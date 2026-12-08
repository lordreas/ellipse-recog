"""Forest rows under the frozen map-null rule (docs/forest_map_rule.md): the landmarks of our stored forest rows, the
engine and count rule of the unified method U (objects only: the config ``ours_uo_car`` of
configs/lidar_benchmarks/unified.toml, list of 50, test2 at 0.3 m, 5 candidates), and the decision of the map-null rule
(docs/map_null.md, "Freeze"; scripts/lidar_benchmarks/map_null.py: run_views, file_rule, tail_model, tail_p).

  forest_mapnull.py run --pair P        one pair: map build, map-only step, queries (writes a jsonl and the map stats)
  forest_mapnull.py table               forms (a) and (b) for every row (forest_map_rule.md tables)

Pairs (named before any result was read): development wp:q04_m03 (Wild-Places Venman, query V-04 / map V-03) and
df:c1_2023-10 (DigiForests C1, query 2023-10 / map 2023-03); test: the other 11 Venman pairs and df:c1_2024-07,
df:d2_2023-10, df:d2_2024-07, df:m2_2023-10, df:m2_2024-07.

Landmarks. Wild-Places: the tree observations of TreeLoc++ (frames/rel, the export of our Venman rows), per frame in
its levelled frame (stem axes, no ground truth). DigiForests: the generic objects of our DigiForests row ("trunks"
values, second levelling; forest/d2/<plot>_<session>_trunks.npz and _level2.npz). Map keyframe pose = the levelled
frame -> world (ground truth; map builder only). The map is built by U's own builder (ours.py build_map, frozen
merge values) from these per-frame landmarks, given to it through its landmark cache.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'lidar_benchmarks'))
sys.path.insert(0, str(HERE.parent / 'forest'))
import data as Dm  # noqa: E402
import map_null as MN  # noqa: E402

OUT = Dm.MAIN / 'data' / 'work' / 'demos' / 'baseline_scale' / 'forest_mapnull'
FOREST = Dm.MAIN / 'data' / 'work' / 'demos' / 'forest'
DEV = ('wp:q04_m03', 'df:c1_2023-10')
WP_PAIRS = [f'wp:q0{a}_m0{b}' for a in range(1, 5) for b in range(1, 5) if a != b]
DF_PAIRS = ['df:c1_2023-10', 'df:c1_2024-07', 'df:d2_2023-10', 'df:d2_2024-07', 'df:m2_2023-10', 'df:m2_2024-07']
EPS = 1e-3


# ---- sources: per frame landmarks (levelled frame) and pose (levelled frame -> world) -----------------------------
class Src:
    def __init__(self, name, uids, poses, sets):
        self.name, self.uids, self.P, self.sets = name, list(uids), np.asarray(poses), sets

    def n(self, seq=None):
        return len(self.uids)

    def uid(self, seq, i):
        return self.uids[int(i)]

    def poses(self, seq=None):
        return self.P

    def scan(self, seq, i):
        return np.zeros((0, 3), np.float32)


def wp_source(seq):
    import treeloc_data as TD
    TD.FOREST = FOREST                       # data of the main checkout (the worktree has no data folder)
    load_session = TD.load_session
    S = load_session('rel', seq)
    P = np.stack([S.pose_lev(k) for k in range(len(S.index))])
    return Src(f'wp{seq}', [f'fmnwp_{seq}_{i}' for i in S.index], P, [np.asarray(t, float) for t in S.trees]), S


EXT = {   # row B: U's object extractor on the raw Wild-Places submaps. 'car' = the frozen values of U (ours_uo_car);
          # 'trunks' = the sensor-level values of our DigiForests row (configs/forest/d2.toml), tried on development only
    'car': dict(max_footprint=4.0, min_extent_z=0.25, min_points=6, max_range=100.0),
    'trunks': dict(min_height=0.5, max_height=3.0, max_footprint=1.2, min_extent_z=1.0, min_points=8, max_range=40.0,
                   voxel=0.1),
    'stems': dict(max_footprint=1.5, min_extent_z=0.5, min_points=6, max_range=40.0),   # development try 2
}


def wp_raw_source(seq, ext):
    """Row B: the raw submaps of the TreeLoc++ frames of session `seq`, levelled from their own ground
    (forest/digiforests.level_transform, no pose), objects of U's extractor with the values EXT[ext]. Pose = the
    Wild-Places submap pose (body -> world; map builder and evaluation only) times the inverse levelling."""
    import treeloc_data as TD
    from digiforests import level_transform
    from scipy.spatial.transform import Rotation
    from ellipse_recog.api import Frame
    from ellipse_recog.landmarks.objects import Objects
    TD.FOREST = FOREST
    S = TD.load_session('rel', seq)
    sub = np.loadtxt(Dm.MAIN / 'data' / 'datasets' / 'forest_other' / 'wild_places_treelocpp' / 'roots' /
                     f'Wild_{seq}' / 'trajectory.txt')[:, 0].astype(int)[S.index]
    root = Path('/media/leonard/T9/ellipse-recog/datasets/wild_places') / f'V-{seq[1:]}'
    cache = OUT / 'rawlm' / f'{seq}_{ext}.npz'
    raw = np.loadtxt(root / 'submap_poses.csv', delimiter=',', skiprows=1, dtype=str)
    if not cache.exists():
        ex = Objects(**EXT[ext])
        sets, Ls, ts = [], [], []
        for k in sub:
            p = np.fromfile(root / 'Clouds_downsampled' / f'{raw[k, 0]}.bin', np.float32).reshape(-1, 4)[:, :3]
            L, _ = level_transform(p.astype(np.float64))
            pl = (p.astype(np.float64) @ L[:3, :3].T).astype(np.float32)
            t0 = time.perf_counter()
            lm = ex.extract(Frame('', pl, np.zeros(len(pl), np.float32), np.zeros(len(pl), np.uint8),
                                  np.zeros((1, 1, 3), np.uint8), np.eye(3), np.eye(4)))
            ts.append(time.perf_counter() - t0)
            sets.append(np.asarray(lm.xyz, float))
            Ls.append(L)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, obj=np.concatenate(sets) if sets else np.zeros((0, 3)),
                 off=np.r_[0, np.cumsum([len(s) for s in sets])], L=np.array(Ls), t=np.array(ts))
    z = np.load(cache)
    o, obj = z['off'], z['obj']                        # read once (each z[...] reads the whole array again)
    sets = [obj[o[i]:o[i + 1]].copy() for i in range(len(o) - 1)]
    v = raw[sub, 1:].astype(float)
    T = np.tile(np.eye(4), (len(sub), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(v[:, 3:7]).as_matrix()
    T[:, :3, 3] = v[:, :3]
    P = np.einsum('kij,kjl->kil', T, np.linalg.inv(z['L']))
    return Src(f'wpb{ext}{seq}', [f'fmnwpb{ext}_{seq}_{i}' for i in S.index], P, sets), S


def df_source(plot, session):
    import d2_digiforests as D2
    D2.OUT, D2.DATA = FOREST / 'd2', Dm.MAIN / 'data' / 'datasets' / 'digiforests'
    sess = next(s for s in D2.sessions(plot) if D2.session_name(s).startswith(session))
    nm = D2.session_name(sess)
    S = D2.Sess(D2.OUT / f'{plot}_{nm}_trunks.npz', 'objects', D2.OUT / f'{plot}_{nm}_level2.npz')
    P = np.stack([S.pose(k) for k in range(len(S.sets))])
    return Src(f'df{plot}{session}', [f'fmndf_{plot}_{nm}_{k}' for k in range(len(S.sets))], P,
               [np.asarray(x, float) for x in S.sets]), S


def landmarks(x):
    from ellipse_recog.landmarks.base import Landmarks
    x = np.asarray(x, np.float32).reshape(-1, 3)
    return Landmarks(x, np.ones(len(x), np.float32), np.full(len(x), 0.3, np.float32), {}, 'objects')


CONFIG = {'name': 'ours_uo_car'}      # --config ours_ufo_car: the final design (docs/map_null.md section 13)
MAPS = OUT / 'maps'                    # the maps of row A (U's map builder; also used by the final design)


def method():
    import lc as L
    return L.OursLC('cpu', L.UNIFIED, CONFIG['name'])


def build(m, src, wd):
    """U's map builder on the given per-frame landmarks (written to its landmark cache under the frame uids)."""
    if (wd / '.built').exists():
        return 0.0
    for u, x in zip(src.uids, src.sets):
        p = m.m.extract.path(u)
        if not p.exists():
            landmarks(x).save(p)
    return m.build(src, None, np.arange(src.n()), wd)


def pair_sources(pair):
    kind, p = pair.split(':')
    if kind.startswith('wp'):
        if kind == 'wp':
            (qs, Sq), (ms, Sm) = wp_source(f'V{p[1:3]}'), wp_source(f'V{p[5:7]}')
        else:                                          # 'wpb-<ext>': row B
            ext = kind.split('-')[1]
            (qs, Sq), (ms, Sm) = wp_raw_source(f'V{p[1:3]}', ext), wp_raw_source(f'V{p[5:7]}', ext)
        import pandas as pd
        csv = pd.read_csv(FOREST / 'results' / f'rel_tuned_{p}.csv')
        rows = np.searchsorted(Sq.index, csv['query'].to_numpy(int))
        assert (Sq.index[rows] == csv['query'].to_numpy(int)).all()
        off = np.asarray(json.loads((FOREST / 'runs' / 'venman' / f'offset_{p}.json').read_text())['offset'])
        return qs, ms, rows, csv['query'].to_numpy(int), csv['in_map'].to_numpy(bool), off
    plot, sess = p.split('_')
    qs, _ = df_source(plot, sess)
    ms, _ = df_source(plot, '2023-03')
    rows = np.arange(qs.n())
    mpos = ms.P[:, :3, 3]
    inm = np.array([np.min(np.linalg.norm(mpos - qs.P[k, :3, 3], axis=1)) <= 5.0 for k in rows])
    return qs, ms, rows, rows, inm, np.zeros(3)


def cmd_run(a):
    global OUT
    CONFIG['name'] = a.config
    if a.out:
        OUT = OUT.parent / a.out
    pair = a.pair
    f = OUT / f'{pair.replace(":", "_")}.jsonl'
    if f.exists():
        print(f'{f} exists')
        return
    OUT.mkdir(parents=True, exist_ok=True)
    qs, ms, rows, qids, inm, off = pair_sources(pair)
    m = method()
    wd = MAPS / ms.name / 'map'
    t0 = time.perf_counter()
    tb = build(m, ms, wd)
    m.load(wd)
    # map-only step (frozen: all views, list of 50, 30 m, first 5, tail above the 90% value)
    stat_f = OUT / 'mapstep' / f'{ms.name}.npz'
    top = m.m.lmrule['top']
    if not stat_f.exists():
        m.m.lmrule['top'] = 50
        nv, dt = MN.run_views(m.m, wd, stat_f, tag='fmn')
        m.m.lmrule['top'] = top
        print(f'{pair}: map {ms.name}, map-only step {nv} views in {dt:.0f} s', flush=True)
    r = MN.file_rule(np.load(stat_f))
    b, l = r['best'][np.isfinite(r['best'])], r['lead'][np.isfinite(r['lead'])]
    V = len(b)
    tbm, tlm = (MN.tail_model(b), MN.tail_model(l)) if V >= MN.MIN_VIEWS else (None, None)
    info = dict(pair=pair, map=ms.name, views=V, build_s=tb,
                theta=float(MN.level(tbm)) if tbm else None, delta=float(MN.level(tlm)) if tlm else None,
                u_b=tbm and tbm['u'], sigma_b=tbm and tbm['sigma'], m_b=tbm and tbm['m'],
                u_l=tlm and tlm['u'], sigma_l=tlm and tlm['sigma'], m_l=tlm and tlm['m'])
    out = []
    for k, qid, im in zip(rows, qids, inm):
        x = qs.sets[k]
        gt = qs.P[k].copy()
        gt[:3, 3] += off
        rec = dict(query=int(qid), in_map=bool(im), n=len(x))
        if len(x) >= 3:
            m.m._frame_uid = f'fmnq_{qs.name}_{k}'
            t1 = time.perf_counter()
            est = m.m._localize_vote(np.asarray(x, np.float64), landmarks(x), {})
            rec['ms'] = 1e3 * (time.perf_counter() - t1)
            d = est.debug
            if 'lm_score' in d and est.T_map_lidar is not None:
                s, g = float(np.asarray(d['lm_score'])[int(d['lm_pick'])]), float(d['lm_margin'])
                T = np.asarray(est.T_map_lidar)
                rec.update(s=s, g=g, te=float(np.linalg.norm(T[:3, 3] - gt[:3, 3])),
                           txy=float(np.linalg.norm(T[:2, 3] - gt[:2, 3])),
                           re=float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3].T @ gt[:3, :3]) - 1) / 2, -1, 1)))))
                if tbm:
                    S = -np.log10(float(MN.tail_p(s, tbm)))
                    G = -np.log10(float(MN.tail_p(g, tlm)))
                    rec.update(S=S, G=G, answer=bool(S >= 3 and G >= 3))
        out.append(rec)
    with open(f, 'w') as fh:
        for x in out:
            fh.write(json.dumps(x) + '\n')
    info['run_s'] = time.perf_counter() - t0
    f.with_suffix('.meta.json').write_text(json.dumps(info))
    na = sum(x.get('answer', False) for x in out)
    print(f'{pair}: {len(out)} queries, {na} answers, theta {info["theta"]}, delta {info["delta"]}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'table'])
    ap.add_argument('--pair', default=DEV[0])
    ap.add_argument('--config', default='ours_uo_car', help='ours_ufo_car: the final design')
    ap.add_argument('--out', default='', help='output folder next to forest_mapnull (final design: forest_final)')
    a = ap.parse_args()
    if a.cmd == 'run':
        cmd_run(a)
    else:
        import forest_mapnull_table as T
        T.main()


if __name__ == '__main__':
    main()
