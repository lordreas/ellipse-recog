"""D2: generic objects (no tree-specific feature) on DigiForests ground scans, then the shared engine.

Stages:
- ``extract``: per scan: level from the scan's own ground (``digiforests.level_transform``), run the Boreas
  object extractor with the parameter values of one ``[extract.<variant>]`` of ``configs/forest/d2.toml``;
  also the oracle stems from the tree-instance labels (diagnosis only). Saved per session.
- ``eval``: revisits inside one session (the sessions are separate SLAM frames, see the progress file). The
  session is cut into ``blocks`` time blocks; a query scan of block k sees a map made of the scans outside
  blocks k-1..k+1 (merged in the SLAM frame with the poses; map building only). Per query: found-again share at
  the true pose and the chance level (``core/diagnose``); then ``Engine(map, cfg).localize(query)`` with
  ``vote_dof = 'full'``. A query is "in map" if a map scan lies within 5 m of it (the TreeLoc++ rule).

Usage:
  env -u PYTHONPATH uv run python scripts/forest/d2_digiforests.py extract --plot m1 --variant default
  env -u PYTHONPATH uv run python scripts/forest/d2_digiforests.py eval --plot m1 --variant default --part tune
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from digiforests import DATA, REPO, extract_objects, level_transform, load_xyz, read_labels, read_poses  # noqa: E402

sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.core.diagnose import chance_level, found_again  # noqa: E402
from ellipse_recog.core.types import EngineConfig, LandmarkSet  # noqa: E402
from ellipse_recog.landmarks.objects import height_above_ground  # noqa: E402

OUT = REPO / 'data' / 'work' / 'demos' / 'forest' / 'd2'
CFG = REPO / 'configs' / 'forest' / 'd2.toml'


def sessions(plot: str) -> list[Path]:
    return sorted(p.parent for p in (DATA / plot).glob('raw/*/*/*/poses.txt'))


def session_name(s: Path) -> str:
    return f'{s.parent.name}_{s.name}'             # e.g. 2023-03_exp07-m1


def oracle_stems(p_lev: np.ndarray, sem: np.ndarray, inst: np.ndarray, fine: np.ndarray, stem_fine: int):
    """Stem position per labelled tree instance: XY centre of its stem points 1.0-2.0 m above the local
    ground, z = local ground. Ground-truth labels: diagnosis only, never a front-end."""
    h = height_above_ground(p_lev)
    g = p_lev[:, 2] - h
    m = (sem == 3) & (fine == stem_fine) & (inst > 0) & (h > 1.0) & (h < 2.0)
    out = []
    for i in np.unique(inst[m]):
        k = m & (inst == i)
        if k.sum() < 5:
            continue
        xy = p_lev[k, :2].mean(0)
        out.append([xy[0], xy[1], float(np.median(g[k]))])
    return np.asarray(out).reshape(-1, 3)


def extract(a):
    cfg = tomllib.loads(CFG.read_text())
    params = cfg['extract'][a.variant]
    OUT.mkdir(parents=True, exist_ok=True)
    for s in sessions(a.plot):
        name = f'{a.plot}_{session_name(s)}_{a.variant}'
        dst = OUT / f'{name}.npz'
        if dst.exists() and not a.force:
            print('exists', dst)
            continue
        stamps, T = read_poses(s / 'poses.txt')
        files = sorted((s / 'ground_clouds').glob('*.pcd'))
        st = np.array([int(f.stem.split('_')[1]) + int(f.stem.split('_')[2]) * 1e-9 for f in files])
        match = np.array([int(np.argmin(np.abs(stamps - t))) for t in st])
        if np.abs(stamps[match] - st).max() > 0.01:
            raise RuntimeError('scan without pose')
        objs, stems, Ls, info, times = [], [], [], [], []
        stem_fine = None
        for f in files[::a.stride]:
            p = load_xyz(f)
            t0 = time.perf_counter()
            L, li = level_transform(p)
            pl = p @ L[:3, :3].T
            x, _ = extract_objects(pl, params)
            times.append(time.perf_counter() - t0)
            lab = s / 'labels' / (f.stem + '.label')
            if lab.exists() and a.variant == 'default':
                w = np.fromfile(lab, np.uint32)
                sem, inst = read_labels(lab)
                fine = ((w >> 8) & 0xFF).astype(np.int32)
                if stem_fine is None:          # the fine class of trees whose points are lower = stem
                    hh = height_above_ground(pl)
                    cand = [(np.median(hh[(sem == 3) & (fine == c)]), c) for c in np.unique(fine[sem == 3])]
                    stem_fine = int(min(cand)[1])
                stems.append(oracle_stems(pl, sem, inst, fine, stem_fine))
            objs.append(x)
            Ls.append(L)
            info.append(li.get('tilt_deg', np.nan))
        idx = np.arange(len(files))[::a.stride]
        np.savez_compressed(dst, files=np.array([f.name for f in files])[idx], T=T[match][idx], L=np.array(Ls),
                            tilt=np.array(info), n_obj=np.array([len(o) for o in objs]),
                            obj=np.concatenate(objs) if objs else np.zeros((0, 3)),
                            obj_off=np.r_[0, np.cumsum([len(o) for o in objs])],
                            stem=np.concatenate(stems) if stems else np.zeros((0, 3)),
                            stem_off=np.r_[0, np.cumsum([len(o) for o in stems])] if stems else np.zeros(1, int),
                            stem_fine=-1 if stem_fine is None else stem_fine, extract_s=np.array(times),
                            params=json.dumps(params))
        n = np.array([len(o) for o in objs])
        print(name, 'scans', len(idx), 'objects per scan q10/50/90', np.percentile(n, [10, 50, 90]),
              'stems per scan median', np.median([len(o) for o in stems]) if stems else None,
              'extract s median %.3f' % np.median(times), 'tilt median %.1f' % np.nanmedian(info), flush=True)


def level2(a):
    """Second levelling per scan from thin vertical clusters (``digiforests.axis_level``), scan only. The tilt of
    the ground-levelled and of the axis-levelled frame against the SLAM vertical is stored for diagnosis."""
    from digiforests import axis_level
    for s in sessions(a.plot):
        z = np.load(OUT / f'{a.plot}_{session_name(s)}_default.npz')
        L2s, nax, t1, t2 = [], [], [], []
        for k, f in enumerate(z['files']):
            p = load_xyz(s / 'ground_clouds' / str(f))
            L = z['L'][k]
            L2, n = axis_level(p @ L[:3, :3].T)
            L2s.append(L2)
            nax.append(n)
            T = z['T'][k]
            t1.append(np.degrees(np.arccos(np.clip((T @ np.linalg.inv(L))[2, 2], -1, 1))))
            t2.append(np.degrees(np.arccos(np.clip((T @ np.linalg.inv(L2 @ L))[2, 2], -1, 1))))
        t1, t2 = np.array(t1), np.array(t2)
        np.savez_compressed(OUT / f'{a.plot}_{session_name(s)}_level2.npz', files=z['files'], L2=np.array(L2s),
                            n_axes=np.array(nax), tilt_ground=t1, tilt_axes=t2)
        print(session_name(s), 'axes per scan median', np.median(nax), 'tilt vs SLAM vertical: ground levelling '
              'q50 %.2f q90 %.2f max %.2f; axis levelling q50 %.2f q90 %.2f max %.2f deg' % (
                  *np.percentile(t1, [50, 90]), t1.max(), *np.percentile(t2, [50, 90]), t2.max()), flush=True)


class Sess:
    def __init__(self, path: Path, kind: str, level2: Path | None = None):
        z = np.load(path)
        self.T, self.L = z['T'], z['L']
        key, off = ('obj', 'obj_off') if kind == 'objects' else ('stem', 'stem_off')
        obj, o = z[key], z[off]                    # read each array once (every z[...] decompresses it again)
        self.sets = [obj[o[k]:o[k + 1]].copy() for k in range(len(o) - 1)]
        self.files = z['files']
        if level2:                                 # landmarks and poses in the axis-levelled frame
            l2 = np.load(level2)
            assert (l2['files'] == self.files).all()
            self.L = np.einsum('kij,kjl->kil', l2['L2'], self.L)
            self.sets = [x @ R[:3, :3].T for x, R in zip(self.sets, l2['L2'])]

    def pose(self, k):                                 # levelled scan -> SLAM frame
        return self.T[k] @ np.linalg.inv(self.L[k])

    def world(self, k):
        P = self.pose(k)
        return self.sets[k] @ P[:3, :3].T + P[:3, 3]


def merge(obs, fr, radius, min_obs):
    tree = cKDTree(obs)
    owner = np.full(len(obs), -1)
    k = 0
    for i in range(len(obs)):
        if owner[i] >= 0:
            continue
        nb = np.asarray(tree.query_ball_point(obs[i], radius), int)
        nb = nb[owner[nb] < 0]
        owner[nb] = k
        k += 1
    key = np.unique(np.c_[owner, fr], axis=0)
    nfr = np.bincount(key[:, 0], minlength=k)
    keep = nfr >= min_obs
    remap = np.full(k, -1)
    remap[keep] = np.arange(keep.sum())
    owner = remap[owner]
    M = int(keep.sum())
    x = np.zeros((M, 3))
    cnt = np.bincount(owner[owner >= 0], minlength=M)
    np.add.at(x, owner[owner >= 0], obs[owner >= 0])
    return x / np.maximum(cnt, 1)[:, None], owner


def build_map(S: Sess, scans, radius, min_obs) -> LandmarkSet:
    obs = [S.world(k) for k in scans]
    fr = np.concatenate([np.full(len(o), k) for k, o in zip(scans, obs)])
    obs = np.concatenate(obs)
    x, owner = merge(obs, fr, radius, min_obs)
    views = []
    for k in scans:
        ids = np.unique(owner[(fr == k) & (owner >= 0)])
        if len(ids) >= 4:
            views.append(ids)
    return LandmarkSet(x=x, views=views, kind=np.zeros(len(x), int))


def evaluate(a):
    from ellipse_recog.core.engine import Engine, limit_gpu_memory
    from scipy.spatial.transform import Rotation
    cfg = tomllib.loads(CFG.read_text())
    ec = dict(cfg['engine'])
    ec.update(json.loads(a.engine_json) if a.engine_json else {})
    if 'pool_radii' in ec:
        ec['pool_radii'] = tuple(ec['pool_radii'])
    ecfg = EngineConfig(**ec)
    ecfg.extra['keep_votes'] = bool(a.debug)
    limit_gpu_memory(2.0)
    rows, summaries, debug = [], {}, []
    name = a.name or f'd2_{a.plot}_{a.variant}_{a.kind}'
    jobs = []                                  # (map session, map scans, query session, query scans, block)
    sess = {session_name(s): Sess(OUT / f'{a.plot}_{session_name(s)}_{a.variant}.npz', a.kind,
                                     OUT / f'{a.plot}_{session_name(s)}_level2.npz' if a.level2 else None)
            for s in sessions(a.plot)}
    if a.map_session:                          # across sessions: map = one whole session, queries = the others
        Sm = sess[a.map_session]
        for qn, Sq in sess.items():
            if qn != a.map_session:
                jobs.append((a.map_session, Sm, np.arange(len(Sm.sets)), qn, Sq, np.arange(len(Sq.sets))[::a.qstride], -1))
    else:                                      # revisits inside one session
        for sn, S in sess.items():
            n = len(S.sets)
            block = np.minimum((np.arange(n) * cfg['map']['blocks']) // n, cfg['map']['blocks'] - 1)
            for b in range(cfg['map']['blocks']):
                jobs.append((sn, S, np.flatnonzero(np.abs(block - b) > 1), sn, S, np.flatnonzero(block == b)[::a.qstride], b))
    for mname, Sm, mscans, qname, Sq, qscans, b in jobs:
        S = Sq
        pos = Sq.T[:, :3, 3]
        if True:
            lm = build_map(Sm, mscans, cfg['map']['merge_radius'], cfg['map']['min_obs'])
            if len(lm) < 8:
                continue
            eng = Engine(lm, ecfg)
            map_file = f'map_{name}_{mname}' + (f'_b{b}' if b >= 0 else '') + '.npz'
            if a.debug:                            # every map that a debug query uses
                np.savez_compressed(REPO / 'data' / 'work' / 'demos' / 'forest' / map_file, x=lm.x, kind=lm.kind,
                                    dataset=f'DigiForests {a.plot} {mname}' + (f' (map of the scans outside blocks {b - 1}..{b + 1})' if b >= 0 else ''))
            mpos = Sm.T[mscans, :3, 3]
            ptree = cKDTree(mpos)
            ltree = cKDTree(lm.x)
            for k in qscans:
                x = S.sets[k]
                P = S.pose(k)
                in_map = bool(len(ptree.query_ball_point(pos[k], 5.0)))
                q = LandmarkSet(x=x)
                r = dict(query=f'{qname}/{S.files[k]}', session=qname, map_session=mname, block=int(b), part=a.part,
                         in_map=in_map, n=len(x), map_size=len(lm))
                if len(x):
                    fa = found_again(q, lm, P[:3, :3], P[:3, 3], radius=ecfg.count_radius, tree=ltree)
                    r['found_again'] = fa['share']
                    if a.chance and k % 10 == 0:
                        c = chance_level(q, lm, radius=ecfg.count_radius, samples=50, seed=int(k))
                        r['chance_mean'], r['chance_max'] = c['mean'], c['max']
                t0 = time.perf_counter()
                res = eng.localize(q) if len(x) >= 4 else None
                r['time_ms'] = 1e3 * (time.perf_counter() - t0)
                r['answered'] = bool(res is not None and res.accepted)
                r['count'] = res.count if res is not None else 0
                r['score'] = res.score if res is not None else -np.inf
                r['count_other'] = res.stats.get('count_other', np.nan) if res is not None else np.nan
                if res is not None and res.groups and len(res.groups.get('count', [])):
                    r['best_count'] = int(np.max(np.asarray(res.groups['count'])))
                if r['answered']:
                    d = res.t - P[:3, 3]
                    Rd = res.R.T @ P[:3, :3]
                    r['te'] = float(np.linalg.norm(d))
                    r['txy'] = float(np.linalg.norm(d[:2]))
                    r['re'] = float(np.degrees(np.arccos(np.clip((np.trace(Rd) - 1) / 2, -1, 1))))
                    # heading of the levelled x axis in the SLAM frame, estimated vs true
                    ye = np.arctan2(res.R[1, 0], res.R[0, 0])
                    yt = np.arctan2(P[1, 0], P[0, 0])
                    r['yaw_deg'] = float(np.degrees(abs((ye - yt + np.pi) % (2 * np.pi) - np.pi)))
                rows.append(r)
                if a.debug and res is not None and len(debug) < 400:
                    debug.append((r['query'], x, res, P, dict(r, map_file=map_file)))
            del eng
    df = pd.DataFrame(rows)
    for c in ('te', 'txy', 'yaw_deg', 're', 'chance_mean', 'chance_max', 'found_again'):
        if c not in df:
            df[c] = np.nan
    df['found'] = df.answered & (df.te <= 1.0) & (df.re <= 5.0)
    df['wrong'] = df.answered & ~df.found
    df['found_2d'] = df.answered & (df.txy <= 1.0) & (df.yaw_deg <= 5.0)
    df['wrong_place'] = df.answered & ((df.txy > 5.0) | (df.yaw_deg > 10.0))
    res_dir = REPO / 'data' / 'work' / 'demos' / 'forest' / 'results'
    df.to_csv(res_dir / f'{name}.csv', index=False)
    im = df[df.in_map]
    summ = dict(name=name, plot=a.plot, variant=a.variant, kind=a.kind, part=a.part, map_session=a.map_session, level2=a.level2, n=len(df), in_map=len(im),
                answered=int(df.answered.sum()), correct=int(df.found.sum()), found=int(im.found.sum()),
                wrong=int(df.wrong.sum()), correct_2d=int(df.found_2d.sum()), wrong_place=int(df.wrong_place.sum()), answered_not_in_map=int((df.answered & ~df.in_map).sum()),
                landmarks_per_scan_median=float(df.n.median()), found_again_in_map=float(im.found_again.mean()),
                chance_mean=float(df.chance_mean.mean()), chance_max=float(df.chance_max.mean()),
                time_ms_median=float(df.time_ms.median()), engine=ec)
    (res_dir / f'{name}.summary.json').write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(summ, default=float))
    if a.debug:
        write_debug(name, df, debug, ecfg, a)


def write_debug(name, df, debug, ecfg, a):
    from d3_treeloc import vote_groups
    d = REPO / 'data' / 'work' / 'demos' / 'forest' / 'debug' / name
    d.mkdir(parents=True, exist_ok=True)
    by = {q: (x, res, P, r) for q, x, res, P, r in debug}
    cats = [df[df.found], df[df.wrong], df[~df.answered]]
    sel = []
    for c in cats:
        c = c[c['query'].isin(by)]
        if len(c):
            sel += list(c['query'].iloc[np.linspace(0, len(c) - 1, min(len(c), a.debug // 3 + 2)).astype(int)])
    for q in sorted(set(sel))[:50]:
        x, res, P, r = by[q]
        vt, vw, vg, vy = vote_groups(res, ecfg.vote_cell, ecfg.vote_angle_deg)
        np.savez_compressed(
            d / (q.replace('/', '__') + '.npz'), q_x=x, est_R=res.R if res.R is not None else np.full((3, 3), np.nan),
            est_t=res.t if res.t is not None else np.full(3, np.nan), est_s=1.0, accepted=res.accepted,
            true_R=P[:3, :3], true_t=P[:3, 3], true_s=1.0,
            matches=res.matches if res.matches is not None else np.zeros((0, 2), int), vote_t=vt, vote_w=vw,
            vote_group=vg, vote_yaw=vy, vote_cell=ecfg.vote_cell, map=r['map_file'],
            group_count=np.asarray(res.groups.get('count', np.zeros(0))) if res.groups else np.zeros(0),
            accept_line=ecfg.accept_count + ecfg.accept_slope * res.n, count=res.count, n=res.n, image='',
            landmark_uv=np.full((len(x), 2), np.nan),
            text=f"DigiForests {a.plot} {q}: {a.kind} ({a.variant}); answered={r['answered']} te={r.get('te', np.nan):.2f} m "
                 f"re={r.get('re', np.nan):.2f} deg count={r['count']} n={r['n']}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['extract', 'eval', 'level2'])
    ap.add_argument('--plot', default='m1')
    ap.add_argument('--variant', default='default')
    ap.add_argument('--kind', default='objects', choices=['objects', 'stems'])
    ap.add_argument('--part', default='tune')
    ap.add_argument('--name', default='')
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--qstride', type=int, default=1)
    ap.add_argument('--engine-json', default='')
    ap.add_argument('--chance', action='store_true')
    ap.add_argument('--debug', type=int, default=0)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--level2', action='store_true', help='use the second levelling (thin vertical clusters)')
    ap.add_argument('--map-session', default='', help='across sessions: name of the map session (e.g. 2023-03_exp20-d2)')
    a = ap.parse_args()
    {'extract': extract, 'eval': evaluate, 'level2': level2}[a.stage](a)
