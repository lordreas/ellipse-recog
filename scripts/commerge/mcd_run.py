"""Task C3: our frozen reference and the Commerge front part on MCD NTU (Livox Mid-70), same keyframes.

Map = keyframes of one session (with their true poses); queries = keyframes of another session. Pairs: ntu_day_01
-> ntu_day_02 (tune pair: any sensor adaptation and the front part's two thresholds), ntu_day_01 -> ntu_day_10 (report
pair). Commands (data under data/work/demos/commerge/mcd/):

  solid   --seq S                   SOLiD per keyframe (profile mid70, field of view turned by the mounting pitch)
  objects --seq S                   our objects per keyframe (today's extractor, frozen Boreas values)
  map     --seq S                   our landmark map of a session (the Boreas map builder: 0.6 m, seen twice)
  front   --map A --query B         SOLiD top 1 over all of A, KISS-Matcher + GICP against it (method side only)
  ours    --map A --query B         the frozen reference ours_gpu_tri_comb_lv2o3 (GPU), on the query objects
  table   --map A --query B         per-query table with the truth (tables/cm-mcd-<A>-<B>.csv)

Ground truth: the map builder reads the map session's keyframe poses; the evaluator reads the query poses. The
methods get the query points (front) or the query objects (ours) in the query frame Q only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import cm_lib as L  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
MCDW = L.WORK / 'mcd'
REF_CONFIG = REPO / 'configs' / 'limits' / 'lv_ho_fw.toml'
REF_METHOD = 'ours_gpu_tri_comb_lv2o3'
FROZEN = dict(max_footprint=4.0, min_extent_z=0.25, min_points=6, max_range=100.0)   # cross/data.py FROZEN


def dataset(seq: str) -> str:
    """Values chosen on a tune pair are kept per dataset and query form: 'venman', 'mcd', or 'mcd_acc<N>' (queries of N
    accumulated sweeps)."""
    if seq.startswith('venman'):
        return 'venman'
    import re
    m = re.search(r'_acc(\d+)$', seq)
    return f'mcd_acc{m.group(1)}' if m else 'mcd'


class KF:
    """Keyframes of a session (mcd_prep.py)."""

    def __init__(self, seq: str):
        z = np.load(MCDW / seq / 'keyframes.npz')
        self.seq, self.stamp, self.T, self.off = seq, z['stamp'], z['T'], z['off']
        self.T_B_L = z['T_B_L']
        side = MCDW / seq / 'xyz.npy'            # the points as a plain array, memory-mapped (low RAM)
        if not side.exists():
            tmp = side.with_name(f'xyz.{os.getpid()}.npy')
            np.save(tmp, z['xyz'])
            tmp.replace(side)
        if 'xyz' in z.files:                     # keep the points once: keyframes.npz without them
            rest = {k: z[k] for k in z.files if k != 'xyz'}
            tmp = MCDW / seq / f'keyframes.{os.getpid()}.npz'
            np.savez(tmp, **rest)
            tmp.replace(MCDW / seq / 'keyframes.npz')
        self.xyz = np.load(side, mmap_mode='r')

    def __len__(self):
        return len(self.stamp)

    def scan(self, k: int) -> np.ndarray:
        return self.xyz[self.off[k]:self.off[k + 1]]

    def uid(self, k: int) -> str:
        return f'{self.seq}/{k:05d}'


def mid70_extractor(kf: KF):
    """SOLiD for the Mid-70 in the query frame: the data-sheet field of view (+-35.2 deg) about the elevation of the
    sensor's axis in Q (from the calibration), the rest of the profile unchanged."""
    import solid
    R_Q_L = np.diag([1.0, -1.0, -1.0]) @ kf.T_B_L[:3, :3]
    ax = R_Q_L @ np.array([1.0, 0.0, 0.0])
    el = float(np.degrees(np.arcsin(np.clip(ax[2], -1, 1))))
    cfg = solid.Config()
    for k, v in L.SOLID_PROFILES['mid70'].items():
        setattr(cfg, k, v)
    cfg.fov_up, cfg.fov_down = el + 35.2, el - 35.2
    return solid.Extractor(cfg), el


def cmd_solid(a):
    kf = KF(a.seq)
    if a.seq.startswith('venman'):
        ext, el = L.solid_extractor('venman'), float('nan')
    else:
        ext, el = mid70_extractor(kf)
    R, A, t = [], [], []
    for k in range(len(kf)):
        r, aa, dt = L.describe(ext, kf.scan(k))
        R.append(r)
        A.append(aa)
        t.append(dt)
    np.savez(MCDW / a.seq / 'solid.npz', rsolid=np.stack(R), asolid=np.stack(A), t_desc=np.array(t), axis_el=el)
    print(f'{a.seq}: SOLiD of {len(kf)} keyframes, sensor axis elevation {el:.2f} deg, {np.median(t) * 1e3:.2f} ms')


def cmd_objects(a):
    from ellipse_recog.api import Frame
    from ellipse_recog.landmarks.base import make_extractor
    kf = KF(a.seq)
    ex = make_extractor('objects', **FROZEN)
    xs, ts = [], []
    for k in range(len(kf)):
        p = kf.scan(k)
        fr = Frame(kf.uid(k), p, np.zeros(len(p), np.float32), np.zeros(len(p), np.uint8),
                   np.zeros((1, 1, 3), np.uint8), np.eye(3), np.eye(4))
        t = time.perf_counter()
        lm = ex.extract(fr)
        ts.append(time.perf_counter() - t)
        xs.append(np.asarray(lm.xyz, np.float32))
    n = np.array([len(x) for x in xs])
    np.savez(MCDW / a.seq / 'objects.npz', off=np.r_[0, np.cumsum(n)], xyz=np.concatenate(xs), extract_s=np.array(ts),
             values=json.dumps(FROZEN))
    print(f'{a.seq}: objects per keyframe median {np.median(n):.0f} (p10 {np.percentile(n, 10):.0f}, p90 '
          f'{np.percentile(n, 90):.0f}), extraction {np.median(ts) * 1e3:.1f} ms')


def objects(seq: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = np.load(MCDW / seq / 'objects.npz')
    return z['off'], z['xyz'], z['extract_s']


def map_dir(seq: str) -> Path:
    return MCDW / 'maps' / seq


def cmd_map(a):
    from ellipse_recog.api import Frame, MapFrame
    from ellipse_recog.landmarks.base import Landmarks
    from ellipse_recog.landmarks.map import build_landmark_map
    kf = KF(a.seq)
    off, xyz, _ = objects(a.seq)
    e = np.zeros((0, 3), np.float32)
    frames = (MapFrame(Frame(kf.uid(k), e, np.zeros(0, np.float32), np.zeros(0, np.uint8),
                             np.zeros((1, 1, 3), np.uint8), np.eye(3), np.eye(4)), kf.T[k]) for k in range(len(kf)))

    def ext(fr):
        k = int(fr.uid.split('/')[1])
        x = xyz[off[k]:off[k + 1]]
        return Landmarks(x, np.ones(len(x), np.float32), np.zeros(len(x), np.float32), {}, 'objects')
    lm = build_landmark_map(frames, ext, merge_radius=0.6, min_obs=2, log=lambda *s: None)
    wd = map_dir(a.seq)
    wd.mkdir(parents=True, exist_ok=True)
    lm.save(wd / 'landmarks.npz')
    (wd / '.built').write_text(json.dumps(dict(seq=a.seq, keyframes=len(kf), landmarks=len(lm.xyz),
                                               values=FROZEN), indent=1))
    print(f'{a.seq}: landmark map of {len(kf)} keyframes: {len(lm.xyz)} objects -> {wd}')


def _jsonl(path: Path) -> dict:
    rows = {}
    if path.exists():
        for s in path.read_text().splitlines():
            try:
                r = json.loads(s)
                rows[r['uid']] = r
            except (json.JSONDecodeError, KeyError):
                pass
    return rows


def front_map(a) -> str:
    """The map session of the front part: --front-map, else the map of an accumulated query form when it exists
    (map and query keyframes accumulated alike), else --map."""
    if getattr(a, 'front_map', None):
        return a.front_map
    import re
    m = re.search(r'_acc(\d+)$', a.query or '')
    if m and (MCDW / f'{a.map}_acc{m.group(1)}' / 'keyframes.npz').exists():
        return f'{a.map}_acc{m.group(1)}'
    return a.map


def ours_map(map_seq: str, query: str) -> str:
    """Our map for a query form: for queries of N accumulated sweeps the map built from the map session's keyframes
    accumulated the same way (maps/<map>_acc<N>), when it exists; else the single-sweep map."""
    import re
    m = re.search(r'_acc(\d+)$', query or '')
    if m and (MCDW / 'maps' / f'{map_seq}_acc{m.group(1)}' / 'landmarks.npz').exists():
        return f'{map_seq}_acc{m.group(1)}'
    return map_seq


def cmd_front(a):
    fm = front_map(a)
    M, Q = KF(fm), KF(a.query)
    sm = np.load(MCDW / fm / 'solid.npz')
    sq = np.load(MCDW / a.query / 'solid.npz')
    R = L.normalise_rows(sm['rsolid'].astype(np.float32))
    out = L.WORK / 'raw' / f'mcd-front-{a.map}-{a.query}' / f'part{a.part.replace("/", "of")}.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    for p in out.parent.glob('*.jsonl'):
        done |= set(_jsonl(p))
    i, n = map(int, a.part.split('/'))
    ks = [k for k in range(0, len(Q), a.every)][i::n]
    with open(out, 'a') as f:
        for k in ks:
            if Q.uid(k) in done:
                continue
            r = sq['rsolid'][k].astype(np.float32)
            t = time.perf_counter()
            s = R @ (r / max(np.linalg.norm(r), 1e-12))
            top = np.argpartition(-s, 5)[:5]
            top = top[np.argsort(-s[top])]
            t_ret = time.perf_counter() - t
            j = int(top[0])
            reg = L.register(L.drop_near(Q.scan(k), L.REG['min_range']), L.drop_near(M.scan(j), L.REG['min_range']))
            row = dict(uid=Q.uid(k), k=k, top=top.tolist(), sim=s[top].astype(float).round(6).tolist(),
                       reg_ok=reg.ok, inliers=reg.inliers, gicp_ok=reg.gicp_ok, gicp_err=reg.gicp_err,
                       T_rel_kiss=reg.T_kiss.ravel().tolist(), T_rel_gicp=reg.T_gicp.ravel().tolist(),
                       T_kiss=(M.T[j] @ reg.T_kiss).ravel().tolist(), T_gicp=(M.T[j] @ reg.T_gicp).ravel().tolist(),
                       t_desc=float(sq['t_desc'][k]), t_ret=t_ret, t_kiss=reg.t_kiss, t_gicp=reg.t_gicp,
                       n_points=int(len(Q.scan(k))))
            f.write(json.dumps(row) + '\n')
            f.flush()
    print(f'front {a.map} -> {a.query} part {a.part}: done')


def reference_params() -> dict:
    cfg = tomllib.loads(REF_CONFIG.read_text())['methods'][REF_METHOD]
    return json.loads(json.dumps(cfg))


def cmd_ours(a):
    import torch
    from ellipse_recog.api import Frame, make_method
    from ellipse_recog.landmarks.base import Landmarks
    Q = KF(a.query)
    off, xyz, ext_s = objects(a.query)
    p = reference_params()
    p['gpu']['gpu_memory_gb'] = float(a.gpu_gb)
    m = make_method(p.pop('method'), p)
    m.name = REF_METHOD
    t0 = time.perf_counter()
    m.load_map(map_dir(ours_map(a.map, a.query)))
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    provider = {}
    m.extract = lambda frame: provider[frame.uid]           # the query objects; no ground truth
    e = np.zeros((0, 3), np.float32)
    out = L.WORK / 'raw' / f'mcd-ours-{a.map}-{a.query}' / 'part0of1.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as f:
        for k in range(len(Q)):
            uid = Q.uid(k)
            x = xyz[off[k]:off[k + 1]]
            provider[uid] = Landmarks(x, np.ones(len(x), np.float32), np.zeros(len(x), np.float32), {}, 'objects',
                                      float(ext_s[k]))
            fr = Frame(uid, e, np.zeros(0, np.float32), np.zeros(0, np.uint8), np.zeros((1, 1, 3), np.uint8),
                       np.eye(3), np.eye(4))
            t = time.perf_counter()
            try:
                est = m.localize(fr, None)
                status = 'ok'
            except Exception as ex:                              # recorded per query
                from ellipse_recog.api import Estimate
                est, status = Estimate.none(), f'error {type(ex).__name__}: {ex}'[-300:]
            wall = time.perf_counter() - t
            provider.pop(uid, None)
            T = None if est.T_map_lidar is None else np.asarray(est.T_map_lidar).ravel().tolist()
            f.write(json.dumps(dict(uid=uid, k=k, n=int(len(x)), status=status, T=T, score=float(est.score),
                                    wall_s=wall, **{f't_{kk}': float(v) for kk, v in est.timing.items()})) + '\n')
    print(f'ours {a.map} -> {a.query}: {len(Q)} queries, map load {load_s:.1f} s')


def cmd_table(a):
    import pandas as pd
    M, Q = KF(a.map), KF(a.query)
    kfp = M.T[:, :3, 3]
    tf = L.WORK / f'thresholds_{dataset(a.query)}.json'
    thr = json.loads(tf.read_text()) if tf.exists() \
        else {'sim': -1.0, 'inliers': 0}
    fr = _jsonl_all(L.WORK / 'raw' / f'mcd-front-{a.map}-{a.query}')
    ou = _jsonl_all(L.WORK / 'raw' / f'mcd-ours-{a.map}-{a.query}')
    off, _, _ = objects(a.query)
    rows = []
    for k in range(len(Q)):
        uid = Q.uid(k)
        Tg = Q.T[k]
        d = np.linalg.norm(kfp - Tg[:3, 3], axis=1)
        row = dict(uid=uid, k=k, stamp=float(Q.stamp[k]), kf_dist=float(d.min()), gt_5=int(d.min() <= 5),
                   gt_15=int(d.min() <= 15), n_points=int(len(Q.scan(k))), n_objects=int(off[k + 1] - off[k]))
        r = fr.get(uid)
        if r is not None:
            top1 = int(r['top'][0])
            Tk, Tq = np.reshape(r['T_kiss'], (4, 4)), np.reshape(r['T_gicp'], (4, 4))
            tek, rek = L.pose_error(Tk, Tg) if r['reg_ok'] else (np.nan, np.nan)
            teg, reg_ = L.pose_error(Tq, Tg) if r['reg_ok'] else (np.nan, np.nan)
            acc = bool(r['reg_ok'] and r['sim'][0] >= thr['sim'] and r['inliers'] >= thr['inliers'])
            row.update(top1=top1, sim1=r['sim'][0], sim2=r['sim'][1], top1_dist=float(d[top1]),
                       r1_5=int(d[top1] <= 5), r1_15=int(d[top1] <= 15), reg_ok=int(r['reg_ok']),
                       inliers=r['inliers'], gicp_ok=int(r['gicp_ok']), te_kiss=tek, re_kiss=rek, te_gicp=teg,
                       re_gicp=reg_, acc=int(acc), cls_kiss=L.classify(acc, tek, rek),
                       cls_gicp=L.classify(acc, teg, reg_), t_desc=r['t_desc'], t_ret=r['t_ret'],
                       t_kiss=r['t_kiss'], t_gicp=r['t_gicp'])
        o = ou.get(uid)
        if o is not None:
            if o['T'] is None:
                row.update(ours_cls='none', ours_te=np.nan, ours_re=np.nan)
            else:
                te, re = L.pose_error(np.reshape(o['T'], (4, 4)), Tg)
                row.update(ours_cls=L.classify(True, te, re), ours_te=te, ours_re=re)
            row.update(ours_status=o['status'], ours_engine_s=o.get('t_backend_s', np.nan),
                       ours_extract_s=o.get('t_frontend_s', np.nan), ours_wall_s=o['wall_s'])
        rows.append(row)
    t = pd.DataFrame(rows)
    out = L.WORK / 'tables' / f'cm-mcd-{a.map}-{a.query}.csv'
    t.to_csv(out, index=False, float_format='%.6g')
    print(f'{out}: {len(t)} queries; front thresholds {thr}')
    for c in ('cls_kiss', 'cls_gicp', 'ours_cls'):
        if c in t:
            print(c, t[c].value_counts().to_dict())


def cmd_thresholds(a):
    """The front part's two thresholds on the tune pair (--map A --query B): among all pairs of observed values, those
    with no wrong-place answer (beyond 15 m); the most found (KISS-Matcher pose); ties: the larger inlier threshold, then
    the larger similarity threshold (the Glen Shields rule without its not-in-map set)."""
    M, Q = KF(a.map), KF(a.query)
    fr = _jsonl_all(L.WORK / 'raw' / f'mcd-front-{a.map}-{a.query}')
    sim, inl, ok, found, wrong = [], [], [], [], []
    for k in range(len(Q)):
        r = fr[Q.uid(k)]
        te, re = L.pose_error(np.reshape(r['T_kiss'], (4, 4)), Q.T[k]) if r['reg_ok'] else (np.inf, np.inf)
        sim.append(r['sim'][0])
        inl.append(r['inliers'])
        ok.append(bool(r['reg_ok']))
        found.append(te <= 2 and re <= 5)
        wrong.append(te > 15)
    sim, inl, ok, found, wrong = map(np.asarray, (sim, inl, ok, found, wrong))
    best = None
    for ti in np.unique(np.r_[inl[ok], 10 ** 9]):
        for ts in np.unique(np.r_[sim[ok], 1.01]):
            acc = ok & (inl >= ti) & (sim >= ts)
            if (acc & wrong).any():
                continue
            key = (int((acc & found).sum()), int(ti), float(ts))
            if best is None or key > best:
                best = key
    thr = {'sim': best[2], 'inliers': best[1], 'tune_pair': [a.map, a.query], 'tune_found': best[0],
           'tune_queries': int(len(Q)), 'found_any_threshold': int((ok & found).sum()), 'rule': cmd_thresholds.__doc__}
    (L.WORK / f'thresholds_{dataset(a.query)}.json').write_text(json.dumps(thr, indent=1))
    print(json.dumps(thr, indent=1))


def _jsonl_all(folder: Path) -> dict:
    rows = {}
    for p in sorted(folder.glob('*.jsonl')):
        rows.update(_jsonl(p))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['solid', 'objects', 'map', 'front', 'ours', 'thresholds', 'table'])
    ap.add_argument('--seq')
    ap.add_argument('--map', default='ntu_day_01')
    ap.add_argument('--query')
    ap.add_argument('--part', default='0/1')
    ap.add_argument('--gpu-gb', type=float, default=4.0)
    ap.add_argument('--every', type=int, default=1, help='front: every k-th query keyframe')
    ap.add_argument('--front-map', default='', help='front: map session of the front part (default: see front_map)')
    a = ap.parse_args()
    globals()[f'cmd_{a.cmd}'](a)


if __name__ == '__main__':
    main()
