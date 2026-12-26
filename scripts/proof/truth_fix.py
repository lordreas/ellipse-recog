"""Corrected ground truth for MulRan DCC02, Riverside02 and Sejong02 against their map sessions (M26,
docs/proof/truth_corrected.md). Evaluation only: no method runs, no stored answer changes; only the evaluator
(truth_score.py) reads the corrected truth.

For every test query of the across-session rows (DCC02, Riverside02) and of the Sejong rows (Sejong02): the query scan
is registered to a local map of the map session (DCC01, Riverside01, Sejong01): the map keyframes (one per 2 m of
path) within 30 m of the stored query truth, each placed with the map session's stored truth. Start: the stored truth
only (no answer of any method).

  1. Grid search (start b): the query scan (0.5 m voxels, points above 1.2 m below the sensor) shifted on a 0.5 m grid
     within +-12 m of the stored truth, heading -2 / 0 / +2 deg; score = share of points in an occupied 0.5 m voxel of
     the local map (occupancy grown by one voxel). Peak = best shift; second peak = best shift more than 3 m away.
  2. GICP (small_gicp), coarse to fine, the stages of docs/mulran_truth_check.md: voxels 1.0 m / correspondences
     within 5 m (40 iterations), 0.5 m / 2 m (30), 0.25 m / 1 m (30). Two starts: (a) the stored truth, (b) the grid
     peak.
  3. Quality test (all must hold): (a) and (b) end within 0.5 m and 1 deg (the rule of the existing check); fitness
     after registration >= 0.5 (share of query points, 0.25 m voxels, with a map point within 0.5 m); at least one
     map keyframe within 15 m of the registered position. Else: "no corrected truth".

  truth_fix.py plan                       query and map frame lists (T9/truth_fix/plan.json)
  truth_fix.py run SEQ --part i --nparts n   cache + register the i-th contiguous block of the queries of SEQ
  truth_fix.py merge                      merge the parts into truth/<SEQ>.parquet
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'lidar_benchmarks'))
import data as Dm  # noqa: E402

T9 = Path('/media/leonard/T9/ellipse-recog/truth_fix')
CACHE = T9 / 'cache'
ROWS = ROOT / 'data' / 'work' / 'demos' / 'paper_tables' / 'rows'
MAPS = {'DCC02': 'DCC01', 'Riverside02': 'Riverside01', 'Sejong02': 'Sejong01'}
SETOF = {'DCC02': 'mxs', 'Riverside02': 'mxs', 'Sejong02': 'sejong'}
KEY_STEP = 2.0          # map keyframes: one per 2 m of path
R_LOCAL = 30.0          # map keyframes within 30 m (horizontal) of the stored query truth
CROP = 80.0             # local map cropped to 80 m around the stored truth
VOX_CACHE = 0.25
STAGES = ((1.0, 5.0, 40), (0.5, 2.0, 30), (0.25, 1.0, 30))
GRID_R, GRID_STEP, GRID_YAW = 12.0, 0.5, (-2.0, 0.0, 2.0)
GRID_ZMIN = -1.2        # grid score: query points above 1.2 m below the sensor (ground left out)
SAME_T, SAME_R = 0.5, 1.0
FIT_R, FIT_MIN = 0.5, 0.5
COVER_R = 15.0


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def yaw_deg(R):
    return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))


def query_frames(seq):
    d = pd.read_parquet(ROWS / f'{SETOF[seq]}_ours_uf.parquet', columns=['own', 'seq', 'frame'])
    return np.sort(d.loc[d['own'] & (d['seq'] == seq), 'frame'].to_numpy(int))


def map_keys(D, seq, qf):
    from scipy.spatial import cKDTree
    m = MAPS[seq]
    k = np.asarray(D.sampled(m, KEY_STEP), int)
    tq = cKDTree(D.poses(seq)[qf, :2, 3])
    d, _ = tq.query(D.poses(m)[k, :2, 3])
    return k[d <= R_LOCAL + 2.0]


def plan(a=None):
    D = Dm.dataset('mulran')
    out = {}
    for seq in MAPS:
        qf = query_frames(seq)
        mk = map_keys(D, seq, qf)
        out[seq] = dict(queries=qf.tolist(), map=MAPS[seq], map_keys=mk.tolist())
        print(seq, len(qf), 'queries', MAPS[seq], len(mk), 'map keyframes', flush=True)
    T9.mkdir(parents=True, exist_ok=True)
    (T9 / 'plan.json').write_text(json.dumps(out))
    return out


def cached(D, s, i):
    """Scan of session s, frame i (sensor frame, points within 1 m removed), 0.25 m voxels; cached on the T9."""
    import small_gicp
    f = CACHE / s / f'{int(i):06d}.npy'
    if f.exists():
        try:
            return np.load(f)
        except Exception:  # noqa: BLE001  (partial file of a killed job)
            pass
    p = D.scan(s, int(i)).astype(np.float64)
    v = small_gicp.voxelgrid_sampling(p, VOX_CACHE).points()[:, :3].astype(np.float32)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f'.tmp{os.getpid()}.npy')
    np.save(tmp, v)
    os.replace(tmp, f)
    return v


def occ_grid(P, vox):
    """Occupied voxels of P (N x 3) grown by one voxel in x and y: dense boolean array and its origin."""
    lo = P.min(0) - 2 * vox
    idx = np.floor((P - lo) / vox).astype(np.int64)
    shape = idx.max(0) + 3
    g = np.zeros(shape, bool)
    g[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    h = g.copy()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            h |= np.roll(np.roll(g, dx, 0), dy, 1)
    return h, lo


def grid_search(tgt, src):
    """Best xy shift and heading of src (query frame = stored truth) against the occupancy of tgt."""
    import small_gicp
    vox = GRID_STEP
    s = small_gicp.voxelgrid_sampling(src.astype(np.float64), vox).points()[:, :3]
    s = s[s[:, 2] > GRID_ZMIN]
    if len(s) > 6000:
        s = s[np.random.default_rng(0).choice(len(s), 6000, replace=False)]
    occ, lo = occ_grid(tgt, vox)
    n = int(round(GRID_R / vox))
    sh = np.arange(-n, n + 1)
    occ = np.pad(occ, ((n + 1, n + 1), (n + 1, n + 1), (1, 1)))     # shifts never leave the grid
    lo = lo - np.array([n + 1, n + 1, 1]) * vox
    nx, ny, nz = occ.shape
    flat = occ.ravel()
    DX, DY = np.meshgrid(sh, sh, indexing='ij')
    off = (DX * ny * nz + DY * nz).ravel()
    best = []
    for yd in GRID_YAW:
        c, si = np.cos(np.radians(yd)), np.sin(np.radians(yd))
        R = np.array([[c, -si, 0], [si, c, 0], [0, 0, 1.0]])
        idx = np.floor((s @ R.T - lo) / vox).astype(np.int64)
        ok = ((idx[:, 0] >= n + 1) & (idx[:, 0] < nx - n - 1) & (idx[:, 1] >= n + 1) & (idx[:, 1] < ny - n - 1)
              & (idx[:, 2] >= 0) & (idx[:, 2] < nz))
        lin = idx[ok, 0] * ny * nz + idx[ok, 1] * nz + idx[ok, 2]
        score = flat[lin[None, :] + off[:, None]].sum(1).reshape(len(sh), len(sh))
        best.append(score / max(len(s), 1))
    S = np.stack(best)                                  # yaw x dx x dy
    k = np.unravel_index(np.argmax(S), S.shape)
    X, Y = np.meshgrid(sh * vox, sh * vox, indexing='ij')
    far = np.hypot(X - sh[k[1]] * vox, Y - sh[k[2]] * vox) > 3.0
    s2 = float(S[:, far].max()) if far.any() else 0.0
    yd = GRID_YAW[k[0]]
    c, si = np.cos(np.radians(yd)), np.sin(np.radians(yd))
    T = np.eye(4)
    T[:3, :3] = [[c, -si, 0], [si, c, 0], [0, 0, 1.0]]
    T[0, 3], T[1, 3] = sh[k[1]] * vox, sh[k[2]] * vox
    return T, float(S[k]), s2, float(S[1, n, n])


def fitness(tree, src, T):
    p = src @ T[:3, :3].T + T[:3, 3]
    d, _ = tree.query(p, distance_upper_bound=FIT_R)
    return float(np.isfinite(d).mean())


def register_one(D, seq, frame, mk_xy, mk, threads=2, scans=None):
    import small_gicp
    from scipy.spatial import cKDTree
    m = MAPS[seq]
    Tq = D.poses(seq)[int(frame)]
    Pm = D.poses(m)
    near = mk[np.hypot(*(mk_xy - Tq[:2, 3]).T) <= R_LOCAL]
    rec = dict(seq=seq, frame=int(frame), n_keys=int(len(near)))
    if len(near) == 0:
        rec['status'] = 'no map keyframe within 30 m'
        return rec
    iq = np.linalg.inv(Tq)
    parts = []
    for j in near:
        p = scans(m, j) if scans else cached(D, m, j)
        X = iq @ Pm[j]
        parts.append(p.astype(np.float64) @ X[:3, :3].T + X[:3, 3])
    tgt = np.concatenate(parts)
    tgt = tgt[np.linalg.norm(tgt[:, :2], axis=1) <= CROP]
    tgt = small_gicp.voxelgrid_sampling(tgt, VOX_CACHE).points()[:, :3]
    src = (scans(seq, frame) if scans else cached(D, seq, frame)).astype(np.float64)
    Tg, g1, g2, g0 = grid_search(tgt, src)
    rec.update(grid_x=float(Tg[0, 3]), grid_y=float(Tg[1, 3]), grid_yaw=yaw_deg(Tg[:3, :3]), grid_score=g1,
               grid_second=g2, grid_at_truth=g0)
    pre = [(small_gicp.preprocess_points(tgt, ds, num_threads=threads),
            small_gicp.preprocess_points(src, ds, num_threads=threads)[0], mc, it) for ds, mc, it in STAGES]
    tree = cKDTree(tgt)
    srcd = small_gicp.voxelgrid_sampling(src, 0.25).points()[:, :3]
    rec['fit_truth'] = fitness(tree, srcd, np.eye(4))
    W = {}
    for tag, X0 in (('a', np.eye(4)), ('b', Tg)):
        X = X0.copy()
        for (tpc, ttree), spc, mc, it in pre:
            r = small_gicp.align(tpc, spc, ttree, X, registration_type='GICP', max_correspondence_distance=mc,
                                 num_threads=threads, max_iterations=it)
            X = np.asarray(r.T_target_source)
        H = np.asarray(r.H)
        ev = np.linalg.eigvalsh(H[3:, 3:]) if H.shape == (6, 6) else [np.nan]
        rec.update({f'{tag}_fit': fitness(tree, srcd, X), f'{tag}_conv': bool(r.converged),
                    f'{tag}_inl': int(r.num_inliers), f'{tag}_hmin': float(ev[0]),
                    f'{tag}_move': float(np.linalg.norm(X[:3, 3] - X0[:3, 3]))})
        W[tag] = Tq @ X                                 # registered world pose of the query
    rec['ab_dt'] = float(np.linalg.norm(W['a'][:3, 3] - W['b'][:3, 3]))
    rec['ab_dr'] = rot_deg(W['a'][:3, :3].T @ W['b'][:3, :3])
    tag = 'a' if rec['a_fit'] >= rec['b_fit'] else 'b'
    Wc = W[tag]
    rec['fit'] = rec[f'{tag}_fit']
    rec['W'] = Wc.ravel().tolist()
    off = Wc[:3, 3] - Tq[:3, 3]
    rec.update(off_x=float(off[0]), off_y=float(off[1]), off_z=float(off[2]), off_yaw=yaw_deg(Tq[:3, :3].T @ Wc[:3, :3]),
               off_rot=rot_deg(Tq[:3, :3].T @ Wc[:3, :3]))
    cover = float(np.min(np.hypot(*(mk_xy - Wc[:2, 3]).T)))
    rec['d_map'] = cover
    same = rec['ab_dt'] <= SAME_T and rec['ab_dr'] <= SAME_R
    if not same:
        rec['status'] = 'starts disagree'
    elif rec['fit'] < FIT_MIN:
        rec['status'] = 'low fitness'
    elif cover > COVER_R:
        rec['status'] = 'no map keyframe within 15 m'
    else:
        rec['status'] = 'ok'
    return rec


def cmd_run(a):
    D = Dm.dataset('mulran')
    P = json.loads((T9 / 'plan.json').read_text())[a.seq]
    qf = np.asarray(P['queries'], int)
    mk = np.asarray(P['map_keys'], int)
    m = MAPS[a.seq]
    mk_xy = D.poses(m)[mk, :2, 3]
    blocks = np.array_split(qf, a.nparts)
    mine = blocks[a.part]
    if a.every > 1:
        mine = mine[::a.every]
    if a.limit:
        mine = mine[:a.limit]
    outd = T9 / ('reg_test' if a.limit else 'reg') / a.seq
    outd.mkdir(parents=True, exist_ok=True)
    # prefetch thread: reads the scans of the next queries from the NAS into the cache while GICP runs
    need = []
    from scipy.spatial import cKDTree
    kt = cKDTree(mk_xy)
    seen = set()
    for f in mine:
        for j in kt.query_ball_point(D.poses(a.seq)[f, :2, 3], R_LOCAL):
            if (m, int(mk[j])) not in seen:
                seen.add((m, int(mk[j])))
                need.append((m, int(mk[j])))
        need.append((a.seq, int(f)))
    done = set()
    cv = threading.Condition()

    def fetch():
        for s, i in need:
            try:
                cached(D, s, i)
            except Exception as e:  # noqa: BLE001
                print('read error', s, i, e, flush=True)
            with cv:
                done.add((s, i))
                cv.notify_all()

    def get(s, i):
        with cv:
            cv.wait_for(lambda: (s, int(i)) in done, timeout=600)
        return cached(D, s, i)

    th = threading.Thread(target=fetch, daemon=True)
    th.start()
    chunk = 100
    t0 = time.time()
    n_done = 0
    for c0 in range(0, len(mine), chunk):
        f_out = outd / f'p{a.part:02d}_{c0:06d}.parquet'
        frames = mine[c0:c0 + chunk]
        if f_out.exists():
            continue
        recs = []
        for f in frames:
            try:
                rec = register_one(D, a.seq, f, mk_xy, mk, threads=2, scans=get)
            except Exception as e:  # noqa: BLE001
                rec = dict(seq=a.seq, frame=int(f), status=f'error {type(e).__name__}: {str(e)[:120]}')
            recs.append(rec)
        n_done += len(frames)
        pd.DataFrame(recs).to_parquet(f_out)
        ok = sum(r.get('status') == 'ok' for r in recs)
        print(f'{a.seq} part {a.part} {c0 + len(frames)}/{len(mine)} ok {ok}/{len(recs)} '
              f'{(time.time() - t0) / n_done:.2f} s/query', flush=True)


def cmd_merge(a):
    for seq in MAPS:
        fs = sorted((T9 / 'reg' / seq).glob('p*.parquet'))
        if not fs:
            continue
        d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True).sort_values('frame')
        d = d.drop_duplicates('frame')
        (T9 / 'truth').mkdir(parents=True, exist_ok=True)
        d.to_parquet(T9 / 'truth' / f'{seq}.parquet')
        print(seq, len(d), d['status'].value_counts().to_dict())


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('plan')
    b = sp.add_parser('run')
    b.add_argument('seq')
    b.add_argument('--part', type=int, default=0)
    b.add_argument('--nparts', type=int, default=1)
    b.add_argument('--every', type=int, default=1)
    b.add_argument('--limit', type=int, default=0)
    sp.add_parser('merge')
    a = ap.parse_args()
    {'plan': plan, 'run': cmd_run, 'merge': cmd_merge}[a.cmd](a)


if __name__ == '__main__':
    main()
