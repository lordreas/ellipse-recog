"""Plane-removal clusters and three-plane corners against today's objects (docs/extractor_planes.md).

Investigation, offline. Ground truth is read only here (map poses for the map builder, query poses for the
evaluation); the extractors see the points of one scan (or one submap) and nothing else.

  extract   --dataset gs|spires|spires_sub [--workers 4]   landmarks of every map keyframe and query (cached)
  timing    --dataset gs|spires [--n 40]                   time per scan: one process, one thread, in sequence
  evaluate  --dataset gs|spires|spires_sub                 maps, repeatability, chance level, tables

Datasets:
- ``gs``: Glen Shields validation (map split ``outbound``; queries of sets A, B, B2, C, D, E with
  ``split == validation``); map keyframes: the outbound keyframes within 120 m of an in-map validation query.
  Reference: today's objects (frozen values of the quad and triple methods), read from the landmark cache.
- ``spires``: Oxford Spires, Christ Church; map = sequence 02 (outdoor and indoor), queries = sequence 03
  (indoor only, stairs). Map keyframes and queries one per metre of travel. Reference: today's objects on the
  cloud levelled with the IMU gravity; diagnosis row levelled with the ground-truth vertical.
- ``spires_sub``: as ``spires``, every scan replaced by a submap of the scans of the last ``SUB_SPAN_S``
  seconds joined with scan-to-scan ICP odometry (``small_gicp``, no ground truth).

Outputs: ``data/work/demos/extractors/<dataset>/`` (cache/, queries.csv, summary.md, timing.csv).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402

OUT = work_root() / 'demos' / 'extractors'
RADII = (0.2, 0.4, 0.8)
CHANCE_DRAWS = 20
SPIRES_MAP, SPIRES_QUERY = '2024-03-18-christ-church-02', '2024-03-18-christ-church-03'
SPACING = 1.0               # Spires: map keyframes and queries one per metre of travel (hand-held, walking)
SUB_SPAN_S = 1.0            # Spires submap: scans of the last second (10 scans, about 1 m of walking)
GS_REF_CACHE = 'objects-ec9a8b6d43'     # today's objects, frozen values of the quad and triple methods
OBJECTS_FROZEN = dict(max_footprint=4.0, min_extent_z=0.25, min_points=6, max_range=100.0)
EXTRACTORS = ('objects', 'plane_clusters', 'plane_corners', 'plane_corners_r16')


def plane_params(dataset: str) -> dict:
    """Parameters of the plane extractors per sensor (docs/extractor_planes.md, section Parameters)."""
    if dataset == 'gs':
        return {}
    # Hesai QT64: 104 deg / 64 beams = 1.63 deg; link slope 2.2 x the beam spacing as for Boreas
    # (0.012 against 40 deg / 128 beams = 0.31 deg); range 60 m (specification); operator within arm's length
    return dict(min_range=1.0, max_range=60.0, link_slope=0.06)


# ---- items ------------------------------------------------------------------------------------------
def _uid(*parts) -> str:
    return hashlib.sha1('/'.join(map(str, parts)).encode()).hexdigest()[:16]


def gs_items() -> tuple[pd.DataFrame, pd.DataFrame]:
    from ellipse_recog.boreas import splits
    from ellipse_recog.boreas.sequence import frame_uid
    q = splits.load_queries('outbound')
    m = splits.load_map('outbound')
    q = q[(q['split'] == 'validation') & q['set'].isin(['A', 'B', 'B2', 'C', 'D', 'E'])].copy()
    inmap = q[q['set'] != 'E']
    d, _ = cKDTree(inmap[['x', 'y']].to_numpy()).query(m[['x', 'y']].to_numpy())
    m = m[d <= 120.0].copy()
    for t in (q, m):
        t['uid'] = [frame_uid(s, st) for s, st in zip(t['sequence'], t['lidar_stamp'])]
    m['set'] = 'map'
    return m.reset_index(drop=True), q.reset_index(drop=True)


def _by_distance(pos: np.ndarray, step: float) -> np.ndarray:
    """Indices of positions one every ``step`` metres of travel (first one included)."""
    keep, acc = [0], 0.0
    for i in range(1, len(pos)):
        acc += np.linalg.norm(pos[i] - pos[i - 1])
        if acc >= step:
            keep.append(i)
            acc = 0.0
    return np.asarray(keep)


def spires_items() -> tuple[pd.DataFrame, pd.DataFrame]:
    from ellipse_recog.spires import SpiresSequence
    out = []
    for name, role in ((SPIRES_MAP, 'map'), (SPIRES_QUERY, 'query')):
        s = SpiresSequence(name)
        st = s.stamps                                   # file stamps: identity of a scan (uid)
        T = s.gt_T_world_lidar(s.times)                 # truth at the sweep middle (the reference time)
        ok = np.isfinite(T[:, 0, 0])
        k = np.flatnonzero(ok)
        # the IMU window (1 s) needs data on both sides: skip the first and the last second
        k = k[(st[k] > st[0] + 1.0) & (st[k] < st[-1] - 1.0)]
        sel = k[_by_distance(T[k, :3, 3], SPACING)]
        out.append(pd.DataFrame(dict(sequence=name, scan=sel, stamp=st[sel], set=role,
                                     uid=[_uid(name, f'{st[i]:.6f}') for i in sel])))
    return out[0], out[1]


def items(dataset: str):
    return gs_items() if dataset == 'gs' else spires_items()


# ---- loading (one object per process) ---------------------------------------------------------------
_SEQ: dict = {}


def _seq(dataset: str, name: str):
    key = (dataset, name)
    if key not in _SEQ:
        if dataset == 'gs':
            from ellipse_recog.boreas.sequence import Sequence
            _SEQ[key] = Sequence(name)
        else:
            from ellipse_recog.spires import SpiresSequence
            _SEQ[key] = SpiresSequence(name)
    return _SEQ[key]


def load(dataset: str, row: dict):
    """Points (N, 3) float32 in the scan frame, ground-truth pose (evaluation only) and the IMU 'up' vector
    (Spires; ``None`` for Boreas, whose reference objects come from the cache)."""
    s = _seq(dataset, row['sequence'])
    if dataset == 'gs':
        rec = s.record(int(row['lidar_stamp']), with_image=False)
        return rec.frame.points, rec.T_map_lidar, None
    k = int(row['scan'])
    T = s.gt_T_world_lidar(s.times[k])[0]
    if dataset == 'spires_sub':
        from ellipse_recog.spires_submap import icp_submap
        pts = icp_submap(s, k, SUB_SPAN_S, threads=1)
    else:
        pts = s.points(k)
    return pts, T, s.up_lidar(s.times[k])


def level_rotation(up: np.ndarray) -> np.ndarray:
    """Smallest rotation that turns ``up`` into +z."""
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(up, z)
    s, c = np.linalg.norm(v), float(up @ z)
    if s < 1e-12:
        return np.eye(3)
    return Rotation.from_rotvec(v / s * np.arctan2(s, c)).as_matrix()


def objects_levelled(pts: np.ndarray, R: np.ndarray):
    """Today's objects (frozen values) on the cloud turned by ``R``; positions back in the scan frame."""
    from ellipse_recog.api import Frame
    from ellipse_recog.landmarks.objects import Objects
    p = (pts.astype(np.float64) @ R.T).astype(np.float32)
    n = len(p)
    f = Frame('x', p, np.zeros(n, np.float32), np.zeros(n, np.uint8), np.zeros((0, 0, 3), np.uint8), np.eye(3),
              np.eye(4))
    lm = Objects(**OBJECTS_FROZEN).extract(f)
    return lm.xyz.astype(np.float64) @ R, lm.size, lm.saliency


def _extractors(dataset: str, relaxed: bool = False):
    """Plane clusters and corners for the sensor of ``dataset``; ``relaxed``: corners with support and adjacency
    of 1.6 m (2 x the match radius) instead of 0.8 m (a sensitivity row, docs/extractor_planes.md)."""
    from ellipse_recog.landmarks.base import make_extractor
    kw = plane_params(dataset)
    pc = make_extractor('plane_clusters', **kw)
    ck = {k: v for k, v in kw.items() if k != 'link_slope'}
    if relaxed:
        ck.update(support_radius=1.6, adjacent=1.6)
    co = make_extractor('plane_corners', **ck)
    return pc, co


def extract_one(dataset: str, row: dict, ref_dir: Path | None) -> dict:
    """Landmarks of every extractor for one scan; times of every stage."""
    from ellipse_recog.landmarks.base import Landmarks
    from ellipse_recog.landmarks.planes import find_planes
    pts, T, up = load(dataset, row)
    pc, co = _extractors(dataset)
    res, info = {}, dict(n_points=len(pts))
    t0 = time.perf_counter()
    ps = find_planes(pts, pc.params)
    t1 = time.perf_counter()
    lm_c, _, _ = pc.run(pts, ps)
    t2 = time.perf_counter()
    lm_k, _, (_, _, _, _, lines) = co.run(pts, ps)
    t3 = time.perf_counter()
    lm_r, _, _ = _extractors(dataset, relaxed=True)[1].run(pts, ps)
    info.update(t_planes=t1 - t0, t_clusters=t2 - t1, t_corners=t3 - t2, n_voxels=len(ps.v),
                planar=float(ps.planar.mean()) if len(ps.v) else 0.0, n_large=len(ps.plane_n),
                n_surfaces=int(ps.surface.max()) + 1 if len(ps.v) else 0,
                removed=float(ps.removed.mean()) if len(ps.v) else 0.0, n_lines=len(lines))
    res['plane_clusters'] = (lm_c.xyz.astype(np.float64), lm_c.size, lm_c.saliency)
    res['plane_corners'] = (lm_k.xyz.astype(np.float64), lm_k.size, lm_k.saliency)
    res['plane_corners_r16'] = (lm_r.xyz.astype(np.float64), lm_r.size, lm_r.saliency)
    if dataset == 'gs':
        lm = Landmarks.load(ref_dir / row['uid'][:2] / f"{row['uid']}.npz")
        res['objects'] = (lm.xyz.astype(np.float64), lm.size, lm.saliency)
        info['t_objects_cache'] = float(lm.extract_s)
    else:
        t4 = time.perf_counter()
        res['objects'] = objects_levelled(pts, level_rotation(up))
        info['t_objects'] = time.perf_counter() - t4
        up_gt = T[:3, :3].T @ np.array([0.0, 0.0, 1.0])                 # diagnosis only
        res['objects_gtlevel'] = objects_levelled(pts, level_rotation(up_gt))
        info['imu_tilt_err_deg'] = float(np.degrees(np.arccos(np.clip(up @ up_gt, -1, 1))))
    out = dict(info=json.dumps(info), T=T)
    for k, (x, s, sal) in res.items():
        out[f'{k}_xyz'], out[f'{k}_size'], out[f'{k}_sal'] = x, np.asarray(s, np.float32), np.asarray(sal, np.float32)
    return out


def _work(args):
    dataset, row, cache, ref_dir = args
    path = cache / f"{row['uid']}.npz"
    if path.exists():
        return row['uid'], 'cached'
    try:
        out = extract_one(dataset, row, ref_dir)
    except Exception as e:                                                # report, continue
        return row['uid'], f'error {type(e).__name__}: {e}'
    tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp.npz')
    np.savez(tmp, **out)
    tmp.replace(path)
    return row['uid'], 'ok'


def cmd_extract(a):
    m, q = items(a.dataset)
    cache = OUT / a.dataset / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    rows = pd.concat([m, q], ignore_index=True)
    rows.to_csv(OUT / a.dataset / 'items.csv', index=False)
    ref_dir = work_root() / 'landmarks' / GS_REF_CACHE if a.dataset == 'gs' else None
    jobs = [(a.dataset, r, cache, ref_dir) for r in rows.to_dict('records')]
    if a.limit:
        jobs = jobs[:a.limit]
    print(f'{a.dataset}: {len(m)} map keyframes, {len(q)} queries; {len(jobs)} jobs', flush=True)
    t0 = time.time()
    if a.workers > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(a.workers) as pool:
            for i, (uid, st) in enumerate(pool.imap_unordered(_work, jobs, chunksize=2)):
                if st.startswith('error') or i % 50 == 0:
                    print(f'  {i}/{len(jobs)} {uid} {st} ({time.time() - t0:.0f} s)', flush=True)
    else:
        for i, j in enumerate(jobs):
            uid, st = _work(j)
            if st.startswith('error') or i % 50 == 0:
                print(f'  {i}/{len(jobs)} {uid} {st} ({time.time() - t0:.0f} s)', flush=True)
    print(f'done in {time.time() - t0:.0f} s', flush=True)


# ---- timing -----------------------------------------------------------------------------------------
def cmd_timing(a):
    """Time per scan of every extractor on ``n`` queries, one after the other in this process."""
    from ellipse_recog.api import Frame
    from ellipse_recog.landmarks.base import make_extractor
    from ellipse_recog.landmarks.planes import find_planes
    _, q = items(a.dataset)
    q = q.iloc[np.linspace(0, len(q) - 1, a.n).astype(int)]
    pc, co = _extractors(a.dataset)
    ob = make_extractor('objects', **OBJECTS_FROZEN)
    og = None
    if a.gpu:
        import torch
        from ellipse_recog.landmarks.objects_gpu import ObjectsGPU
        og = ObjectsGPU(**OBJECTS_FROZEN)
    rows = []
    for r in q.to_dict('records'):
        pts, T, up = load(a.dataset, r)
        R = np.eye(3) if up is None else level_rotation(up)
        p_l = (pts.astype(np.float64) @ R.T).astype(np.float32)
        n = len(p_l)
        f = Frame('x', p_l, np.zeros(n, np.float32), np.zeros(n, np.uint8), np.zeros((0, 0, 3), np.uint8),
                  np.eye(3), np.eye(4))
        t0 = time.perf_counter()
        ob.extract(f)
        t1 = time.perf_counter()
        ps = find_planes(pts, pc.params)
        t2 = time.perf_counter()
        pc.run(pts, ps)
        t3 = time.perf_counter()
        co.run(pts, ps)
        t4 = time.perf_counter()
        row = dict(uid=r['uid'], n_points=n, objects=t1 - t0, planes=t2 - t1, clusters=t3 - t2, corners=t4 - t3)
        if og is not None:
            og.extract(f)                                   # warm-up of the kernels and allocations
            torch.cuda.synchronize()
            t5 = time.perf_counter()
            og.extract(f)
            torch.cuda.synchronize()
            row['objects_gpu'] = time.perf_counter() - t5
        rows.append(row)
    d = pd.DataFrame(rows)
    d['plane_clusters'] = d['planes'] + d['clusters']
    d['plane_corners'] = d['planes'] + d['corners']
    d.to_csv(OUT / a.dataset / 'timing.csv', index=False)
    load_avg = os.getloadavg()
    cols = ['n_points', 'objects'] + (['objects_gpu'] if og is not None else []) + \
        ['planes', 'clusters', 'corners', 'plane_clusters', 'plane_corners']
    txt = (f'{a.dataset}: {len(d)} queries, one process, EXTRACT_WORKERS={os.environ.get("EXTRACT_WORKERS", "1")}, '
           f'OMP_NUM_THREADS={os.environ.get("OMP_NUM_THREADS")}, load average {load_avg[0]:.1f}\n' +
           d[cols].describe(percentiles=[0.5, 0.9]).to_string())
    (OUT / a.dataset / 'timing.txt').write_text(txt)
    print(txt)


# ---- accuracy of the yardstick (Spires) ---------------------------------------------------------------
def cmd_gtcheck(a):
    """Query scan against the nearest map keyframe scan, GICP started at the ground-truth relative pose; the
    correction it applies is the disagreement of the ground truth (plus de-skew and registration errors)."""
    import small_gicp
    M, Q = items('spires')
    qs = Q.iloc[np.linspace(0, len(Q) - 1, a.n).astype(int)]
    mT = {}
    for r in M.itertuples():
        mT[r.uid] = _seq('spires', r.sequence).gt_T_world_lidar(_seq('spires', r.sequence).times[r.scan])[0]
    mpos = np.array([mT[u][:3, 3] for u in M['uid']])
    rows = []
    for r in qs.to_dict('records'):
        sq = _seq('spires', r['sequence'])
        Tq = sq.gt_T_world_lidar(sq.times[r['scan']])[0]
        j = int(np.argmin(np.linalg.norm(mpos - Tq[:3, 3], axis=1)))
        mr = M.iloc[j]
        sm = _seq('spires', mr['sequence'])
        target = sm.points(int(mr['scan'])).astype(np.float64)
        source = sq.points(int(r['scan'])).astype(np.float64)
        init = np.linalg.inv(mT[mr['uid']]) @ Tq
        res = small_gicp.align(target, source, init, registration_type='GICP', downsampling_resolution=0.1,
                               max_correspondence_distance=0.5, num_threads=4, max_iterations=50)
        D = np.linalg.inv(init) @ np.asarray(res.T_target_source)
        rows.append(dict(uid=r['uid'], dist_m=float(np.linalg.norm(mpos[j] - Tq[:3, 3])),
                         dt_m=float(np.linalg.norm(D[:3, 3])),
                         dr_deg=float(np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))),
                         inliers=int(res.num_inliers)))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / 'spires' / 'gtcheck.csv', index=False)
    txt = d.describe(percentiles=[0.5, 0.95]).to_string()
    (OUT / 'spires' / 'gtcheck.txt').write_text(txt)
    print(txt)


def cmd_odocheck(a):
    """Error of the submap odometry over its window against the ground truth (evaluation only)."""
    from ellipse_recog.spires_submap import chain
    _, Q = items('spires')
    s = _seq('spires', SPIRES_QUERY)
    rows = []
    for k in Q['scan'].to_numpy()[np.linspace(0, len(Q) - 1, a.n).astype(int)]:
        t0 = time.perf_counter()
        idx, T, _ = chain(s, int(k), SUB_SPAN_S)
        dt = time.perf_counter() - t0
        G = s.gt_T_world_lidar(s.times[idx])
        e = np.linalg.inv(np.linalg.inv(G[-1]) @ G[0]) @ T[idx[0]]
        rows.append(dict(scan=int(k), scans=len(idx), travel_m=float(np.linalg.norm((np.linalg.inv(G[-1]) @ G[0])[:3, 3])),
                         err_m=float(np.linalg.norm(e[:3, 3])),
                         err_deg=float(np.degrees(np.arccos(np.clip((np.trace(e[:3, :3]) - 1) / 2, -1, 1)))),
                         build_s=dt))
    d = pd.DataFrame(rows)
    txt = f'submap odometry, {SUB_SPAN_S} s windows, 4 threads\n' + d.describe(percentiles=[0.5, 0.9]).to_string()
    (OUT / 'spires_sub' / 'odocheck.txt').write_text(txt)
    print(txt)


# ---- evaluation -------------------------------------------------------------------------------------
def quads(x: np.ndarray) -> np.ndarray:
    """Quads (Q, 4) of span 4-40 m by the map rule of the quad methods (anchor and 3 of its 5 nearest,
    neighbourhood 25 m), before any query cap."""
    from ellipse_recog.tuplehash.descriptors import Descriptor
    from ellipse_recog.tuplehash.index import SpatialConfig, tuple_pool
    if len(x) < 4:
        return np.zeros((0, 4), np.int64)
    cfg = SpatialConfig(neighborhood_radius=25.0, min_span=4.0, max_span=40.0, hash_radius=0.8, fit_radius=0.5,
                        verification_radius=0.8)
    return tuple_pool(np.asarray(x, np.float64), np.zeros((len(x), 1)), Descriptor('frame', 3, 4), cfg, 'geometry')


def random_rotations(rng, n):
    return Rotation.random(n, random_state=rng).as_matrix()


def random_shifts(rng, n, dim=3):
    v = rng.normal(size=(n, dim))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v * rng.uniform(3.0, 20.0, size=(n, 1))


def evaluate_extractor(name, M: pd.DataFrame, Q: pd.DataFrame, data: dict, kf_pos: np.ndarray, seed=0):
    from ellipse_recog.landmarks.map import merge
    xs, sal, size, kf = [], [], [], []
    for k, r in enumerate(M.itertuples()):
        z = data[r.uid]
        T = z['T']
        x = z[f'{name}_xyz']
        if not len(x):
            continue
        xs.append(x @ T[:3, :3].T + T[:3, 3])
        sal.append(z[f'{name}_sal'])
        size.append(z[f'{name}_size'])
        kf.append(np.full(len(x), k))
    if xs:
        mx, _, _, nobs, _, _ = merge(np.concatenate(xs), np.concatenate(sal), np.concatenate(size), {},
                                     np.concatenate(kf), 0.6, 2)
    else:
        mx, nobs = np.zeros((0, 3)), np.zeros(0)
    if not len(mx):                                     # far point: nothing matches
        mx, nobs = np.full((1, 3), 1e9), np.zeros(1)
    tree = cKDTree(mx)
    rng = np.random.default_rng(seed)
    rows = []
    for r in Q.itertuples():
        z = data[r.uid]
        T = z['T']
        x = z[f'{name}_xyz']
        R, t = T[:3, :3], T[:3, 3]
        pool = quads(x)
        row = dict(uid=r.uid, set=r.set, view_m=float(np.min(np.linalg.norm(kf_pos - t, axis=1))),
                   n=len(x), size_med=float(np.median(z[f'{name}_size'])) if len(x) else np.nan,
                   quads=len(pool), quads_matched=0)
        if len(x):
            d, _ = tree.query(x @ R.T + t)
            # quads whose four landmarks all have a map landmark within 0.8 m at the true pose (an upper bound of
            # the quads that can give a true hit; the map must also hold such a quad)
            row['quads_matched'] = int((d[pool] <= 0.8).all(1).sum()) if len(pool) else 0
            for rad in RADII:
                row[f'rep_{rad}'] = float((d <= rad).mean())
            row['err_med_08'] = float(np.median(d[d <= 0.8])) if (d <= 0.8).any() else np.nan
            row['err_med_04'] = float(np.median(d[d <= 0.4])) if (d <= 0.4).any() else np.nan
            row['n_matched_08'] = int((d <= 0.8).sum())
            # chance: random 3D rotation about the sensor and a 3D shift of 3-20 m (in the scan frame)
            Rr, tr = random_rotations(rng, CHANCE_DRAWS), random_shifts(rng, CHANCE_DRAWS)
            c3 = {rad: [] for rad in RADII}
            cz = {rad: [] for rad in RADII}
            for j in range(CHANCE_DRAWS):
                dc, _ = tree.query((x @ Rr[j].T + tr[j]) @ R.T + t)
                for rad in RADII:
                    c3[rad].append((dc <= rad).mean())
            # second control: a turn about the map vertical and a horizontal shift of 3-20 m
            yaw = rng.uniform(0, 2 * np.pi, CHANCE_DRAWS)
            th = random_shifts(rng, CHANCE_DRAWS, dim=2)
            xm0 = x @ R.T
            for j in range(CHANCE_DRAWS):
                Rz = Rotation.from_rotvec([0, 0, yaw[j]]).as_matrix()
                dc, _ = tree.query(xm0 @ Rz.T + t + np.r_[th[j], 0.0])
                for rad in RADII:
                    cz[rad].append((dc <= rad).mean())
            for rad in RADII:
                row[f'chance3d_{rad}'] = float(np.mean(c3[rad]))
                row[f'chanceyaw_{rad}'] = float(np.mean(cz[rad]))
        rows.append(row)
    return pd.DataFrame(rows), dict(map_landmarks=len(mx), map_nobs_med=float(np.median(nobs)))


def load_cache(dataset: str, uids) -> dict:
    cache = OUT / dataset / 'cache'
    data, missing = {}, 0
    for u in uids:
        p = cache / f'{u}.npz'
        if not p.exists():
            missing += 1
            continue
        z = np.load(p)
        data[u] = {k: z[k] for k in z.files}
        data[u]['info'] = json.loads(str(z['info']))
    if missing:
        print(f'WARNING: {missing} items without cached landmarks', flush=True)
    return data


BANDS = (0, 1, 2, 5, 10, 15, 1e9)


def pooled(d: pd.DataFrame, col: str) -> float:
    """Share over all landmarks of the queries (each query weighted by its landmark count)."""
    e = d[d['n'] > 0]
    return float((e[col] * e['n']).sum() / max(e['n'].sum(), 1))


def summarise(dataset: str, per: dict, maps: dict, data: dict, Q: pd.DataFrame) -> str:
    lines = [f'# {dataset}: plane extractors against today\'s objects', '',
             'Per extractor: shares of the query landmarks within r of a map landmark at the true pose; pooled over '
             'all landmarks of all queries (median over queries with at least one landmark in brackets). Chance = '
             'the same share at 20 random wrong poses per query (3D: random rotation about the sensor and a 3D '
             'shift of 3-20 m; yaw: a turn about the map vertical and a horizontal shift of 3-20 m). '
             'Ratio = within 0.8 m / chance 3D at 0.8 m (pooled).', '']
    head = ('| Extractor | queries | landmarks per scan, median (p5-p95) | queries with >= 4 | extent, m | '
            'quads per scan, median (all four matched) | map landmarks | within 0.8 m | chance 3D 0.8 | '
            'chance yaw 0.8 | ratio 3D / yaw | '
            'within 0.4 m | chance 3D 0.4 | within 0.2 m | chance 3D 0.2 | error of matched (<= 0.8 m), median m |')
    lines += [head, '|' + '---|' * 16]
    for name, d in per.items():
        e = d[d['n'] > 0]

        def cell(col):
            return f"{100 * pooled(d, col):.1f}% ({100 * e[col].median():.1f}%)" if len(e) else '-'

        c3, cy = pooled(d, 'chance3d_0.8') if len(e) else np.nan, pooled(d, 'chanceyaw_0.8') if len(e) else np.nan
        r8 = pooled(d, 'rep_0.8') if len(e) else np.nan

        def ratio(c):                               # only with enough landmarks and a measurable chance level
            return f'{r8 / c:.1f}' if d['n'].sum() >= 500 and c > 0 else '-'

        lines.append(
            f"| {name} | {len(d)} | {d['n'].median():.0f} ({d['n'].quantile(0.05):.0f}-{d['n'].quantile(0.95):.0f}) | "
            f"{int((d['n'] >= 4).sum())} | {d['size_med'].median():.2f} | {d['quads'].median():.0f} "
            f"({d['quads_matched'].median():.0f}) | "
            f"{maps[name]['map_landmarks']} | {cell('rep_0.8')} | {cell('chance3d_0.8')} | {cell('chanceyaw_0.8')} | "
            f"{ratio(c3)} / {ratio(cy)} | {cell('rep_0.4')} | {cell('chance3d_0.4')} | "
            f"{cell('rep_0.2')} | {cell('chance3d_0.2')} | {e['err_med_08'].median():.2f} |")
    lines += ['', '## Repeatability within 0.8 m against the distance to the nearest map keyframe (pooled share; '
              'median over queries in brackets)', '']
    cut = pd.cut(next(iter(per.values()))['view_m'], BANDS, right=False)
    names = list(per)
    lines += ['| distance, m | queries | ' + ' | '.join(names) + ' |', '|' + '---|' * (len(names) + 2)]
    for band in cut.cat.categories:
        sel = (cut == band).to_numpy()
        if not sel.any():
            continue
        cells = []
        for name in names:
            d = per[name][sel]
            e = d[d['n'] > 0]
            share = e['n_matched_08'].sum() / max(e['n'].sum(), 1)
            cells.append(f"{100 * share:.1f}% ({100 * e['rep_0.8'].median():.1f}%)" if len(e) else '-')
        lines.append(f'| {band} | {int(sel.sum())} | ' + ' | '.join(cells) + ' |')
    groups = per[names[0]]['set']
    if groups.nunique() > 1:
        what = 'set' if dataset == 'gs' else 'part (staircase = sensor below 5.3 m in the site frame)'
        lines += ['', f'## Per {what}: landmarks per scan (median), within 0.8 m / chance 3D / chance yaw (pooled)',
                  '']
        lines += ['| set | queries | ' + ' | '.join(names) + ' |', '|' + '---|' * (len(names) + 2)]
        for s in sorted(groups.unique()):
            cells = []
            for name in names:
                d = per[name][per[name]['set'] == s]
                if not (d['n'] > 0).any():
                    cells.append(f"{d['n'].median():.0f}, -")
                    continue
                cells.append(f"{d['n'].median():.0f}, {100 * pooled(d, 'rep_0.8'):.1f} / "
                             f"{100 * pooled(d, 'chance3d_0.8'):.1f} / {100 * pooled(d, 'chanceyaw_0.8'):.1f}%")
            lines.append(f"| {s} | {int((groups == s).sum())} | " + ' | '.join(cells) + ' |')
    info = pd.DataFrame([data[u]['info'] for u in Q['uid'] if u in data])
    lines += ['', '## Plane statistics of the query scans (medians)', '',
              info.median(numeric_only=True).to_frame('median').to_string()]
    return '\n'.join(lines)


def cmd_evaluate(a):
    M, Q = items(a.dataset)
    if a.dataset == 'gs':
        Q = Q[Q['set'] != 'E']                     # not in map: repeatability is undefined there
    data = load_cache(a.dataset, list(M['uid']) + list(Q['uid']))
    M, Q = M[M['uid'].isin(data)], Q[Q['uid'].isin(data)]
    kf_pos = np.array([data[u]['T'][:3, 3] for u in M['uid']])
    if a.dataset != 'gs':                         # Christ Church 03: hall level and the staircase below it
        z = np.array([data[u]['T'][2, 3] for u in Q['uid']])
        Q = Q.assign(set=np.where(z < 5.3, 'staircase', 'upper floor'))
    names = list(EXTRACTORS) + (['objects_gtlevel'] if a.dataset != 'gs' else [])
    per, maps = {}, {}
    for name in names:
        t0 = time.time()
        f = OUT / a.dataset / f'queries_{name}.csv'
        if a.summary_only and f.exists():
            per[name] = pd.read_csv(f)
            maps[name] = json.loads((OUT / a.dataset / f'map_{name}.json').read_text())
        else:
            per[name], maps[name] = evaluate_extractor(name, M, Q, data, kf_pos)
            per[name].to_csv(f, index=False)
            (OUT / a.dataset / f'map_{name}.json').write_text(json.dumps(maps[name]))
        per[name]['set'] = Q['set'].to_numpy()
        print(f'{name}: {maps[name]} ({time.time() - t0:.0f} s)', flush=True)
    txt = summarise(a.dataset, per, maps, data, Q)
    (OUT / a.dataset / 'summary.md').write_text(txt)
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['extract', 'timing', 'evaluate', 'gtcheck', 'odocheck'])
    ap.add_argument('--dataset', required=True, choices=['gs', 'spires', 'spires_sub'])
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--n', type=int, default=40)
    ap.add_argument('--gpu', action='store_true', help='timing: also today\'s extractor on the GPU')
    ap.add_argument('--summary-only', action='store_true', help='evaluate: tables from the stored query tables')
    a = ap.parse_args()
    (OUT / a.dataset).mkdir(parents=True, exist_ok=True)
    {'extract': cmd_extract, 'timing': cmd_timing, 'evaluate': cmd_evaluate, 'gtcheck': cmd_gtcheck,
     'odocheck': cmd_odocheck}[a.cmd](a)


if __name__ == '__main__':
    main()
