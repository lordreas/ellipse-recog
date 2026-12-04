"""Found-again fraction of landmarks between hand-held LiDAR queries and the TLS map of Oxford Spires.

Report: docs/spires_tls_bench.md. TLS = terrestrial laser scanner (the survey map of each site).

ORACLE measurement: the true pose of a query is read only here (to move its landmarks into the site frame, for the
chance poses and the indoor label); the map builder reads the true poses of the mobile map keyframes. No detector
reads a pose: a detector sees the points of one scan, one 1 s submap, one TLS tile or one virtual scan, and the IMU
gravity of the query (levelling, as the repository does).

  items                         queries (one per 2 m of travel) and mobile map keyframes (one per metre)
  chains   [--workers 5]        submap chains (scan-to-scan GICP over 1 s) and the IMU 'up' of every item
  tls      --site S             TLS cloud thinned to 0.05 m (streamed in chunks) and to 0.1 m; indoor labels
  vscans   --site S             viewpoints and virtual scans of the TLS cloud
  extract  --dets D,... [--clouds scan,sub] [--split tune|val|all] [--workers 5]   landmarks of every item
  tlsmap   --dets D,... --site S [--variant tiles|vscan] [--workers 4]           landmarks of the TLS map
  evaluate --dets D,... [--split tune|val]                                         per query tables, summary
  timing   --dets D,... [--n 40]                                                   time per scan, one process
  ellcheck [--split tune|val]   ellipsoids: centre error along the map axes, attribute agreement (ell_<split>.md)
  vmap     --site S --spacing 3 --kind scan|sub --dets D,...   round 2: TLS map from virtual scans (v<spacing><kind>)

Detector names: objects, corners16, topview, ss_tsdf, ss_occ, ell (evaluation also ellplane, ellall); a tuning
variant is name@tag (VARIANTS). Frozen choice: objects, corners16, topview@r03, ss_tsdf@t05, ss_occ, ell.
Outputs: WORK_ROOT/demos/spires_tls/ (items.csv, truth.npz, chain/, tls/, vscan/, lm/, tlsmap/, eval/, summary_*.md).
"""
from __future__ import annotations

import argparse
import hashlib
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

OUT = work_root() / 'demos' / 'spires_tls'
CC, KC, OQ = 'christ-church', 'keble-college', 'observatory-quarter'
SEQ = {
    '2024-03-18-christ-church-02': (CC, 'tune'), '2024-03-18-christ-church-03': (CC, 'tune'),
    '2024-03-20-christ-church-05': (CC, 'val'),
    '2024-03-12-keble-college-02': (KC, 'tune'), '2024-03-12-keble-college-03': (KC, 'tune'),
    '2024-03-12-keble-college-04': (KC, 'tune'), '2024-03-12-keble-college-05': (KC, 'val'),
    '2024-03-13-observatory-quarter-01': (OQ, 'tune'), '2024-03-13-observatory-quarter-02': (OQ, 'val'),
}
# environment as listed on the dataset's project page (dynamic.robots.ox.ac.uk/datasets/oxford-spires/)
DOC_ENV = {
    '2024-03-18-christ-church-02': 'outdoor + indoor (proper)', '2024-03-18-christ-church-03': 'indoor (proper)',
    '2024-03-20-christ-church-05': 'outdoor + indoor (proper)',
    '2024-03-12-keble-college-02': 'outdoor + indoor (limited)', '2024-03-12-keble-college-03': 'outdoor + indoor (limited)',
    '2024-03-12-keble-college-04': 'outdoor', '2024-03-12-keble-college-05': 'outdoor + indoor (limited)',
    '2024-03-13-observatory-quarter-01': 'outdoor', '2024-03-13-observatory-quarter-02': 'outdoor',
}
# mobile map of each query sequence (another sequence of the site; maps are development sequences only)
MOBILE_MAP = {
    '2024-03-18-christ-church-02': '2024-03-18-christ-church-03', '2024-03-18-christ-church-03': '2024-03-18-christ-church-02',
    '2024-03-20-christ-church-05': '2024-03-18-christ-church-02',
    '2024-03-12-keble-college-02': '2024-03-12-keble-college-03', '2024-03-12-keble-college-03': '2024-03-12-keble-college-02',
    '2024-03-12-keble-college-04': '2024-03-12-keble-college-02', '2024-03-12-keble-college-05': '2024-03-12-keble-college-04',
    '2024-03-13-observatory-quarter-02': '2024-03-13-observatory-quarter-01',
}
Q_SPACING, KF_SPACING, SUB_SPAN_S = 2.0, 1.0, 1.0
RADII = (0.5, 1.0, 2.0)
CHANCE_DRAWS = 20
TLS_VOXEL, TLS_INPUT = 0.05, 0.10          # stored thinning; input of the detectors (they voxelise further)
TILE_CORE, TILE_MARGIN = 20.0, 6.0
OBJECTS_FROZEN = dict(max_footprint=4.0, min_extent_z=0.25, min_points=6, max_range=100.0)
HANDHELD = dict(min_range=1.0, max_range=60.0)                       # docs/extractor_planes.md (Hesai QT64)


# ---- detectors ----------------------------------------------------------------------------------------------------
# Each detector: (needs a level cloud, mobile parameters, TLS-tile parameters). Output (xyz, size, kind, score).
def _objects(params):
    from ellipse_recog.api import Frame
    from ellipse_recog.landmarks.objects import Objects
    ex = Objects(**params)

    def f(p, bounds=None):
        n = len(p)
        fr = Frame('x', p.astype(np.float32), np.zeros(n, np.float32), np.zeros(n, np.uint8),
                   np.zeros((0, 0, 3), np.uint8), np.eye(3), np.eye(4))
        lm = ex.extract(fr)
        return lm.xyz.astype(np.float64), lm.size, np.zeros(len(lm), np.int64), lm.saliency
    return f


def _corners(params):
    from ellipse_recog.landmarks.plane_corners import PlaneCorners

    def f(p, bounds=None):
        lm, _, _ = PlaneCorners(**params).run(p)
        return lm.xyz.astype(np.float64), lm.size, np.zeros(len(lm), np.int64), lm.saliency
    return f


def _topview(params):
    from ellipse_recog.landmarks.topview_corners import TopviewCorners
    ex = TopviewCorners(**params)

    def f(p, bounds=None):
        x, s, k = ex.run(p)
        return x, np.zeros(len(x)), k, s
    return f


def _scale(params):
    from ellipse_recog.landmarks.scale_space import ScaleSpace
    ex = ScaleSpace(**params)

    def f(p, bounds=None):
        x, r, k, sz, _ = ex.run(p, bounds)
        return x, sz, k, r
    return f


def _ellipsoids(params):
    from ellipse_recog.landmarks.ellipsoids import Ellipsoids
    ex = Ellipsoids(**params)

    def f(p, bounds=None):
        x, C, k, n, _ = ex.run(p)
        return x, np.sqrt(np.clip(np.linalg.eigvalsh(C)[:, -1], 0, None)) * 4 if len(C) else np.zeros(0), k, n, C
    return f


def _topview_f32(params):
    """Top-view corners of the CuPy front-end with its option f32 (docs/jetson_bevplace.md; a detector variant)."""
    from ellipse_recog.landmarks.frontend_cuda import FrontendCuda
    fe = FrontendCuda(topview=dict(params))
    fe.f32 = True

    def f(p, bounds=None):
        x, s, k = fe.run([np.ascontiguousarray(p, np.float32)])['topview']
        return x, np.zeros(len(x)), k, s
    return f


TLS_NOSENSOR = dict(min_range=0.0, max_range=None)
DETECTORS = {
    # name: (level, factory, mobile params, TLS tile params, GPU)
    'objects': (True, _objects, dict(OBJECTS_FROZEN), dict(OBJECTS_FROZEN, min_range=0.0, link_slope=0.0), False),
    'corners16': (False, _corners, dict(HANDHELD, support_radius=1.6, adjacent=1.6),
                  dict(min_range=0.0, max_range=1e9, support_radius=1.6, adjacent=1.6), False),
    'topview': (True, _topview, {}, dict(TLS_NOSENSOR), False),
    # variants of docs/jetson_bevplace.md (tuning only): corner step on the GPU; float32 top-view steps of the front-end
    'topviewg': (True, _topview, dict(gpu_corners=True), dict(TLS_NOSENSOR, gpu_corners=True), True),
    'topviewf': (True, _topview_f32, {}, dict(TLS_NOSENSOR), True),
    'ss_tsdf': (True, _scale, {}, dict(TLS_NOSENSOR), True),
    'ss_occ': (True, _scale, dict(field='occupancy', min_response=0.1),
               dict(TLS_NOSENSOR, field='occupancy', min_response=0.1), True),
    'ell': (False, _ellipsoids, dict(HANDHELD), dict(TLS_NOSENSOR, link_slope=0.0), False),
}
# evaluation names that read the landmarks of a detector and keep some kinds (ellipsoids: 0 line, 1 plane, 2 compact)
LM_SOURCE = {'ell': ('ell', (0, 2)), 'ellplane': ('ell', (1,)), 'ellall': ('ell', None)}
# round 4: edges of the range image (kind 0 occlusion vertical, 1 occlusion other, 2 curvature vertical, 3 curvature
# other); evaluation names <detector>:<part>
EDGE_DETS = ('edges', 'edges@c05', 'edges@c20')
EDGE_PARTS = {'occv': (0,), 'occo': (1,), 'curv': (2,), 'curo': (3,), 'occ': (0, 1), 'cur': (2, 3), 'vert': (0, 2),
              'all': None}
for _e in EDGE_DETS:
    for _k, _v in EDGE_PARTS.items():
        LM_SOURCE[f'{_e}:{_k}'] = (_e, _v)


def is_edge(det: str) -> bool:
    return det.split('@')[0].split(':')[0] == 'edges'


def source(det: str):
    return LM_SOURCE.get(det, (det, None))
# tuning variants (development sequences that are not validation only): name@tag -> changed values (both sides)
VARIANTS = {
    'topview@r03': dict(min_response=0.3), 'topview@r005': dict(min_response=0.05),
    'topviewg@r03': dict(min_response=0.3), 'topviewf@r03': dict(min_response=0.3),
    'topview@px10': dict(pixel=0.10), 'topview@px20': dict(pixel=0.20),
    'topview@b3': dict(bands=((0.5, 1.5), (1.5, 3.0), (3.0, 6.0))),
    'ss_tsdf@r06': dict(min_response=0.6), 'ss_tsdf@r10': dict(min_response=1.0),
    'ss_tsdf@r14': dict(min_response=1.4),
    'ss_tsdf@v10': dict(voxel=0.10), 'ss_tsdf@v20': dict(voxel=0.20), 'ss_tsdf@t05': dict(trunc=0.5),
    'ss_tsdf@t20': dict(trunc=2.0),
    'ss_occ@r02': dict(min_response=0.2), 'ss_occ@r03': dict(min_response=0.3),
    'ell@c05': dict(cell=0.5), 'ell@c20': dict(cell=2.0),
    'edges@c05': dict(curv_thr=0.005), 'edges@c20': dict(curv_thr=0.02),
}
# round 2, selective scale space: determinant of the Hessian, sigma^3 (distance) / sigma^4 (occupancy) per
# derivative so that coarse levels can win, key points from sigma >= 0.6 m, suppression radius 2 sigma, no cap
_SEL = dict(response='doh', min_scale=0.6, nms_scale=2.0, max_points=None)
for _t in (0.01, 0.015, 0.022, 0.03):
    VARIANTS[f'ss_tsdf@D{int(_t * 1000):03d}'] = dict(_SEL, trunc=0.5, gamma=3.0, min_response=_t)
for _t in (0.004, 0.006, 0.01, 0.016):
    VARIANTS[f'ss_occ@D{int(_t * 1000):03d}'] = dict(_SEL, gamma=4.0, min_response=_t)
VARIANTS['ss_tsdf@D022all'] = dict(VARIANTS['ss_tsdf@D022'], min_scale=None)
VARIANTS['ss_occ@D010all'] = dict(VARIANTS['ss_occ@D010'], min_scale=None)
SWEEP2 = [k for k in VARIANTS if '@D' in k]


def detector(name: str, side: str):
    """side: 'mobile' (scans, submaps and virtual scans: a sensor at the origin) or 'tile' (TLS tile)."""
    base = name.split('@')[0]
    level, fac, mob, tile, _ = DETECTORS[base]
    extra = VARIANTS.get(name, {})
    return level, fac({**(mob if side == 'mobile' else tile), **extra})


def is_gpu(name: str) -> bool:
    return False if is_edge(name) else DETECTORS[name.split('@')[0]][4]


def load_scans(row: dict, cloud: str):
    """Scans of a query or keyframe with their rings: [(points, ring, None, T to the cloud frame)] and the
    levelling rotation (IMU)."""
    z = np.load(OUT / 'chain' / f"{row['uid']}.npz")
    s = seq(row['sequence'])
    if cloud == 'scan':
        js, Ts = [int(row['scan'])], [np.eye(4)]
    else:
        js, Ts = z['idx'], z['T']
    scans = [(s.points(int(j)).astype(np.float64), s.raw(int(j))['ring'], None, T) for j, T in zip(js, Ts)]
    return scans, level_rotation(z['up'])


def run_edges(det: str, scans, R: np.ndarray) -> dict:
    """Edge landmarks in the cloud frame (levelled inside the detector, turned back)."""
    from ellipse_recog.landmarks.range_edges import RangeEdges
    t0 = time.perf_counter()
    x, d, k, ln = RangeEdges(**VARIANTS.get(det, {})).run(scans, R)
    return dict(xyz=x @ R, dir=d @ R, kind=k, size=ln.astype(np.float32), score=ln.astype(np.float32),
                t=time.perf_counter() - t0)


# ---- items --------------------------------------------------------------------------------------------------------
def _uid(*parts) -> str:
    return hashlib.sha1('/'.join(map(str, parts)).encode()).hexdigest()[:16]


def _by_distance(pos: np.ndarray, step: float) -> np.ndarray:
    keep, acc = [0], 0.0
    for i in range(1, len(pos)):
        acc += np.linalg.norm(pos[i] - pos[i - 1])
        if acc >= step:
            keep.append(i)
            acc = 0.0
    return np.asarray(keep)


_SEQS: dict = {}


def seq(name: str):
    if name not in _SEQS:
        from ellipse_recog.spires import SpiresSequence
        _SEQS[name] = SpiresSequence(name)
    return _SEQS[name]


def cmd_items(a):
    rows, truth = [], {}
    maps = set(MOBILE_MAP.values())
    for name, (site, split) in SEQ.items():
        s = seq(name)
        st = s.stamps
        T = s.gt_T_world_lidar(s.times)
        k = np.flatnonzero(np.isfinite(T[:, 0, 0]))
        k = k[(st[k] > st[0] + 1.0) & (st[k] < st[-1] - 1.0)]
        roles = [('query', Q_SPACING)] + ([('map', KF_SPACING)] if name in maps else [])
        for role, step in roles:
            sel = k[_by_distance(T[k, :3, 3], step)]
            for i in sel:
                u = _uid(name, f'{st[i]:.6f}')
                rows.append(dict(uid=u, sequence=name, site=site, split=split, role=role, scan=int(i), stamp=st[i]))
                truth[u] = T[i]
        print(f'{name}: {sum(r["sequence"] == name for r in rows)} items', flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / 'items.csv', index=False)
    np.savez(OUT / 'truth.npz', uid=np.array(list(truth)), T=np.stack(list(truth.values())))
    print(d.groupby(['sequence', 'role']).size().to_string())


def items() -> pd.DataFrame:
    return pd.read_csv(OUT / 'items.csv')


def truth() -> dict:
    z = np.load(OUT / 'truth.npz')
    return dict(zip(z['uid'].tolist(), z['T']))


# ---- clouds -------------------------------------------------------------------------------------------------------
def _chain_job(row):
    path = OUT / 'chain' / f"{row['uid']}.npz"
    if path.exists():
        return 'cached'
    from ellipse_recog.spires_submap import chain
    s = seq(row['sequence'])
    k = int(row['scan'])
    idx, T, _ = chain(s, k, SUB_SPAN_S, threads=2)
    tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp.npz')
    np.savez(tmp, idx=np.asarray(idx), T=np.stack([T[j] for j in idx]), up=s.up_lidar(s.times[k]))
    tmp.replace(path)
    return 'ok'


def cmd_chains(a):
    (OUT / 'chain').mkdir(exist_ok=True)
    rows = items().drop_duplicates('uid').to_dict('records')
    _pool_run(_chain_job, rows, a.workers, 'chains')


def level_rotation(up: np.ndarray) -> np.ndarray:
    """Smallest rotation that turns ``up`` into +z (as scripts/study/extractor_planes.py)."""
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(up, z)
    s, c = np.linalg.norm(v), float(up @ z)
    if s < 1e-12:
        return np.eye(3)
    return Rotation.from_rotvec(v / s * np.arctan2(s, c)).as_matrix()


def load_cloud(row: dict, cloud: str):
    """Points (N, 3) in the scan frame and the levelling rotation (from the IMU gravity)."""
    z = np.load(OUT / 'chain' / f"{row['uid']}.npz")
    s = seq(row['sequence'])
    if cloud == 'scan':
        p = s.points(int(row['scan'])).astype(np.float64)
    else:
        p = np.concatenate([s.points(int(j)).astype(np.float64) @ T[:3, :3].T + T[:3, 3]
                            for j, T in zip(z['idx'], z['T'])])
    return p, level_rotation(z['up'])


def run_detector(name: str, p: np.ndarray, R: np.ndarray, side='mobile', bounds=None):
    """Landmarks of one cloud in its own frame (levelled detectors: level, detect, turn back)."""
    level, f = detector(name, side)
    t0 = time.perf_counter()
    res = f(p @ R.T, bounds) if level else f(p, bounds)
    t = time.perf_counter() - t0
    x, sz, k, sc = res[:4]
    out = dict(xyz=np.asarray(x, np.float64).reshape(-1, 3), size=np.asarray(sz, np.float32),
               kind=np.asarray(k, np.int64), score=np.asarray(sc, np.float32), t=t)
    if level:
        out['xyz'] = out['xyz'] @ R
    if len(res) > 4:                                         # shape covariances (ellipsoids)
        C = np.asarray(res[4], np.float64).reshape(-1, 3, 3)
        out['cov'] = R.T @ C @ R if level else C
    return out


def _lm_path(det, cloud, uid):
    return OUT / 'lm' / det / cloud / f'{uid}.npz'


def _save(path: Path, out: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp.npz')
    np.savez(tmp, **out)
    tmp.replace(path)


def _extract_job(job):
    row, dets, clouds = job
    done = 0
    for cloud in clouds:
        todo = [d for d in dets if not _lm_path(d, cloud, row['uid']).exists()]
        if not todo:
            continue
        edge = [d for d in todo if is_edge(d)]
        rest = [d for d in todo if not is_edge(d)]
        if edge:
            scans, R = load_scans(row, cloud)
            for d in edge:
                _save(_lm_path(d, cloud, row['uid']), run_edges(d, scans, R))
                done += 1
        if rest:
            p, R = load_cloud(row, cloud)
            for d in rest:
                _save(_lm_path(d, cloud, row['uid']), dict(run_detector(d, p, R), n_points=len(p)))
                done += 1
    return f'{done} new'


def _load_job(job):
    row, cloud = job
    p, R = load_cloud(row, cloud)
    return row, cloud, p.astype(np.float32), R


def select(split: str) -> pd.DataFrame:
    d = items()
    if split == 'all':
        return d
    # the items of the split, plus the map keyframes of the mobile maps its queries use (development sequences)
    q = d[(d['split'] == split) & (d['role'] == 'query')]
    m = d[(d['role'] == 'map') & d['sequence'].isin({MOBILE_MAP[s] for s in q['sequence'].unique() if s in MOBILE_MAP})]
    return pd.concat([q, m])


def cmd_extract(a):
    dets = a.dets.split(',')
    clouds = a.clouds.split(',')
    sel = views_items(a.split) if a.role == 'view' else select(a.split)
    if a.role and a.role != 'view':
        sel = sel[sel['role'] == a.role]
    rows = sel.drop_duplicates('uid').to_dict('records')
    cpu = [d for d in dets if not is_gpu(d)]
    gpu = [d for d in dets if is_gpu(d)]
    if cpu:
        _pool_run(_extract_job, [(r, cpu, clouds) for r in rows], a.workers, f'extract {cpu}')
    if gpu:                          # loaders in forked processes (before CUDA starts), detectors in this process
        import multiprocessing as mp
        jobs = [(r, c) for r in rows for c in clouds if any(not _lm_path(d, c, r['uid']).exists() for d in gpu)]
        print(f'extract {gpu}: {len(jobs)} clouds', flush=True)
        t0 = time.time()
        batch = 4 * a.workers                     # bounded prefetch: at most this many clouds in memory
        with mp.get_context('fork').Pool(a.workers) as pool:
            for b0 in range(0, len(jobs), batch):
                for row, cloud, p, R in pool.map(_load_job, jobs[b0:b0 + batch]):
                    for d in gpu:
                        path = _lm_path(d, cloud, row['uid'])
                        if not path.exists():
                            _save(path, dict(run_detector(d, p, R), n_points=len(p)))
                if (b0 // batch) % 20 == 0:
                    print(f'  {b0}/{len(jobs)} ({time.time() - t0:.0f} s)', flush=True)
        print(f'done in {time.time() - t0:.0f} s', flush=True)


def _pool_run(fn, jobs, workers, what):
    print(f'{what}: {len(jobs)} jobs, {workers} workers', flush=True)
    t0 = time.time()
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(workers) as pool:
            it = pool.imap_unordered(_safe(fn), jobs, chunksize=1)
            for i, st in enumerate(it):
                if st.startswith('error') or i % 200 == 0:
                    print(f'  {i}/{len(jobs)} {st} ({time.time() - t0:.0f} s)', flush=True)
    else:
        for i, j in enumerate(jobs):
            st = _safe(fn)(j)
            if st.startswith('error') or i % 200 == 0:
                print(f'  {i}/{len(jobs)} {st} ({time.time() - t0:.0f} s)', flush=True)
    print(f'done in {time.time() - t0:.0f} s', flush=True)


class _safe:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, job):
        try:
            return self.fn(job)
        except Exception as e:                                            # report, continue
            import traceback
            return f'error {type(e).__name__}: {e} {traceback.format_exc(limit=3)!r}'


# ---- round 6: odometry of the walk and the grid of views ---------------------------------------------------------
VIEW_STEP = 0.5             # views every 0.5 m of odometry path (round 6)


def _odo_job(name: str):
    """Scan-to-scan GICP over the whole sequence, the method of the 1 s submaps (spires_submap.chain: points
    down-sampled to 0.25 m, correspondences within 1 m, initial guess = IMU rotation and the previous translation).
    T[j] = pose of scan j in the frame of scan 0. No ground truth."""
    import small_gicp
    from ellipse_recog.spires_submap import DOWNSAMPLE, MAX_CORR, imu_rotation
    path = OUT / 'odo' / f'{name}.npz'
    if path.exists():
        return 'cached'
    s = seq(name)
    st = s.times
    n = len(st)
    T = np.tile(np.eye(4), (n, 1, 1))
    t_prev = np.zeros(3)
    prev = s.points(0).astype(np.float64)
    t0 = time.time()
    for j in range(1, n):
        cur = s.points(j).astype(np.float64)
        init = np.eye(4)
        init[:3, :3] = imu_rotation(s, st[j - 1], st[j])
        init[:3, 3] = t_prev
        r = small_gicp.align(cur, prev, init, registration_type='GICP', downsampling_resolution=DOWNSAMPLE,
                             max_correspondence_distance=MAX_CORR, num_threads=2, max_iterations=30)
        rel = np.asarray(r.T_target_source)                  # T_{j <- j-1}
        t_prev = rel[:3, 3]
        T[j] = T[j - 1] @ np.linalg.inv(rel)
        prev = cur
    step = np.r_[0.0, np.linalg.norm(np.diff(T[:, :3, 3], axis=0), axis=1)]
    np.savez(path, stamps=s.stamps, T=T, s=np.cumsum(step), seconds=time.time() - t0)
    return f'ok {n} scans {time.time() - t0:.0f} s'


def cmd_odo(a):
    (OUT / 'odo').mkdir(exist_ok=True)
    _pool_run(_odo_job, list(SEQ), a.workers, 'walk odometry')


def odometry(name: str) -> dict:
    z = np.load(OUT / 'odo' / f'{name}.npz')
    return dict(stamps=z['stamps'], T=z['T'], s=z['s'])


def views_items(split: str | None = None) -> pd.DataFrame:
    d = pd.read_csv(OUT / 'items_views.csv')
    return d if split in (None, 'all') else d[d['split'] == split]


def cmd_views(a):
    """Views every VIEW_STEP m of odometry path of every sequence (not in the first and last second), with the chain
    files of their 1 s submaps taken from the walk odometry (the same GICP)."""
    rows = []
    (OUT / 'chain').mkdir(exist_ok=True)
    for name, (site, split) in SEQ.items():
        o = odometry(name)
        s = seq(name)
        st, path = s.times, o['s']
        ok = (s.stamps > s.stamps[0] + 1.0) & (s.stamps < s.stamps[-1] - 1.0)
        nxt, sel = 0.0, []
        for k in np.flatnonzero(ok):
            if path[k] >= nxt:
                sel.append(k)
                nxt = path[k] + VIEW_STEP
        for k in sel:
            u = _uid(name, f'{s.stamps[k]:.6f}')
            rows.append(dict(uid=u, sequence=name, site=site, split=split, role='view', scan=int(k),
                             stamp=s.stamps[k], path_m=float(path[k])))
            f = OUT / 'chain' / f'{u}.npz'
            if not f.exists():
                idx = np.array([j for j in range(k, -1, -1) if st[k] - st[j] <= SUB_SPAN_S + 1e-6][::-1])
                Tk = np.linalg.inv(o['T'][k])
                np.savez(f, idx=idx, T=np.stack([Tk @ o['T'][j] for j in idx]), up=s.up_lidar(st[k]))
        print(f'{name}: {len(sel)} views over {path[-1]:.0f} m of odometry path', flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'items_views.csv', index=False)


# ---- TLS side -----------------------------------------------------------------------------------------------------
def tls_cloud(site: str, voxel=TLS_INPUT) -> np.ndarray:
    return np.load(OUT / 'tls' / f'{site}_{int(round(voxel * 100)):03d}.npz')['xyz'].astype(np.float64)


def cmd_tls(a):
    """Thin the TLS cloud of a site (streamed) and label the items of the site indoor / outdoor (evaluation)."""
    from ellipse_recog.spires_tls import covered, thin_file, tls_path, voxel_thin
    (OUT / 'tls').mkdir(exist_ok=True)
    f05 = OUT / 'tls' / f'{a.site}_005.npz'
    if not f05.exists():
        t0 = time.time()
        xyz, cnt = thin_file(tls_path(a.site), TLS_VOXEL)
        np.savez(f05, xyz=xyz, count=cnt)
        print(f'{a.site}: {len(xyz) / 1e6:.1f} M voxels of {TLS_VOXEL} m ({time.time() - t0:.0f} s)', flush=True)
    f10 = OUT / 'tls' / f'{a.site}_010.npz'
    if not f10.exists():
        x = np.load(f05)['xyz'].astype(np.float64)
        np.savez(f10, xyz=voxel_thin(x, TLS_INPUT).astype(np.float32))
    p = tls_cloud(a.site)
    print(f'{a.site}: {len(p) / 1e6:.1f} M points of {TLS_INPUT} m; extent {p.min(0).round(1)} .. {p.max(0).round(1)}')
    # indoor label (evaluation only): TLS points above the true sensor position; sequences documented as outdoor
    # only, or indoor only, take the documented label
    d = items()
    d = d[d['site'] == a.site].drop_duplicates('uid')
    T = truth()
    pos = np.stack([T[u][:3, 3] for u in d['uid']])
    cov = covered(cKDTree(p[:, :2]), p[:, 2], pos)
    env = []
    for s, c in zip(d['sequence'], cov):
        doc = DOC_ENV[s]
        env.append('indoor' if doc.startswith('indoor') else 'outdoor' if doc == 'outdoor' else
                   ('indoor' if c else 'outdoor'))
    lab = pd.DataFrame(dict(uid=d['uid'], covered=cov, env=env))
    f = OUT / 'labels.csv'
    old = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=lab.columns)
    pd.concat([old[~old['uid'].isin(lab['uid'])], lab]).to_csv(f, index=False)
    print(lab.merge(d, on='uid').groupby(['sequence', 'env']).size().to_string())


def _vscan_job(job):
    site, i, eye = job
    from ellipse_recog.spires_tls import virtual_scan
    path = OUT / 'vscan' / site / f'{i:05d}.npz'
    if path.exists():
        return 'cached'
    q = virtual_scan(_TLS['p'], _TLS['tree'], eye, max_range=40.0)
    _save(path, dict(points=q.astype(np.float32), eye=eye))
    return 'ok'


_TLS: dict = {}


def cmd_vscans(a):
    from ellipse_recog.spires_tls import viewpoints
    (OUT / 'vscan' / a.site).mkdir(parents=True, exist_ok=True)
    p = tls_cloud(a.site)
    f = OUT / 'vscan' / f'{a.site}_viewpoints.npy'
    if not f.exists():
        np.save(f, viewpoints(p))
    eyes = np.load(f)
    print(f'{a.site}: {len(eyes)} viewpoints', flush=True)
    _TLS.update(p=p, tree=cKDTree(p))
    _pool_run(_vscan_job, [(a.site, i, e) for i, e in enumerate(eyes)], a.workers, 'virtual scans')


VIEW_HEIGHT = 1.6           # round 2: viewpoints 1.6 m above a floor (about the height of the TLS set-ups)
VS_RANGE = 60.0             # range of the Hesai QT64 (specification)


def _vmap_cpu_job(job):
    dets, pts, i = job
    if isinstance(pts, list):                    # edges: the virtual scans with their beam rows and columns
        return i, {d: run_edges(d, pts, np.eye(3)) for d in dets}
    return i, {d: run_detector(d, pts, np.eye(3), side='mobile') for d in dets}


def _virtual_cells(P, eye, kind: str):
    """Virtual scan(s) with rows and columns, as scans of the edge detector (frame of the last position)."""
    from ellipse_recog.spires_tls import virtual_scan_torch
    offs = [np.zeros(3)] if kind == 'scan' else [np.array([t, 0.0, 0.0]) for t in np.linspace(-1.0, 0.0, 5)]
    out = []
    for o in offs:
        q, r, c = virtual_scan_torch(P, np.asarray(eye) + o, max_range=VS_RANGE, cells=True)
        T = np.eye(4)
        T[:3, 3] = o
        out.append((q, r, c, T))
    return out


def cmd_vmap(a):
    """Round 2: TLS map from virtual scans. Viewpoints: a grid of ``--spacing`` metres, every floor of a column
    (a flat surface with free space above it), 1.6 m above it; no trajectory is read. Per viewpoint a virtual scan
    (``--kind scan``) or a virtual 1 s submap (``--kind sub``: 5 scans on a 1 m line). The detectors see it as a
    levelled scan with the hand-held values; the evaluation merges the landmarks with the map builder."""
    import multiprocessing as mp
    from ellipse_recog.spires_tls import viewpoints, virtual_scan_torch, virtual_submap
    variant = f'v{a.spacing:g}{a.kind}'
    todo = [d for d in a.dets.split(',') if not (OUT / 'tlsmap' / variant / d / f'{a.site}.npz').exists()]
    if not todo:
        return
    f = OUT / 'vscan' / f'{a.site}_grid{a.spacing:g}.npy'
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, viewpoints(tls_cloud(a.site), step=a.spacing, height=VIEW_HEIGHT))
    eyes = np.load(f)
    p = tls_cloud(a.site, TLS_VOXEL)          # the 0.05 m cloud: dense enough for the beams near the sensor
    cpu = [d for d in todo if not is_gpu(d)]
    gpu = [d for d in todo if is_gpu(d)]
    pool = mp.get_context('fork').Pool(a.workers) if cpu else None        # forked before CUDA starts
    import torch
    P = torch.as_tensor(p.astype(np.float32), device='cuda')
    res = {d: [] for d in todo}
    n_pts = []
    t0 = time.time()
    B = 4 * a.workers
    for b0 in range(0, len(eyes), B):
        if any(is_edge(d) for d in todo):
            clouds = [(i, _virtual_cells(P, eyes[i], a.kind)) for i in range(b0, min(b0 + B, len(eyes)))]
            n_pts += [sum(len(s[0]) for s in q) for _, q in clouds]
        else:
            clouds = [(i, virtual_scan_torch(P, eyes[i], max_range=VS_RANGE) if a.kind == 'scan'
                       else virtual_submap(P, eyes[i], max_range=VS_RANGE)) for i in range(b0, min(b0 + B, len(eyes)))]
            n_pts += [len(q) for _, q in clouds]
        if cpu:
            for i, out in pool.map(_vmap_cpu_job, [(cpu, q, i) for i, q in clouds]):
                for d, o in out.items():
                    res[d].append((i, o))
        for i, q in clouds:
            for d in gpu:
                res[d].append((i, run_detector(d, q, np.eye(3), side='mobile')))
    if pool is not None:
        pool.close()
    for d, lst in res.items():
        out = dict(xyz=np.concatenate([o['xyz'] + eyes[i] for i, o in lst]),
                   size=np.concatenate([o['size'] for _, o in lst]), kind=np.concatenate([o['kind'] for _, o in lst]),
                   score=np.concatenate([o['score'] for _, o in lst]),
                   view=np.concatenate([np.full(len(o['xyz']), i) for i, o in lst]),
                   t=np.array([o['t'] for _, o in lst]), n_points=np.array(n_pts))
        if 'cov' in lst[0][1]:
            out['cov'] = np.concatenate([o['cov'] for _, o in lst])
        g = OUT / 'tlsmap' / variant / d / f'{a.site}.npz'
        g.parent.mkdir(parents=True, exist_ok=True)
        np.savez(g, **out)
        print(f'{a.site} {variant} {d}: {len(eyes)} viewpoints, {len(out["xyz"])} landmarks, median '
              f'{np.median(n_pts):.0f} points per virtual cloud ({time.time() - t0:.0f} s)', flush=True)


def _tile_job(job):
    det, site, centre, idx, inner_n = job
    p = _TLS['p'][idx]
    q = p.copy()
    q[:, :2] -= centre
    lo, hi = q.min(0) - 0.5, q.max(0) + 0.5
    out = run_detector(det, q, np.eye(3), side='tile', bounds=(lo, hi))
    x = out['xyz']
    keep = (np.abs(x[:, :2]) < TILE_CORE / 2).all(1)
    x = x[keep]
    x[:, :2] += centre
    res = dict(xyz=x, size=out['size'][keep], kind=out['kind'][keep], score=out['score'][keep], t=out['t'],
               n_points=len(p))
    if 'cov' in out:
        res['cov'] = out['cov'][keep]
    return res


def _vscan_det_job(job):
    det, site, path = job
    z = np.load(path)
    out = run_detector(det, z['points'].astype(np.float64), np.eye(3), side='mobile')
    out['xyz'] = out['xyz'] + z['eye']
    out['n_points'] = len(z['points'])
    return out


def cmd_tlsmap(a):
    from ellipse_recog.spires_tls import tiles
    for det in a.dets.split(','):
        f = OUT / 'tlsmap' / a.variant / det / f'{a.site}.npz'
        if f.exists():
            print(f'{f} exists', flush=True)
            continue
        f.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        if a.variant == 'tiles':
            p = tls_cloud(a.site)
            _TLS['p'] = p
            jobs = [(det, a.site, c, idx, int(inner.sum())) for c, idx, inner in tiles(p, TILE_CORE, TILE_MARGIN)]
            fn = _tile_job
        else:
            paths = sorted((OUT / 'vscan' / a.site).glob('*.npz'))
            jobs = [(det, a.site, pth) for pth in paths]
            fn = _vscan_det_job
        if is_gpu(det) or a.workers <= 1:
            res = [fn(j) for j in jobs]
        else:
            import multiprocessing as mp
            with mp.get_context('fork').Pool(a.workers) as pool:
                res = list(pool.imap(fn, jobs, chunksize=1))
        x = np.concatenate([r['xyz'] for r in res]) if res else np.zeros((0, 3))
        out = dict(xyz=x, size=np.concatenate([r['size'] for r in res]), kind=np.concatenate([r['kind'] for r in res]),
                   score=np.concatenate([r['score'] for r in res]), t=np.array([r['t'] for r in res]),
                   n_points=np.array([r['n_points'] for r in res]))
        if res and 'cov' in res[0]:
            out['cov'] = np.concatenate([r['cov'] for r in res])
        if a.variant == 'vscan':                     # map builder of the mobile maps: merge, seen in 2 views
            view = np.concatenate([np.full(len(r['xyz']), i) for i, r in enumerate(res)])
            out['view'] = view
        np.savez(f, **out)
        print(f'{a.site} {a.variant} {det}: {len(jobs)} pieces, {len(x)} landmarks ({time.time() - t0:.0f} s; '
              f'detector median {np.median(out["t"]):.2f} s)', flush=True)


# ---- evaluation ---------------------------------------------------------------------------------------------------
def merged_map(x, score, size, view):
    """Map builder of the repository (landmarks.map.merge: 0.6 m, seen in at least 2 views)."""
    from ellipse_recog.landmarks.map import merge
    if not len(x):
        return np.zeros((0, 3))
    mx, *_ = merge(x, np.asarray(score, np.float32), np.asarray(size, np.float32), {}, np.asarray(view), 0.6, 2)
    return mx


def load_lm(det: str, cloud: str, uid: str):
    """Stored landmarks of an evaluation name (with the kind filter of ``LM_SOURCE``); None if missing."""
    src, kinds = source(det)
    p = _lm_path(src, cloud, uid)
    if not p.exists():
        return None
    z = dict(np.load(p))
    if kinds is not None:
        sel = np.isin(z['kind'], kinds)
        z = {k: (v[sel] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(sel) else v) for k, v in z.items()}
    return z


def mobile_map(det, cloud, map_seq, d_items, T):
    m = d_items[(d_items['sequence'] == map_seq) & (d_items['role'] == 'map')]
    xs, sc, sz, view, kf = [], [], [], [], []
    for i, u in enumerate(m['uid']):
        z = load_lm(det, cloud, u)
        if z is None:
            continue
        if len(z['xyz']):
            xs.append(z['xyz'] @ T[u][:3, :3].T + T[u][:3, 3])
            sc.append(np.abs(z['score']))
            sz.append(z['size'])
            view.append(np.full(len(z['xyz']), i))
        kf.append(T[u][:3, 3])
    if not xs:
        return np.zeros((0, 3)), np.asarray(kf).reshape(-1, 3)
    return merged_map(np.concatenate(xs), np.concatenate(sc), np.concatenate(sz), np.concatenate(view)), np.asarray(kf)


def tls_map(det, site, variant, full=False):
    src, kinds = source(det)
    f = OUT / 'tlsmap' / variant / src / f'{site}.npz'
    if not f.exists():
        return None
    z = dict(np.load(f))
    if kinds is not None:
        sel = np.isin(z['kind'], kinds)
        z = {k: (v[sel] if k not in ('t', 'n_points') else v) for k, v in z.items()}
    if full:
        return z
    if variant != 'tiles':                    # virtual scans: the map builder of the mobile maps
        return merged_map(z['xyz'], np.abs(z['score']), z['size'], z['view'])
    return z['xyz']


def eval_queries(x_list, T_list, mx, rng):
    """Per query: n, found within each radius, chance (turn about the vertical and a horizontal shift of 3-20 m;
    3D: random rotation and 3D shift of 3-20 m), matched distances within 1 m."""
    tree = cKDTree(mx) if len(mx) else None
    rows, errs = [], []
    for x, T in zip(x_list, T_list):
        R, t = T[:3, :3], T[:3, 3]
        row = dict(n=len(x))
        if not len(x) or tree is None:
            for r in RADII:
                row[f'found_{r}'] = 0
                row[f'chance_{r}'] = row[f'chance3d_{r}'] = 0.0
            row['err_med'] = np.nan
            rows.append(row)
            errs.append(np.zeros(0))
            continue
        xm = x @ R.T
        d, _ = tree.query(xm + t)
        for r in RADII:
            row[f'found_{r}'] = int((d <= r).sum())
        e = d[d <= 1.0]
        row['err_med'] = float(np.median(e)) if len(e) else np.nan
        errs.append(e)
        yaw = rng.uniform(0, 2 * np.pi, CHANCE_DRAWS)
        v = rng.normal(size=(CHANCE_DRAWS, 2))
        sh = v / np.linalg.norm(v, axis=1, keepdims=True) * rng.uniform(3, 20, (CHANCE_DRAWS, 1))
        R3 = Rotation.random(CHANCE_DRAWS, random_state=rng).as_matrix()
        v3 = rng.normal(size=(CHANCE_DRAWS, 3))
        sh3 = v3 / np.linalg.norm(v3, axis=1, keepdims=True) * rng.uniform(3, 20, (CHANCE_DRAWS, 1))
        c, c3 = {r: 0.0 for r in RADII}, {r: 0.0 for r in RADII}
        for j in range(CHANCE_DRAWS):
            Rz = Rotation.from_rotvec([0, 0, yaw[j]]).as_matrix()
            dc, _ = tree.query(xm @ Rz.T + t + np.r_[sh[j], 0.0])
            d3, _ = tree.query((x @ R3[j].T + sh3[j]) @ R.T + t)
            for r in RADII:
                c[r] += (dc <= r).mean() / CHANCE_DRAWS
                c3[r] += (d3 <= r).mean() / CHANCE_DRAWS
        for r in RADII:
            row[f'chance_{r}'], row[f'chance3d_{r}'] = c[r], c3[r]
        rows.append(row)
    return rows, errs


def cmd_evaluate(a):
    d = items()
    T = truth()
    lab = pd.read_csv(OUT / 'labels.csv').set_index('uid')
    Q = d[(d['role'] == 'query') & (d['split'] == a.split)].copy()
    Q['env'] = lab.loc[Q['uid'], 'env'].to_numpy()
    (OUT / 'eval').mkdir(exist_ok=True)
    for det in a.dets.split(','):
        for cloud in a.clouds.split(','):
            for mapkind in a.maps.split(','):
                mapkind = mapkind.format(cloud=cloud)          # e.g. v3{cloud}: virtual scans for scan queries
                f = OUT / 'eval' / f'{a.split}_{det}_{cloud}_{mapkind}.csv'
                if f.exists() and not a.force:
                    continue
                rows, errs = [], []
                for (site, qseq), g in Q.groupby(['site', 'sequence']):
                    kf = None
                    if mapkind == 'mobile':
                        if qseq not in MOBILE_MAP:
                            continue
                        mx, kf = mobile_map(det, cloud, MOBILE_MAP[qseq], d, T)
                    else:
                        mx = tls_map(det, site, 'tiles' if mapkind == 'tls' else mapkind)
                        if mx is None:
                            continue
                    xl, Tl, ok = [], [], []
                    for u in g['uid']:
                        z = load_lm(det, cloud, u)
                        ok.append(z is not None)
                        if z is not None:
                            xl.append(z['xyz'])
                            Tl.append(T[u])
                    gg = g[np.asarray(ok)]
                    r, e = eval_queries(xl, Tl, mx, np.random.default_rng(0))
                    r = pd.DataFrame(r)
                    r.insert(0, 'uid', gg['uid'].to_numpy())
                    for c in ('sequence', 'site', 'env'):
                        r[c] = gg[c].to_numpy()
                    r['map_n'] = len(mx)
                    mseq = MOBILE_MAP.get(qseq)
                    if mseq is not None:                      # distance to the mobile map path (both map kinds)
                        mk = np.stack([T[u][:3, 3] for u in d[(d['sequence'] == mseq) & (d['role'] == 'map')]['uid']])
                        r['view_m'] = cKDTree(mk).query(np.stack([t[:3, 3] for t in Tl]))[0] if len(Tl) else []
                    else:
                        r['view_m'] = np.nan
                    rows.append(r)
                    errs += e
                if not rows:
                    continue
                r = pd.concat(rows, ignore_index=True)
                r.to_csv(f, index=False)
                np.save(f.with_suffix('.err.npy'), np.concatenate(errs) if errs else np.zeros(0))
                print(f'{f.name}: {len(r)} queries', flush=True)
    summarise(a.split)


def pooled(r: pd.DataFrame, rad=1.0):
    n = r['n'].sum()
    if n == 0:
        return dict(q=len(r), n_med=0, found=np.nan, chance=np.nan, ratio=np.nan)
    f = r[f'found_{rad}'].sum() / n
    c = (r[f'chance_{rad}'] * r['n']).sum() / n
    return dict(q=len(r), n_med=float(r['n'].median()), found=f, chance=c, ratio=f / c if c > 0 else np.inf)


def summarise(split: str):
    files = sorted((OUT / 'eval').glob(f'{split}_*.csv'))
    lines = [f'# TLS bench, split {split}', '',
             'ORACLE (true pose). Pooled over all landmarks of the queries. found = share of query landmarks with a '
             'map landmark within r; chance = the same at 20 poses turned about the vertical and shifted 3-20 m '
             '(chance 3D: random rotation, 3D shift); ratio = found / chance at 1 m; err = median distance of the '
             'landmarks matched within 1 m (pooled).', '']
    head = ('| detector | cloud | map | env | queries | landmarks/query (median) | map landmarks | found 0.5 / 1 / 2 m | '
            'chance 1 m | chance 3D 1 m | ratio 1 m | err (m) |')
    lines += [head, '|' + '---|' * 12]
    sub = ['', '## Queries within 2 m of the mobile map path: TLS map against mobile map (same queries)', '',
           '| detector | cloud | map | env | queries | found 1 m | chance 1 m | ratio 1 m |', '|' + '---|' * 8]
    for f in files:
        _, det, cloud, mapkind = f.stem.split('_', 1)[0], *f.stem.split('_', 1)[1].rsplit('_', 2)
        r = pd.read_csv(f)
        e_all = np.load(f.with_suffix('.err.npy'))
        for env in ('all', 'indoor', 'outdoor'):
            g = r if env == 'all' else r[r['env'] == env]
            if not len(g):
                continue
            P = pooled(g)
            fs = ' / '.join(f"{100 * g[f'found_{x}'].sum() / max(g['n'].sum(), 1):.1f}" for x in RADII)
            c3 = (g['chance3d_1.0'] * g['n']).sum() / max(g['n'].sum(), 1)
            err = np.nan
            if env == 'all':
                err = float(np.median(e_all)) if len(e_all) else np.nan
            else:
                err = float(np.nanmedian(g['err_med'])) if g['err_med'].notna().any() else np.nan
            lines.append(f"| {det} | {cloud} | {mapkind} | {env} | {P['q']} | {P['n_med']:.0f} | "
                         f"{int(r['map_n'].median())} | {fs} | {100 * P['chance']:.2f} | {100 * c3:.2f} | "
                         f"{P['ratio']:.1f} | {err:.2f}{'' if env == 'all' else '*'} |")
            if mapkind in ('tls', 'mobile'):
                h = g[g['view_m'] <= 2.0]
                if len(h):
                    P2 = pooled(h)
                    sub.append(f"| {det} | {cloud} | {mapkind} | {env} | {P2['q']} | {100 * P2['found']:.1f} | "
                               f"{100 * P2['chance']:.2f} | {P2['ratio']:.1f} |")
    lines += ['', '(*: median of the per-query medians)'] + sub
    txt = '\n'.join(lines)
    (OUT / f'summary_{split}.md').write_text(txt)
    print(txt)


# ---- ellipsoids: centre error along the map axes (f), attribute agreement (g) ------------------------------------
ELL_CLASSES = ('line', 'plane', 'compact')
ELL_RADIUS = 1.0


def _axes(C):
    w, U = np.linalg.eigh(C)
    return np.sqrt(np.clip(w[:, ::-1], 0, None)), U[:, :, ::-1]


def _mutual(xq, xm, radius):
    """Index pairs (i, j) of mutual nearest neighbours within ``radius``."""
    if not len(xq) or not len(xm):
        return np.zeros(0, int), np.zeros(0, int)
    d, j = cKDTree(xm).query(xq, distance_upper_bound=radius)
    ok = np.isfinite(d)
    i = np.flatnonzero(ok)
    j = j[ok]
    _, back = cKDTree(xq).query(xm[j])
    keep = back == i
    return i[keep], j[keep]


def cmd_ellcheck(a):
    """ORACLE: mutual nearest ellipsoids (all classes) within 1 m of query (true pose) and map; the TLS map, and the
    nearest keyframe of the mobile map (single view: its shape covariances)."""
    d = items()
    T = truth()
    lab = pd.read_csv(OUT / 'labels.csv').set_index('uid')
    Q = d[(d['role'] == 'query') & (d['split'] == a.split)]
    (OUT / 'ell').mkdir(exist_ok=True)
    for cloud in a.clouds.split(','):
        for mapkind in ('tls', 'mobile'):
            rec = {k: [] for k in ('qk', 'mk', 'e', 'sm', 'Um', 'sq', 'Uq', 'indoor')}
            for (site, qseq), g in Q.groupby(['site', 'sequence']):
                if mapkind == 'tls':
                    M = tls_map('ellall', site, 'tiles', full=True)
                    if M is None:
                        continue
                else:
                    if qseq not in MOBILE_MAP:
                        continue
                    mk_ = d[(d['sequence'] == MOBILE_MAP[qseq]) & (d['role'] == 'map')]
                    kpos = np.stack([T[u][:3, 3] for u in mk_['uid']])
                    ktree = cKDTree(kpos)
                for u in g['uid']:
                    z = load_lm('ellall', cloud, u)
                    if z is None or not len(z['xyz']):
                        continue
                    R, t = T[u][:3, :3], T[u][:3, 3]
                    xq, Cq = z['xyz'] @ R.T + t, R @ z['cov'] @ R.T
                    if mapkind == 'tls':
                        xm, Cm, km = M['xyz'], M['cov'], M['kind']
                    else:
                        ku = mk_['uid'].iloc[int(ktree.query(t)[1])]
                        zm = load_lm('ellall', cloud, ku)
                        if zm is None or not len(zm['xyz']):
                            continue
                        Rm, tm = T[ku][:3, :3], T[ku][:3, 3]
                        xm, Cm, km = zm['xyz'] @ Rm.T + tm, Rm @ zm['cov'] @ Rm.T, zm['kind']
                    i, j = _mutual(xq, xm, ELL_RADIUS)
                    if not len(i):
                        continue
                    sm, Um = _axes(Cm[j])
                    sq, Uq = _axes(Cq[i])
                    rec['qk'].append(z['kind'][i])
                    rec['mk'].append(km[j])
                    rec['e'].append(xq[i] - xm[j])
                    rec['sm'].append(sm)
                    rec['Um'].append(Um)
                    rec['sq'].append(sq)
                    rec['Uq'].append(Uq)
                    rec['indoor'].append(np.full(len(i), lab.loc[u, 'env'] == 'indoor'))
            out = {k: np.concatenate(v) for k, v in rec.items() if v}
            np.savez(OUT / 'ell' / f'{a.split}_{cloud}_{mapkind}.npz', **out)
            print(f'{cloud} {mapkind}: {len(out.get("e", []))} pairs', flush=True)
    ell_summary(a.split, a.clouds.split(','))


def ell_summary(split: str, clouds):
    L = [f'# Ellipsoids, split {split}: centre error along the map axes (f) and attribute agreement (g)', '',
         f'Pairs: mutual nearest ellipsoids within {ELL_RADIUS} m at the true pose (all classes). Axes 1-3: longest '
         'first; s = axis standard deviation of the map ellipsoid; e_i = centre error along axis i.', '']
    fit_rows = []
    for cloud in clouds:
        for mapkind in ('tls', 'mobile'):
            f = OUT / 'ell' / f'{split}_{cloud}_{mapkind}.npz'
            if not f.exists():
                continue
            z = np.load(f)
            if 'e' not in z.files:
                continue
            qk, mk, e, sm, Um, sq, Uq = (z[k] for k in ('qk', 'mk', 'e', 'sm', 'Um', 'sq', 'Uq'))
            ea = np.abs(np.einsum('nij,ni->nj', Um, e))           # |error| along the map axes
            L += [f'## {cloud} queries, {mapkind} map: {len(e)} pairs', '',
                  '| map class | pairs | median abs e1 / e2 / e3 (m) | p95 abs e1 / e2 / e3 (m) | '
                  'median abs e/s 1 / 2 / 3 | p95 abs e/s 1 / 2 / 3 | energy share axis 1 | alpha | noise (m) |',
                  '|' + '---|' * 9]
            for c, name in enumerate(ELL_CLASSES):
                s = mk == c
                if s.sum() < 10:
                    continue
                r = ea[s] / np.maximum(sm[s], 1e-3)
                share = float((ea[s, 0] ** 2).sum() / max((ea[s] ** 2).sum(), 1e-12))
                # e_i^2 = alpha^2 s_i^2 + sigma^2, least squares over all pairs and axes
                A = np.c_[(sm[s] ** 2).ravel(), np.ones(sm[s].size)]
                coef, *_ = np.linalg.lstsq(A, (ea[s] ** 2).ravel(), rcond=None)
                al, sg = np.sqrt(max(coef[0], 0)), np.sqrt(max(coef[1], 0))
                fit_rows.append(dict(cloud=cloud, map=mapkind, cls=name, alpha=al, noise=sg, pairs=int(s.sum())))
                L.append(f"| {name} | {int(s.sum())} | " +
                         ' / '.join(f'{np.median(ea[s, i]):.2f}' for i in range(3)) + ' | ' +
                         ' / '.join(f'{np.percentile(ea[s, i], 95):.2f}' for i in range(3)) + ' | ' +
                         ' / '.join(f'{np.median(r[:, i]):.2f}' for i in range(3)) + ' | ' +
                         ' / '.join(f'{np.percentile(r[:, i], 95):.2f}' for i in range(3)) +
                         f' | {share:.2f} | {al:.2f} | {sg:.2f} |')
            # g: class confusion, axis lengths, direction of the longest axis
            conf = np.zeros((3, 3), int)
            np.add.at(conf, (qk, mk), 1)
            P = conf / conf.sum()
            pq, pm = P.sum(1, keepdims=True), P.sum(0, keepdims=True)
            with np.errstate(divide='ignore', invalid='ignore'):
                mi = float(np.nansum(P * np.log2(P / (pq * pm))))
            lmk = np.isin(qk, (0, 2))
            flip = float((qk[lmk] != mk[lmk]).mean()) if lmk.any() else np.nan
            L += ['', 'Class confusion (rows: query class, columns: map class; pairs):', '',
                  '| query \\ map | line | plane | compact |', '|---|---|---|---|']
            L += [f'| {ELL_CLASSES[i]} | ' + ' | '.join(str(conf[i, j]) for j in range(3)) + ' |' for i in range(3)]
            L += ['', f'Agreement {100 * np.trace(conf) / conf.sum():.1f}%; mutual information of the class '
                  f'{mi:.2f} bits; query landmarks (line, compact) whose map class differs: {100 * flip:.1f}%.', '',
                  '| class (both) | pairs | ratio s1 median (p10-p90) | ratio s2 | ratio s3 | longest axis: angle error '
                  'median (deg) | against the vertical, median abs diff (deg) | horizontal direction, median abs '
                  'diff (deg; both axes >= 45 deg from vertical) | rough bits |', '|' + '---|' * 9]
            for c, name in enumerate(ELL_CLASSES):
                s = (qk == c) & (mk == c)
                if s.sum() < 10:
                    continue
                rat = sq[s] / np.maximum(sm[s], 1e-3)
                u1q, u1m = Uq[s][:, :, 0], Um[s][:, :, 0]
                ang = np.degrees(np.arccos(np.clip(np.abs((u1q * u1m).sum(1)), 0, 1)))
                tq = np.degrees(np.arccos(np.clip(np.abs(u1q[:, 2]), 0, 1)))
                tm = np.degrees(np.arccos(np.clip(np.abs(u1m[:, 2]), 0, 1)))
                hz = (tq >= 45) & (tm >= 45)
                dphi = np.abs(np.degrees(np.arctan2(u1q[hz, 1], u1q[hz, 0]) - np.arctan2(u1m[hz, 1], u1m[hz, 0])))
                dphi = np.minimum(dphi % 180, 180 - dphi % 180)
                # rough bits: population spread (p5-p95 of the map value) over twice the p90 disagreement
                bits = 0.0
                for i in range(3):
                    lm_ = np.log(np.maximum(sm[s, i], 1e-3))
                    W, E = np.percentile(lm_, 95) - np.percentile(lm_, 5), np.percentile(np.abs(np.log(rat[:, i])), 90)
                    bits += np.log2(max(W / (2 * E), 1.0))
                if name != 'compact':
                    W, E = np.percentile(tm, 95) - np.percentile(tm, 5), np.percentile(np.abs(tq - tm), 90)
                    bits += np.log2(max(W / (2 * E), 1.0))
                    if hz.sum() >= 10:
                        bits += np.log2(max(180 / (2 * np.percentile(dphi, 90)), 1.0))
                L.append(f'| {name} | {int(s.sum())} | ' + ' | '.join(
                    f'{np.median(rat[:, i]):.2f} ({np.percentile(rat[:, i], 10):.2f}-{np.percentile(rat[:, i], 90):.2f})'
                    for i in range(3)) + f' | {np.median(ang):.1f} | {np.median(np.abs(tq - tm)):.1f} | '
                    f"{np.median(dphi) if hz.sum() else float('nan'):.1f} ({int(hz.sum())}) | {bits:.1f} |")
            L.append('')
    pd.DataFrame(fit_rows).to_csv(OUT / 'ell' / f'{split}_alpha.csv', index=False)
    txt = '\n'.join(L)
    (OUT / f'ell_{split}.md').write_text(txt)
    print(txt)


# ---- timing -------------------------------------------------------------------------------------------------------
def cmd_timing(a):
    d = items()
    q = d[(d['role'] == 'query') & (d['split'] == 'tune')]
    q = q.iloc[np.linspace(0, len(q) - 1, a.n).astype(int)]
    rows = []
    for r in q.to_dict('records'):
        for cloud in ('scan', 'sub'):
            p, R = load_cloud(r, cloud)
            for det in a.dets.split(','):
                if is_gpu(det):
                    import torch
                    run_detector(det, p, R)                 # warm-up (kernels, allocations)
                    torch.cuda.synchronize()
                out = run_detector(det, p, R)
                if is_gpu(det):
                    torch.cuda.synchronize()
                    out['t'] = None
                    t0 = time.perf_counter()
                    run_detector(det, p, R)
                    torch.cuda.synchronize()
                    out['t'] = time.perf_counter() - t0
                rows.append(dict(uid=r['uid'], cloud=cloud, det=det, n_points=len(p), t=out['t'], n=len(out['xyz'])))
    t = pd.DataFrame(rows)
    f = OUT / f'timing_{a.tag}.csv'
    t.to_csv(f, index=False)
    s = t.groupby(['det', 'cloud'])['t'].describe(percentiles=[0.5, 0.9])
    txt = (f'{len(q)} queries, one process, OMP_NUM_THREADS={os.environ.get("OMP_NUM_THREADS")}, '
           f'load average {os.getloadavg()[0]:.1f}\n' + s.to_string())
    (OUT / f'timing_{a.tag}.txt').write_text(txt)
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['items', 'chains', 'tls', 'vscans', 'extract', 'tlsmap', 'evaluate', 'timing',
                                    'summary', 'ellcheck', 'vmap', 'odo', 'views'])
    ap.add_argument('--spacing', type=float, default=3.0)
    ap.add_argument('--kind', default='scan', choices=['scan', 'sub'])
    ap.add_argument('--site', choices=[CC, KC, OQ])
    ap.add_argument('--dets', default='objects,corners16,topview')
    ap.add_argument('--clouds', default='scan,sub')
    ap.add_argument('--split', default='tune', choices=['tune', 'val', 'all'])
    ap.add_argument('--variant', default='tiles', choices=['tiles', 'vscan'])
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--n', type=int, default=40)
    ap.add_argument('--tag', default='cpu')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--maps', default='tls,vscan,mobile')
    ap.add_argument('--role', default='', help="extract: 'query' = queries only (tuning variants)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == 'summary':
        summarise(a.split)
        return
    {'items': cmd_items, 'chains': cmd_chains, 'tls': cmd_tls, 'vscans': cmd_vscans, 'extract': cmd_extract,
     'tlsmap': cmd_tlsmap, 'evaluate': cmd_evaluate, 'timing': cmd_timing, 'ellcheck': cmd_ellcheck,
     'vmap': cmd_vmap, 'odo': cmd_odo, 'views': cmd_views}[a.cmd](a)


if __name__ == '__main__':
    main()
