"""Run time of the front-end and the engine (docs/runtime_cuda.md, 2026-12-03).

Clouds: Oxford Spires tuning queries (single scans and 1 s submaps, as tls_bench.py) and KITTI odometry scans
(sequence 07, frames spread over the sequence; the end-to-end check uses the stored runs of 07 and 09). No validation sequence, no locked site.

  profile --cloud scan|sub|kitti [--limit 200]      processor stages, existing GPU extractor, submap build
  engine  --cloud scan|sub|kitti [--limit 200]      engine stages (CUDA events) and its PyTorch calls
  compare --cloud scan|sub|kitti [--limit 200]      GPU front-end against the processor detectors (same cloud)
  extract --cloud sub|scan                          GPU landmarks of all tuning queries into runtime/lm/<det>/
  timing  --cloud scan|sub|kitti [--limit 200]      final timing: GPU front-end per stage + engine, median / p90
  check                                             end-to-end on the tuning set with the GPU landmarks

Processor stages run with one thread (OMP_NUM_THREADS=1, OpenCV one thread), as the reference timing of
docs/spires_candidates.md section 6.1. GPU jobs run under scripts/tools/gpu_lock.sh (exclusive for reported times).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tls_bench as B  # noqa: E402
import tls_e2e as E  # noqa: E402

OUT = B.OUT / 'runtime'
KITTI = Path(os.environ.get('KITTI_ROOT', '/media/leonard/T9/ellipse-recog/datasets/kitti_odometry/dataset'))
KITTI_SEQ = '07'
OBJ = dict(B.OBJECTS_FROZEN)     # the hand-held / car values of the objects (KITTI: kernels_gs.toml, the same values)
TOPVIEW = dict(B.VARIANTS['topview@r03'])


def spires_rows(limit: int) -> list[dict]:
    Q = E.queries('tune')
    Q = Q.iloc[np.linspace(0, len(Q) - 1, limit).astype(int)]
    return Q.to_dict('records')


def kitti_frames(limit: int) -> np.ndarray:
    n = len(list((KITTI / 'sequences' / KITTI_SEQ / 'velodyne').glob('*.bin')))
    return np.linspace(0, n - 1, limit).astype(int)        # spread over the whole sequence


def kitti_scan(i: int) -> np.ndarray:
    return np.fromfile(KITTI / 'sequences' / KITTI_SEQ / 'velodyne' / f'{i:06d}.bin', np.float32).reshape(-1, 4)[:, :3]


def spires_input(row: dict, cloud: str):
    """Raw input of one query: the de-skewed float32 scans of the window, their poses T_{k <- j} (odometry chain,
    stored), the levelling rotation (IMU gravity)."""
    z = np.load(B.OUT / 'chain' / f"{row['uid']}.npz")
    s = B.seq(row['sequence'])
    if cloud == 'scan':
        return [s.points(int(row['scan']))], np.eye(4)[None], B.level_rotation(z['up'])
    return [s.points(int(j)) for j in z['idx']], np.asarray(z['T']), B.level_rotation(z['up'])


def host_join(scans, T) -> np.ndarray:
    """The cloud of tls_bench.load_cloud (float64, frame of the query scan)."""
    if len(scans) == 1 and np.array_equal(T[0], np.eye(4)):
        return scans[0].astype(np.float64)
    return np.concatenate([s.astype(np.float64) @ t[:3, :3].T + t[:3, 3] for s, t in zip(scans, T)])


# ---- processor stages (copies of the detector code with timers; the outputs are checked against the detectors) ----
def objects_host(p_lev: np.ndarray, P: dict, t: dict) -> np.ndarray:
    """Objects.extract of a levelled cloud, stage by stage (tls_bench._objects: float32 frame, then float64)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    from ellipse_recog.landmarks.lidar_corners import voxel_downsample
    from ellipse_recog.landmarks.objects import cluster_statistics, height_above_ground
    c = time.perf_counter

    def mark(name, t0):
        t[name] = t.get(name, 0.0) + c() - t0
        return c()
    t0 = c()
    p = p_lev.astype(np.float32).astype(np.float64)
    r = np.linalg.norm(p[:, :2], axis=1)
    p = p[(r > P.get('min_range', 2.5)) & (r < P['max_range'])]
    t0 = mark('obj_range', t0)
    h = height_above_ground(p)
    t0 = mark('obj_ground', t0)
    keep = (h > P['min_height']) & (h < P['max_height'])
    p = p[keep]
    t0 = mark('obj_height_filter', t0)
    if len(p) < P['min_points']:
        return np.zeros((0, 3), np.float32)
    v = voxel_downsample(p, P['voxel'])
    t0 = mark('obj_voxel', t0)
    rr = np.linalg.norm(v[:, :2], axis=1)
    pairs = cKDTree(v).query_pairs(0.9, output_type='ndarray')
    t0 = mark('obj_kdtree_pairs', t0)
    if len(pairs):
        d = np.linalg.norm(v[pairs[:, 0]] - v[pairs[:, 1]], axis=1)
        lim = np.clip(0.3 + 0.012 * 0.5 * (rr[pairs[:, 0]] + rr[pairs[:, 1]]), 0.3, 0.9)
        pairs = pairs[d <= lim]
        g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(v), len(v)))
        lab = connected_components(g, directed=False)[1]
    else:
        lab = np.arange(len(v))
    t0 = mark('obj_components', t0)
    xyz = cluster_statistics(v, lab, P)[0]
    mark('obj_statistics', t0)
    return np.asarray(xyz, np.float32).reshape(-1, 3)


def topview_host(p_lev: np.ndarray, P: dict, t: dict) -> np.ndarray:
    """TopviewCorners.run, stage by stage."""
    import cv2
    from ellipse_recog.landmarks.topview_corners import ground_at, ground_grid, ideal_corner, radius_nms
    c = time.perf_counter

    def mark(name, t0):
        t[name] = t.get(name, 0.0) + c() - t0
        return c()
    t0 = c()
    p = np.asarray(p_lev, np.float64)
    r = np.hypot(p[:, 0], p[:, 1])
    sel = r >= P['min_range']
    if P['max_range']:
        sel &= r <= P['max_range']
    p = p[sel]
    t0 = mark('tv_range', t0)
    g, go = ground_grid(p, P['ground_cell'])
    t0 = mark('tv_ground_grid', t0)
    h = p[:, 2] - ground_at(g, go, P['ground_cell'], p[:, :2])
    t0 = mark('tv_height', t0)
    px = P['pixel']
    o = np.floor(p[:, :2].min(0) / px) * px - 4 * px
    shape = tuple((np.ceil((p[:, :2].max(0) - o) / px) + 4).astype(int))
    ref = ideal_corner(px, P['blur'], P['block'], P['k'])
    xs = []
    for b, (lo, hi) in enumerate(P['bands']):
        q = p[(h >= lo) & (h < hi)]
        if len(q) < 3:
            continue
        ij = np.floor((q[:, :2] - o) / px).astype(np.int64)
        img = np.zeros(shape, np.float32)
        img[ij[:, 0], ij[:, 1]] = 1.0
        t0 = mark('tv_image', t0)
        if P['blur'] > 0:
            img = cv2.GaussianBlur(img, (0, 0), P['blur'] / px)
        t0 = mark('tv_blur', t0)
        R = cv2.cornerHarris(img, int(P['block']), 3, P['k']) / ref
        t0 = mark('tv_harris', t0)
        peak = (R >= cv2.dilate(R, np.ones((3, 3), np.uint8))) & (R >= P['min_response'])
        peak[:3], peak[-3:], peak[:, :3], peak[:, -3:] = False, False, False, False
        i, j = np.nonzero(peak)
        t0 = mark('tv_peaks', t0)
        if not len(i):
            continue
        xy = o + (np.c_[i, j] + 0.5) * px
        sc = R[i, j]
        gz = ground_at(g, go, P['ground_cell'], xy)
        ok = np.isfinite(gz)
        if P['max_range']:
            ok &= np.hypot(xy[:, 0], xy[:, 1]) <= P['max_range']
        xy, sc, gz = xy[ok], sc[ok], gz[ok]
        keep = radius_nms(xy, sc, P['nms']) if len(xy) else np.zeros(0, np.int64)
        xs.append(np.c_[xy[keep], gz[keep] + (lo + hi) / 2])
        t0 = mark('tv_nms', t0)
    return np.concatenate(xs) if xs else np.zeros((0, 3))


# ---- commands -------------------------------------------------------------------------------------------------------
def inputs(cloud: str, limit: int):
    """(name, scans, T, R) per query; KITTI: the scan as recorded (no levelling: the car LiDAR is upright)."""
    if cloud == 'kitti':
        for i in kitti_frames(limit):
            yield f'kitti{KITTI_SEQ}_{i}', [kitti_scan(int(i))], np.eye(4)[None], None
    else:
        for r in spires_rows(limit):
            s, T, R = spires_input(r, cloud)
            yield r['uid'], s, T, R


def cmd_profile(a):
    import cv2
    cv2.setNumThreads(1)
    from ellipse_recog.landmarks.objects import Objects
    from ellipse_recog.landmarks.topview_corners import TopviewCorners
    rows = []
    load0 = os.getloadavg()
    ex_obj, ex_tv = Objects(**OBJ), TopviewCorners(**TOPVIEW)
    gpu = None
    if a.gpu:
        from ellipse_recog.landmarks.objects_gpu import ObjectsGPU, Stages
        gpu = ObjectsGPU(**OBJ)
    for k, (name, scans, T, R) in enumerate(inputs(a.cloud, a.limit)):
        t = {}
        c = time.perf_counter
        t0 = c()
        p = host_join(scans, T)
        t['join'] = c() - t0
        t0 = c()
        lev = p @ R.T if R is not None else p
        t['level'] = c() - t0
        n_pts = len(p)
        if a.cloud == 'sub' and a.gicp:                       # the window registration of the submap build
            from ellipse_recog.spires_submap import chain
            r = spires_rows(a.limit)[k]
            s = B.seq(r['sequence'])
            t0 = c()
            chain(s, int(r['scan']), B.SUB_SPAN_S, threads=a.gicp)
            t['gicp_window'] = c() - t0
        xo = objects_host(lev, ex_obj.params, t)
        if a.check:
            from ellipse_recog.api import Frame
            fr = Frame('x', lev.astype(np.float32), np.zeros(n_pts, np.float32), np.zeros(n_pts, np.uint8),
                       np.zeros((0, 0, 3), np.uint8), np.eye(3), np.eye(4))
            assert np.array_equal(ex_obj.extract(fr).xyz, xo), name
        if R is not None or a.cloud == 'kitti':
            xt = topview_host(lev, ex_tv.params, t)
            if a.check:
                assert np.array_equal(ex_tv.run(lev)[0], xt), name
        if gpu is not None:
            from ellipse_recog.api import Frame
            fr = Frame('x', lev.astype(np.float32), np.zeros(n_pts, np.float32), np.zeros(n_pts, np.uint8),
                       np.zeros((0, 0, 3), np.uint8), np.eye(3), np.eye(4))
            gpu.run(fr, Stages(False))
            st = Stages(True)
            t0 = c()
            lm, _ = gpu.run(fr, st)
            t['gpu_obj_total_sync'] = c() - t0
            for kk, v in st.times.items():
                t[f'gpu_obj_{kk}'] = v
            t0 = c()
            lm2, _ = gpu.run(fr, Stages(False))
            t['gpu_obj_total'] = c() - t0
            t['gpu_obj_equal'] = float(len(lm2) == len(xo) and np.array_equal(lm2.xyz, xo))
        rows.append(dict(name=name, n_points=n_pts, n_obj=len(xo), **t))
        if k % 20 == 0:
            print(f'{k} {name} {n_pts} points', flush=True)
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f'{a.cloud}{a.tag}'
    d.to_csv(OUT / f'profile_{tag}.csv', index=False)
    load1 = os.getloadavg()
    lines = [f'profile {tag}: {len(d)} clouds; load average {load0[0]:.1f} -> {load1[0]:.1f}', '',
             '| stage | ms median | ms p90 |', '|---|---|---|']
    for col in d.columns:
        if col in ('name',):
            continue
        lines.append(f'| {col} | {_ms(d[col].median(), col)} | {_ms(d[col].quantile(.9), col)} |')
    for pre in ('obj_', 'tv_'):
        cols = [c_ for c_ in d.columns if c_.startswith(pre)]
        if cols:
            s = d[cols].sum(1)
            lines.append(f'| {pre}sum | {1e3 * s.median():.2f} | {1e3 * s.quantile(.9):.2f} |')
    text = '\n'.join(lines)
    (OUT / f'profile_{tag}.md').write_text(text + '\n')
    print(text)


def frontend(cloud: str):
    """The CuPy front-end with the detector values of the bench (objects and top-view corners)."""
    from ellipse_recog.landmarks.frontend_cuda import FrontendCuda
    return FrontendCuda(objects=OBJ, topview=TOPVIEW)


def cmd_compare(a):
    """GPU front-end against the processor detectors on the same clouds: counts, positions, other outputs."""
    import cv2
    cv2.setNumThreads(1)
    from ellipse_recog.api import Frame
    from ellipse_recog.landmarks.base import normalise
    from ellipse_recog.landmarks.objects import Objects
    from ellipse_recog.landmarks.topview_corners import TopviewCorners
    ex_obj, ex_tv = Objects(**OBJ), TopviewCorners(**TOPVIEW)
    fe = frontend(a.cloud)
    rows = []
    for k, (name, scans, T, R) in enumerate(inputs(a.cloud, a.limit)):
        p = host_join(scans, T)
        lev = p @ R.T if R is not None else p
        n = len(p)
        fr = Frame('x', lev.astype(np.float32), np.zeros(n, np.float32), np.zeros(n, np.uint8),
                   np.zeros((0, 0, 3), np.uint8), np.eye(3), np.eye(4))
        lo = ex_obj.extract(fr)
        xt, st, kt = ex_tv.run(lev)
        g = fe.run(scans, T, R)
        xo, so, zo, go = g['objects']
        xg, sg, kg = g['topview']
        same_n = len(xo) == len(lo)
        row = dict(name=name, n_points=n, obj_cpu=len(lo), obj_gpu=len(xo),
                   obj_pos_equal=bool(same_n and np.array_equal(xo, lo.xyz)),
                   obj_sal_equal=bool(same_n and np.array_equal(so, lo.saliency)),
                   obj_size_max=float(np.abs(zo - lo.size).max()) if same_n and len(zo) else 0.0,
                   obj_geom_max=float(np.abs(normalise(go).astype(np.float32) - lo.features['geom']).max())
                   if same_n and len(go) else 0.0,
                   tv_cpu=len(xt), tv_gpu=len(xg), tv_pos_equal=bool(len(xt) == len(xg) and np.array_equal(xt, xg)),
                   tv_score_equal=bool(len(st) == len(sg) and np.array_equal(st, sg)),
                   tv_band_equal=bool(len(kt) == len(kg) and np.array_equal(kt, kg)))
        rows.append(row)
        if not (row['obj_pos_equal'] and row['tv_pos_equal']):
            print('DIFFERENT', row, flush=True)
        if k % 50 == 0:
            print(k, name, flush=True)
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / f'compare_{a.cloud}{a.tag}.csv', index=False)
    print(f'{a.cloud}: {len(d)} clouds; objects {d.obj_cpu.sum()} processor / {d.obj_gpu.sum()} GPU, positions equal in '
          f'{d.obj_pos_equal.sum()}, saliency equal in {d.obj_sal_equal.sum()}, size max diff {d.obj_size_max.max():.2e}, '
          f'geom max diff {d.obj_geom_max.max():.2e}; top-view {d.tv_cpu.sum()} processor / {d.tv_gpu.sum()} GPU, '
          f'positions equal in {d.tv_pos_equal.sum()}, scores equal in {d.tv_score_equal.sum()}, '
          f'bands equal in {d.tv_band_equal.sum()}', flush=True)


# ---- engine and timing ------------------------------------------------------------------------------------------------
KITTI_RUNS = (('07', '07', 'own'), ('07', '09', 'control'), ('09', '09', 'own'))      # (query sequence, map, run)
KITTI_OUT = Path(os.environ.get('MAIN_CHECKOUT', '/home/leonard/git/ellipse-recog')) / 'data' / 'work' / 'demos' / \
    'kitti_baselines'


def spires_method(spec: str, site: str, variant: str, groups: int):
    """ours_gpu_tri_comb of configs/spires/e2e.toml with the map of cand_cover.py (list length ``groups``)."""
    import tomllib
    import cand_cover as C
    from ellipse_recog.api import make_method
    C.register(spec)
    cfg = tomllib.loads(E.CONFIG.read_text())['methods'][C.METHOD['tri']]
    patch = {} if groups == 8 else {'engine': {'groups': groups}}
    p = E._deep_merge(cfg, patch)
    m = make_method(p.pop('method'), p)
    m.name = C.METHOD['tri']
    m.load_map(C.build_map(spec, site, variant))
    return m


def kitti_method(map_seq: str):
    import tomllib
    from ellipse_recog.api import make_method
    cfg = Path(__file__).resolve().parents[2] / 'configs' / 'boreas' / 'kernels_gs.toml'
    p = dict(tomllib.loads(cfg.read_text())['methods']['ours_gpu_tri_comb'])
    m = make_method(p.pop('method'), p)
    m.load_map(KITTI_OUT / 'maps' / 'ours' / map_seq / 'map')
    return m


def query_landmarks(out: dict, spec: str):
    """Engine input of one query from the GPU front-end output (levelled frame; tags as cand_cover.to_landmarks)."""
    from ellipse_recog.landmarks.base import Landmarks
    xo, so, zo, go = out['objects']
    if spec == 'objects':
        return Landmarks(xo, so, zo, {}, 'objects')
    xt, st, _ = out['topview']
    x = np.concatenate([xo.astype(np.float64), xt]).astype(np.float32)
    return Landmarks(x, np.r_[so, np.abs(st)].astype(np.float32), np.r_[zo, np.zeros(len(xt))].astype(np.float32), {},
                     spec, 0.0, np.r_[np.zeros(len(xo)), np.ones(len(xt))].astype(np.int8))


def timing_items(cloud: str, limit: int):
    """(site or map, name, scans, T, R, row) per query: Spires tuning queries spread over the set (site order kept),
    KITTI: the stored queries of 07 and 09 (own and control maps)."""
    if cloud == 'kitti':
        for qs, ms, kind in KITTI_RUNS:
            for ln in (KITTI_OUT / 'runs' / 'ours' / f'{qs}_{kind}.jsonl').read_text().splitlines():
                r = json.loads(ln)
                i = int(r['frame'])
                p = np.fromfile(KITTI / 'sequences' / qs / 'velodyne' / f'{i:06d}.bin', np.float32).reshape(-1, 4)[:, :3]
                yield ms, f'kitti{qs}_{i}', [np.ascontiguousarray(p)], np.eye(4)[None], None, r
    else:
        for r in sorted(spires_rows(limit), key=lambda r: r['site']):
            s, T, R = spires_input(r, cloud)
            yield r['site'], r['uid'], s, T, R, r


def cmd_timing(a):
    """Front-end (GPU, CuPy) + engine per query, back to back in one process: one warm-up and ``--reps`` timed runs per
    query, median per query; stage times from CUDA events in an extra run. Load average before and after."""
    import cupy as cp
    from ellipse_recog.api import Frame
    from ellipse_recog.landmarks.frontend_cuda import FrontendCuda
    spec = a.spec
    fe = FrontendCuda(objects=OBJ, topview=None if spec == 'objects' else TOPVIEW)
    variant = 'v5scan' if a.cloud == 'scan' else 'v5sub'
    load0 = os.getloadavg()
    rows, m, cur = [], None, None
    for site, name, scans, T, R, row in timing_items(a.cloud, a.limit):
        if site != cur:
            del m
            m = kitti_method(site) if a.cloud == 'kitti' else spires_method(spec, site, variant, a.groups)
            provider = {}
            m.extract = lambda frame: provider[frame.uid]
            cur = site
        fr = Frame(name, np.zeros((0, 3), np.float32), np.zeros(0, np.float32), np.zeros(0, np.uint8),
                   np.zeros((1, 1, 3), np.uint8), np.eye(3), np.eye(4))
        tf, te, tw = [], [], []
        for rep in range(a.reps + 1):
            t0 = time.perf_counter()
            out = fe.run(scans, T, R)
            t1 = time.perf_counter()
            provider[name] = query_landmarks(out, spec)
            est = m.localize(fr, None)
            t2 = time.perf_counter()
            if rep:
                tf.append(t1 - t0)
                te.append(est.timing['backend_s'])
                tw.append(t2 - t0)
        st = fe.run(scans, T, R, timed=True)['times']
        res = dict(site=site, name=name, n_points=out['n_points'], n_lm=len(provider[name]),
                   frontend=float(np.median(tf)), engine=float(np.median(te)), total=float(np.median(tw)),
                   answered=est.T_map_lidar is not None, est=None if est.T_map_lidar is None else
                   np.asarray(est.T_map_lidar).ravel().tolist(), **{f'st_{k}': v for k, v in st.items()},
                   **{f'eng_{k}': v for k, v in est.timing.items() if k.endswith('_s') and k not in ('backend_s',)})
        if a.cloud == 'kitti':
            res['stored_est'] = row['est']
        rows.append(res)
        if len(rows) % 25 == 0:
            print(len(rows), name, f"fe {1e3 * res['frontend']:.2f} engine {1e3 * res['engine']:.2f}", flush=True)
    del m
    cp.get_default_memory_pool().free_all_blocks()
    load1 = os.getloadavg()
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f'{a.cloud}_{spec}_g{a.groups}{a.tag}'
    d.to_json(OUT / f'timing_{tag}.jsonl', orient='records', lines=True)
    lines = [f'timing {tag}: {len(d)} queries; load average (1 min) {load0[0]:.1f} before, {load1[0]:.1f} after; '
             f'{os.cpu_count()} logical processors; median of {a.reps} runs per query', '',
             '| quantity | ms median | ms p90 |', '|---|---|---|']
    for col in d.columns:
        if col in ('frontend', 'engine', 'total') or col.startswith('st_') or col.startswith('eng_'):
            lines.append(f'| {col} | {1e3 * d[col].median():.2f} | {1e3 * d[col].quantile(.9):.2f} |')
    lines.append(f'| points | {d.n_points.median():,.0f} | {d.n_points.quantile(.9):,.0f} |')
    lines.append(f'| landmarks | {d.n_lm.median():.0f} | {d.n_lm.quantile(.9):.0f} |')
    if a.cloud == 'kitti':
        same = [(x is None and y is None) or (x is not None and y is not None and np.allclose(x, y, rtol=0, atol=1e-9))
                for x, y in zip(d['est'], d['stored_est'])]
        lines.append(f'\nanswers equal to the stored processor run (pose within 1e-9): {sum(same)} of {len(d)}; '
                     f'answered {int(d.answered.sum())}')
    text = '\n'.join(lines)
    (OUT / f'timing_{tag}.md').write_text(text + '\n')
    print(text)


def cmd_engine(a):
    """Where the engine time goes (``--limit`` queries, stored processor landmarks; KITTI: GPU landmarks of the
    stored queries): wall time per query, GPU kernel time (ours / PyTorch's), copies, PyTorch operator calls and
    kernel launches (torch.profiler with CUDA activity; the profiler adds host time, so the wall time comes from a
    run without it)."""
    import torch
    from torch.profiler import ProfilerActivity, profile
    import cand_cover as C
    from ellipse_recog.api import Frame
    from ellipse_recog.landmarks.frontend_cuda import FrontendCuda
    spec = a.spec
    variant = 'v5scan' if a.cloud == 'scan' else 'v5sub'
    fe = FrontendCuda(objects=OBJ) if a.cloud == 'kitti' else None
    items = []
    if a.cloud == 'kitti':
        for site, name, scans, T, R, _ in timing_items('kitti', 0):
            items.append((site, name, query_landmarks(fe.run(scans, T, R), 'objects')))
    else:
        C.register(spec)
        for r in sorted(spires_rows(a.limit), key=lambda r: r['site']):
            Rl = B.level_rotation(np.load(B.OUT / 'chain' / f"{r['uid']}.npz")['up'])
            x, s_, sz, tg = C.lm_raw(spec, 'scan' if a.cloud == 'scan' else 'sub', r['uid'])
            items.append((r['site'], r['uid'], C.to_landmarks(spec, x @ Rl.T, s_, sz, tg)))
    rows, m, cur, prof = [], None, None, []
    for site, name, lm in items:
        if site != cur:
            del m
            m = kitti_method(site) if a.cloud == 'kitti' else spires_method(spec, site, variant, a.groups)
            provider = {}
            m.extract = lambda frame: provider[frame.uid]
            cur = site
        provider[name] = lm
        fr = Frame(name, np.zeros((0, 3), np.float32), np.zeros(0, np.float32), np.zeros(0, np.uint8),
                   np.zeros((1, 1, 3), np.uint8), np.eye(3), np.eye(4))
        m.localize(fr, None)
        walls = []
        for _ in range(3):
            t0 = time.perf_counter()
            est = m.localize(fr, None)
            walls.append(time.perf_counter() - t0)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as pr:
            m.localize(fr, None)
            torch.cuda.synchronize()
        ev = pr.events()
        k_ours = k_torch = cp_t = 0.0
        n_aten = n_launch = n_sync = n_copy = n_kern = 0
        for e in ev:
            dev = getattr(e, 'device_type', None)
            name_ = e.name
            if str(dev).endswith('CUDA'):
                dt = e.device_time_total if hasattr(e, 'device_time_total') else e.cuda_time_total
                if 'memcpy' in name_.lower() or 'memset' in name_.lower():
                    cp_t += dt
                    n_copy += 1
                else:
                    n_kern += 1
                    if '::' in name_ or name_.startswith('void '):      # PyTorch / CUB kernels (C++ names)
                        k_torch += dt
                    else:                                             # our extern "C" kernels
                        k_ours += dt
            else:
                if name_.startswith('aten::') and e.cpu_parent is None:
                    n_aten += 1
                if name_ in ('cudaLaunchKernel', 'cuLaunchKernel', 'cudaLaunchKernelExC', 'cuLaunchKernelEx'):
                    n_launch += 1
                if 'Synchronize' in name_:
                    n_sync += 1
        rows.append(dict(name=name, n=len(lm), wall=float(np.median(walls)), backend=est.timing['backend_s'],
                         k_ours=k_ours / 1e6, k_torch=k_torch / 1e6, copies=cp_t / 1e6, n_aten=n_aten,
                         n_launch=n_launch, n_kernels=n_kern, n_copies=n_copy, n_sync=n_sync))
        if len(rows) == 1:
            prof.append(pr.key_averages().table(sort_by='self_cpu_time_total', row_limit=25))
    d = pd.DataFrame(rows)
    tag = f'{a.cloud}_{spec}_g{a.groups}{a.tag}'
    d.to_csv(OUT / f'engine_{tag}.csv', index=False)
    lines = [f'engine {tag}: {len(d)} queries; load average {os.getloadavg()[0]:.1f}', '',
             '| quantity | median | p90 |', '|---|---|---|']
    for c_ in ('wall', 'backend', 'k_ours', 'k_torch', 'copies'):
        lines.append(f'| {c_} ms | {1e3 * d[c_].median():.3f} | {1e3 * d[c_].quantile(.9):.3f} |')
    for c_ in ('n', 'n_aten', 'n_launch', 'n_kernels', 'n_copies', 'n_sync'):
        lines.append(f'| {c_} | {d[c_].median():.0f} | {d[c_].quantile(.9):.0f} |')
    text = '\n'.join(lines)
    (OUT / f'engine_{tag}.md').write_text(text + '\n\n' + prof[0] + '\n')
    print(text)
    print(prof[0])


# ---- end-to-end check with the GPU landmarks ----------------------------------------------------------------------------
GPU_DETS = ('objects', 'topview@r03')


def gpu_lm_path(det: str, cloud: str, uid: str) -> Path:
    return OUT / 'lm' / det / cloud / f'{uid}.npz'


def cmd_extract(a):
    """GPU landmarks of all tuning queries in the format of tls_bench.run_detector (cloud frame: levelled @ R), and
    the comparison with the stored processor caches (arrays equal)."""
    from ellipse_recog.landmarks.frontend_cuda import FrontendCuda
    fe = FrontendCuda(objects=OBJ, topview=TOPVIEW)
    rows = E.queries('tune').to_dict('records')
    stats = {d: dict(clouds=0, equal=0, n_cpu=0, n_gpu=0, diff=[]) for d in GPU_DETS}
    for k, r in enumerate(rows):
        scans, T, R = spires_input(r, a.cloud)
        out = fe.run(scans, T, R)
        xo, so, zo, _ = out['objects']
        xt, st, kt = out['topview']
        res = {'objects': dict(xyz=xo.astype(np.float64) @ R, size=zo, kind=np.zeros(len(xo), np.int64), score=so),
               'topview@r03': dict(xyz=np.asarray(xt, np.float64).reshape(-1, 3) @ R, size=np.zeros(len(xt), np.float32),
                                   kind=np.asarray(kt, np.int64), score=np.asarray(st, np.float32))}
        for det, o in res.items():
            o = dict(o, n_points=out['n_points'])
            B._save(gpu_lm_path(det, a.cloud, r['uid']), o)
            ref = B.load_lm(det, a.cloud, r['uid'])
            s = stats[det]
            s['clouds'] += 1
            s['n_gpu'] += len(o['xyz'])
            if ref is None:
                continue
            s['n_cpu'] += len(ref['xyz'])
            eq = all(np.array_equal(np.asarray(o[f]), np.asarray(ref[f]).astype(np.asarray(o[f]).dtype))
                     for f in ('xyz', 'kind', 'score')) and len(o['xyz']) == len(ref['xyz'])
            s['equal'] += eq
            if not eq:
                s['diff'].append(r['uid'])
                print('DIFFERENT', det, r['uid'], len(o['xyz']), len(ref['xyz']), flush=True)
        if k % 100 == 0:
            print(k, r['uid'], flush=True)
    for det, s in stats.items():
        print(f"{det} {a.cloud}: {s['clouds']} clouds, cached arrays equal (xyz, kind, score) in {s['equal']}; landmarks "
              f"{s['n_cpu']} processor / {s['n_gpu']} GPU; different: {s['diff'][:20]}", flush=True)
    (OUT / f'extract_{a.cloud}.json').write_text(json.dumps(stats, indent=1))


def cmd_check(a):
    """cand_cover.py run with the GPU landmark caches in place of the processor caches (tag _cuda); compare with the
    reference result file row by row."""
    import cand_cover as C
    orig = B._lm_path

    def path(det, cloud, uid):
        return gpu_lm_path(det, cloud, uid) if det in GPU_DETS else orig(det, cloud, uid)
    B._lm_path = path
    ns = argparse.Namespace(spec=a.spec, variant='v5scan' if a.cloud == 'scan' else 'v5sub', method='tri',
                            groups=a.groups, patch='', tag='_cuda', limit=0, force=True, grow='')
    if not a.compare_only:
        C.cmd_run(ns)
    stem = f'{a.spec}_{ns.variant}_tri_g{a.groups}'
    new = pd.read_json(C.CAND / 'runs' / f'{stem}_cuda.jsonl', lines=True)
    ref = pd.read_json(C.CAND / 'runs' / f'{stem}.jsonl', lines=True)
    m = new.merge(ref, on='uid', suffixes=('', '_ref'))
    cols = [c for c in ('n', 'answered', 'te', 're', 'rank', 'groups', 'g_t', 'g_yaw', 'g_count')
            if c in new.columns and c in ref.columns]                  # older result files lack the group columns
    same = {c: int(sum(_same(x, y) for x, y in zip(m[c], m[f'{c}_ref']))) for c in cols}
    cov = {k: (float((new['rank'].fillna(999) <= k).mean() * 100), float((ref['rank'].fillna(999) <= k).mean() * 100))
           for k in (1, 5)}
    text = (f'{stem}: {len(m)} queries in both; rows equal per column: {same}; coverage@1 / @5 GPU {cov[1][0]:.1f} / '
            f'{cov[5][0]:.1f}, reference {cov[1][1]:.1f} / {cov[5][1]:.1f}; found (GPU) {C.found(new)}, '
            f'reference {C.found(ref)}')
    (OUT / f'check_{stem}.txt').write_text(text + '\n')
    print(text)


def _same(x, y) -> bool:
    if isinstance(x, float) and isinstance(y, float) and np.isnan(x) and np.isnan(y):
        return True
    if x is None or y is None:
        return x is None and y is None
    return np.array_equal(np.asarray(x), np.asarray(y))


# ---- the whole chain from the clouds: GPU front-end in the method (live_frontend), engine, decision ------------------
VARIANT_SPEC = {'objects': ('objects', None), 'C': ('objects+topview@r03', None), 'D': ('objects+topview@r03', 64),
                # detector variants of docs/jetson_bevplace.md (maps built with the same variant)
                'Cg': ('objects+topviewg@r03', None), 'Cf': ('objects+topviewf@r03', None)}


def chain_method(spec: str, site: str, variant: str, groups: int, cap, lmrule: dict | None, kitti: bool,
                 member_cap: int = 0):
    """ours_gpu_tri_comb with the GPU front-end as the method's live front-end (and the option lmrule)."""
    import tomllib
    import cand_cover as C
    from ellipse_recog.api import make_method
    fe = dict(kind='frontend_cuda', objects=dict(OBJ), topview=None if spec == 'objects' else dict(TOPVIEW),
              topview_cap=cap)
    if 'topviewg@' in spec:
        fe['topview']['gpu_corners'] = True
    if 'topviewf@' in spec:
        fe['f32'] = True
    if kitti:
        cfgf = Path(__file__).resolve().parents[2] / 'configs' / 'boreas' / 'kernels_gs.toml'
        p = dict(tomllib.loads(cfgf.read_text())['methods']['ours_gpu_tri_comb'])
        wd = KITTI_OUT / 'maps' / 'ours' / site / 'map'
    else:
        C.register(spec)
        p = tomllib.loads(E.CONFIG.read_text())['methods'][C.METHOD['tri']]
        if groups != 8:
            p = E._deep_merge(p, {'engine': {'groups': groups}})
        wd = C.build_map(spec, site, variant)
    p = E._deep_merge(p, {'live_frontend': fe, **({'lmrule': lmrule} if lmrule else {}),
                          **({'member_cap': member_cap} if member_cap else {})})
    m = make_method(p.pop('method'), p)
    m.load_map(wd)
    return m


def cmd_chain(a):
    """Clouds to answers with the GPU front-end inside the method: found / near / wrong on the tuning queries (Spires)
    or the stored queries (KITTI), and the time per query: front-end, engine, decision (``--reps`` timed runs per
    query after one warm-up; 0: one run, no repeat). ``--variant D``: growing horizon (round 7: L_max 60 m, d 10 m;
    the landmarks of the earlier views come from the same front-end, computed once per view outside the clock)."""
    import cupy as cp
    from ellipse_recog.geometry import pose_errors
    from ellipse_recog.landmarks.base import Landmarks
    rows_c = None
    lmrule = None
    if a.lmrule:
        import tomllib
        rows_c = tomllib.loads((Path(__file__).resolve().parents[2] / 'configs' / 'spires' / 'lmrules.toml')
                               .read_text())['rows']
        lmrule = rows_c[a.lmrule]['lmrule']
    spec, cap = VARIANT_SPEC[a.variant]
    kitti = a.cloud == 'kitti'
    variant = 'v5scan' if a.cloud == 'scan' else 'v5sub'
    T = B.truth() if not kitti else None
    grow = a.variant == 'D'
    if grow:
        Q = E.queries('tune')
        V = B.views_items('tune')
        hz = E._horizon_grow(Q, V, 60.0, 10.0)
        odo = {s: B.odometry(s) for s in Q['sequence'].unique()}
        vrows = V.drop_duplicates('uid').set_index('uid')
        vcache = {}
    load0 = os.getloadavg()
    rows, m, cur = [], None, None
    items = timing_items(a.cloud, a.limit) if (a.limit or kitti) else \
        ((r['site'], r['uid'], *spires_input(r, a.cloud), r) for r in sorted(E.queries('tune').to_dict('records'),
                                                                              key=lambda r: r['site']))
    for site, name, scans, Tw, R, row in items:
        if site != cur:
            del m
            msite = site
            if a.map_shift and not kitti:              # control: the map of another tuning site (cyclic order)
                sites = sorted(E.queries('tune')['site'].unique())
                msite = sites[(sites.index(site) + a.map_shift) % len(sites)]
            m = chain_method(spec, msite, variant, a.groups, cap, lmrule, kitti, a.member_cap)
            cur = site
        tf, te, tl, tw = [], [], [], []
        for rep in range(a.reps + 1):
            t0 = time.perf_counter()
            if grow:
                lm = m.live.extract_scans(scans, Tw, R)
                t1 = time.perf_counter()
                parts, views = [lm], None
                Tq = odo[row['sequence']]['T'][int(row['scan'])]
                for vu, vs in hz[row['uid']][1]:
                    if vu not in vcache:                      # earlier view: detected when it was the newest
                        vr = dict(vrows.loc[vu])
                        vr['uid'] = vu
                        vs_, vT, vR = spires_input(vr, 'sub')
                        lv = m.live.extract_scans(vs_, vT, vR)
                        vcache[vu] = (lv.xyz.astype(np.float64) @ vR, lv)        # back to the view's scan frame
                    xv, lv = vcache[vu]
                    Tqv = np.linalg.inv(Tq) @ odo[row['sequence']]['T'][vs]
                    parts.append(Landmarks((((xv @ Tqv[:3, :3].T + Tqv[:3, 3]) @ R.T)).astype(np.float32), lv.saliency,
                                           lv.size, {}, lv.kind, 0.0, lv.tag))
                if len(parts) > 1:
                    ends = np.cumsum([len(p_) for p_ in parts])
                    views = [(int(e - len(p_)), int(e)) for p_, e in zip(parts, ends) if len(p_)]
                    lm = Landmarks(np.concatenate([p_.xyz for p_ in parts]), np.concatenate([p_.saliency for p_ in parts]),
                                   np.concatenate([p_.size for p_ in parts]), {}, lm.kind, 0.0,
                                   np.concatenate([p_.tag for p_ in parts]))
                m.query_views = views if views and len(views) > 1 else None
                m._frame_uid = name
                est = m._localize_vote(lm.xyz.astype(np.float64), lm, {'frontend_s': t1 - t0})
                m.query_views = None
            else:
                est = m.localize_scans(name, scans, Tw, R)
            t2 = time.perf_counter()
            if rep or not a.reps:
                tf.append(est.timing['frontend_s'])
                te.append(est.timing['backend_s'] - est.timing.get('lmrule_s', 0.0))
                tl.append(est.timing.get('lmrule_s', 0.0))
                tw.append(t2 - t0)
        res = dict(site=site, name=name, n_lm=int(est.debug.get('n', 0)), frontend=float(np.median(tf)),
                   engine=float(np.median(te)), decision=float(np.median(tl)), total=float(np.median(tw)),
                   answered=est.T_map_lidar is not None, repeated='repeated=' in est.debug.get('text', ''),
                   **{f'eng_{k}': v for k, v in est.timing.items() if k.endswith('_s')})
        if est.T_map_lidar is not None and not kitti:
            L4 = np.eye(4)
            L4[:3, :3] = R
            tr, rr = pose_errors(np.asarray(est.T_map_lidar) @ L4, T[name])
            res['lab'] = 'true' if tr <= 2 and rr <= 5 else 'wrong' if tr > 15 else 'near'
        if not kitti and not a.map_shift:              # ORACLE: rank of the first true group (cand_cover.true_rank)
            import cand_cover as CC
            res['rank'] = CC.true_rank(est.debug, T[name], R)[0]
        if kitti:
            res['est'] = None if est.T_map_lidar is None else np.asarray(est.T_map_lidar).ravel().tolist()
            res['stored_est'] = row['est']
        rows.append(res)
        if len(rows) % 100 == 0:
            print(len(rows), name, flush=True)
    del m
    cp.get_default_memory_pool().free_all_blocks()
    load1 = os.getloadavg()
    d = pd.DataFrame(rows)
    tag = f"chain_{a.cloud}_{a.variant}_g{a.groups}{'_' + a.lmrule if a.lmrule else ''}" \
          f"{f'_mc{a.member_cap}' if a.member_cap else ''}{f'_shift{a.map_shift}' if a.map_shift else ''}{a.tag}"
    d.to_json(OUT / f'{tag}.jsonl', orient='records', lines=True)
    lab = d['lab'].value_counts() if 'lab' in d else {}
    lines = [f'{tag}: {len(d)} queries; load average (1 min) {load0[0]:.1f} before, {load1[0]:.1f} after; median of '
             f'{max(a.reps, 1)} runs per query', '',
             f"found / near / wrong: {lab.get('true', 0)} / {lab.get('near', 0)} / {lab.get('wrong', 0)}; answered "
             f"{int(d.answered.sum())}; queries run twice by the back-end (member tables too small): "
             f"{int(d.repeated.sum())}" + (f"; coverage@1 {(d['rank'].fillna(999) <= 1).mean() * 100:.1f}%"
                                              if 'rank' in d else ''),
             '', '| quantity | ms median | ms p90 |', '|---|---|---|']
    for col in ('frontend', 'engine', 'decision', 'total'):
        lines.append(f'| {col} | {1e3 * d[col].median():.2f} | {1e3 * d[col].quantile(.9):.2f} |')
    lines.append(f'| landmarks | {d.n_lm.median():.0f} | {d.n_lm.quantile(.9):.0f} |')
    for col in [c_ for c_ in d.columns if c_.startswith('eng_')]:
        lines.append(f'| {col} (last run, CUDA events) | {1e3 * d[col].median():.2f} | {1e3 * d[col].quantile(.9):.2f} |')
    if kitti:
        same = [(x is None and y is None) or (x is not None and y is not None and np.allclose(x, y, rtol=0, atol=1e-9))
                for x, y in zip(d['est'], d['stored_est'])]
        lines.append(f'\nanswers equal to the stored processor run: {sum(same)} of {len(d)}')
    text = '\n'.join(lines)
    (OUT / f'{tag}.md').write_text(text + '\n')
    print(text)


def _ms(v, col):
    return f'{v:.0f}' if col.startswith('n_') or col.endswith('_equal') else f'{1e3 * v:.2f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['profile', 'engine', 'compare', 'extract', 'timing', 'check', 'chain'])
    ap.add_argument('--variant', default='objects', choices=list(VARIANT_SPEC))
    ap.add_argument('--member-cap', type=int, default=0, help='chain: option member_cap of ours_gpu (0: default)')
    ap.add_argument('--lmrule', default='', help='chain: a row of configs/spires/lmrules.toml (e.g. r3_C)')
    ap.add_argument('--cloud', default='sub', choices=['scan', 'sub', 'kitti'])
    ap.add_argument('--limit', type=int, default=200)
    ap.add_argument('--gpu', action='store_true', help='profile: also the existing GPU object extractor')
    ap.add_argument('--gicp', type=int, default=0, help='profile: time the window registration with this many threads')
    ap.add_argument('--check', action='store_true', help='profile: check the staged copies against the detectors')
    ap.add_argument('--tag', default='')
    ap.add_argument('--spec', default='objects', choices=['objects', 'objects+topview@r03'])
    ap.add_argument('--groups', type=int, default=8)
    ap.add_argument('--map-shift', type=int, default=0, help='chain: map of another tuning site (control)')
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--compare-only', action='store_true', help='check: only compare the stored result files')
    a = ap.parse_args()
    {'profile': cmd_profile, 'compare': cmd_compare, 'timing': cmd_timing, 'extract': cmd_extract,
     'check': cmd_check, 'engine': cmd_engine, 'chain': cmd_chain}[a.cmd](a)


if __name__ == '__main__':
    main()
