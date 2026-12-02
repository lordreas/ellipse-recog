"""Front-end time per scan on this machine (docs/jetson_runtime.md); the same script on the Jetson and the workstation.

    WORK_ROOT=... python scripts/jetson/frontend.py --ds gs|fw|sp --tag jetson [--runs 3] [--warmup 3]

Input: the samples of ``export.py frontend`` (WORK_ROOT/demos/jetson/fe/<ds>.npz: de-skewed scans; Spires also the
IMU initial guesses and the IMU 'up' of each scan). No ground truth.
- gs, fw: the object extractor of the Boreas reference (the method's ``landmark_params``), one scan, processor.
- sp: per end scan (50): the 1 s submap as ``spires_submap.chain`` builds it (GICP of every scan pair of the window,
  newest first, the IMU rotation and the previous translation as initial guess; small_gicp, 0.25 m, 1 m, 30
  iterations, ``THREADS`` threads), the accumulation, the levelling (IMU up), then the detectors as
  ``tls_bench.run_detector`` runs them on the levelled cloud: objects (processor) and the selective scale space
  ``ss_tsdf@D030`` (graphics processor, torch). Times per stage; ``gicp_pair`` = one scan pair (the streaming cost of
  a new scan).
Output: WORK_ROOT/demos/jetson/out/<tag>/fe_<ds>.jsonl (per scan and run) and fe_<ds>_lm.npz (landmarks of run 0).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from common import BENCH, proc_mem_mb


def level_rotation(up: np.ndarray) -> np.ndarray:
    """As tls_bench.level_rotation (not imported: it pulls the Spires data layer)."""
    from scipy.spatial.transform import Rotation
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(up, z)
    s, c = np.linalg.norm(v), float(up @ z)
    if s < 1e-12:
        return np.eye(3)
    return Rotation.from_rotvec(v / s * np.arctan2(s, c)).as_matrix()


def frame(p, ring=None):
    from ellipse_recog.api import Frame
    n = len(p)
    return Frame('x', p.astype(np.float32), np.zeros(n, np.float32),
                 np.zeros(n, np.uint8) if ring is None else ring, np.zeros((0, 0, 3), np.uint8), np.eye(3), np.eye(4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', required=True, choices=['gs', 'fw', 'sp'])
    ap.add_argument('--runs', type=int, default=3)
    ap.add_argument('--warmup', type=int, default=3)
    ap.add_argument('--tag', required=True)
    a = ap.parse_args()
    z = np.load(BENCH / 'fe' / f'{a.ds}.npz')
    pts = np.split(z['pts'], np.cumsum(z['n'])[:-1])
    out = BENCH / 'out' / a.tag
    out.mkdir(parents=True, exist_ok=True)
    rows, lms = [], {}
    if a.ds in ('gs', 'fw'):
        from ellipse_recog.landmarks.base import make_extractor
        ex = make_extractor(str(z['kind']), **json.loads(str(z['params'])))
        rings = np.split(z['ring'], np.cumsum(z['n'])[:-1])
        for run in range(a.runs):
            for i in range(a.warmup):                        # untimed
                ex.extract(frame(pts[i], rings[i]))
            for i in range(len(pts)):
                t0 = time.perf_counter()
                lm = ex.extract(frame(pts[i], rings[i]))
                dt = time.perf_counter() - t0
                rows.append(dict(run=run, scan=i, objects_ms=1e3 * dt, n_points=len(pts[i]), n_lm=len(lm)))
                if run == 0:
                    lms[f'objects_{i}'] = np.asarray(lm.xyz, np.float64)
    else:
        import small_gicp
        import torch
        from ellipse_recog.landmarks.objects import Objects
        from ellipse_recog.landmarks.scale_space import ScaleSpace
        from ellipse_recog.spires_submap import DOWNSAMPLE, MAX_CORR, THREADS
        dets = json.loads(str(z['dets']))
        obj = Objects(**dets['objects'])
        ss = ScaleSpace(**dets['ss_tsdf@D030'])
        t, init, up, span = z['time'], z['init'], z['up'], float(z['span'])
        pts64 = [p.astype(np.float64) for p in pts]
        ends = list(range(int(z['first_end']), len(pts)))

        def one(k):
            st = {}
            idx = [j for j in range(k, -1, -1) if t[k] - t[j] <= span + 1e-6][::-1]
            T = {k: np.eye(4)}
            t_prev = np.zeros(3)
            g = []
            t0 = time.perf_counter()
            for j in idx[::-1][1:]:                          # as spires_submap.chain
                nxt = idx[idx.index(j) + 1]
                ini = np.eye(4)
                ini[:3, :3] = init[j]
                ini[:3, 3] = t_prev
                t1 = time.perf_counter()
                r = small_gicp.align(pts64[nxt], pts64[j], ini, registration_type='GICP',
                                     downsampling_resolution=DOWNSAMPLE, max_correspondence_distance=MAX_CORR,
                                     num_threads=THREADS, max_iterations=30)
                g.append(time.perf_counter() - t1)
                rel = np.asarray(r.T_target_source)
                t_prev = rel[:3, 3]
                T[j] = T[nxt] @ rel
            st['gicp_ms'] = 1e3 * (time.perf_counter() - t0)
            st['gicp_pair_ms'] = 1e3 * g[0] if g else 0.0
            st['pairs'] = len(g)
            t0 = time.perf_counter()
            p = np.concatenate([pts64[j] @ T[j][:3, :3].T + T[j][:3, 3] for j in idx]).astype(np.float32)
            p = p.astype(np.float64)                         # as tls_bench.load_cloud (float32 submap, then float64)
            R = level_rotation(up[k])
            pl = p @ R.T
            st['accumulate_level_ms'] = 1e3 * (time.perf_counter() - t0)
            t0 = time.perf_counter()
            lo = obj.extract(frame(pl))
            st['objects_ms'] = 1e3 * (time.perf_counter() - t0)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            xs = ss.run(pl, None)[0]
            torch.cuda.synchronize()
            st['ss_ms'] = 1e3 * (time.perf_counter() - t0)
            st['ss_gpu_peak_mb'] = torch.cuda.max_memory_allocated() / 2 ** 20
            st.update(n_points=len(p), n_obj=len(lo), n_ss=len(xs))
            return st, np.asarray(lo.xyz, np.float64) @ R, np.asarray(xs, np.float64).reshape(-1, 3) @ R

        for run in range(a.runs):
            for k in ends[:a.warmup]:
                one(k)
            for k in ends:
                st, xo, xs = one(k)
                rows.append(dict(run=run, scan=int(z['scan'][k]), **st))
                if run == 0:
                    lms[f'objects_{k}'] = xo
                    lms[f'ss_{k}'] = xs
    with open(out / f'fe_{a.ds}.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    np.savez(out / f'fe_{a.ds}_lm.npz', **lms)
    meta = dict(ds=a.ds, warmup=a.warmup, runs=a.runs, host=os.uname().nodename, mem=proc_mem_mb(),
                loadavg=open('/proc/loadavg').read().split()[:3])
    (out / f'fe_{a.ds}.json').write_text(json.dumps(meta, indent=1))
    for run in range(a.runs):
        v = [r for r in rows if r['run'] == run]
        keys = [k for k in v[0] if k.endswith('_ms')]
        print(a.ds, run, {k: round(float(np.median([r[k] for r in v])), 2) for k in keys}, flush=True)


if __name__ == '__main__':
    main()
