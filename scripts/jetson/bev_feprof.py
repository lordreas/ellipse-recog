"""Host profile (cProfile) of the GPU front-end of our chain on exported queries (docs/jetson_bevplace.md, profile).

    WORK_ROOT=... python scripts/jetson/bev_feprof.py --set sub --limit 20
"""
from __future__ import annotations

import argparse
import cProfile
import json
import pstats

import bev_bench as BB
from ellipse_recog.landmarks.base import make_extractor

ap = argparse.ArgumentParser()
ap.add_argument('--set', default='sub')
ap.add_argument('--limit', type=int, default=20)
ap.add_argument('--sched', type=int, default=None)
ap.add_argument('--gpu-corners', action='store_true')
ap.add_argument('--f32', action='store_true')
a = ap.parse_args()
if a.sched is not None:
    import ctypes
    cu = ctypes.CDLL('libcuda.so.1')
    assert cu.cuInit(0) == 0 and cu.cuDevicePrimaryCtxSetFlags_v2(0, a.sched) == 0
meta, z = BB.load(a.set)
spec = dict(json.loads(json.dumps(meta['ours']['params']))['live_frontend'])
if a.gpu_corners:
    spec['topview'] = dict(spec['topview'], gpu_corners=True)
if a.f32:
    spec['f32'] = True
fe = make_extractor(spec.pop('kind'), **spec)
qs = [BB.scans_of(z, i) for i in range(a.limit)]
for s, T, R in qs:                          # warm-up
    fe.extract_scans(s, T, R)
pr = cProfile.Profile()
pr.enable()
for s, T, R in qs:
    fe.extract_scans(s, T, R)
pr.disable()
pstats.Stats(pr).sort_stats('tottime').print_stats(8)

# stage times (CUDA events between stages, host steps) and wall time per query
import time  # noqa: E402

import numpy as np  # noqa: E402

rows, wall = [], []
for s, T, R in qs:
    t0 = time.perf_counter()
    rows.append(fe.fe.run(s, T, R, timed=True)['times'])
    wall.append(time.perf_counter() - t0)
for k in rows[0]:
    v = [r.get(k, 0.0) for r in rows]
    print(f'{k:20s} {1e3 * np.median(v):7.2f} {1e3 * np.quantile(v, .9):7.2f} ms')
print(f'{"wall":20s} {1e3 * np.median(wall):7.2f} {1e3 * np.quantile(wall, .9):7.2f} ms')
