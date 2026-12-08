"""Stages of the GPU front-end on development scans (docs/runtime_cuda.md section 10): CUDA events of
``FrontendCuda.run`` (timed) and the host time of the radius suppression of the corners.

  fe_profile.py --data nclt|kitti|mulran [--n 100] [--gpu-corners 1]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fe_check as F  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--gpu-corners', type=int, default=1)
    ap.add_argument('--option', default='', help='extra FrontendCuda attribute set to True (e.g. overlap)')
    a = ap.parse_args()
    import cupy as cp
    from ellipse_recog.landmarks import topview_corners as TC
    from ellipse_recog.landmarks import topview_gpu as TG
    from ellipse_recog.landmarks.frontend_cuda import FrontendCuda
    nms = {'s': 0.0}
    orig = TC.radius_nms

    def timed_nms(*args, **kw):
        t0 = time.perf_counter()
        r = orig(*args, **kw)
        nms['s'] += time.perf_counter() - t0
        return r
    TG_nms = timed_nms
    import ellipse_recog.landmarks.topview_corners as TCm
    TCm.radius_nms = TG_nms
    D = F.Dm.dataset(a.data)
    P = F.params(a.data)
    tv = {**P.get('topview', {}), **({'gpu_corners': True} if a.gpu_corners else {})}
    fe = FrontendCuda(objects=P['objects'], topview=tv)
    if a.option:
        setattr(fe, a.option, True)
    scans = [D.scan(s, i) for s, i in F.scans(D, a.data, a.n)]
    for p in scans[:5]:
        fe.run([p])
    rows = []
    for p in scans:
        for rep in range(2):
            nms['s'] = 0.0
            cp.cuda.Device().synchronize()
            t0 = time.perf_counter()
            out = fe.run([p], timed=bool(rep))
            t1 = time.perf_counter()
            if rep:
                rows.append(dict(out['times'], wall=t1 - t0, nms=nms['s'], n=len(p)))
            else:
                wall = t1 - t0
        rows[-1]['wall_untimed'] = wall
    keys = sorted({k for r in rows for k in r})
    res = {k: (round(1e3 * float(np.median([r.get(k, 0) for r in rows])), 3) if k != 'n' else
               int(np.median([r['n'] for r in rows]))) for k in keys}
    print(json.dumps(res), flush=True)
    TC.radius_nms = orig
    _ = TG


if __name__ == '__main__':
    main()
