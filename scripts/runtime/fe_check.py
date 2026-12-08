"""Landmarks of the GPU front-end against the processor detectors (docs/runtime_cuda.md section 10).

  fe_check.py --data nclt|kitti|mulran [--n 500]

Scans: N development scans evenly spread over the development query sessions (NCLT 2012-05-26, 2012-08-20; KITTI 07,
09, 13, 15, 16, 18; MulRan Riverside03, Riverside01). Detector values: U of configs/lidar_benchmarks/unified.toml
(NCLT: ours_u_nclt, the scanner values; KITTI and MulRan: ours_u_car). Reference = the processor detectors
(``objects.Objects``, ``topview_corners.TopviewCorners``). Variants: (A) ``FrontendCuda`` with the OpenCV corner step on
the host, (B) ``FrontendCuda`` with the corner step on the GPU (``gpu_corners``). No ground truth is read.
Output: <work>/demos/runtime/fe_check_<data>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'scripts' / 'lidar_benchmarks'))
import data as Dm  # noqa: E402

OUT = Dm.MAIN / 'data' / 'work' / 'demos' / 'runtime'
SEQS = dict(nclt=('2012-05-26', '2012-08-20'), kitti=('07', '09', '13', '15', '16', '18'),
            mulran=('Riverside03', 'Riverside01'))


def params(data):
    cfg = tomllib.loads((Dm.REPO / 'configs' / 'lidar_benchmarks' / 'unified.toml').read_text())['methods']
    return cfg['ours_u_nclt' if data == 'nclt' else 'ours_u_car']['landmark_params']


def scans(D, data, n):
    seqs = SEQS[data]
    out = []
    for s in seqs:
        f = np.arange(D.n(s)) if data == 'kitti' else D.sampled(s)
        k = n // len(seqs) + (1 if len(out) == 0 and n % len(seqs) else 0)
        out += [(s, int(i)) for i in f[np.linspace(0, len(f) - 1, k).astype(int)]]
    return out[:n]


def match(a, b, tol):
    """Share of the rows of a with a row of b within tol (and the largest nearest distance)."""
    if not len(a):
        return 1.0, 0.0
    if not len(b):
        return 0.0, np.inf
    from scipy.spatial import cKDTree
    d = cKDTree(b).query(a)[0]
    return float((d <= tol).mean()), float(d.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, choices=list(SEQS))
    ap.add_argument('--n', type=int, default=500)
    a = ap.parse_args()
    from ellipse_recog.landmarks.frontend_cuda import FrontendCuda
    from ellipse_recog.landmarks.objects import Objects
    from ellipse_recog.landmarks.topview_corners import TopviewCorners
    from ellipse_recog.api import Frame
    D = Dm.dataset(a.data)
    P = params(a.data)
    po, pt = P['objects'], P.get('topview', {})
    ref_o, ref_t = Objects(**po), TopviewCorners(**pt)
    fa = FrontendCuda(objects=po, topview=dict(pt))
    fb = FrontendCuda(objects=po, topview={**pt, 'gpu_corners': True})
    S = dict(scans=0, obj_ref=0, obj_gpu=0, obj_equal=0, obj_maxdiff=0.0, cor_ref=0, cor_host=0, cor_host_equal=0,
             cor_gpu=0, cor_gpu_in_ref=0, cor_ref_in_gpu=0, cor_gpu_score_maxrel=0.0, per_scan_count_diff=[],
             t_ref=[], t_a=[], t_b=[])
    t0 = time.perf_counter()
    for s, i in scans(D, a.data, a.n):
        p = D.scan(s, i)
        f = Frame(f'{s}_{i}', np.asarray(p, np.float32), np.zeros(len(p), np.float32), np.zeros(len(p), np.uint8),
                  np.zeros((1, 1, 3), np.uint8), np.eye(3), np.eye(4))
        t1 = time.perf_counter()
        lo = ref_o.extract(f)
        xt, st, kt = ref_t.run(p)
        t2 = time.perf_counter()
        ra = fa.run([np.asarray(p, np.float32)])
        t3 = time.perf_counter()
        rb = fb.run([np.asarray(p, np.float32)])
        t4 = time.perf_counter()
        S['t_ref'].append(t2 - t1)
        S['t_a'].append(t3 - t2)
        S['t_b'].append(t4 - t3)
        S['scans'] += 1
        xo = np.asarray(lo.xyz, np.float32).reshape(-1, 3)
        go = ra['objects'][0]
        S['obj_ref'] += len(xo)
        S['obj_gpu'] += len(go)
        if xo.shape == go.shape and np.array_equal(xo, go) and np.array_equal(rb['objects'][0], go):
            S['obj_equal'] += 1
        elif xo.shape == go.shape:
            S['obj_maxdiff'] = max(S['obj_maxdiff'], float(np.abs(xo - go).max()) if len(xo) else 0.0)
        # corners: (A) host OpenCV, (B) GPU corner step
        xa, sa, ka = ra['topview']
        xb, sb, kb = rb['topview']
        S['cor_ref'] += len(xt)
        S['cor_host'] += len(xa)
        if len(xa) == len(xt) and np.array_equal(xa, xt) and np.array_equal(sa, st) and np.array_equal(ka, kt):
            S['cor_host_equal'] += 1
        S['cor_gpu'] += len(xb)
        S['per_scan_count_diff'].append(int(len(xb) - len(xt)))
        for band in (0, 1):
            A, B = xt[kt == band], xb[kb == band]
            if len(B):
                m, _ = match(B, A, 0.05)
                S['cor_gpu_in_ref'] += m * len(B)
            if len(A):
                m, _ = match(A, B, 0.05)
                S['cor_ref_in_gpu'] += m * len(A)
    res = {k: v for k, v in S.items() if not isinstance(v, list)}
    res.update(cor_gpu_in_ref=round(S['cor_gpu_in_ref'] / max(S['cor_gpu'], 1) * 100, 3),
               cor_ref_in_gpu=round(S['cor_ref_in_gpu'] / max(S['cor_ref'], 1) * 100, 3),
               count_diff_abs_mean=float(np.mean(np.abs(S['per_scan_count_diff']))),
               count_diff_max=int(np.max(np.abs(S['per_scan_count_diff']))),
               ms_ref=1e3 * float(np.median(S['t_ref'])), ms_a=1e3 * float(np.median(S['t_a'])),
               ms_b=1e3 * float(np.median(S['t_b'])), run_s=time.perf_counter() - t0, data=a.data,
               objects=po, topview=pt)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'fe_check_{a.data}.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
