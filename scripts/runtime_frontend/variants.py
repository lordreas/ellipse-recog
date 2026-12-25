"""Gain of each front-end change, all variants in one process, interleaved per scan (docs/runtime_frontend.md).

  variants.py --set kitti|nclt|mulran [--reps 3] [--tag T]

Variants (each gives the same landmarks, landmarks_check.py and tests/test_frontend_cuda.py):
- ``cpu_objects`` (NCLT only): processor objects + GPU top-view with the corner step of devel (the code before);
- ``ref``: GPU objects, corner step of devel (``FrontendCuda._corners_ref``);
- ``serial``: new corner step (peaks above the threshold only, pair suppression), bands one after the other;
- ``parallel``: new corner step, first band in a host thread;
- ``overlap``: as ``parallel`` and the corner step in a host thread while the object stages run on the GPU;
- ``gpu``: the corner step on the GPU, bit-identical to OpenCV (``topview_exact.py``; the default);
- ``gpu_overlap``: as ``gpu`` with the steps after the peaks in a host thread while the object stages run.
The variants ``ref`` .. ``overlap`` run the OpenCV corner step on the host (``host_corners``).
Per scan and variant: 1 warm-up call and ``reps`` timed calls of ``extract`` (wall), the median; then median and 90 %
value over the scans. Micro steps on the band images of every scan: dilate peaks against ``_peaks``, ball-search
suppression against pair suppression (host time per scan, both bands).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True, choices=list(C.SETS))
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--tag', default='v')
    ap.add_argument('--n', type=int, default=C.N)
    ap.add_argument('--only', default='')
    a = ap.parse_args()
    import cupy as cp
    import cv2
    cv2.setNumThreads(int(os.environ.get('RTF_CV_THREADS', '3')))
    from ellipse_recog.landmarks.base import make_extractor
    from ellipse_recog.landmarks.frontend_cuda import _peaks
    from ellipse_recog.landmarks.objects_topview import ObjectsTopview
    from ellipse_recog.landmarks.topview_corners import radius_nms, radius_nms_pairs
    kind, lp = C.landmark_params(a.set)
    V = {}
    if kind == 'objects_topview':
        e = ObjectsTopview(**lp, gpu_objects=False)
        e.t.fe._corners = e.t.fe._corners_ref
        e.t.fe.host_corners = True
        V['cpu_objects'] = e
    for name in ('ref', 'serial', 'parallel', 'overlap', 'gpu', 'gpu_overlap'):
        e = make_extractor(kind, **lp)
        fe = e.fe
        if name == 'ref':
            fe._corners = fe._corners_ref
        fe.host_corners = not name.startswith('gpu')
        fe.serial_corners = name == 'serial'
        fe.overlap = name.endswith('overlap')
        V[name] = e
    if a.only:
        V = {k: v for k, v in V.items() if k in a.only.split(',')}
    S = C.scans(a.set)[:a.n]
    for uid, p in S[:5]:
        for e in V.values():
            e.extract(C.frame(uid, p))
    sync = cp.cuda.Device().synchronize
    rows = []
    cap = []
    fe0 = V['ref'].fe if 'ref' in V else next(iter(V.values())).fe
    fe0.host_corners = True
    for k, (uid, p) in enumerate(S):
        f = C.frame(uid, p)
        rec = {}
        for name, e in V.items():
            e.extract(f)
            ts = []
            for _ in range(a.reps):
                sync()
                t0 = time.perf_counter()
                e.extract(f)
                ts.append(time.perf_counter() - t0)
            rec[name] = float(np.median(ts))
        # micro steps on this scan's band images
        cap.clear()
        saved = fe0._corners
        fe0._corners = lambda *x: (cap.append(x), saved(*x))[1]
        fe0.run([p])
        fe0._corners = saved
        imgs, counts, g, go, o = cap[0]
        P = fe0.pt
        t_dil = t_pk = t_ball = t_pair = 0.0
        for b, (lo, hi) in enumerate(P['bands']):
            if counts[b] < 3:
                continue
            img = cv2.GaussianBlur(imgs[b].astype(np.float32), (0, 0), P['blur'] / P['pixel'])
            R = cv2.cornerHarris(img, int(P['block']), 3, P['k']) / fe0.ref
            t0 = time.perf_counter()
            peak = (R >= cv2.dilate(R, np.ones((3, 3), np.uint8))) & (R >= P['min_response'])
            peak[:3], peak[-3:], peak[:, :3], peak[:, -3:] = False, False, False, False
            i, j = np.nonzero(peak)
            t1 = time.perf_counter()
            i2, j2 = _peaks(R, P['min_response'])
            t2 = time.perf_counter()
            assert np.array_equal(i, i2) and np.array_equal(j, j2)
            xy = o + (np.c_[i, j] + 0.5) * P['pixel']
            sc = R[i, j]
            t3 = time.perf_counter()
            k1 = radius_nms(xy, sc, P['nms']) if len(xy) else None
            t4 = time.perf_counter()
            k2 = radius_nms_pairs(xy, sc, P['nms']) if len(xy) else None
            t5 = time.perf_counter()
            assert (k1 is None and k2 is None) or np.array_equal(k1, k2)
            t_dil += t1 - t0
            t_pk += t2 - t1
            t_ball += t4 - t3
            t_pair += t5 - t4
        rec.update(peaks_dilate=t_dil, peaks_new=t_pk, nms_ball=t_ball, nms_pairs=t_pair)
        rows.append(rec)
        if k % 50 == 0:
            print(a.set, k, json.dumps({x: round(1e3 * v, 3) for x, v in rec.items()}), flush=True)
    res = {x: dict(median=round(1e3 * float(np.median([r[x] for r in rows])), 3),
                   p90=round(1e3 * float(np.percentile([r[x] for r in rows], 90)), 3)) for x in rows[0]}
    meta = dict(set=a.set, kind=kind, scans=len(rows), reps=a.reps, cv_threads=cv2.getNumThreads(),
                load=os.getloadavg(), time=time.strftime('%Y-%m-%d %H:%M:%S'))
    (C.T9 / f'variants_{a.set}_{a.tag}.json').write_text(json.dumps(dict(meta=meta, res=res, rows=rows), indent=1))
    print(json.dumps(dict(meta=meta, res=res)), flush=True)


if __name__ == '__main__':
    main()
