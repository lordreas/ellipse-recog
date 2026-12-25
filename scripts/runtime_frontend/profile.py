"""Per-stage profile of the query front-end of the final design (docs/runtime_frontend.md).

  profile.py --set kitti|nclt|mulran [--reps 3] [--tag before]

Per scan: 1 warm-up call, then ``reps`` calls of each measurement; per scan the median of the calls, then median and
90 % value over the 200 scans. Measurements:
- ``chain``: the call that the final design times, ``CachedExtractor(frame)`` with an empty cache folder (extraction
  plus the write of the landmark file), wall time;
- ``extract``: ``extractor.extract(frame)`` alone, wall time;
- ``save``: the write of the landmark file alone;
- stages: car rows (``frontend_cuda``): CUDA events of ``FrontendCuda.run(timed=True)`` and its host steps;
  NCLT row (``objects_topview``): the processor object steps (copy of ``Objects.extract`` with timers, checked equal to
  it) and the GPU top-view stages.
Output: <T9>/runtime_frontend/profile_<set>_<tag>.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def cpu_objects_timed(P, points, t):
    """``objects.Objects.extract`` (grid ground, Euclidean clusters, centroid) with a timer per step."""
    from ellipse_recog.landmarks import objects as O
    from ellipse_recog.landmarks.lidar_corners import voxel_downsample
    s = time.perf_counter
    t0 = s()
    p = points.astype(np.float64)
    r = np.linalg.norm(p[:, :2], axis=1)
    p = p[(r > P.get('min_range', 2.5)) & (r < P['max_range'])]
    t1 = s()
    h = O.height_above_ground(p, P.get('ground_cell', 2.0))
    p = p[(h > P['min_height']) & (h < P['max_height'])]
    t2 = s()
    v = voxel_downsample(p, P['voxel'])
    t3 = s()
    lab = O.cluster(v, slope=P.get('link_slope', 0.012))
    t4 = s()
    xyz, sal, size, geom, _ = O.cluster_statistics(v, lab, P)
    t5 = s()
    for k, a, b in (('cpu_obj_crop', t0, t1), ('cpu_obj_ground', t1, t2), ('cpu_obj_voxel', t2, t3),
                    ('cpu_obj_cluster', t3, t4), ('cpu_obj_statistics', t4, t5)):
        t[k] = t.get(k, 0.0) + b - a
    return np.asarray(xyz, np.float32).reshape(-1, 3)


def corners_timed(fe, t):
    """``FrontendCuda._corners`` (the OpenCV corner step) with a timer per step; installed on the instance."""
    import cv2
    from ellipse_recog.landmarks import topview_corners as TC

    def run(imgs, counts, g, go, o):
        P = fe.pt
        px = P['pixel']
        xs, ss, ks = [], [], []
        s = time.perf_counter
        for b, (lo, hi) in enumerate(P['bands']):
            if counts[b] < 3:
                continue
            t0 = s()
            img = imgs[b].astype(np.float32)
            if P['blur'] > 0:
                img = cv2.GaussianBlur(img, (0, 0), P['blur'] / px)
            t1 = s()
            R = cv2.cornerHarris(img, int(P['block']), 3, P['k']) / fe.ref
            t2 = s()
            peak = (R >= cv2.dilate(R, np.ones((3, 3), np.uint8))) & (R >= P['min_response'])
            peak[:3], peak[-3:], peak[:, :3], peak[:, -3:] = False, False, False, False
            i, j = np.nonzero(peak)
            t3 = s()
            if not len(i):
                continue
            xy = o + (np.c_[i, j] + 0.5) * px
            sc = R[i, j]
            gz = TC.ground_at(g, go, P['ground_cell'], xy)
            ok = np.isfinite(gz)
            if P['max_range']:
                ok &= np.hypot(xy[:, 0], xy[:, 1]) <= P['max_range']
            xy, sc, gz = xy[ok], sc[ok], gz[ok]
            t4 = s()
            nms = TC.radius_nms_pairs if getattr(fe, 'fast_nms', False) else TC.radius_nms
            keep = nms(xy, sc, P['nms']) if len(xy) else np.zeros(0, np.int64)
            t5 = s()
            xs.append(np.c_[xy[keep], gz[keep] + (lo + hi) / 2])
            ss.append(sc[keep])
            ks.append(np.full(len(keep), b, np.int64))
            for k, a, b_ in (('cv_blur', t0, t1), ('cv_harris', t1, t2), ('cv_peaks', t2, t3), ('cv_ground', t3, t4),
                             ('cv_nms', t4, t5)):
                t[k] = t.get(k, 0.0) + b_ - a
        if not xs:
            return np.zeros((0, 3)), np.zeros(0), np.zeros(0, np.int64)
        return np.concatenate(xs), np.concatenate(ss), np.concatenate(ks)
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True, choices=list(C.SETS))
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--tag', default='before')
    ap.add_argument('--n', type=int, default=C.N)
    a = ap.parse_args()
    import cupy as cp
    import cv2
    import os
    cv_threads = int(os.environ.get('RTF_CV_THREADS', '3'))    # the thread budget of the study (OpenCV default: 16)
    if cv_threads > 0:
        cv2.setNumThreads(cv_threads)
    from ellipse_recog.landmarks.base import CachedExtractor, make_extractor
    kind, lp = C.landmark_params(a.set)
    ex = make_extractor(kind, **lp)
    S = C.scans(a.set)[:a.n]
    tmp = Path(tempfile.mkdtemp(prefix='rtf-', dir='/tmp/claude-1000'))
    sync = cp.cuda.Device().synchronize
    rows = []
    for uid, p in S[:5]:
        ex.extract(C.frame(uid, p))
    for k, (uid, p) in enumerate(S):
        f = C.frame(uid, p)
        ex.extract(f)                                   # warm-up of this scan
        rec = {}
        per = []
        for rep in range(a.reps):
            d = tmp / f'r{rep}'
            ce = CachedExtractor(ex, root=d)
            sync()
            t0 = time.perf_counter()
            lm = ce(f)
            t1 = time.perf_counter()
            t2 = time.perf_counter()
            lm2 = ex.extract(f)
            t3 = time.perf_counter()
            t4 = time.perf_counter()
            lm2.save(tmp / 'save' / f'{uid}.npz')
            t5 = time.perf_counter()
            st = {}
            fe = ex.fe if kind == 'frontend_cuda' else ex.t.fe
            if kind != 'frontend_cuda':                 # objects_topview: processor objects + GPU top-view corners
                cpu_objects_timed(ex.o.params, p, st)
            fe._corners = corners_timed(fe, st)
            out = fe.run([np.asarray(p, np.float32)], timed=True)
            del fe._corners
            st.update(out['times'])
            per.append(dict(chain=t1 - t0, extract=t3 - t2, save=t5 - t4, **st))
            shutil.rmtree(d, ignore_errors=True)
        for key in per[0]:
            rec[key] = float(np.median([x.get(key, 0.0) for x in per]))
        rec.update(n_points=len(p), n_lm=len(lm), n_obj=int((lm.tag == 0).sum()) if lm.tag is not None else len(lm))
        rows.append(rec)
        if k % 50 == 0:
            print(a.set, k, json.dumps({x: round(1e3 * v, 3) for x, v in rec.items() if isinstance(v, float)}),
                  flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    keys = sorted({x for r in rows for x in r})
    res = {}
    for x in keys:
        v = np.array([r.get(x, 0.0) for r in rows], float)
        scale = 1 if x.startswith('n_') else 1e3
        res[x] = dict(median=round(scale * float(np.median(v)), 3), p90=round(scale * float(np.percentile(v, 90)), 3))
    meta = dict(cv_threads=cv2.getNumThreads(), set=a.set, kind=kind, landmark_params=lp, scans=len(rows), reps=a.reps, tag=a.tag,
                load=os.getloadavg(), time=time.strftime('%Y-%m-%d %H:%M:%S'))
    out = C.T9 / f'profile_{a.set}_{a.tag}.json'
    out.write_text(json.dumps(dict(meta=meta, stages=res, rows=rows), indent=1))
    print(json.dumps(dict(meta=meta, stages=res)), flush=True)


if __name__ == '__main__':
    main()
