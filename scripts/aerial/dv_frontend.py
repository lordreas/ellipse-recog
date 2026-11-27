"""Front-end of a development flight (agent "devrun", docs/aerial_dev.md): the AMtown01 query front-end on the query
frames of a UAVScenes flight. No truth is read (the frame table gives the camera tilt from gravity and the measured
height above ground, as the AMtown01 bag gives them).

Per query frame (every 5th cruise frame of the 2 Hz release, one per 2.5 s):
1. ``img025/<frame>.png|.npz``: the image levelled with the camera tilt from gravity (heading removed) and resampled
   with the MEASURED height above ground to 0.25 m per pixel (``scripts/aerial/img_cache.py`` drone());
2. ``det/drone/<det>/<frame>.npz``: Harris corners at 0.5 m with edge directions, 5,000 and 12,000 per km2
   (``harris05_d5k_ow4`` = the triple corners, ``harris05_d12k_ow4`` = the count corners), by ``det_run._drone``
   itself (points in metres at the assumed 80 m);
3. ``mot/<frame>.npz`` and ``motion.npz``: the image motion between consecutive query frames, SIFT (4,000) + RANSAC
   similarity on the images levelled at 0.25 m for the assumed 80 m (``drone_frontend.sift_motion``); the nadir
   pixel, gsd and shape of those images (footprints of the decision).

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/aerial/dv_frontend.py AMtown02 [--workers 4]
Output: data/work/demos/aerial_dev/cache/<seq>/ (resumable).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import det_run  # noqa: E402
from drone_frontend import sift_motion  # noqa: E402,F401  (the pair rule, replicated in match_pair)
from dv_common import DETS, make_seq  # noqa: E402

G = 0.25
_W = {}


def _seq(name):
    if 'S' not in _W:
        _W['S'] = make_seq(name, offset=False)          # no truth is used here
        _W['sift'] = cv2.SIFT_create(4000)
    return _W['S'], _W['sift']


def frame_job(args):
    name, f, is_query = args                           # not a query: only the image of the motion chain
    cv2.setNumThreads(1)
    S, sift = _seq(name)
    F = S.F
    c = S.cache
    det_run.DET = f'{c}/det'                            # det_run._drone writes <DET>/drone/<det>/<frame>.npz
    t0 = time.perf_counter()
    png = f'{c}/img025/{f:06d}.png'
    mot = f'{c}/mot/{f:06d}.npz'
    kp = f'{c}/sift/{f:06d}.npz'
    need = not ((os.path.exists(png) or not is_query) and os.path.exists(mot) and os.path.exists(kp))
    raw = F.image(f) if need else None
    t_read = time.perf_counter() - t0
    if is_query and not os.path.exists(png):
        h = float(F.agl[f])
        img, valid, nad = F.query_image(f, None, G, h, img=raw)
        np.savez(f'{c}/img025/{f:06d}.npz', valid=valid, nadir=nad, gsd=G, height=h)
        cv2.imwrite(png + '.tmp.png', img)
        os.replace(png + '.tmp.png', png)
    t_lev = time.perf_counter() - t0 - t_read
    dt_det = 0.0
    for d in DETS if is_query else ():
        dt, _ = det_run._drone((d, png))
        dt_det += dt
    if not (os.path.exists(mot) and os.path.exists(kp)):
        im80, v80, nad80 = F.query_image(f, None, G, 80.0, img=raw)
        gray = cv2.cvtColor(im80, cv2.COLOR_BGR2GRAY)
        k, d = sift.detectAndCompute(gray, (v80 * 255).astype(np.uint8))
        pts = np.float32([x.pt for x in k]).reshape(-1, 2)
        des = np.zeros((0, 128), np.float32) if d is None else d
        assert np.array_equal(des, np.round(des)) and (des.size == 0 or des.max() <= 255)
        np.savez(kp, pts=pts, des=des.astype(np.uint8))
        np.savez(mot, nadir=nad80, gsd=G, height=80.0, shape=np.array(im80.shape[:2]))
    return f, t_read, t_lev, dt_det, time.perf_counter() - t0


def match_pair(a, b):
    """``drone_frontend.sift_motion`` on stored keypoints and descriptors (same rule: ratio 0.75, at least 12 good
    matches, RANSAC similarity with 2 px, 5,000 iterations, confidence 0.999; A maps pixels of a to pixels of b)."""
    if len(a['pts']) < 10 or len(b['pts']) < 10:
        return None, 0
    da, db = a['des'].astype(np.float32), b['des'].astype(np.float32)
    m = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < 12:
        return None, 0
    pa = np.float32([a['pts'][g.queryIdx] for g in good])
    pb = np.float32([b['pts'][g.trainIdx] for g in good])
    A, inl = cv2.estimateAffinePartial2D(pa, pb, ransacReprojThreshold=2.0, maxIters=5000, confidence=0.999)
    if A is None:
        return None, 0
    return A, int(inl.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('seq')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    S = make_seq(a.seq, offset=False)
    det_run.DET = f'{S.cache}/det'                      # det_run._drone writes <DET>/drone/<det>/<frame>.npz
    for d in ('img025', 'mot', 'sift') + tuple(f'det/drone/{x}' for x in DETS):
        os.makedirs(f'{S.cache}/{d}', exist_ok=True)
    queries = set(int(f) for f in S.frames)
    frames = [int(f) for f in S.cached]                # processed frames (VPAIR: every frame of the even segments)
    if a.limit:
        frames = frames[:a.limit]
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, r in enumerate(ex.map(frame_job, [(a.seq, f, f in queries) for f in frames], chunksize=4)):
            rows.append(r)
            if k % 50 == 0:
                print(f'{k + 1}/{len(frames)} frame {r[0]}: read {r[1]:.2f} s, level {r[2]:.2f} s, detectors '
                      f'{r[3]:.3f} s, {time.time() - t0:.0f} s', flush=True)
    # image motion between consecutive query frames
    mp = f'{S.cache}/motion.npz'
    motion = {}
    if os.path.exists(mp):
        z = np.load(mp)
        motion = {(int(i), int(j)): (A, int(n)) for i, j, A, n in zip(z['i'], z['j'], z['A'], z['n'])}
    for fa, fb in zip(frames[:-1], frames[1:]):
        if (fa, fb) in motion:
            continue
        za, zb = np.load(f'{S.cache}/sift/{fa:06d}.npz'), np.load(f'{S.cache}/sift/{fb:06d}.npz')
        A, n = match_pair(za, zb)
        motion[(fa, fb)] = (A if A is not None else np.full((2, 3), np.nan), n)
    keys = sorted(motion)
    np.savez(mp, i=[x[0] for x in keys], j=[x[1] for x in keys], A=np.array([motion[x][0] for x in keys]),
             n=[motion[x][1] for x in keys])
    n = np.array([motion[x][1] for x in keys])
    r = np.array(rows)
    print(f'done {len(frames)} frames in {time.time() - t0:.0f} s; per frame median read {np.median(r[:, 1]):.2f} s, '
          f'level {np.median(r[:, 2]):.2f} s, detectors {np.median(r[:, 3]):.3f} s; motion links {len(keys)}, inliers '
          f'min {n.min()} median {np.median(n):.0f}, below 15: {int((n < 15).sum())}', flush=True)


if __name__ == '__main__':
    main()
