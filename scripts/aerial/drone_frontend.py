"""Drone-side front-end on every ``--step``-th frame of the cruise (resumable; GPU through the lock):

- levelled image at ``--gsd`` (tilt from gravity only, height assumed ``--height``): SAM segments with features;
- levelled image at each ``--kp-gsd``: learned keypoints (SuperPoint, ALIKED, DISK) with scores, no NMS yet;
- image-to-image motion between consecutive processed frames (SIFT + RANSAC similarity on the levelled images),
  from the images alone; used to join a strip of images into one query.

    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python \
        scripts/aerial/drone_frontend.py
Output: data/work/demos/aerial/cache/drone/<frame>.npz, motion.npz
"""
from __future__ import annotations

import argparse
import os
import time

import cv2
import numpy as np

from ellipse_recog.aerial import landmarks as L
from ellipse_recog.aerial import segments as S
from ellipse_recog.aerial.data import OUT, Frames, Mount

CACHE = f'{OUT}/cache/drone'


def cruise_frames(F: Frames, step: int, margin_m: float = 5.0) -> np.ndarray:
    z = F.enu[:, 2]
    ok = F.ok & (z > np.nanmax(z[F.ok]) - margin_m)
    idx = np.flatnonzero(ok)
    return idx[::step] if step > 1 else idx


def sift_motion(sift, a, b, va, vb):
    ka, da = sift.detectAndCompute(a, (va * 255).astype(np.uint8))
    kb, db = sift.detectAndCompute(b, (vb * 255).astype(np.uint8))
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return None, 0
    m = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < 12:
        return None, 0
    pa = np.float32([ka[g.queryIdx].pt for g in good])
    pb = np.float32([kb[g.trainIdx].pt for g in good])
    A, inl = cv2.estimateAffinePartial2D(pa, pb, ransacReprojThreshold=2.0, maxIters=5000, confidence=0.999)
    if A is None:
        return None, 0
    return A, int(inl.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--step', type=int, default=25)
    ap.add_argument('--gsd', type=float, default=0.25)
    ap.add_argument('--height', type=float, default=80.0)
    ap.add_argument('--kp-gsd', type=float, nargs='*', default=[0.5])
    ap.add_argument('--kp-methods', nargs='*', default=['superpoint', 'aliked', 'disk'])
    ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args()
    import torch
    torch.cuda.set_per_process_memory_fraction(0.3)         # under 10 GB of 32
    os.makedirs(CACHE, exist_ok=True)
    F, M = Frames(), Mount.load()
    frames = cruise_frames(F, a.step)
    if a.limit:
        frames = frames[:a.limit]
    sift = cv2.SIFT_create(4000)
    mot_path = f'{CACHE}/motion.npz'
    motion = {}
    if os.path.exists(mot_path):
        z = np.load(mot_path)
        motion = {(int(i), int(j)): (A, int(n)) for i, j, A, n in zip(z['i'], z['j'], z['A'], z['n'])}
    prev = None
    t0 = time.time()
    for k, i in enumerate(frames):
        dst = f'{CACHE}/{i:06d}.npz'
        img = None
        redo = os.path.exists(dst) and 'corners' not in np.load(dst).files
        if not os.path.exists(dst) or redo:
            raw = F.image(i)
            img, valid, nad = F.query_image(i, M, a.gsd, a.height, img=raw)
            seg, corners = S.segments(img, valid, corner_eps=0.75 / a.gsd)
            out = dict(frame=i, gsd=a.gsd, height=a.height, nadir=nad, shape=img.shape[:2], seg=seg, corners=corners)
            for g in a.kp_gsd:
                im2, v2, nad2 = F.query_image(i, M, g, a.height, img=raw)
                out[f'kp_nadir_{g}'] = nad2
                for meth in a.kp_methods:
                    xy, sc = L.keypoints(im2, v2, meth, g, nms_m=0.0, density=1e9)
                    out[f'kp_{meth}_{g}'] = np.c_[xy, sc]
            np.savez(dst, **out)
        if prev is not None and (prev, i) not in motion:
            if img is None:
                img, valid, _ = F.query_image(i, M, a.gsd, a.height)
            pimg, pvalid, _ = F.query_image(prev, M, a.gsd, a.height)
            A, n = sift_motion(sift, cv2.cvtColor(pimg, cv2.COLOR_BGR2GRAY), cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                               pvalid, valid)
            motion[(prev, i)] = (A if A is not None else np.full((2, 3), np.nan), n)
        prev = i
        if k % 20 == 0:
            print(f'{k + 1}/{len(frames)} frame {i} {time.time() - t0:.0f} s', flush=True)
            keys = sorted(motion)
            np.savez(mot_path, i=[x[0] for x in keys], j=[x[1] for x in keys],
                     A=np.array([motion[x][0] for x in keys]), n=[motion[x][1] for x in keys])
    keys = sorted(motion)
    np.savez(mot_path, i=[x[0] for x in keys], j=[x[1] for x in keys], A=np.array([motion[x][0] for x in keys]),
             n=[motion[x][1] for x in keys])
    print(f'done {len(frames)} frames, {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
