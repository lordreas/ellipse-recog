"""Heading of the camera on the airframe (mount angle phi) from image motion and RTK motion.

For two images 1 s apart the image-to-image similarity (SIFT, RANSAC) moves the principal point by d_img; the
RTK moves the camera by d_enu. In a level nadir view ``d_enu = (H / f) Rot(theta) flip(-d_img)``, so the camera
heading theta follows from the two directions and phi = theta - body yaw. The ratio of the lengths gives the
height above ground, a check of f and of the LiDAR height. Ground truth side only.

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/calib_mount.py
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np

from ellipse_recog.aerial import bag as B
from ellipse_recog.aerial.camera import F, K, level_homography, mount, quat_to_R, undistort_points

WORK = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
OUT = f'{WORK}/demos/aerial'


def load_gray(path, off, n, scale=0.25):
    im = B.compressed_image(B.read(path, off, n))
    a = cv2.imdecode(np.frombuffer(im['data'], np.uint8), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(a, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def main():
    import sys
    phi0 = float(sys.argv[1]) if len(sys.argv) > 1 else None
    gap = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    npairs = int(sys.argv[3]) if len(sys.argv) > 3 else 80
    fr = np.load(f'{OUT}/frames.npz')
    path = str(fr['bag'])
    enu, yaw, agl, ok = fr['enu'], fr['yaw'], fr['agl'], fr['ok']
    cruise = ok & (enu[:, 2] > np.nanmax(enu[:, 2]) - 5) & np.isfinite(agl)
    sp = np.linalg.norm(fr['vel'][:, :2], axis=1)
    cand = np.flatnonzero(cruise & (sp > 2.5))
    cand = cand[cand + gap < len(enu)]
    cand = cand[cruise[cand + gap]]
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(cand, size=min(npairs, len(cand)), replace=False))
    sift = cv2.SIFT_create(2000)
    bf = cv2.BFMatcher()
    s = 0.25
    rows = []
    for i in pick:
        j = i + gap
        a = load_gray(path, fr['offset'][i], fr['length'][i], s)
        b = load_gray(path, fr['offset'][j], fr['length'][j], s)
        ka, da = sift.detectAndCompute(a, None)
        kb, db = sift.detectAndCompute(b, None)
        if da is None or db is None:
            continue
        m = bf.knnMatch(da, db, k=2)
        good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
        if len(good) < 30:
            continue
        pa = undistort_points(np.array([ka[g.queryIdx].pt for g in good]) / s)
        pb = undistort_points(np.array([kb[g.trainIdx].pt for g in good]) / s)
        if phi0 is not None:                           # level both views with the attitude (tilt only)
            for arr, k in ((pa, i), (pb, j)):
                Hl = level_homography(quat_to_R(fr['q'][k]) @ mount(phi0))
                arr[:] = cv2.perspectiveTransform(arr.reshape(-1, 1, 2), Hl).reshape(-1, 2)
        A, inl = cv2.estimateAffinePartial2D(pa, pb, ransacReprojThreshold=4.0)
        if A is None or inl.sum() < 20:
            continue
        pp = K[:2, 2]
        d_img = pp - (A[:, :2] @ pp + A[:, 2])          # u_i - u_j at the principal point
        fl = np.array([d_img[0], -d_img[1]])
        d_enu = enu[j, :2] - enu[i, :2]
        theta = np.arctan2(d_enu[1], d_enu[0]) - np.arctan2(fl[1], fl[0])
        h_img = F * np.linalg.norm(d_enu) / np.linalg.norm(fl)
        rot_img = np.degrees(np.arctan2(A[1, 0], A[0, 0]))
        dyaw = np.degrees(np.angle(np.exp(1j * (yaw[j] - yaw[i]))))
        rows.append((i, theta, yaw[i], 0.5 * (agl[i] + agl[j]), h_img, rot_img, dyaw, int(inl.sum())))
    r = np.array(rows)
    phi = np.angle(np.exp(1j * (r[:, 1] - r[:, 2])))
    phi_mean = np.angle(np.mean(np.exp(1j * phi)))
    dev = np.degrees(np.angle(np.exp(1j * (phi - phi_mean))))
    phi_mean = phi_mean + np.radians(np.median(dev))     # robust: median of the deviations from the circular mean
    dev = np.degrees(np.angle(np.exp(1j * (phi - phi_mean))))
    ratio = r[:, 4] / r[:, 3]
    out = dict(phi_rad=float(phi_mean), phi_deg=float(np.degrees(phi_mean)), phi_sd_deg=float(dev.std()),
               phi_mad_deg=float(np.median(np.abs(dev))), pairs=len(r),
               height_ratio_median=float(np.median(ratio)), height_ratio_sd=float(ratio.std()),
               headings_deg=sorted(set(np.round(np.degrees(r[:, 2]) / 10) * 10)),
               image_rotation_vs_body_yaw_change=float(np.median(r[:, 5] + r[:, 6])))
    out.update(levelled_with_phi=phi0, gap_frames=gap)
    json.dump(out, open(f'{OUT}/calib_mount.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
