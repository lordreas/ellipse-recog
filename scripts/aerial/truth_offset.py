"""Systematic offset between the drone landmarks placed with the truth and the map landmarks (tune part only).

For every tune query the roof centroids are moved into the map with the true similarity; each takes its nearest
map centroid within ``--gate`` m. The median offset in east-north tells a georeference shift of the map against RTK;
the median offset in the camera frame tells a tilt of the mount. Truth side only.

    scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/truth_offset.py
"""
from __future__ import annotations

import argparse
import sys
import os
import tomllib

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import part_frames  # noqa: E402

from ellipse_recog.aerial import maps as MP  # noqa: E402
from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial.data import Frames, Mount  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default='seg_roof30')
    ap.add_argument('--map', default='msb')
    ap.add_argument('--gate', type=float, default=6.0)
    ap.add_argument('--save', action='store_true', help='write shift_en and shift_q to mount.json')
    a = ap.parse_args()
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    F, M = Frames(), Mount.load()
    M.shift_en, M.shift_q = (0.0, 0.0), (0.0, 0.0)  # fit from the RTK + attitude + mount truth alone
    frames = part_frames(F, 'tune', Q.cached_frames())
    mp = MP.build_map(a.map, 500)
    tree = cKDTree(mp.x)
    d_en, d_cam, r, Rs = [], [], [], []
    for i in frames:
        q, _, _ = Q.frame_points(int(i), V[a.variant])
        if not len(q):
            continue
        R, t, s = F.true_similarity(int(i), M, 80.0)
        p = s * q @ R.T + t
        dist, j = tree.query(p, distance_upper_bound=a.gate)
        ok = np.isfinite(dist)
        d = mp.x[j[ok]] - p[ok]
        d_en.append(d)
        d_cam.append(d @ R)                           # offset in the query frame (x right, y up of the image)
        r.append(np.linalg.norm(q[ok], axis=1) * s)
        Rs.append(np.repeat(R[None], ok.sum(), 0))
    d_en, d_cam, r, Rs = np.concatenate(d_en), np.concatenate(d_cam), np.concatenate(r), np.concatenate(Rs)
    # joint robust fit d = a + R b (a: east-north shift of the map, b: shift in the query frame), Huber weights
    w = np.ones(len(d_en))
    for _ in range(20):
        A = np.zeros((2 * len(d_en), 4))
        A[0::2, 0], A[1::2, 1] = 1, 1
        A[:, 2:] = Rs.reshape(-1, 2)
        y = d_en.reshape(-1)
        sw = np.repeat(np.sqrt(w), 2)
        x = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
        res = np.linalg.norm((y - A @ x).reshape(-1, 2), axis=1)
        w = np.minimum(1.0, 1.5 / np.maximum(res, 1e-9))
    print(f'joint fit: map shift east-north {np.round(x[:2], 2)} m, nadir shift in the query frame {np.round(x[2:], 2)} m, '
          f'median residual {np.median(res):.2f} m (before {np.median(np.linalg.norm(d_en, axis=1)):.2f})')
    if a.save:
        M.shift_en, M.shift_q = tuple(float(v) for v in x[:2]), tuple(float(v) for v in x[2:])
        M.save(source=f'scripts/aerial/truth_offset.py, tune part, {a.variant} against {a.map}, {len(d_en)} pairs')
    print(f'{len(frames)} tune frames, {len(d_en)} pairs within {a.gate} m')
    print('median offset map - drone, east-north (m):', np.round(np.median(d_en, 0), 2),
          ' camera frame:', np.round(np.median(d_cam, 0), 2), ' median |offset|:', round(float(np.median(np.linalg.norm(d_en, axis=1))), 2))
    # radial part (relief displacement grows with the distance from the nadir point)
    for lo, hi in ((0, 20), (20, 40), (40, 60), (60, 90)):
        s = (r >= lo) & (r < hi)
        if s.sum() > 10:
            print(f'  distance from nadir {lo}-{hi} m: {s.sum()} pairs, median |offset| {np.median(np.linalg.norm(d_en[s], axis=1)):.2f} m')


if __name__ == '__main__':
    main()
