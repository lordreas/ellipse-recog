"""Truth check by eye: map data drawn into the levelled drone image with the true similarity.

Map data: Microsoft building footprints (always) and, if present, the satellite raster (side by side).
    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/overlay_truth.py [frame ...]
Output: data/work/demos/aerial/fig/truth_overlay_<frame>.png
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

from ellipse_recog.aerial import buildings
from ellipse_recog.aerial.camera import query_to_pixels
from ellipse_recog.aerial.data import OUT, Frames, Mount


def draw_buildings(img, b, R, t, s, nad, gsd, color=(0, 255, 255)):
    st, P = b['outline_start'], b['outline']
    c = b['centroid']
    q_c = ((c - t) @ R) / s
    near = np.abs(q_c).max(1) < 120
    for k in np.flatnonzero(near):
        p = P[st[k]:st[k + 1]]
        q = ((p - t) @ R) / s
        uv = query_to_pixels(q, nad, gsd)
        cv2.polylines(img, [np.round(uv * 4).astype(np.int32)], True, color, 1, cv2.LINE_AA, shift=2)
    return int(near.sum())


def scale_bar(img, gsd, metres=20, color=(255, 255, 255)):
    h = img.shape[0]
    L = int(round(metres / gsd))
    cv2.rectangle(img, (8, h - 22), (12 + L, h - 6), (0, 0, 0), -1)
    cv2.line(img, (10, h - 12), (10 + L, h - 12), color, 3)
    cv2.putText(img, f'{metres} m', (12, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('frames', nargs='*', type=int)
    ap.add_argument('--gsd', type=float, default=0.2)
    a = ap.parse_args()
    F, M = Frames(), Mount.load()
    b = buildings.load()
    os.makedirs(f'{OUT}/fig', exist_ok=True)
    frames = a.frames or list(np.linspace(np.flatnonzero(F.ok)[200], np.flatnonzero(F.ok)[-200], 5).astype(int))
    for i in frames:
        H = float(F.agl[i])
        img, valid, nad = F.query_image(i, M, a.gsd, H)
        R, t, s = F.true_similarity(i, M, H)
        n = draw_buildings(img, b, R, t, s, nad, a.gsd)
        # north arrow from the truth (figure only)
        north = R.T @ np.array([0.0, 1.0])
        c0 = np.array([img.shape[1] - 30, 40])
        tip = c0 + 22 * np.array([north[0], -north[1]])
        cv2.arrowedLine(img, tuple(int(v) for v in c0), tuple(int(v) for v in tip), (255, 255, 255), 2, tipLength=0.3)
        cv2.putText(img, 'N', (int(tip[0]) - 4, int(tip[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        scale_bar(img, a.gsd)
        cv2.putText(img, f'frame {i}  tilt {F.tilt_deg(i, M):.1f} deg  H {H:.1f} m  buildings {n}', (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(f'{OUT}/fig/truth_overlay_{i}.png', img)
        print(i, n, img.shape)


if __name__ == '__main__':
    main()
