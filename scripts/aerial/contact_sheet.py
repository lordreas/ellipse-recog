"""Contact sheet of a prepared sequence: levelled frames (true height, 1 m per pixel) evenly spaced over the queries,
for the built-up share by eye. Figure only.

    env -u PYTHONPATH uv run python scripts/aerial/contact_sheet.py AMtown02 [--n 12]
Output: data/work/demos/aerial_datasets/fig/<seq>_sheet.jpg
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

from ellipse_recog.aerial import uavscenes as U

OUT = '/home/leonard/git/ellipse-recog/data/work/demos/aerial_datasets/fig'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('seq')
    ap.add_argument('--n', type=int, default=12)
    ap.add_argument('--gsd', type=float, default=1.0)
    ap.add_argument('--cell', type=int, default=180)
    a = ap.parse_args()
    F = U.SeqFrames(a.seq)
    qs = F.queries()
    pick = qs[np.linspace(0, len(qs) - 1, min(a.n, len(qs))).astype(int)]
    cells = []
    for i in pick:
        img, valid, nad = F.query_image(int(i), None, a.gsd, float(F.agl[i]))
        c = np.zeros((a.cell, a.cell, 3), np.uint8)
        h, w = img.shape[:2]
        y0, x0 = int(nad[1]) - a.cell // 2, int(nad[0]) - a.cell // 2
        ys, xs = max(0, y0), max(0, x0)
        ye, xe = min(h, y0 + a.cell), min(w, x0 + a.cell)
        c[ys - y0:ye - y0, xs - x0:xe - x0] = img[ys:ye, xs:xe]
        cv2.putText(c, str(int(i)), (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cells.append(c)
    while len(cells) % 4:
        cells.append(np.zeros_like(cells[0]))
    rows = [np.concatenate(cells[k:k + 4], 1) for k in range(0, len(cells), 4)]
    os.makedirs(OUT, exist_ok=True)
    cv2.imwrite(f'{OUT}/{a.seq}_sheet.jpg', np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(f'{OUT}/{a.seq}_sheet.jpg', len(pick))


if __name__ == '__main__':
    main()
