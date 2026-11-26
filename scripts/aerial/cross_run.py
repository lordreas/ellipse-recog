"""Truth check between two runs over the same ground (no satellite tiles needed). For frames of run A, the frame of
run B with the nearest camera position is taken; both levelled images are resampled north-up at the true poses
around the position of A, and the offset of B against A is measured by normalised cross-correlation of the gradient
magnitudes within +-``--search`` m. If both truths are right, the offsets are small (relief displacement from
different view points adds up to a few metres on roofs). Uses the truth: evaluation and diagnosis only.

    env -u PYTHONPATH uv run python scripts/aerial/cross_run.py AMtown02 AMtown01 --n 40
Output: data/work/demos/aerial_datasets/oracle/cross_<A>_<B>.csv and a summary line
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ellipse_recog.aerial import camera as C
from ellipse_recog.aerial import uavscenes as U

OUT = '/home/leonard/git/ellipse-recog/data/work/demos/aerial_datasets/oracle'


def north_up(F, i, centre_en, half, gsd, qgsd=0.25):
    """North-up patch (+-half m around centre_en, gsd m per px) sampled from the levelled image of frame i."""
    H = float(F.agl[i])
    img, valid, nad = F.query_image(int(i), None, qgsd, H)
    R, t, s = F.true_similarity(int(i), None, H)
    n = int(round(2 * half / gsd))
    e = centre_en[0] - half + (np.arange(n) + 0.5) * gsd
    no = centre_en[1] + half - (np.arange(n) + 0.5) * gsd
    E, N = np.meshgrid(e, no)
    p = np.stack([E, N], -1).reshape(-1, 2)
    q = ((p - t) @ R) / s
    uv = C.query_to_pixels(q, nad, qgsd).reshape(n, n, 2).astype(np.float32)
    out = cv2.remap(img, uv[..., 0], uv[..., 1], cv2.INTER_AREA if gsd > qgsd else cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ok = cv2.remap(valid.astype(np.uint8) * 255, uv[..., 0], uv[..., 1], cv2.INTER_NEAREST,
                   borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return out, ok


def grad(img):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--n', type=int, default=40)
    ap.add_argument('--gsd', type=float, default=0.5)
    ap.add_argument('--half', type=float, default=35.0, help='half size of the compared patch (m)')
    ap.add_argument('--search', type=float, default=15.0)
    ap.add_argument('--max-dist', type=float, default=10.0, help='largest distance between the two camera positions (m)')
    a = ap.parse_args()
    A, B = U.SeqFrames(a.a), U.SeqFrames(a.b)
    if A.origin != B.origin:
        raise SystemExit('different areas')
    qa = A.queries()
    qb = np.flatnonzero(B.ok & B.z['cruise'])
    tree = cKDTree(B.enu[qb, :2])
    pick = qa[np.linspace(0, len(qa) - 1, min(a.n, len(qa))).astype(int)]
    rows = []
    m = int(round(a.search / a.gsd))
    for i in pick:
        d, k = tree.query(A.enu[i, :2])
        if d > a.max_dist:
            continue
        j = qb[k]
        c = A.enu[i, :2]
        pa, oka = north_up(A, i, c, a.half, a.gsd)
        pb, okb = north_up(B, j, c, a.half + a.search, a.gsd)
        if oka.mean() < 0.9 or okb.mean() < 0.9:
            continue
        res = cv2.matchTemplate(grad(pb), grad(pa), cv2.TM_CCOEFF_NORMED)
        _, pk, _, loc = cv2.minMaxLoc(res)
        r2 = res.copy()
        cv2.circle(r2, loc, 6, -1.0, -1)
        off = np.array([(loc[0] - m) * a.gsd, -(loc[1] - m) * a.gsd])   # B position minus A position (east, north)
        dh = np.degrees(np.angle(np.exp(1j * (B.z['heading'][j] - A.z['heading'][i]))))
        rows.append((int(i), int(j), float(d), float(dh), float(pk), float(r2.max()), off[0], off[1]))
    r = np.array(rows, float)
    os.makedirs(OUT, exist_ok=True)
    np.savetxt(f'{OUT}/cross_{a.a}_{a.b}.csv', r, delimiter=',', fmt='%.3f',
               header='frame_a,frame_b,camera_distance,heading_b_minus_a,ncc_peak,ncc_second,d_east,d_north', comments='')
    conf = (r[:, 4] > 0.3) & (r[:, 4] > 1.2 * r[:, 5]) if len(r) else np.zeros(0, bool)
    d = r[conf, 6:8]
    S = dict(a=a.a, b=a.b, pairs=len(r), confident=int(conf.sum()),
             median_offset_en=np.median(d, 0).round(2).tolist() if len(d) else None,
             median_abs_offset_m=float(np.median(np.linalg.norm(d, axis=1))) if len(d) else None,
             p90_abs_offset_m=float(np.percentile(np.linalg.norm(d, axis=1), 90)) if len(d) else None)
    json.dump(S, open(f'{OUT}/cross_{a.a}_{a.b}.json', 'w'), indent=1)
    print(json.dumps(S))


if __name__ == '__main__':
    main()
