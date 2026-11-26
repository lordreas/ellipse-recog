"""VPAIR heading and scale check without any map: image motion between consecutive images against the GNSS/INS motion.

For a pair (i, i+1) both images are levelled with the truth tilt (heading removed) at 1 m per pixel for the truth
height; SIFT + RANSAC similarity gives the shift b of the nadir point of i in image i+1 (query frame, metres). With
the truth, ``R_i^T (t_{i+1} - t_i) = -b``: the angle between the GNSS step and ``-b`` is the camera heading from the
motion, compared with the truth heading; the length ratio checks the height above ground (scale). Truth side only.

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/vpair_motion.py --n 150
"""
from __future__ import annotations

import argparse
import json
import math

import cv2
import numpy as np

from ellipse_recog.aerial import camera as C
from ellipse_recog.aerial import vpair as V

OUT = '/home/leonard/git/ellipse-recog/data/work/demos/aerial_datasets/oracle/vpair_motion.json'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=150)
    ap.add_argument('--gsd', type=float, default=1.0)
    a = ap.parse_args()
    Fr = V.VpairFrames()
    idx = np.flatnonzero(Fr.ok[:-1] & Fr.ok[1:])
    pick = idx[np.linspace(0, len(idx) - 1, min(a.n, len(idx))).astype(int)]
    sift = cv2.SIFT_create(3000)
    rows = []
    for i in pick:
        j = i + 1
        ims = []
        for k in (i, j):
            img, valid, nad = Fr.query_image(int(k), None, a.gsd, float(Fr.agl[k]))
            ims.append((cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), nad))
        (ga, na), (gb, nb) = ims
        ka, da = sift.detectAndCompute(ga, None)
        kb, db = sift.detectAndCompute(gb, None)
        if da is None or db is None or len(ka) < 30 or len(kb) < 30:
            continue
        m = cv2.BFMatcher().knnMatch(da, db, k=2)
        g = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
        if len(g) < 25:
            continue
        pa = np.array([ka[x.queryIdx].pt for x in g])
        pb = np.array([kb[x.trainIdx].pt for x in g])
        A, inl = cv2.estimateAffinePartial2D(pa, pb, ransacReprojThreshold=3.0)
        if A is None or inl.sum() < 20:
            continue
        ub = A[:, :2] @ na + A[:, 2]                     # nadir pixel of i in image j
        b = C.pixels_to_query(ub[None], nb, a.gsd)[0]     # its query coordinates in j (metres)
        d_en = Fr.enu[j, :2] - Fr.enu[i, :2]
        th_m = math.atan2(d_en[1], d_en[0]) - math.atan2(-b[1], -b[0])
        th_t = float(C.camera_heading_tilt(Fr.R[i])[0])
        dth = math.degrees(math.atan2(math.sin(th_m - th_t), math.cos(th_m - th_t)))
        ratio = float(np.linalg.norm(b) / max(np.linalg.norm(d_en), 1e-9))
        rows.append((int(i), dth, ratio, int(inl.sum()), float(np.linalg.norm(d_en)), Fr.tilt_deg(int(i))))
    r = np.array(rows, float)
    level = r[:, 5] < 8
    S = dict(pairs=len(r), level_pairs=int(level.sum()),
             heading_motion_minus_truth_median_deg=float(np.median(r[level, 1])),
             heading_mad_deg=float(np.median(np.abs(r[level, 1] - np.median(r[level, 1])))),
             image_over_gnss_step_median=float(np.median(r[level, 2])),
             image_over_gnss_step_p10_p90=[float(np.percentile(r[level, 2], 10)), float(np.percentile(r[level, 2], 90))],
             note='heading from image motion and the GNSS step minus the truth heading (pairs with tilt < 8 deg); '
                  'step ratio 1 = the depth-render height gives the right scale')
    json.dump(S, open(OUT, 'w'), indent=1)
    print(json.dumps(S, indent=1))


if __name__ == '__main__':
    main()
