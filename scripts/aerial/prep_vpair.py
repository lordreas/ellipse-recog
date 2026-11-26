"""Frame table of VPAIR (``data/datasets/vpair/frames_vpair.npz``) and the ORACLE check of its truth against the
dataset's own reference renders. Truth side only.

Frame table: camera pose in a local ENU frame (origin ``ORIGIN``), rotation from ``poses.csv`` roll / pitch / yaw and
``camera_calibration.yaml`` (conventions in ``aerial/vpair.py``), height above ground = median depth of the central
20% x 20% of the reference render (nadir, at the query position, Geobasis NRW surface model incl. buildings and trees).
Query list: every k-th image so that the flight gives about 300 queries; segments of about 10 km for a split.

Check (``--check N``): N queries, levelled with the truth tilt, turned north-up with the truth heading and resampled at
1 m per pixel; the reference render resampled the same way (flat ground at the central depth); gradient correlation
over a turn of -10..10 deg (1 deg steps) and shifts of +-40 m. Right conventions give a turn near 0 and a small shift
(GNSS/INS position against the orthophoto georeference).

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/prep_vpair.py --check 60
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import zipfile

import cv2
import numpy as np
import pandas as pd

from ellipse_recog.aerial import camera as C
from ellipse_recog.aerial import geo
from ellipse_recog.aerial import vpair as V

ORIGIN = (50.65, 7.10, 0.0)          # near the middle of the VPAIR track (Bonn - Eifel)
OUT = '/home/leonard/git/ellipse-recog/data/work/demos/aerial_datasets/oracle'


def grad(img):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def north_up_query(Fr, i, half, gsd, turn_deg=0.0):
    """North-up patch around the camera nadir point, from the levelled query (truth tilt, heading + turn)."""
    H = float(Fr.agl[i])
    img, valid, nad = Fr.query_image(i, None, 0.5, H)
    R, t, s = Fr.true_similarity(i, None, H)
    a = math.radians(turn_deg)
    R = C.rot2(a) @ R
    n = int(round(2 * half / gsd))
    e = -half + (np.arange(n) + 0.5) * gsd
    E, N = np.meshgrid(e, -e)
    q = (np.stack([E, N], -1).reshape(-1, 2) @ R) / s
    uv = C.query_to_pixels(q, nad, 0.5).reshape(n, n, 2).astype(np.float32)
    return cv2.remap(img, uv[..., 0], uv[..., 1], cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def north_up_ref(ref, depth, half, gsd):
    """North-up patch of the reference render (nadir, north-up, same pinhole), flat ground at the central depth."""
    h, w = ref.shape[:2]
    d = float(np.median(depth[int(0.4 * h):int(0.6 * h), int(0.4 * w):int(0.6 * w)]))
    n = int(round(2 * half / gsd))
    e = -half + (np.arange(n) + 0.5) * gsd
    E, N = np.meshgrid(e, -e)
    u = (E * V.K[0, 0] / d + V.K[0, 2]).astype(np.float32)
    v = (-N * V.K[1, 1] / d + V.K[1, 2]).astype(np.float32)
    return cv2.remap(ref, u, v, cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', default=V.ZIP)
    ap.add_argument('--check', type=int, default=0)
    ap.add_argument('--target-queries', type=int, default=300)
    a = ap.parse_args()
    zf = zipfile.ZipFile(a.zip)
    d = pd.read_csv(io.BytesIO(zf.read('poses.csv')))
    n = len(d)
    lat, lon, alt = d['lat'].to_numpy(), d['lon'].to_numpy(), d['altitude'].to_numpy()
    enu = geo.geodetic_to_enu(lat, lon, alt, ORIGIN)
    R = np.stack([V.R_enu_cam(r, p, y) for r, p, y in zip(d['roll'], d['pitch'], d['yaw'])])
    theta, tilt = C.camera_heading_tilt(R)
    agl = np.full(n, np.nan)
    agl_full = np.full(n, np.nan)
    for i, name in enumerate(d['filename']):
        dep = np.load(io.BytesIO(zf.read(f'reference_views/depth_{name[:-4]}.npy')))
        h, w = dep.shape[:2]
        c = dep[int(0.4 * h):int(0.6 * h), int(0.4 * w):int(0.6 * w)]
        c = c[np.isfinite(c) & (c > 0)]
        agl[i] = float(np.median(c)) if c.size else np.nan
        f = dep[np.isfinite(dep) & (dep > 0)]
        agl_full[i] = float(np.median(f)) if f.size else np.nan
    step = np.r_[0.0, np.linalg.norm(np.diff(enu[:, :2], axis=0), axis=1)]
    dist = np.cumsum(step)
    every = max(1, int(round(np.isfinite(agl).sum() / a.target_queries)))
    segment = (dist // 10_000).astype(int)
    np.savez(f'{V.DATA}/frames_vpair.npz', name=d['filename'].to_numpy().astype(str), lat=lat, lon=lon, alt=alt,
             enu=enu, R_enu_cam=R, heading=theta, tilt=tilt, agl=agl, agl_full=agl_full, dist_m=dist, segment=segment,
             origin=np.array(ORIGIN), query_every=every)
    Fr = V.VpairFrames()
    qs = Fr.queries()
    with open(f'{V.DATA}/queries.csv', 'w') as fq:
        fq.write('index,name,segment,east,north,agl\n')
        for i in qs:
            fq.write(f'{i},{Fr.z["name"][i]},{segment[i]},{enu[i, 0]:.2f},{enu[i, 1]:.2f},{agl[i]:.1f}\n')
    gaps = step[1:]
    S = dict(images=n, with_agl=int(np.isfinite(agl).sum()), path_km=float(dist[-1] / 1000),
             step_median_m=float(np.median(gaps)), step_max_m=float(gaps.max()),
             agl_median=float(np.nanmedian(agl)), agl_p5_p95=[float(np.nanpercentile(agl, 5)), float(np.nanpercentile(agl, 95))],
             alt_median=float(np.median(alt)), tilt_median=float(np.median(tilt)), tilt_p95=float(np.percentile(tilt, 95)),
             query_every=every, queries=int(len(qs)), segments_10km=int(segment.max() + 1),
             bbox_latlon=[float(lat.min()), float(lon.min()), float(lat.max()), float(lon.max())],
             bbox_en=[float(enu[:, 0].min()), float(enu[:, 1].min()), float(enu[:, 0].max()), float(enu[:, 1].max())],
             origin=list(ORIGIN))
    json.dump(S, open(f'{V.DATA}/prep_summary.json', 'w'), indent=1)
    print(json.dumps(S))
    if a.check:
        os.makedirs(f'{OUT}/fig', exist_ok=True)
        pick = qs[np.linspace(0, len(qs) - 1, min(a.check, len(qs))).astype(int)]
        gsd, half, srch = 1.0, 120.0, 40.0
        m = int(srch / gsd)
        rows = []
        for k, i in enumerate(pick):
            name = Fr.z['name'][i]
            ref = Fr.reference(i)
            dep = np.load(io.BytesIO(zf.read(f'reference_views/depth_{name[:-4]}.npy')))
            pr = north_up_ref(ref, dep, half + srch, gsd)
            best = None
            for turn in range(-10, 11):
                pq = north_up_query(Fr, i, half, gsd, turn)
                res = cv2.matchTemplate(grad(pr), grad(pq), cv2.TM_CCOEFF_NORMED)
                _, pk, _, loc = cv2.minMaxLoc(res)
                if best is None or pk > best[0]:
                    r2 = res.copy()
                    cv2.circle(r2, loc, 6, -1.0, -1)
                    best = (pk, float(r2.max()), turn, (loc[0] - m) * gsd, -(loc[1] - m) * gsd)
            rows.append((int(i),) + tuple(best))
            if k % max(1, len(pick) // 4) == 0:
                pq = north_up_query(Fr, i, half, gsd, 0)
                pr0 = pr[m:m + pq.shape[0], m:m + pq.shape[1]]
                cb = ((np.arange(pq.shape[0])[:, None] // 30 + np.arange(pq.shape[1])[None, :] // 30) % 2).astype(bool)
                bl = pq.copy()
                bl[cb] = pr0[cb]
                cv2.imwrite(f'{OUT}/fig/vpair_overlay_{i}.jpg', np.concatenate([pq, pr0, bl], 1))
        r = np.array(rows, float)
        np.savetxt(f'{OUT}/vpair_check.csv', r, delimiter=',', fmt='%.3f',
                   header='index,ncc_peak,ncc_second,turn_deg,d_east,d_north', comments='')
        conf = (r[:, 1] > 0.2) & (r[:, 1] > 1.2 * r[:, 2])
        C_ = dict(frames=len(r), confident=int(conf.sum()), turn_median_deg=float(np.median(r[conf, 3])) if conf.any() else None,
                  turn_abs_le_2deg=int((np.abs(r[conf, 3]) <= 2).sum()),
                  offset_median_en=np.median(r[conf, 4:6], 0).round(2).tolist() if conf.any() else None,
                  offset_abs_median_m=float(np.median(np.linalg.norm(r[conf, 4:6], axis=1))) if conf.any() else None,
                  offset_abs_p90_m=float(np.percentile(np.linalg.norm(r[conf, 4:6], axis=1), 90)) if conf.any() else None,
                  meaning='render minus query position of the same ground (east, north), and the extra turn of the query that fits best')
        json.dump(C_, open(f'{OUT}/vpair_check.json', 'w'), indent=1)
        print(json.dumps(C_))


if __name__ == '__main__':
    main()
