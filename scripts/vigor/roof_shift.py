"""Roof shift of the satellite mosaic (the tiles are not true orthophotos): per OSM building with a height
tag, the shift of its footprint outline that best fits the image edges of the mosaic; then the shift per
metre of height (shift = height * v).

    env -u PYTHONPATH uv run python scripts/vigor/roof_shift.py --area m1

Source of footprints and heights: OSM (data/datasets/osm/sf_buildings_m1.json, ODbL). Diagnosis only.
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

import data as D
import facades
import mosaic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--area', default='m1')
    ap.add_argument('--max_shift', type=float, default=6.0)
    ap.add_argument('--limit', type=int, default=0, help='first N buildings only (memory/time test)')
    a = ap.parse_args()
    A, img = mosaic.load(a.area)
    F = D.Frame(A['frame']['lat0'], A['frame']['lon0'])
    res = mosaic.m_per_px(A)
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gm = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    H, W = g.shape
    S = int(round(a.max_shift / res))
    rows = []
    for e in json.load(open(facades.SRC))['elements']:
        if e['type'] != 'way' or 'geometry' not in e:
            continue
        try:
            h = float(str(e.get('tags', {}).get('height', 'nan')).split()[0])
        except ValueError:
            continue
        if not np.isfinite(h) or h < 3:
            continue
        ll = np.array([(q['lat'], q['lon']) for q in e['geometry']])
        xy = F.from_latlon(ll[:, 0], ll[:, 1])
        c, r = mosaic.to_px(A, xy)
        P = np.c_[c, r]
        x0, y0 = np.floor(P.min(0)).astype(int) - S - 2
        x1, y1 = np.ceil(P.max(0)).astype(int) + S + 2
        if x0 < 0 or y0 < 0 or x1 >= W or y1 >= H:
            continue
        area = 0.5 * abs(np.dot(xy[:-1, 0], xy[1:, 1]) - np.dot(xy[1:, 0], xy[:-1, 1]))
        if area < 40:
            continue
        win = gm[y0:y1, x0:x1]
        m = np.zeros_like(win, np.uint8)
        cv2.polylines(m, [np.round((P - [x0, y0]) * 4).astype(np.int32)], True, 1, 1, shift=2)
        ys, xs = np.nonzero(m)
        best, bs, scores = -1, None, np.zeros((2 * S + 1, 2 * S + 1))
        for dy in range(-S, S + 1):
            for dx in range(-S, S + 1):
                yy, xx = ys + dy, xs + dx
                ok = (yy >= 0) & (yy < win.shape[0]) & (xx >= 0) & (xx < win.shape[1])
                v = win[yy[ok], xx[ok]].mean()
                scores[dy + S, dx + S] = v
                if v > best:
                    best, bs = v, (dx, dy)
        # clear peak: best against the 90th percentile of all shifts
        clear = best / max(np.percentile(scores, 90), 1e-6)
        rows.append(dict(id=e['id'], height=h, area=area, de=bs[0] * res, dn=-bs[1] * res, clear=clear))
        if a.limit and len(rows) >= a.limit:
            break
    import pandas as pd
    d = pd.DataFrame(rows)
    d.to_csv(D.OUT / 'g2' / f'roof_shift_{a.area}.csv', index=False)
    c = d[(d.clear > 1.3) & (np.hypot(d.de, d.dn) < a.max_shift - 0.5)]
    # least squares shift = height * v
    v, *_ = np.linalg.lstsq(c[['height']].values, c[['de', 'dn']].values, rcond=None)
    resid = c[['de', 'dn']].values - c[['height']].values * v
    out = dict(buildings=int(len(d)), clear=int(len(c)), v_per_m=[round(float(x), 4) for x in v[0]],
               offnadir_deg=round(float(np.degrees(np.arctan(np.hypot(*v[0])))), 1),
               shift_at_10m=round(float(10 * np.hypot(*v[0])), 2),
               resid_median_m=round(float(np.median(np.hypot(*resid.T))), 2),
               height_median=float(c.height.median()), shift_median_m=round(float(np.median(np.hypot(c.de, c.dn))), 2))
    print(json.dumps(out, indent=1))
    json.dump(out, open(D.OUT / 'g2' / f'roof_shift_{a.area}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
