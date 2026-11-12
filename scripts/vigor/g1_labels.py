"""Label accuracy (G1): offset between the labelled panorama position and the satellite mosaic, measured by
dense correlation of the road-marking response of the panorama top view against the mosaic.

    env -u PYTHONPATH uv run python scripts/vigor/g1_labels.py --area m1 --n 150

Diagnosis with ground truth (the true heading is used; nothing here is part of the method). For each
panorama: top view of the turned panorama (ground pixels within 14 m), white top-hat clipped at 120;
the mosaic around the labelled position in the query frame at the true heading, radius + 8 m; normalised
cross-correlation over shifts (template matching) for camera-height scales 0.85-1.15 and heading offsets
of -2, 0, +2 deg. Output: ``labels_<area>.csv`` (best shift east/north in metres, scale, peak NCC, NCC of the
second peak at least 2 m away) and a scatter figure.
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import pandas as pd

import data as D
import landmarks as LM
import mosaic
import pano
import seg

RANGE = 14.0
SEARCH = 8.0


def response(img, res, valid=None):
    _, th, _ = LM.marking_mask(img, res, None)
    r = np.clip(th, 0, 120).astype(np.float32)
    if valid is not None:
        r[~valid] = 0
    return r


def measure(row, area, res=0.1):
    img, k, delta = pano.load(row.file)
    lab = seg.load(row.pid)
    out = []
    S_cache = {}
    for dth in (-2.0, 0.0, 2.0):
        th = delta + np.radians(dth)
        sv = mosaic.view(area, [row.x, row.y], th, RANGE + SEARCH, res)
        S = response(sv, res, sv.max(-1) > 0)
        for s in (0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15):
            tv, tl, valid = LM.pano_top_view(img, lab, RANGE, res, pano.CAM_H * s)
            n = tv.shape[0]
            c = (np.arange(n) + 0.5) * res - RANGE
            X, Y = np.meshgrid(c, -c)
            ok = np.isin(tl, seg.GROUND) & valid & (np.hypot(X, Y) <= RANGE)
            Q = response(tv, res, ok)
            if Q.sum() < 50 * 120:
                continue
            ncc = cv2.matchTemplate(S, Q, cv2.TM_CCORR_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(ncc)
            out.append((mx, dth, s, loc, ncc))
    if not out:
        return None
    mx, dth, s, loc, ncc = max(out, key=lambda z: z[0])
    # shift of the query-frame origin in the query frame, then into east/north
    off = SEARCH / res
    dx = (loc[0] - off) * res
    dy = -(loc[1] - off) * res
    th = delta + np.radians(dth)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    de, dn = R @ [dx, dy]
    # second peak at least 2 m away
    m2 = ncc.copy()
    r2 = int(2.0 / res)
    m2[max(loc[1] - r2, 0):loc[1] + r2 + 1, max(loc[0] - r2, 0):loc[0] + r2 + 1] = 0
    return dict(pid=row.pid, de=de, dn=dn, scale=s, dheading=dth, ncc=mx, ncc2=float(m2.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--area', default='m1')
    ap.add_argument('--n', type=int, default=150)
    ap.add_argument('--pids', default='')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    P = pd.read_csv(D.OUT / f'panos_{a.area}.csv')
    A = D.load_area(a.area)
    lim = A['box'][1] - 30
    P = P[P.in_map & (P.x.abs() < lim) & (P.y.abs() < lim)]
    P = P[[seg.path(p).exists() for p in P.pid]]
    if a.pids:
        P = P[P.pid.isin(pd.read_csv(a.pids).pid)].iloc[:a.n]
    else:
        P = P[~P.vigor_test].sort_values('pid').iloc[:a.n]
    rows = []
    for i, (_, r) in enumerate(P.iterrows()):
        z = measure(r, a.area)
        if z:
            z['slope'] = r.slope
            rows.append(z)
        if i % 20 == 0:
            print(i, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(D.OUT / f'labels_{a.area}{a.tag}.csv', index=False)
    good = df[(df.ncc - df.ncc2) > 0.03]
    print(f'{len(df)} measured, {len(good)} with a clear peak (ncc - ncc2 > 0.03)')
    for name, d in (('all', df), ('clear', good)):
        e = np.hypot(d.de, d.dn)
        print(name, 'offset median', np.median(e).round(2), 'q75', np.quantile(e, .75).round(2), 'q90',
              np.quantile(e, .9).round(2), 'mean de, dn', d.de.mean().round(2), d.dn.mean().round(2),
              'median scale', d.scale.median())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    ax[0].scatter(df.de, df.dn, s=8, c='0.6', label='all')
    ax[0].scatter(good.de, good.dn, s=10, c='r', label='clear peak')
    ax[0].set_aspect('equal')
    ax[0].grid(True)
    ax[0].set_xlabel('east offset (m)')
    ax[0].set_ylabel('north offset (m)')
    ax[0].legend()
    ax[1].hist(np.hypot(good.de, good.dn), bins=30)
    ax[1].set_xlabel('label offset (m), clear peaks')
    fig.savefig(D.OUT / 'fig' / f'g1_{a.area}{a.tag}_label_offsets.png', dpi=100, bbox_inches='tight')


if __name__ == '__main__':
    main()
