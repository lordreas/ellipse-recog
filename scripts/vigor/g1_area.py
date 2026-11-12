"""Step G1: study area, satellite mosaic in a local metric frame, panoramas with labelled positions.

    env -u PYTHONPATH uv run python scripts/vigor/g1_area.py --name g1 --lat 37.7395 --lon -122.4015 --size 1000

Writes to ``data/work/demos/vigor``:
- ``area_<name>.json``: frame (reference latitude/longitude, metres per Mercator pixel), box, mosaic extent;
- ``mosaic_<name>.png`` (native 0.118 m/px) and ``mosaic_<name>_small.jpg`` (1/4) with extent
  ``[xmin, xmax, ymin, ymax]`` in metres (x east, y north);
- ``panos_<name>.csv``: panoramas inside the box (and a ring of outside panoramas for "not in map"),
  with x, y, split (train = tune part, val = report part), terrain slope, in_map flag;
- ``fig/g1_<name>_positions.png`` and a zoomed figure for the check of the labels by eye.

Mosaic: every tile is placed by its centre latitude/longitude in zoom-20 Mercator pixels (one tile pixel =
one Mercator pixel, verified: neighbouring tiles agree at an integer shift of 309 px against 309.44 px
predicted, mean absolute grey difference 1.6). Each mosaic pixel is taken from the tile with the nearest
centre, so the "Google" mark in the tile corners never enters the mosaic.
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

import data as D
import dem


def build(name: str, lat: float, lon: float, size: float, ring: float = 400.0):
    F = D.Frame(lat, lon)
    h = size / 2
    box = [-h, h, -h, h]
    t = D.tiles()
    txy = F.from_latlon(t.lat.values, t.lon.values)
    sel = (np.abs(txy[:, 0]) < h + 40) & (np.abs(txy[:, 1]) < h + 40)
    T = t[sel].reset_index(drop=True)
    txy = txy[sel]
    print(f'{len(T)} tiles')
    # canvas in Mercator pixels
    mx0, my0 = F.to_merc(np.array([box[0], box[3]]))     # top-left (west, north)
    mx1, my1 = F.to_merc(np.array([box[1], box[2]]))     # bottom-right
    c0, r0 = int(np.floor(mx0)), int(np.floor(my0))
    W, H = int(np.ceil(mx1)) - c0, int(np.ceil(my1)) - r0
    mos = np.zeros((H, W, 3), np.uint8)
    best = np.full((H, W), np.inf, np.float32)
    tmx, tmy = D.merc_px(T.lat.values, T.lon.values)
    for k, f in enumerate(T.file):
        img = D.read_image(D.cached_copy(D.SAT_DIR / f, 'sat'))
        # tile pixel (row i, col j) centre at Mercator (tmx - 320 + j + 0.5, tmy - 320 + i + 0.5)
        cj, ci = int(round(tmx[k] - 320 - c0)), int(round(tmy[k] - 320 - r0))
        a0, a1 = max(ci, 0), min(ci + 640, H)
        b0, b1 = max(cj, 0), min(cj + 640, W)
        if a0 >= a1 or b0 >= b1:
            continue
        rr, cc = np.mgrid[a0:a1, b0:b1]
        d = np.maximum(np.abs(rr + 0.5 + r0 - tmy[k]), np.abs(cc + 0.5 + c0 - tmx[k])).astype(np.float32)
        win = d < best[a0:a1, b0:b1]
        sub = img[a0 - ci:a1 - ci, b0 - cj:b1 - cj]
        mos[a0:a1, b0:b1][win] = sub[win]
        best[a0:a1, b0:b1][win] = d[win]
        if k % 100 == 0:
            print(f'tile {k}/{len(T)}', flush=True)
    # extent of the canvas in metres (pixel edges)
    ext = [(c0 - F.mx0) * F.m_per_px, (c0 + W - F.mx0) * F.m_per_px,
           -(r0 + H - F.my0) * F.m_per_px, -(r0 - F.my0) * F.m_per_px]
    D.OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(D.OUT / f'mosaic_{name}.png'), mos[:, :, ::-1])
    small = cv2.resize(mos, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(D.OUT / f'mosaic_{name}_small.jpg'), small[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    # tiles table (views of the map)
    T = T.assign(x=txy[:, 0], y=txy[:, 1], merc_col=tmx - c0, merc_row=tmy - r0)
    T.to_csv(D.OUT / f'tiles_{name}.csv', index=False)
    # panoramas
    p = D.panoramas()
    pxy = F.from_latlon(p.lat.values, p.lon.values)
    inside = (np.abs(pxy[:, 0]) <= h) & (np.abs(pxy[:, 1]) <= h)
    dist_out = np.maximum(np.abs(pxy[:, 0]) - h, np.abs(pxy[:, 1]) - h)
    ring_sel = (dist_out > 100) & (dist_out < 100 + ring)
    P = p[inside | ring_sel].copy()
    P['x'], P['y'] = pxy[inside | ring_sel, 0], pxy[inside | ring_sel, 1]
    P['in_map'] = inside[inside | ring_sel]
    P['slope'], P['slope_e'], P['slope_n'] = dem.slope(P.lat.values, P.lon.values)
    P['elev'] = dem.elevation(P.lat.values, P.lon.values)
    # the nearest tile of the area (the "matching tile" of a query: fine localisation map)
    from scipy.spatial import cKDTree
    _, j = cKDTree(txy).query(P[['x', 'y']].values)
    P['tile'] = T.file.values[j]
    P.to_csv(D.OUT / f'panos_{name}.csv', index=False)
    area = dict(name=name, frame=F.to_dict(), box=box, extent=ext, mosaic=str(D.OUT / f'mosaic_{name}.png'),
                mosaic_small=str(D.OUT / f'mosaic_{name}_small.jpg'), mosaic_hw=[H, W], merc_origin=[c0, r0],
                n_tiles=int(len(T)), n_in=int(inside.sum()), n_ring=int(ring_sel.sum()),
                n_in_train=int((inside & (p.split.values == 'train')).sum()),
                n_in_val=int((inside & (p.split.values == 'val')).sum()))
    json.dump(area, open(D.OUT / f'area_{name}.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in area.items() if k.startswith('n_')}))
    return area, P


def figure(name: str):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    A = D.load_area(name)
    P = pd.read_csv(D.OUT / f'panos_{name}.csv')
    img = cv2.imread(A['mosaic_small'])[:, :, ::-1]
    (D.OUT / 'fig').mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 14))
    ax.imshow(img, extent=A['extent'])
    q = P[P.in_map]
    for sp, c in (('train', 'yellow'), ('val', 'red')):
        m = q[q.split == sp]
        ax.scatter(m.x, m.y, s=6, c=c, label=f'{sp} ({len(m)})')
    o = P[~P.in_map]
    ax.scatter(o.x, o.y, s=3, c='cyan', label=f'outside, not in map ({len(o)})')
    b = A['box']
    ax.add_patch(plt.Rectangle((b[0], b[2]), b[1] - b[0], b[3] - b[2], fill=False, ec='w', lw=1))
    ax.set_xlim(A['extent'][0] - 150, A['extent'][1] + 150)
    ax.set_ylim(A['extent'][2] - 150, A['extent'][3] + 150)
    ax.legend(loc='upper right')
    ax.set_xlabel('east (m)')
    ax.set_ylabel('north (m)')
    ax.set_title(f'study area {name}: mosaic of {A["n_tiles"]} tiles, panoramas at their labelled positions')
    fig.savefig(D.OUT / 'fig' / f'g1_{name}_positions.png', dpi=110, bbox_inches='tight')
    plt.close(fig)
    # zoomed panels at native resolution around a few intersections for the check by eye
    full = cv2.imread(A['mosaic'])[:, :, ::-1]
    H, W = full.shape[:2]
    ext = A['extent']
    rng = np.random.default_rng(0)
    centres = q.sample(6, random_state=1)[['x', 'y']].values
    fig, axs = plt.subplots(2, 3, figsize=(18, 12))
    for ax, (cx, cy) in zip(axs.ravel(), centres):
        r = 40.0
        c0 = int((cx - r - ext[0]) / (ext[1] - ext[0]) * W)
        c1 = int((cx + r - ext[0]) / (ext[1] - ext[0]) * W)
        r0 = int((ext[3] - (cy + r)) / (ext[3] - ext[2]) * H)
        r1 = int((ext[3] - (cy - r)) / (ext[3] - ext[2]) * H)
        c0, r0 = max(c0, 0), max(r0, 0)
        sub = full[r0:r1, c0:c1]
        e = [ext[0] + c0 / W * (ext[1] - ext[0]), ext[0] + c1 / W * (ext[1] - ext[0]),
             ext[3] - r1 / H * (ext[3] - ext[2]), ext[3] - r0 / H * (ext[3] - ext[2])]
        ax.imshow(sub, extent=e)
        m = q[(np.abs(q.x - cx) < r) & (np.abs(q.y - cy) < r)]
        ax.scatter(m.x, m.y, s=30, c=np.where(m.split == 'val', 'r', 'yellow'), edgecolors='k')
        ax.set_xlim(cx - r, cx + r)
        ax.set_ylim(cy - r, cy + r)
        ax.set_title(f'({cx:.0f}, {cy:.0f}) m')
    fig.savefig(D.OUT / 'fig' / f'g1_{name}_zoom.png', dpi=80, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='g1')
    ap.add_argument('--lat', type=float, default=37.7395)
    ap.add_argument('--lon', type=float, default=-122.4015)
    ap.add_argument('--size', type=float, default=1000.0)
    ap.add_argument('--figure-only', action='store_true')
    a = ap.parse_args()
    if not a.figure_only:
        build(a.name, a.lat, a.lon, a.size)
    figure(a.name)


if __name__ == '__main__':
    main()
