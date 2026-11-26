"""Boxes that a satellite map must cover for each prepared sequence, and the zoom-19 tile counts (no download).

Per sequence: the flight box (cruise camera positions, plus 150 m for the image footprint), and squares of 25, 100
and 625 km2 centred on the flight box (each grown to contain the flight box). Tile counts are XYZ tiles (Web
Mercator, 256 px) at zoom 19 that touch the box; ``in existing map`` counts those already under
data/datasets/mars_lvig/AMtown01/maps/google_sat/19 (the AMtown 2,460 km2 map).

    env -u PYTHONPATH uv run python scripts/aerial/tile_boxes.py [--visloc]
Output: data/work/demos/aerial_datasets/tile_boxes.json (and a markdown table on stdout)
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

import numpy as np

from ellipse_recog.aerial import geo

DATA = '/home/leonard/git/ellipse-recog/data/datasets'
EXIST = f'{DATA}/mars_lvig/AMtown01/maps/google_sat/19'
OUT = '/home/leonard/git/ellipse-recog/data/work/demos/aerial_datasets'
Z = 19


def tile_range(lat0, lon0, lat1, lon1, z=Z):
    x0, y1 = geo.latlon_to_pixel(lat0, lon0, z)
    x1, y0 = geo.latlon_to_pixel(lat1, lon1, z)
    return int(x0 // 256), int(y0 // 256), int(x1 // 256), int(y1 // 256)


def count(tr):
    x0, y0, x1, y1 = tr
    return (x1 - x0 + 1) * (y1 - y0 + 1)


def existing_range():
    xs = sorted(int(os.path.basename(p)) for p in glob.glob(f'{EXIST}/*'))
    if not xs:
        return None
    ys = sorted(int(os.path.basename(p)[:-4]) for p in glob.glob(f'{EXIST}/{xs[0]}/*.jpg'))
    return xs[0], ys[0], xs[-1], ys[-1]


def inter(a, b):
    if a is None:
        return 0
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    return max(0, x1 - x0 + 1) * max(0, y1 - y0 + 1)


def boxes(lat, lon, margin_m=150.0):
    """lat/lon arrays of camera positions -> dict of boxes (lat0, lon0, lat1, lon1)."""
    la0, la1, lo0, lo1 = lat.min(), lat.max(), lon.min(), lon.max()
    mlat = margin_m / 111_320.0
    mlon = margin_m / (111_320.0 * math.cos(math.radians(0.5 * (la0 + la1))))
    out = {'flight': (la0 - mlat, lo0 - mlon, la1 + mlat, lo1 + mlon)}
    cl, co = 0.5 * (la0 + la1), 0.5 * (lo0 + lo1)
    for km2 in (25, 100, 625):
        half = 500.0 * math.sqrt(km2)
        hl = half / 111_320.0
        ho = half / (111_320.0 * math.cos(math.radians(cl)))
        f = out['flight']
        out[f'{km2}km2'] = (min(cl - hl, f[0]), min(co - ho, f[1]), max(cl + hl, f[2]), max(co + ho, f[3]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--visloc', action='store_true', help='also the UAV-VisLoc flights (from their tables)')
    a = ap.parse_args()
    ex = existing_range()
    res = {}
    for p in sorted(glob.glob(f'{DATA}/mars_lvig/*/frames_uavscenes.npz')):
        z = np.load(p)
        c = z['cruise'] & z['ok']
        res[str(z['seq'])] = boxes(z['lat'][c], z['lon'][c])
    vp = f'{DATA}/vpair/frames_vpair.npz'
    if os.path.exists(vp):
        z = np.load(vp)
        res['VPAIR (whole flight)'] = boxes(z['lat'], z['lon'], margin_m=300.0)
        for g in np.unique(z['segment']):
            s = z['segment'] == g
            res[f'VPAIR segment {g}'] = boxes(z['lat'][s], z['lon'][s], margin_m=300.0)
    if a.visloc:
        import pandas as pd
        for p in sorted(glob.glob(f'{DATA}/uav_visloc/*/frames.csv')):
            d = pd.read_csv(p)
            res['visloc' + os.path.basename(os.path.dirname(p))] = boxes(d['lat'].to_numpy(), d['lon'].to_numpy())
    table = {}
    print('| sequence | flight box lat0, lon0, lat1, lon1 | tiles flight | 25 km2 | 100 km2 | 625 km2 | of these in the existing map (625 km2) |')
    print('|---|---|---|---|---|---|---|')
    for seq, b in res.items():
        row = {k: dict(box=[round(v, 6) for v in bb], tiles=count(tile_range(*bb)),
                       in_existing=inter(ex, tile_range(*bb))) for k, bb in b.items()}
        table[seq] = row
        f = row['flight']['box']
        print(f"| {seq} | {f[0]:.5f}, {f[1]:.5f}, {f[2]:.5f}, {f[3]:.5f} | {row['flight']['tiles']:,} | "
              f"{row['25km2']['tiles']:,} | {row['100km2']['tiles']:,} | {row['625km2']['tiles']:,} | "
              f"{row['625km2']['in_existing']:,} |")
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(zoom=Z, existing_map_tile_range=ex, sequences=table), open(f'{OUT}/tile_boxes.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
