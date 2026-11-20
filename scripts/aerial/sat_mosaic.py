"""Mosaic of the student's satellite tiles in the local ENU frame (north up) and the detail check of zoom 19 / 20.

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/sat_mosaic.py
Output (tiles stay on this machine): data/work/demos/aerial/sat/mosaic_z<z>_g<gsd>.jpg + .json (extent), and the
detail numbers (high-frequency energy of z20 against z19 resampled to the same grid).
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np

from ellipse_recog.aerial import geo
from ellipse_recog.aerial import satellite as S

OUT = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work') + '/demos/aerial/sat'


def tile_extent(z: int):
    """ENU box covered by every tile of zoom z (inner box of the tile corners)."""
    d = S.STUDENT_ROOT / S.STUDENT / str(z)
    xs = sorted(int(v) for v in os.listdir(d))
    ys = sorted(int(v[:-4]) for v in os.listdir(d / str(xs[0])))
    lat0, lon0 = geo.pixel_to_latlon(xs[0] * 256, (ys[-1] + 1) * 256, z)
    lat1, lon1 = geo.pixel_to_latlon((xs[-1] + 1) * 256, ys[0] * 256, z)
    sw = geo.geodetic_to_enu(lat0, lon0, geo.ORIGIN[2])
    ne = geo.geodetic_to_enu(lat1, lon1, geo.ORIGIN[2])
    return float(sw[0]), float(sw[1]), float(ne[0]), float(ne[1]), (xs[0], xs[-1], ys[0], ys[-1])


def main():
    os.makedirs(OUT, exist_ok=True)
    info = {}
    for z in (19, 20):
        e0, n0, e1, n1, ix = tile_extent(z)
        info[z] = dict(e0=e0, n0=n0, e1=e1, n1=n1, tiles=ix, width_m=e1 - e0, height_m=n1 - n0,
                       gsd_native=float(geo.ground_resolution(geo.ORIGIN[0], z)))
        print(z, info[z])
    # usable box: inside both zooms, 2 m margin
    e0 = max(info[19]['e0'], info[20]['e0']) + 2
    n0 = max(info[19]['n0'], info[20]['n0']) + 2
    e1 = min(info[19]['e1'], info[20]['e1']) - 2
    n1 = min(info[19]['n1'], info[20]['n1']) - 2
    box = dict(e0=e0, n0=n0, e1=e1, n1=n1, km2=(e1 - e0) * (n1 - n0) / 1e6)
    json.dump(dict(zooms={str(k): v for k, v in info.items()}, box=box), open(f'{OUT}/extent.json', 'w'), indent=1)
    print('box', box)
    # detail: 120 m windows at 0.114 m from z20 and from z19 (bilinear up), energy of the Laplacian
    rng = np.random.default_rng(0)
    rows = []
    for k in range(6):
        ce = rng.uniform(e0 + 100, e1 - 100)
        cn = rng.uniform(n0 + 100, n1 - 100)
        a, _ = S.raster(S.student_cache(20), ce - 60, cn - 60, ce + 60, cn + 60, 0.114)
        b, _ = S.raster(S.student_cache(19), ce - 60, cn - 60, ce + 60, cn + 60, 0.114)
        ga, gb = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32) for x in (a, b))
        la, lb = cv2.Laplacian(ga, cv2.CV_32F).var(), cv2.Laplacian(gb, cv2.CV_32F).var()
        # shift between the two zooms (phase correlation): the same georeference?
        (dx, dy), resp = cv2.phaseCorrelate(gb, ga)
        rows.append((la / lb, dx * 0.114, dy * 0.114, resp))
    r = np.array(rows)
    print(f'z20 / z19 Laplacian energy at 0.114 m: median {np.median(r[:, 0]):.2f}; shift z20 - z19 median '
          f'({np.median(r[:, 1]):.2f}, {np.median(r[:, 2]):.2f}) m, response {np.median(r[:, 3]):.2f}')
    for z, g in ((19, 0.5),):
        img, valid = S.raster(S.student_cache(z), e0, n0, e1, n1, g)
        cv2.imwrite(f'{OUT}/mosaic_z{z}_g{g}.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        json.dump(dict(e0=e0, n1=n1, gsd=g, shape=img.shape[:2], valid=float(valid.mean())),
                  open(f'{OUT}/mosaic_z{z}_g{g}.json', 'w'))
        print('mosaic', img.shape, 'valid', valid.mean())


if __name__ == '__main__':
    main()
