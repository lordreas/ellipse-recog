"""Terrain elevation of San Francisco for the diagnosis (choice of a flat study area, slope per panorama).

Source: Tilezen/Mapzen terrain tiles (terrarium encoding, zoom 15, about 3.8 m per pixel; for the USA
from USGS 3DEP), public on AWS (s3://elevation-tiles-prod), downloaded to data/datasets/terrain_tiles.
Never used by the method; the ground-plane range of the front-end assumes flat ground, and the slope
explains where that assumption fails.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from data import REPO

DIR = REPO / 'data' / 'datasets' / 'terrain_tiles' / 'terrarium15'
Z = 15


@lru_cache(maxsize=1)
def mosaic():
    import cv2
    files = sorted(DIR.glob('*_*.png'))
    xs = sorted({int(f.stem.split('_')[0]) for f in files})
    ys = sorted({int(f.stem.split('_')[1]) for f in files})
    H = np.full((256 * len(ys), 256 * len(xs)), np.nan, np.float32)
    for f in files:
        x, y = map(int, f.stem.split('_'))
        im = cv2.imread(str(f))[:, :, ::-1].astype(np.float32)
        e = im[..., 0] * 256 + im[..., 1] + im[..., 2] / 256 - 32768
        H[(y - ys[0]) * 256:(y - ys[0] + 1) * 256, (x - xs[0]) * 256:(x - xs[0] + 1) * 256] = e
    return H, xs[0], ys[0]


def _px(lat, lon):
    lat = np.radians(np.asarray(lat, np.float64))
    n = 2 ** Z * 256
    px = (np.asarray(lon) + 180) / 360 * n
    py = (1 - np.log(np.tan(lat) + 1 / np.cos(lat)) / np.pi) / 2 * n
    return px, py


def elevation(lat, lon):
    from scipy.ndimage import map_coordinates
    H, x0, y0 = mosaic()
    px, py = _px(lat, lon)
    return map_coordinates(H, [py - y0 * 256 - 0.5, px - x0 * 256 - 0.5], order=1, mode='nearest')


def slope(lat, lon, radius_m: float = 15.0):
    """Terrain slope (rise over run) from the elevation at +-radius east-west and north-south."""
    lat = np.asarray(lat, np.float64)
    lon = np.asarray(lon, np.float64)
    dlat = radius_m / 111_195.0
    dlon = dlat / np.cos(np.radians(lat))
    ge = (elevation(lat, lon + dlon) - elevation(lat, lon - dlon)) / (2 * radius_m)
    gn = (elevation(lat + dlat, lon) - elevation(lat - dlat, lon)) / (2 * radius_m)
    return np.hypot(ge, gn), ge, gn
