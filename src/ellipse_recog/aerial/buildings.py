"""Microsoft Global ML Building Footprints (ODbL; polygons detected by Microsoft in satellite imagery) in the
local ENU frame: centroid, area and outline per building."""
from __future__ import annotations

import glob
import gzip
import json
import os

import numpy as np

from . import geo

SRC = '/home/leonard/git/ellipse-recog/data/datasets/mars_lvig/buildings_ms'
WORK = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
CACHE = f'{WORK}/demos/aerial/buildings_ms_enu.npz'


def polygon_area_centroid(p: np.ndarray):
    x, y = p[:, 0], p[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    c = x * y1 - x1 * y
    a = 0.5 * c.sum()
    if abs(a) < 1e-9:
        return 0.0, p.mean(0)
    cx = ((x + x1) * c).sum() / (6 * a)
    cy = ((y + y1) * c).sum() / (6 * a)
    return abs(a), np.array([cx, cy])


def load(half_km: float = 60.0, rebuild: bool = False):
    """Buildings within a square of +-half_km around the ENU origin. Returns dict with centroid (N, 2),
    area (N,), height (N,) (-1 unknown), confidence (N,), outline_start (N + 1,), outline (M, 2)."""
    if os.path.exists(CACHE) and not rebuild:
        z = np.load(CACHE)
        return {k: z[k] for k in z.files}
    cen, area, hgt, conf, starts, pts = [], [], [], [], [0], []
    lim = half_km * 1000
    for f in sorted(glob.glob(f'{SRC}/*.csv.gz')):
        with gzip.open(f, 'rt') as fh:
            for line in fh:
                line = line.strip()
                if not line.startswith('{'):
                    continue
                d = json.loads(line)
                g = d['geometry']
                if g['type'] != 'Polygon':
                    continue
                ring = np.asarray(g['coordinates'][0], float)
                if abs(ring[0, 1] - geo.ORIGIN[0]) > half_km / 100 or abs(ring[0, 0] - geo.ORIGIN[1]) > half_km / 80:
                    continue
                e = geo.geodetic_to_enu(ring[:, 1], ring[:, 0], np.full(len(ring), geo.ORIGIN[2]))[:, :2]
                if np.abs(e[0]).max() > lim:
                    continue
                if np.allclose(e[0], e[-1]):
                    e = e[:-1]
                a, c = polygon_area_centroid(e)
                pr = d.get('properties', {})
                cen.append(c)
                area.append(a)
                hgt.append(pr.get('height', -1) if pr.get('height') is not None else -1)
                conf.append(pr.get('confidence', -1) if pr.get('confidence') is not None else -1)
                pts.append(e)
                starts.append(starts[-1] + len(e))
    out = dict(centroid=np.asarray(cen), area=np.asarray(area), height=np.asarray(hgt, float),
               confidence=np.asarray(conf, float), outline_start=np.asarray(starts, np.int64),
               outline=np.concatenate(pts) if pts else np.zeros((0, 2)))
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez(CACHE, **out)
    return out
