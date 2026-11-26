"""Satellite map raster for the aerial demo: XYZ tiles (Web Mercator, 256 px) -> rasters in the local ENU frame.

The tile source is chosen by the lead / user (terms of use); this module only reads tiles that are already on
disk (``<root>/<source>/<z>/<x>/<y>.<ext>``) and fetches missing ones only when ``fetch`` is called explicitly
with an allowed source. A map raster is an image whose pixel (col, row) is at ENU
``(e0 + (col + 0.5) * gsd, n1 - (row + 0.5) * gsd)``: north up, east right.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import geo

DATA = Path('/home/leonard/git/ellipse-recog/data/datasets/mars_lvig/satellite')
# Tiles of the user's student (Google imagery with a watermark; 2026-11-20): use on this machine only, never send a
# tile or a crop to an outside service, never download more. Zoom 19 (0.229 m) and 20 (0.114 m), flight area only.
STUDENT_ROOT = Path('/home/leonard/git/ellipse-recog/data/datasets/mars_lvig/AMtown01/maps')
STUDENT = 'student_tiles'


@dataclass
class Source:
    name: str
    url: str                     # template with {z} {x} {y}
    ext: str = 'jpg'
    max_zoom: int = 19
    licence: str = ''


SOURCES = {
    # Only used after the lead / user has cleared the terms of use (see docs/aerial_satellite.md).
    'esri_world_imagery': Source('esri_world_imagery',
                                 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
                                 'jpg', 19, 'Esri Master License Agreement; Esri, Vantor, Earthstar Geographics'),
}


def tile_path(root: Path, src: str, z: int, x: int, y: int, ext: str = 'jpg') -> Path:
    return root / src / str(z) / str(x) / f'{y}.{ext}'


def tiles_for_bbox(lat0, lon0, lat1, lon1, z):
    x0, y1 = latlon_tile(lat0, lon0, z)
    x1, y0 = latlon_tile(lat1, lon1, z)
    return [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]


def latlon_tile(lat, lon, z):
    x, y = geo.latlon_to_pixel(lat, lon, z)
    return int(x // 256), int(y // 256)


def fetch(source: Source, tiles, z: int, root: Path = DATA, pause: float = 0.05, user_agent: str = 'research-client/0.1',
          max_tiles: int | None = None, log=print) -> int:
    """Download missing tiles (sequential, polite). Returns the number downloaded."""
    import requests
    s = requests.Session()
    s.headers['User-Agent'] = user_agent
    n = 0
    for k, (x, y) in enumerate(tiles):
        p = tile_path(root, source.name, z, x, y, source.ext)
        if p.exists():
            continue
        if max_tiles is not None and n >= max_tiles:
            break
        p.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            try:
                r = s.get(source.url.format(z=z, x=x, y=y), timeout=20)
                if r.status_code == 200 and len(r.content) > 100:
                    tmp = p.with_suffix('.part')
                    tmp.write_bytes(r.content)
                    tmp.replace(p)
                    n += 1
                    break
                if r.status_code == 404:
                    break
            except Exception as e:                       # network hiccup: retry
                log(f'tile {z}/{x}/{y}: {e}')
            time.sleep(1.0 + 2 * attempt)
        time.sleep(pause)
        if n and n % 500 == 0:
            log(f'{n} tiles downloaded ({k + 1} of {len(tiles)} checked)')
    return n


class TileCache:
    """Decoded tiles with a small LRU (images are large: never hold many)."""

    def __init__(self, source: str, z: int, root: Path = DATA, ext: str = 'jpg', size: int = 512):
        self.source, self.z, self.root, self.ext, self.size = source, z, root, ext, size
        self._c: dict = {}

    def get(self, x: int, y: int):
        import cv2
        key = (x, y)
        if key in self._c:
            v = self._c.pop(key)
            self._c[key] = v
            return v
        p = tile_path(self.root, self.source, self.z, x, y, self.ext)
        img = cv2.imread(str(p), cv2.IMREAD_COLOR) if p.exists() else None
        self._c[key] = img
        if len(self._c) > self.size:
            self._c.pop(next(iter(self._c)))
        return img


def student_cache(z: int = 19) -> 'TileCache':
    return TileCache(STUDENT, z, STUDENT_ROOT)


def raster(cache: TileCache, e0: float, n0: float, e1: float, n1: float, gsd: float, origin=geo.ORIGIN):
    """ENU raster (north up) of the box [e0, e1] x [n0, n1] at ``gsd`` m per pixel, bilinear from the tiles.
    Returns (image uint8 HxWx3, valid mask)."""
    import cv2
    w = int(math.ceil((e1 - e0) / gsd))
    h = int(math.ceil((n1 - n0) / gsd))
    cols = e0 + (np.arange(w) + 0.5) * gsd
    rows = n1 - (np.arange(h) + 0.5) * gsd
    E, N = np.meshgrid(cols, rows)
    lat, lon, _ = geo.enu_to_geodetic(E.ravel(), N.ravel(), np.zeros(E.size), origin)
    px, py = geo.latlon_to_pixel(lat, lon, cache.z)
    px, py = px.reshape(h, w), py.reshape(h, w)
    tx0, ty0 = int(px.min() // 256), int(py.min() // 256)
    tx1, ty1 = int(px.max() // 256), int(py.max() // 256)
    big = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), np.uint8)
    have = np.zeros(big.shape[:2], np.uint8)
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            t = cache.get(tx, ty)
            if t is None:
                continue
            if t.shape[:2] != (256, 256):
                t = cv2.resize(t, (256, 256), interpolation=cv2.INTER_AREA)
            big[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = t
            have[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = 255
    mx = (px - tx0 * 256 - 0.5).astype(np.float32)
    my = (py - ty0 * 256 - 0.5).astype(np.float32)
    res = geo.ground_resolution(origin[0], cache.z)      # tile resolution at the map's latitude (AM: unchanged)
    if gsd > 1.5 * res:                               # shrinking: blur first against aliasing
        sig = 0.5 * gsd / res
        k = int(2 * math.ceil(2 * sig) + 1)
        big = cv2.GaussianBlur(big, (k, k), sig)
    img = cv2.remap(big, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = cv2.remap(have, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return img, valid


def raster_to_enu(uv: np.ndarray, e0: float, n1: float, gsd: float) -> np.ndarray:
    uv = np.asarray(uv, float)
    return np.c_[e0 + (uv[:, 0] + 0.5) * gsd, n1 - (uv[:, 1] + 0.5) * gsd]


def enu_to_raster(en: np.ndarray, e0: float, n1: float, gsd: float) -> np.ndarray:
    en = np.asarray(en, float)
    return np.c_[(en[:, 0] - e0) / gsd - 0.5, (n1 - en[:, 1]) / gsd - 0.5]
