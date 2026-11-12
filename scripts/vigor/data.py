"""VIGOR (San Francisco) data access for the satellite demo: paths, file-name parsing, Web Mercator frame.

The dataset is read-only on the NAS. Everything derived goes to ``data/work/demos/vigor``.

Conventions (checked in step G1, see ``g1_area.py``):
- satellite tiles: 640 x 640 px Google crops at Web Mercator zoom 20, centred on the latitude and
  longitude in the file name; one tile pixel = one zoom-20 Mercator pixel (0.118 m at 37.77 deg);
- panoramas: 2048 x 1024 equirectangular, gravity levelled, centre column = north, the azimuth grows to
  the right (clockwise seen from above): column u has the compass azimuth (u + 0.5 - W/2) / W * 360 deg;
- local metric frame of the study area: x = east, y = north in metres, from Mercator pixels scaled by the
  ground sample distance at the reference latitude (the scale changes by 1e-4 over 1 km).
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DATA = Path('/home/leonard/nashome/Projects/student_projects/26_mt_ishesterikov_m4a/VIGOR_dataset')
CITY = 'SanFrancisco'
PANO_DIR = DATA / CITY / 'panorama'
SAT_DIR = DATA / CITY / 'satellite'
DEPTH_DIR = DATA / CITY / 'panorama_depth_16bitpng' / 'depth_16bit_100m'
SPLITS = DATA / 'splits'
OUT = REPO / 'data' / 'work' / 'demos' / 'vigor'
CACHE = OUT / 'cache'

ZOOM = 20
TILE_PX = 640
MERC_C = 156_543.03392          # m per px at zoom 0 on the equator (256-px tiles)
WORLD_PX = 256 * 2 ** ZOOM      # zoom-20 world width in Mercator pixels


def merc_px(lat, lon):
    """Zoom-20 Web Mercator pixel coordinates (mx to the east, my to the south)."""
    lat = np.radians(np.asarray(lat, np.float64))
    lon = np.asarray(lon, np.float64)
    mx = (lon + 180.0) / 360.0 * WORLD_PX
    my = (1.0 - np.log(np.tan(lat) + 1.0 / np.cos(lat)) / np.pi) / 2.0 * WORLD_PX
    return mx, my


def gsd(lat_deg: float) -> float:
    """Metres per zoom-20 Mercator pixel at a latitude."""
    return MERC_C * math.cos(math.radians(lat_deg)) / 2 ** ZOOM


def parse_pano(name: str):
    """'<id>,<lat>,<lon>,.jpg' -> (id, lat, lon)."""
    parts = Path(name).name.split(',')
    return parts[0], float(parts[1]), float(parts[2])


def parse_tile(name: str):
    """'satellite_<lat>_<lon>.png' -> (lat, lon)."""
    stem = Path(name).stem
    _, lat, lon = stem.split('_')
    return float(lat), float(lon)


@lru_cache(maxsize=1)
def panoramas() -> pd.DataFrame:
    """All San Francisco panoramas with the student's split label (train | val | none)."""
    p = CACHE / 'panoramas.csv'
    if p.exists():
        return pd.read_csv(p)
    names = [ln.split()[0] for ln in open(SPLITS / CITY / 'pano_label_balanced.txt')]
    rows = [(n, *parse_pano(n)) for n in names]
    df = pd.DataFrame(rows, columns=['file', 'pid', 'lat', 'lon'])
    part = {}
    for split, fn in (('train', 'offset_train.json'), ('val', 'offset_val.json')):
        for r in json.load(open(SPLITS / fn)):
            part[Path(r['panorama_path']).name] = split
    df['split'] = [part.get(n, 'none') for n in df['file']]
    test = {ln.split()[0] for ln in open(SPLITS / CITY / 'same_area_balanced_test.txt')}
    df['vigor_test'] = df['file'].isin(test)
    CACHE.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    return df


@lru_cache(maxsize=1)
def tiles() -> pd.DataFrame:
    p = CACHE / 'tiles.csv'
    if p.exists():
        return pd.read_csv(p)
    names = [ln.strip() for ln in open(SPLITS / CITY / 'satellite_list.txt') if ln.strip()]
    df = pd.DataFrame([(n, *parse_tile(n)) for n in names], columns=['file', 'lat', 'lon'])
    CACHE.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    return df


class Frame:
    """Local metric frame (x east, y north, metres) of a study area, through zoom-20 Mercator pixels."""

    def __init__(self, lat0: float, lon0: float):
        self.lat0, self.lon0 = lat0, lon0
        self.mx0, self.my0 = merc_px(lat0, lon0)
        self.m_per_px = gsd(lat0)

    def from_latlon(self, lat, lon) -> np.ndarray:
        mx, my = merc_px(lat, lon)
        return np.stack([(mx - self.mx0) * self.m_per_px, -(my - self.my0) * self.m_per_px], -1)

    def to_merc(self, xy) -> tuple[np.ndarray, np.ndarray]:
        xy = np.asarray(xy, np.float64)
        return xy[..., 0] / self.m_per_px + self.mx0, -xy[..., 1] / self.m_per_px + self.my0

    def to_dict(self):
        return dict(lat0=self.lat0, lon0=self.lon0, m_per_px=self.m_per_px)


def load_area(name: str = 'g1'):
    """Study-area definition written by ``g1_area.py``."""
    return json.load(open(OUT / f'area_{name}.json'))


def read_image(path) -> np.ndarray:
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img[:, :, ::-1].copy()


def cached_copy(src: Path, sub: str) -> Path:
    """Copy a NAS file once into the local cache and return the local path."""
    import shutil
    dst = CACHE / sub / src.name
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + '.tmp')
        shutil.copyfile(src, tmp)
        tmp.replace(dst)
    return dst
