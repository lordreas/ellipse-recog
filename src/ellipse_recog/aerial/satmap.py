"""Map landmarks detected in the satellite raster (independently of any query), cached per 500 m chunk.

Detector names follow configs/aerial/variants.toml (``kp_superpoint``, ``kp_aliked``, ``kp_disk``, ``seg_all`` ...).
A chunk is an ENU raster of CHUNK m with OVERLAP m on each side; landmarks in the overlap are dropped, so each
map point comes from exactly one chunk. Needs the satellite tiles on disk (see satellite.py).
"""
from __future__ import annotations

import os
import tomllib

import numpy as np

from ..core.types import LandmarkSet

WORK = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CHUNK, OVERLAP = 500.0, 40.0
SOURCE, ZOOM = os.environ.get('AERIAL_SAT_SOURCE', 'esri_world_imagery'), int(os.environ.get('AERIAL_SAT_ZOOM', 18))


def chunk_dir(detector: str) -> str:
    return f'{WORK}/demos/aerial/cache/sat_{SOURCE}_z{ZOOM}/{detector}'


def detect_chunk(detector: str, ce: float, cn: float, var: dict, gsd_seg: float = 0.25):
    """Landmarks (ENU, score, kind) of the chunk with lower-left corner (ce, cn)."""
    from . import landmarks as L
    from . import satellite as S
    from . import segments as SG
    from .queries import segment_kind, select_segments
    from .segments import FEATURES
    fi = {k: i for i, k in enumerate(FEATURES)}
    cache = S.TileCache(SOURCE, ZOOM)
    e0, n0, e1, n1 = ce - OVERLAP, cn - OVERLAP, ce + CHUNK + OVERLAP, cn + CHUNK + OVERLAP
    if var['type'] == 'keypoints':
        g = float(var['gsd'])
        img, valid = S.raster(cache, e0, n0, e1, n1, g)
        if valid.mean() < 0.05:
            return np.zeros((0, 2)), np.zeros(0), np.zeros(0, int)
        xy, sc = L.keypoints(img, valid, var['method'], g, nms_m=var.get('nms_m', 5.0), density=var.get('density', 3000))
        en = S.raster_to_enu(xy, e0, n1, g)
        kind = np.full(len(en), -1)
    else:
        g = gsd_seg
        img, valid = S.raster(cache, e0, n0, e1, n1, g)
        if valid.mean() < 0.05:
            return np.zeros((0, 2)), np.zeros(0), np.zeros(0, int)
        seg = SG.segments(img, valid)
        keep = select_segments(seg, g, var.get('rule', {}))
        seg = seg[keep]
        en = S.raster_to_enu(seg[:, [fi['cx'], fi['cy']]], e0, n1, g)
        sc = seg[:, fi['score']]
        kind = segment_kind(seg, g, var['kinds']) if var.get('kinds') else np.full(len(en), -1)
    inside = (en[:, 0] >= ce) & (en[:, 0] < ce + CHUNK) & (en[:, 1] >= cn) & (en[:, 1] < cn + CHUNK)
    return en[inside], sc[inside], kind[inside]


def sat_map(detector: str, half_m: float, centre=(250.0, 250.0), build: bool = True) -> LandmarkSet:
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    var = V[detector]
    d = chunk_dir(detector)
    os.makedirs(d, exist_ok=True)
    e0, n0 = centre[0] - half_m, centre[1] - half_m
    k0e, k0n = int(np.floor(e0 / CHUNK)), int(np.floor(n0 / CHUNK))
    k1e, k1n = int(np.floor((centre[0] + half_m) / CHUNK)), int(np.floor((centre[1] + half_m) / CHUNK))
    X, S_, K = [], [], []
    for ie in range(k0e, k1e + 1):
        for jn in range(k0n, k1n + 1):
            p = f'{d}/{ie}_{jn}.npz'
            if not os.path.exists(p):
                if not build:
                    continue
                en, sc, kind = detect_chunk(detector, ie * CHUNK, jn * CHUNK, var)
                np.savez(p, x=en, score=sc, kind=kind)
            z = np.load(p)
            X.append(z['x'])
            S_.append(z['score'])
            K.append(z['kind'])
    x = np.concatenate(X) if X else np.zeros((0, 2))
    kind = np.concatenate(K) if K else np.zeros(0, int)
    sel = (np.abs(x[:, 0] - centre[0]) <= half_m) & (np.abs(x[:, 1] - centre[1]) <= half_m)
    return LandmarkSet(x[sel], kind=kind[sel], meta=dict(kind=f'sat_{detector}', half_m=half_m,
                                                         km2=(2 * half_m / 1000) ** 2))
