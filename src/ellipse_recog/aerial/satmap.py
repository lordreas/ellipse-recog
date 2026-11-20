"""Map landmarks detected in the satellite mosaic (independently of any query): the chunk cache of
``scripts/aerial/sat_frontend.py`` through the same variant rules as the drone images (``queries.frame_points``).

Each chunk is a north-up raster whose "nadir" pixel is its centre, so a point of the chunk's query frame q (x east,
y north, metres) lies at ``centre_en + q``. Only points inside the chunk core are kept (each point from exactly
one chunk). The constant georeference shift of the tiles (``sat/sat_shift.json``, measured on the tune part with
the RoMa oracle) is subtracted: a calibration of the evaluation, never seen by a method.
"""
from __future__ import annotations

import json
import os
import tomllib

import numpy as np

from ..core.types import LandmarkSet

WORK = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CACHE = f'{WORK}/demos/aerial/cache/sat_z20'
SHIFT = f'{WORK}/demos/aerial/sat/sat_shift.json'


def sat_points(variant: dict, cache: str = CACHE, shift: bool = True):
    """(ENU (N, 2), score (N,), kind (N,)) of the whole satellite map for one variant."""
    from .queries import cached_frames, frame_points, _load
    X, S, K = [], [], []
    for c in cached_frames(cache):
        q, sc, kind = frame_points(int(c), variant, cache)
        if not len(q):
            continue
        d = _load(int(c), cache)
        p = q + d['centre_en']
        e0, n0, e1, n1 = d['core']
        inside = (p[:, 0] >= e0) & (p[:, 0] < e1) & (p[:, 1] >= n0) & (p[:, 1] < n1)
        X.append(p[inside])
        S.append(sc[inside])
        K.append(kind[inside])
    x = np.concatenate(X) if X else np.zeros((0, 2))
    if shift and os.path.exists(SHIFT):
        x = x - np.asarray(json.load(open(SHIFT))['shift_en'])
    return x, (np.concatenate(S) if S else np.zeros(0)), (np.concatenate(K) if K else np.zeros(0, int))


def sat_map(detector: str, half_m: float | None = None, centre=None, build: bool = True) -> LandmarkSet:
    """The satellite map of one variant (the whole mosaic; ``half_m`` and ``centre`` are ignored: the tiles cover
    the flight area only)."""
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    x, _, kind = sat_points(V[detector])
    box = json.load(open(f'{WORK}/demos/aerial/sat/extent.json'))['box']
    return LandmarkSet(x, kind=kind, meta=dict(kind=f'sat_{detector}', km2=box['km2'], box=box))
