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


def sat_points(variant: dict, cache: str = CACHE, shift: bool = True, det_dir: str | None = None,
               with_dir: bool = False):
    """(ENU (N, 2), score (N,), kind (N,)) of the whole satellite map for one variant."""
    from .queries import DET, _variants, cached_frames, det_select, frame_points, _load
    if variant['type'] == 'union' and with_dir:
        V = _variants()
        parts = [sat_points(V[n], cache, shift, det_dir, with_dir=True) for n in variant['parts']]
        return np.concatenate([p[0] for p in parts]).reshape(-1, 2), np.concatenate([p[1] for p in parts])
    if variant['type'] == 'union':
        V = _variants()
        parts = [sat_points(V[n], cache, shift, det_dir) for n in variant['parts']]
        return (np.concatenate([p[0] for p in parts]).reshape(-1, 2), np.concatenate([p[1] for p in parts]),
                np.concatenate([np.full(len(p[0]), j) for j, p in enumerate(parts)]).astype(int))
    if variant['type'] == 'det':                     # classical detectors: cache/det/sat_z<zoom>/<det>/<chunk>.npz
        import glob
        d0 = det_dir or f"{DET}/sat_z{int(variant.get('zoom', 20))}"
        X, S, K, D = [], [], [], []
        for f in sorted(glob.glob(f"{d0}/{variant['det']}/*.npz")):
            z = np.load(f)
            k = det_select(z, variant)
            X.append(z['x'][k])
            S.append(z['score'][k])
            K.append(z['kind'][k])
            D.append(z['dir1'][k])
        x = np.concatenate(X).reshape(-1, 2) if X else np.zeros((0, 2))
        if shift and os.path.exists(SHIFT):
            x = x - np.asarray(json.load(open(SHIFT))['shift_en'])
        if with_dir:
            return x, np.concatenate(D) if D else np.zeros(0)
        return x, (np.concatenate(S) if S else np.zeros(0)), (np.concatenate(K) if K else np.zeros(0, int))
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


BIG = f'{WORK}/demos/aerial/cache/bigmap'


def big_points(variant: dict, half_km: float | None, centre=(285.4, 234.6), shift: bool = True,
               with_dir: bool = False, area=None):
    """Points of the real larger map (``scripts/aerial/bigmap_frontend.py`` chunks, zoom 19) inside +-half_km of the
    centre: (ENU (N, 2), score, kind). Every chunk of the box must be done (else ValueError). ``area``: the map
    definition (``aerial/mapdef.py``; default AMtown, whose centre is ``centre``); ``half_km`` None: its fixed box."""
    from . import mapdef as MD
    from .queries import _variants, det_select, dict_points
    md = MD.get(area)
    if variant['type'] == 'union' and with_dir:
        V = _variants()
        parts = [big_points(V[n], half_km, centre, shift, with_dir=True, area=area) for n in variant['parts']]
        return np.concatenate([p[0] for p in parts]).reshape(-1, 2), np.concatenate([p[1] for p in parts])
    if variant['type'] == 'union':
        V = _variants()
        parts = [big_points(V[n], half_km, centre, shift, area=area) for n in variant['parts']]
        return (np.concatenate([p[0] for p in parts]).reshape(-1, 2), np.concatenate([p[1] for p in parts]),
                np.concatenate([np.full(len(p[0]), j) for j, p in enumerate(parts)]).astype(int))
    if md is MD.AMTOWN and tuple(centre) != tuple(md.centre):
        import dataclasses
        md = dataclasses.replace(md, centre=tuple(centre))
    sub = variant['det'] if variant['type'] == 'det' else 'sam'
    half_m = None if half_km is None else half_km * 1000.0
    need = md.chunk_list(half_m)
    X, S, K, D = [], [], [], []
    missing = 0
    for (i, j) in need:
        f = f'{md.bigmap}/{sub}/{i}_{j}.npz'
        if not os.path.exists(f):
            missing += 1
            continue
        z = np.load(f)
        if variant['type'] == 'det':
            k = det_select(z, variant)
            x, sc, kd = z['x'][k], z['score'][k], z['kind'][k]
            dd = z['dir1'][k]
        else:
            d = {k: z[k] for k in z.files}
            q, sc, kd = dict_points(d, variant, d['prob'])
            x = q + d['centre_en']
            e0, n0, e1, n1 = d['core']
            ok = (x[:, 0] >= e0) & (x[:, 0] < e1) & (x[:, 1] >= n0) & (x[:, 1] < n1)
            x, sc, kd = x[ok], sc[ok], kd[ok]
            dd = np.full(len(x), np.nan)
        inb = md.in_box(x, half_m)
        X.append(x[inb])
        S.append(sc[inb])
        K.append(kd[inb])
        D.append(dd[inb])
    if missing:
        raise ValueError(f'{missing} of {len(need)} chunks of the {md.name} box ({md.tag(half_m)}) are not done yet')
    x = np.concatenate(X).reshape(-1, 2) if X else np.zeros((0, 2))
    if shift and md.shift_file and os.path.exists(md.shift_file):
        x = x - md.shift()
    if with_dir:
        return x, np.concatenate(D) if D else np.zeros(0)
    return x, (np.concatenate(S) if S else np.zeros(0)), (np.concatenate(K) if K else np.zeros(0, int))


def map_dirs(map_name: str, half_m: float, det: str, area=None) -> np.ndarray:
    """Directions (``dir1``) of the detector ``det`` at the points of the map ``map_name`` (a 'sat_' or 'big_' map
    of a 'det' variant whose detector gives the same points, e.g. harris05_d5k and harris05_d5k_ow4); the points are
    checked to be the same, in the same order (option of 2026-11-23)."""
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    hk = None if not half_m else half_m / 1000.0
    if det == 'self':                                # the map variant's own directions (e.g. a union of det variants)
        var = V[map_name[4:]]
        if map_name.startswith('sat_'):
            return sat_points(var, with_dir=True)[1]
        return big_points(var, hk, with_dir=True, area=area)[1]
    if map_name.startswith('sat_'):
        var = V[map_name[4:]]
        x0, _, _ = sat_points(var)
        x1, d = sat_points({**var, 'det': det}, with_dir=True)
    elif map_name.startswith('big_'):
        var = V[map_name[4:]]
        x0, _, _ = big_points(var, hk, area=area)
        x1, d = big_points({**var, 'det': det}, hk, with_dir=True, area=area)
    else:
        raise ValueError(f'map_dirs: no directions for map {map_name}')
    if x0.shape == x1.shape and np.array_equal(x0, x1):
        return d
    # a chunk whose tiles changed between the two front-end runs (1 of 43,890 chunks at +-12.5 km): the points of the
    # map get the direction of the same point of det (within 1 mm), NaN (no direction) where there is none
    from scipy.spatial import cKDTree
    dist, idx = cKDTree(x1).query(x0, distance_upper_bound=1e-3)
    out = np.full(len(x0), np.nan)
    ok = np.isfinite(dist)
    out[ok] = d[idx[ok]]
    if (~ok).sum() > 1e-3 * len(x0):
        raise ValueError(f'map_dirs: {int((~ok).sum())} of {len(x0)} points of {map_name} have no point in {det}')
    print(f'map_dirs: {int((~ok).sum())} of {len(x0)} map points without a direction (chunks that differ)', flush=True)
    return out


def big_map(detector: str, half_km: float | None, area=None) -> LandmarkSet:
    from . import mapdef as MD
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    x, _, kind = big_points(V[detector], half_km, area=area)
    md = MD.get(area)
    if md.is_amtown:
        return LandmarkSet(x, kind=kind, meta=dict(kind=f'big_{detector}', km2=(2 * half_km) ** 2, half_km=half_km))
    e0, n0, e1, n1 = md.box_for(None if half_km is None else half_km * 1000.0)
    return LandmarkSet(x, kind=kind, meta=dict(kind=f'big_{detector}', km2=(e1 - e0) * (n1 - n0) / 1e6,
                                               half_km=half_km, area=md.name, box=[e0, n0, e1, n1]))
