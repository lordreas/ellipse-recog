"""Map landmark sets of the aerial demo (built without any query) and the two diagnosis measurements.

Map variants:
- ``msb``: centroids of the Microsoft building footprints (objects detected by Microsoft in satellite imagery);
- ``sat_<detector>``: landmarks detected in the satellite raster (needs the satellite tiles).
"""
from __future__ import annotations

import os

import numpy as np
from scipy.spatial import cKDTree

from ..core.types import LandmarkSet

WORK = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')

# map extents (ENU metres, square half-widths around the centre of the flight)
CENTRE = (280.0, 230.0)                     # centre of the flight (E -149..714, N -61..525)


def box(half_m: float, centre=CENTRE):
    return (centre[0] - half_m, centre[1] - half_m, centre[0] + half_m, centre[1] + half_m)


def msb_map(half_m: float, min_area: float = 15.0, centre=CENTRE) -> LandmarkSet:
    from . import buildings
    b = buildings.load()
    c, a = b['centroid'], b['area']
    e0, n0, e1, n1 = box(half_m, centre)
    sel = (a >= min_area) & (c[:, 0] >= e0) & (c[:, 0] <= e1) & (c[:, 1] >= n0) & (c[:, 1] <= n1)
    return LandmarkSet(c[sel], meta=dict(kind='msb', half_m=half_m, area=a[sel].tolist() if sel.sum() < 5000 else None,
                                         km2=(2 * half_m / 1000) ** 2))


def msb_corner_map(half_m: float, min_area: float = 15.0, centre=CENTRE, merge_m: float = 1.5) -> LandmarkSet:
    """Outline vertices of the Microsoft footprints (vertices closer than ``merge_m`` merged)."""
    from . import buildings
    from .landmarks import radius_nms
    b = buildings.load()
    c, a, st, P = b['centroid'], b['area'], b['outline_start'], b['outline']
    e0, n0, e1, n1 = box(half_m, centre)
    sel = np.flatnonzero((a >= min_area) & (c[:, 0] >= e0) & (c[:, 0] <= e1) & (c[:, 1] >= n0) & (c[:, 1] <= n1))
    v = np.concatenate([P[st[k]:st[k + 1]] for k in sel]) if len(sel) else np.zeros((0, 2))
    keep = radius_nms(v, np.zeros(len(v)), merge_m) if len(v) else np.zeros(0, int)
    return LandmarkSet(v[keep], meta=dict(kind='msbc', half_m=half_m, km2=(2 * half_m / 1000) ** 2))


def build_map(name: str, half_m: float | None, variants: dict | None = None, centre=CENTRE, area=None) -> LandmarkSet:
    """``area`` (``aerial/mapdef.py``, default AMtown): the map area of the 'big_' maps; ``half_m`` None = its fixed
    box."""
    if area is not None and not name.startswith('big_'):
        from . import mapdef as MD
        if not MD.get(area).is_amtown:
            raise ValueError(f'map {name}: AMtown only')
    if name.startswith('big_') and area is not None:
        from .satmap import big_map
        return big_map(name[4:], None if not half_m else half_m / 1000.0, area=area)
    if name == 'msb':
        return msb_map(half_m, centre=centre)
    if name == 'msbc':
        return msb_corner_map(half_m, centre=centre)
    if name.startswith('sat_'):
        from .satmap import sat_map
        return sat_map(name[4:], half_m, centre=centre)
    if name.startswith('big_'):                       # real larger map from the downloaded zoom-19 tiles; half_m
        from .satmap import big_map
        return big_map(name[4:], half_m / 1000.0)
    if name.startswith('mixsat_'):                    # satellite landmarks inside the tiles, footprints outside
        from .satmap import sat_map
        s = sat_map(name[7:])
        b = s.meta['box']
        m = msb_map(half_m, centre=centre)
        out = ~((m.x[:, 0] >= b['e0']) & (m.x[:, 0] <= b['e1']) & (m.x[:, 1] >= b['n0']) & (m.x[:, 1] <= b['n1']))
        x = np.r_[s.x, m.x[out]]
        return LandmarkSet(x, meta=dict(kind=name, half_m=half_m, km2=(2 * half_m / 1000) ** 2, box=b,
                                        n_sat=len(s), n_footprints=int(out.sum())))
    raise ValueError(name)


def pose_search_bound(q: np.ndarray, map_x: np.ndarray, R_true, t_true, s: float, radius: float,
                      area, step_deg: float = 5.0, away_m: float = 10.0, away_deg: float = 10.0,
                      tree: cKDTree | None = None) -> dict:
    """Does the true pose have the highest found-again count over a pose grid (headings every ``step_deg``,
    translations binned at ``radius`` over ``area`` = (e0, n0, e1, n1)), scale fixed at ``s``?

    The count at a grid pose is the number of distinct query points whose transformed position has a map
    point in the same translation cell (Hough binning). Poses within ``away_m`` and ``away_deg`` of the truth
    are not competitors. Returns true count, best other count and whether the truth wins (strictly).
    """
    tree = cKDTree(map_x) if tree is None else tree
    n = len(q)
    if n == 0:
        return dict(true=0, other=0, win=False)
    pt = s * q @ np.asarray(R_true).T + t_true
    d, _ = tree.query(pt, distance_upper_bound=radius)
    true_count = int(np.isfinite(d).sum())
    e0, n0, e1, n1 = area
    m = map_x[(map_x[:, 0] >= e0 - 150) & (map_x[:, 0] <= e1 + 150) & (map_x[:, 1] >= n0 - 150) & (map_x[:, 1] <= n1 + 150)]
    th_true = np.arctan2(R_true[1, 0], R_true[0, 0])
    best = 0
    cell = radius
    for th in np.radians(np.arange(0, 360, step_deg)):
        c, sn = np.cos(th), np.sin(th)
        p = s * q @ np.array([[c, -sn], [sn, c]]).T                      # (n, 2)
        tr = (m[None, :, :] - p[:, None, :]).reshape(-1, 2)              # translations of all pairs
        jj = np.repeat(np.arange(n), len(m))
        ok = (tr[:, 0] >= e0) & (tr[:, 0] <= e1) & (tr[:, 1] >= n0) & (tr[:, 1] <= n1)
        if not ok.any():
            continue
        cx = np.floor(tr[ok] / cell).astype(np.int64)
        key = (cx[:, 0] * 1_000_003 + cx[:, 1]) * 4096 + jj[ok]
        key = np.unique(key)
        cellkey, cnt = np.unique(key // 4096, return_counts=True)
        dth = abs(np.degrees(np.angle(np.exp(1j * (th - th_true)))))
        # recover the cell centre for the distance test
        ci = np.round(cellkey / 1_000_003).astype(np.int64)
        cj = cellkey - ci * 1_000_003
        centre = (np.c_[ci, cj] + 0.5) * cell
        far = (np.linalg.norm(centre - t_true, axis=1) > away_m) | (dth > away_deg)
        if far.any():
            best = max(best, int(cnt[far].max()))
    return dict(true=true_count, other=best, win=bool(true_count > best))
