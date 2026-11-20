"""Grid of the match count with the option ``count_local`` (docs/scale_limits.md; off by default). No torch: the CPU
engine reads it too.

The reference count (``kernels.ObjectGridT`` of ``core.lookup.object_grid``) holds the map objects as float32 positions
relative to the map centre (the mean of all map objects) and moves the query objects to float32 positions relative to
it: a place D away from the centre is counted with positions rounded to the float32 spacing at D (2 mm at 30 km, 16 mm
at 250 km, 31 mm at 500 km), so the count of a place depends on where the rest of the map lies.

With ``count_local`` the kernels (``count_near_local`` of ``cuda/item_math.cuh``) take every number that depends on the
place in float64: the cell of a moved query object in this grid (cells of 2 x radius from the map minimum, computed in
float64 here and there) and the difference of each map object (float64, ``xm``) to the moved query object; only these
differences (below 2 x radius) are cast to float32, and the float32 arithmetic of the reference count follows. The grid
holds no positions (the kernels read ``xm`` through the entry's object id): 8 bytes per object (ids) and 16 bytes per
cell (dense cells, as the reference) or per occupied cell plus 8 bytes per occupied cell (sparse, as the reference
above ``max_cells`` cells).
"""
from __future__ import annotations

import numpy as np


def local_grid(xyz: np.ndarray, radius: float, max_cells: int = 50_000_000) -> dict:
    """Cells of 2 x radius over the map box in float64 (origin: the map minimum less one cell), entries sorted by cell
    (stable), dense cell arrays unless the box holds more than ``max_cells`` cells (the rule of
    ``core.lookup.object_grid``), then the occupied cells only (sorted ids). Returns the kernel arguments: oid (n,)
    int64, ostart, ocount, okeys (or None), nx, ny, lo (2,) float64, c, r (float64) and the float32 scalars of the
    reference's radius test (orad2, oinv_r2)."""
    xyz = np.asarray(xyz, np.float64)
    r = float(radius)
    c = 2.0 * r
    ext = np.ptp(xyz[:, :2], axis=0) / c + 4
    sparse = float(ext[0]) * float(ext[1]) > max_cells
    lo = xyz[:, :2].min(0) - c
    ij = np.floor((xyz[:, :2] - lo) / c).astype(np.int64)
    nx, ny = (int(v) + 2 for v in ij.max(0))
    cell = ij[:, 0] * ny + ij[:, 1]
    order = np.argsort(cell, kind='stable')
    out = dict(oid=order.astype(np.int64), nx=nx, ny=ny, lo=lo, c=c, r=r, sparse=sparse,
               orad2=np.float32(r * r), oinv_r2=np.float32(1.0) / np.float32(r * r))
    if sparse:
        keys, count = np.unique(cell[order], return_counts=True)
        out.update(okeys=keys.astype(np.int64), ocount=count.astype(np.int64),
                   ostart=(np.cumsum(count) - count).astype(np.int64))
    else:
        count = np.bincount(cell, minlength=nx * ny)
        out.update(okeys=None, ocount=count.astype(np.int64), ostart=(np.cumsum(count) - count).astype(np.int64))
    return out


def count_float64(xm: np.ndarray, x: np.ndarray, R: np.ndarray, t: np.ndarray, radius: float) -> int:
    """The count rule in float64 (the reference of the checks): the nearest map object of every moved query object
    within the radius, every map object counted once. ``xm`` the map objects near the place (any subset that holds
    every object within the radius of a moved query object)."""
    from scipy.spatial import cKDTree
    p = np.asarray(x, np.float64) @ np.asarray(R, np.float64).T + np.asarray(t, np.float64)
    d, j = cKDTree(np.asarray(xm, np.float64)).query(p, distance_upper_bound=radius)
    return len(set(j[np.isfinite(d) & (d <= radius)].tolist()))
