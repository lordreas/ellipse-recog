"""Floor model and landmark heights for a levelled cloud with the sensor at the origin (Spires front-end study,
hand-held Hesai QT64 against virtual submaps of a TLS map). Investigation code; the car front-ends do not use it.

The stored detectors (``objects.py``, ``topview_corners.py``) take the ground under a point as the lowest point of
the 3 x 3 cells of 2 m around it ("grid"). The hand-held sensor sees little ground far away and none at wall feet,
and indoors the lowest point of a 6 m patch can be a lower floor; the two sides then disagree in z. Models here:

- ``plane``: one floor plane under the sensor: robust fit (RANSAC + least squares) to the lowest point of 0.5 m cells
  within ``r_max`` of the sensor and within [-h - below, -h + above] of the nominal sensor height h; normal within
  ``max_tilt`` of the vertical; fallback the horizontal plane z = median of the cell minima (or -h).
- ``hybrid``: the grid ground where it exists and lies within ``tol`` of the plane, else the plane.
- ``clip``: the grid ground built only from points above plane - ``tol`` (no lower floor, no ground seen through a
  window), then the hybrid rule.
- ``asym`` / ``low15`` (``BANDED``): the grid ground built only from points above plane - lo; where it lies above
  plane + hi (wall feet and far ground not seen) or does not exist, the plane. Keeps real level changes downward
  (sunken lawns) up to lo; asym: lo 1.5, hi 0.3; low15: lo 1.5, no upper rule (grid without the points far below).

Detection with a model: the height above ground of every point (bands of the corners, ground removal of the objects)
comes from the model; corner z = model ground + middle of the band; object z = centroid, or ``canon`` = model ground
under the footprint centre + ``OBJ_Z``, or ``band`` = mean z of the cluster part ``OBJ_BAND`` above the model ground.
"""
from __future__ import annotations

import cv2
import numpy as np

from .lidar_corners import voxel_downsample
from .objects import cluster, cluster_statistics
from .topview_corners import TOPVIEW_DEFAULTS, ground_at, ground_grid, ideal_corner, radius_nms

FLOOR = dict(r_min=1.0, r_max=8.0, below=1.0, above=0.7, cell=0.5, inlier=0.08, max_tilt=15.0, iters=200,
             min_cells=8)
BANDED = {'asym': (1.5, 0.3), 'low15': (1.5, np.inf)}
TOL = 0.5           # m: hybrid / clip: grid ground accepted within this distance of the plane
OBJ_Z = 1.0         # m above the model ground: canonical object height (same on both sides; any constant)
OBJ_BAND = (0.3, 2.0)   # m above the model ground: part of the cluster whose mean z is the object z ('band')
OBJECTS_P = dict(voxel=0.15, min_height=0.3, max_height=6.0, max_range=100.0, max_footprint=4.0, min_extent_z=0.25,
                 min_points=6, min_range=2.5, link_slope=0.012, ground_cell=2.0)   # frozen car values (bench)
TOPVIEW_P = {**TOPVIEW_DEFAULTS, 'min_response': 0.3}                               # topview@r03


def fit_floor(p: np.ndarray, sensor_h: float, **kw):
    """Plane z = a x + b y + c of the floor under the sensor. Returns (a, b, c) and an info dict."""
    F = {**FLOOR, **kw}
    r = np.hypot(p[:, 0], p[:, 1])
    sel = (r >= F['r_min']) & (r <= F['r_max']) & (p[:, 2] > -sensor_h - F['below']) & \
        (p[:, 2] < -sensor_h + F['above'])
    q = p[sel]
    flat = np.array([0.0, 0.0, -sensor_h])
    if len(q) < 20:
        return flat, dict(ok=0, cells=0, inl=0, tilt=0.0)
    key = np.floor(q[:, :2] / F['cell']).astype(np.int64)
    lin = (key[:, 0] - key[:, 0].min()) * (key[:, 1].max() - key[:, 1].min() + 1) + key[:, 1] - key[:, 1].min()
    o = np.lexsort((q[:, 2], lin))
    first = o[np.r_[True, lin[o][1:] != lin[o][:-1]]]
    m = q[first]                                          # lowest point per cell
    flat = np.array([0.0, 0.0, float(np.median(m[:, 2]))])
    if len(m) < F['min_cells']:
        return flat, dict(ok=0, cells=len(m), inl=0, tilt=0.0)
    rng = np.random.default_rng(0)
    cmax = np.cos(np.radians(F['max_tilt']))
    best, best_n = None, -1
    A = np.c_[m[:, :2], np.ones(len(m))]
    for _ in range(F['iters']):
        i = rng.choice(len(m), 3, replace=False)
        nrm = np.cross(m[i[1]] - m[i[0]], m[i[2]] - m[i[0]])
        nn = np.linalg.norm(nrm)
        if nn < 1e-9 or abs(nrm[2]) / nn < cmax:
            continue
        nrm /= nn
        res = np.abs((m - m[i[0]]) @ nrm)
        cnt = int((res < F['inlier']).sum())
        if cnt > best_n:
            best_n, best = cnt, res < F['inlier']
    if best is None or best_n < max(F['min_cells'], 3):
        return flat, dict(ok=0, cells=len(m), inl=0, tilt=0.0)
    sol, *_ = np.linalg.lstsq(A[best], m[best, 2], rcond=None)
    tilt = float(np.degrees(np.arctan(np.hypot(sol[0], sol[1]))))
    if tilt > F['max_tilt']:
        return flat, dict(ok=0, cells=len(m), inl=best_n, tilt=tilt)
    return sol, dict(ok=1, cells=len(m), inl=best_n, tilt=tilt)


def plane_at(pl, xy):
    return pl[0] * xy[:, 0] + pl[1] * xy[:, 1] + pl[2]


class Ground:
    """Ground height function of one model over the input points of a detector (levelled, sensor at the origin)."""

    def __init__(self, model: str, p: np.ndarray, plane, cell: float = 2.0, tol: float = TOL):
        self.model, self.plane, self.cell, self.tol = model, plane, cell, tol
        self.g = self.go = None
        if model in ('grid', 'hybrid'):
            self.g, self.go = ground_grid(p, cell)
        elif model == 'clip' or model in BANDED:
            lo = BANDED[model][0] if model in BANDED else tol
            k = p[:, 2] > plane_at(plane, p[:, :2]) - lo
            self.g, self.go = ground_grid(p[k] if k.sum() >= 10 else p, cell)
        elif model != 'plane':
            raise ValueError(model)

    def __call__(self, xy: np.ndarray) -> np.ndarray:
        if self.model == 'plane':
            return plane_at(self.plane, xy)
        g = ground_at(self.g, self.go, self.cell, xy)
        if self.model == 'grid':
            return g
        pz = plane_at(self.plane, xy)
        if self.model in BANDED:
            lo, hi = BANDED[self.model]
            ok = np.isfinite(g) & (g - pz < hi) & (g - pz > -lo)
            return np.where(ok, g, pz)
        ok = np.isfinite(g) & (np.abs(g - pz) < self.tol)
        return np.where(ok, g, pz)


def topview(p: np.ndarray, model: str, plane, P: dict | None = None, zextra=()):
    """Top-view corners (copy of ``TopviewCorners.run``) with the heights from a ground model. 'grid' = stored.
    zextra: other models whose ground + band middle is returned as an alternative z of the same corners."""
    P = {**TOPVIEW_P, **(P or {})}
    r = np.hypot(p[:, 0], p[:, 1])
    sel = r >= P['min_range']
    if P['max_range']:
        sel &= r <= P['max_range']
    p = p[sel]
    empty = (np.zeros((0, 3)), np.zeros(0), np.zeros(0, np.int64), {m: np.zeros(0) for m in zextra})
    if len(p) < 10:
        return empty
    G = Ground(model, p, plane, P['ground_cell'])
    GX = {m: Ground(m, p, plane, P['ground_cell']) for m in zextra}
    h = p[:, 2] - G(p[:, :2])
    px = P['pixel']
    o = np.floor(p[:, :2].min(0) / px) * px - 4 * px
    shape = tuple((np.ceil((p[:, :2].max(0) - o) / px) + 4).astype(int))
    ref = ideal_corner(px, P['blur'], P['block'], P['k'])
    xs, ss, ks = [], [], []
    zx = {m: [] for m in GX}
    for b, (lo, hi) in enumerate(P['bands']):
        q = p[(h >= lo) & (h < hi)]
        if len(q) < 3:
            continue
        ij = np.floor((q[:, :2] - o) / px).astype(np.int64)
        img = np.zeros(shape, np.float32)
        img[ij[:, 0], ij[:, 1]] = 1.0
        if P['blur'] > 0:
            img = cv2.GaussianBlur(img, (0, 0), P['blur'] / px)
        R = cv2.cornerHarris(img, int(P['block']), 3, P['k']) / ref
        peak = (R >= cv2.dilate(R, np.ones((3, 3), np.uint8))) & (R >= P['min_response'])
        peak[:3], peak[-3:], peak[:, :3], peak[:, -3:] = False, False, False, False
        i, j = np.nonzero(peak)
        if not len(i):
            continue
        xy = o + (np.c_[i, j] + 0.5) * px
        sc = R[i, j]
        gz = G(xy)
        ok = np.isfinite(gz)
        if P['max_range']:
            ok &= np.hypot(xy[:, 0], xy[:, 1]) <= P['max_range']
        xy, sc, gz = xy[ok], sc[ok], gz[ok]
        keep = radius_nms(xy, sc, P['nms']) if len(xy) else np.zeros(0, np.int64)
        xs.append(np.c_[xy[keep], gz[keep] + (lo + hi) / 2])
        ss.append(sc[keep])
        ks.append(np.full(len(keep), b, np.int64))
        for m, Gm in GX.items():
            zx[m].append(Gm(xy[keep]) + (lo + hi) / 2)
    if not xs:
        return empty
    return np.concatenate(xs), np.concatenate(ss), np.concatenate(ks), {m: np.concatenate(v) for m, v in zx.items()}


def objects(p: np.ndarray, model: str, plane, zmodes=('centroid',), P: dict | None = None, zextra=()):
    """Objects (copy of ``Objects.extract``, euclidean clusters) with the ground removal from a ground model.
    Returns {zmode: xyz}, saliency, size, {model: canonical z by another model}; 'grid' + 'centroid' = stored."""
    P = {**OBJECTS_P, **(P or {})}
    p = np.asarray(p, np.float32).astype(np.float64)      # as the bench (Frame points are float32)
    r = np.linalg.norm(p[:, :2], axis=1)
    p = p[(r > P['min_range']) & (r < P['max_range'])]
    empty = ({z: np.zeros((0, 3)) for z in zmodes}, np.zeros(0), np.zeros(0), {m: np.zeros(0) for m in zextra})
    if not len(p):
        return empty
    G = Ground(model, p, plane, P['ground_cell'])
    GX = {m: Ground(m, p, plane, P['ground_cell']) for m in zextra}
    h = p[:, 2] - G(p[:, :2])
    p = p[(h > P['min_height']) & (h < P['max_height'])]
    if len(p) < P['min_points']:
        return empty
    v = voxel_downsample(p, P['voxel'])
    lab = cluster(v, slope=P['link_slope'])
    xyz, sal, size, _, members = cluster_statistics(v, lab, P)
    if not xyz:
        return empty
    xyz = np.asarray(xyz, np.float64)
    out = {}
    for zm in zmodes:
        if zm == 'centroid':
            out[zm] = xyz.copy()
        elif zm == 'canon':
            out[zm] = np.c_[xyz[:, :2], G(xyz[:, :2]) + OBJ_Z]
        elif zm == 'band':
            z = xyz[:, 2].copy()
            for i, c in enumerate(members):
                hc = c[:, 2] - G(c[:, :2])
                k = (hc >= OBJ_BAND[0]) & (hc < OBJ_BAND[1])
                if k.any():
                    z[i] = c[k, 2].mean()
            out[zm] = np.c_[xyz[:, :2], z]
        else:
            raise ValueError(zm)
    return out, np.asarray(sal), np.asarray(size), {m: Gm(xyz[:, :2]) + OBJ_Z for m, Gm in GX.items()}


CEIL = dict(r_max=6.0, z_lo=1.0, z_hi=12.0, cell=0.5)


def ceiling_share(p: np.ndarray, **kw) -> float:
    """Share of the 0.5 m cells of the disk of r_max around the sensor that hold a point between z_lo and z_hi above
    the sensor (a roof over the sensor: indoors, arcades). Levelled cloud, sensor at the origin."""
    C = {**CEIL, **kw}
    r = np.hypot(p[:, 0], p[:, 1])
    q = p[(r <= C['r_max']) & (p[:, 2] > C['z_lo']) & (p[:, 2] < C['z_hi'])]
    n = int(np.ceil(C['r_max'] / C['cell']))
    ij = np.floor(q[:, :2] / C['cell']).astype(np.int64) + n
    occ = np.zeros((2 * n, 2 * n), bool)
    occ[ij[:, 0], ij[:, 1]] = True
    c = (np.arange(2 * n) - n + 0.5) * C['cell']
    disk = np.hypot(*np.meshgrid(c, c, indexing='ij')) <= C['r_max']
    return float(occ[disk].mean())
