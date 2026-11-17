"""Per-object features from the points of one scan (scale plan item S5, study only).

The objects are those of :class:`~ellipse_recog.landmarks.objects.Objects` (centroid position, Euclidean
clusters): :func:`scan_objects` repeats its steps with the same functions and keeps, for every object, its
voxel points and its raw points (with intensity and height above the local ground). Nothing here changes the
extraction or its cache; the positions are checked against the stored landmarks by the study scripts.

Features of one object (``NAMES``; lengths in metres):

- ``height``: vertical extent of the voxel points (the ``ez`` of ``objects.cluster_statistics``);
- ``top``, ``base``: highest and lowest raw point above the local ground (2 m ground cells, 3 x 3 minimum);
  points below ``min_height`` (0.3 m) are removed before clustering, so ``base`` >= 0.3;
- ``hmean``: mean height of the voxel points above the local ground;
- ``major``, ``minor``: footprint extents along the two horizontal principal axes; ``footprint``: log of
  ``major * minor`` (m^2, floor 0.01);
- ``linearity``, ``planarity``, ``scattering``: (l1 - l2) / l1, (l2 - l3) / l1, l3 / l1 of the 3D covariance
  of the voxel points; ``verticality``: |z| of the principal axis;
- ``curvature``, ``roughness``: median over voxel points of the local surface variation l3 / (l1 + l2 + l3) and
  of sqrt(l3) (m), neighbours within ``LOCAL_RADIUS`` (at least ``LOCAL_MIN`` points; NaN if no point has
  enough);
- ``slice0`` .. ``slice3``: share of the voxel points at 0.3-1, 1-2, 2-3, 3-6 m above the local ground
  (vertical profile);
- ``width_ratio``: horizontal radius of gyration of the upper half of the object (by height above ground)
  over that of the lower half (log; tree crown > 0, pole about 0);
- ``nvox``: log number of voxels; ``density``: log(raw points x range^2), the point count corrected for range
  (points on a surface fall with the square of the range);
- ``int_mean``, ``int_std``, ``int_med``: intensity of the raw points (sensor units; the 2020-2021 and the
  2025 sensors differ in scale);
- ``range``: horizontal distance of the centroid from the sensor (not a feature: bands of the study).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .objects import cluster, height_above_ground

NAMES = ('height', 'top', 'base', 'hmean', 'major', 'minor', 'footprint', 'linearity', 'planarity', 'scattering',
         'verticality', 'curvature', 'roughness', 'slice0', 'slice1', 'slice2', 'slice3', 'width_ratio', 'nvox',
         'density', 'int_mean', 'int_std', 'int_med', 'range')
SLICES = (0.3, 1.0, 2.0, 3.0, 6.0)
LOCAL_RADIUS = 0.45
LOCAL_K = 16
LOCAL_MIN = 5
FROZEN = dict(voxel=0.15, min_height=0.3, max_height=6.0, max_range=100.0, max_footprint=4.0, min_extent_z=0.25,
              min_points=6)                       # landmark_params of the frozen methods (configs/boreas/engine.toml)


def _voxels(p: np.ndarray, size: float):
    """``lidar_corners.voxel_downsample`` with the voxel index of every point."""
    key = np.floor(p / size).astype(np.int64)
    key -= key.min(axis=0)
    dims = key.max(axis=0) + 1
    lin = (key[:, 0] * dims[1] + key[:, 1]) * dims[2] + key[:, 2]
    _, inv, cnt = np.unique(lin, return_inverse=True, return_counts=True)
    out = np.zeros((len(cnt), 3))
    np.add.at(out, inv, p)
    return out / cnt[:, None], inv.ravel()


def local_shape(c: np.ndarray) -> tuple[float, float]:
    """Median surface variation and median sqrt(l3) of the neighbourhoods of the voxel points ``c``."""
    if len(c) < LOCAL_MIN:
        return np.nan, np.nan
    k = min(LOCAL_K, len(c))
    d, idx = cKDTree(c).query(c, k=k, distance_upper_bound=LOCAL_RADIUS)
    ok = np.isfinite(d)
    n = ok.sum(1)
    idx = np.where(ok, idx, 0)
    nb = c[idx]                                                   # (M, k, 3)
    w = ok[..., None].astype(float)
    mu = (nb * w).sum(1) / np.maximum(n, 1)[:, None]
    dx = (nb - mu[:, None]) * w
    cov = np.einsum('mki,mkj->mij', dx, dx) / np.maximum(n, 1)[:, None, None]
    ev = np.clip(np.linalg.eigvalsh(cov), 0, None)               # ascending
    good = n >= LOCAL_MIN
    if not good.any():
        return np.nan, np.nan
    s = ev[good].sum(1)
    curv = ev[good, 0] / np.maximum(s, 1e-12)
    return float(np.median(curv)), float(np.median(np.sqrt(ev[good, 0])))


def object_features(c: np.ndarray, hv: np.ndarray, raw: np.ndarray, hraw: np.ndarray, inten: np.ndarray) -> np.ndarray:
    """``NAMES`` of one object: voxel points ``c`` (sensor frame) with heights above ground ``hv``, raw points
    ``raw`` with heights ``hraw`` and intensities ``inten``."""
    xy = c[:, :2] - c[:, :2].mean(0)
    _, vec2 = np.linalg.eigh(np.cov(xy.T) + 1e-9 * np.eye(2))
    proj = xy @ vec2
    ext = proj.max(0) - proj.min(0)
    major, minor = float(ext.max()), float(ext.min())
    ez = float(c[:, 2].max() - c[:, 2].min())
    ev, vec = np.linalg.eigh(np.cov(c.T))
    ev = np.clip(ev, 0, None)[::-1]
    l1 = max(ev[0], 1e-12)
    vert = abs(float(vec[2, -1]))
    curv, rough = local_shape(c)
    sl = np.histogram(np.clip(hv, SLICES[0], SLICES[-1] - 1e-6), bins=SLICES)[0] / len(hv)
    mid = np.median(hv)
    lo, hi = c[hv <= mid, :2], c[hv > mid, :2]

    def gyr(q):
        return float(np.sqrt(((q - q.mean(0)) ** 2).sum(1).mean())) if len(q) >= 2 else np.nan

    gl, gh = gyr(lo), gyr(hi)
    wr = float(np.log((gh + 0.05) / (gl + 0.05))) if np.isfinite(gl) and np.isfinite(gh) else np.nan
    rng = float(np.linalg.norm(c[:, :2].mean(0)))
    return np.array([ez, hraw.max(), hraw.min(), hv.mean(), major, minor, np.log(max(major * minor, 0.01)),
                     (ev[0] - ev[1]) / l1, (ev[1] - ev[2]) / l1, ev[2] / l1, vert, curv, rough, *sl, wr,
                     np.log(len(c)), np.log(len(raw) * max(rng, 1.0) ** 2), inten.mean(), inten.std(),
                     np.median(inten), rng], dtype=np.float64)


def scan_objects(points: np.ndarray, intensity: np.ndarray, P: dict | None = None):
    """Objects of one scan by the rule of ``Objects.extract`` (``position = 'centroid'``, Euclidean clusters).

    Returns ``xyz`` (M, 3) float32 centroids (equal to the cached landmarks), ``geom`` (M, 7) un-normalised
    ``geom`` vectors of ``objects.cluster_statistics`` and ``F`` (M, len(NAMES)) features.
    """
    P = {**FROZEN, **(P or {})}
    p = points.astype(np.float64)
    r = np.linalg.norm(p[:, :2], axis=1)
    sel = (r > 2.5) & (r < P['max_range'])
    p, inten = p[sel], np.asarray(intensity, np.float64)[sel]
    h = height_above_ground(p)
    keep = (h > P['min_height']) & (h < P['max_height'])
    p, h, inten = p[keep], h[keep], inten[keep]
    empty = (np.zeros((0, 3), np.float32), np.zeros((0, 7)), np.zeros((0, len(NAMES))))
    if len(p) < P['min_points']:
        return empty
    v, vox = _voxels(p, P['voxel'])
    hvox = np.zeros(len(v))
    np.add.at(hvox, vox, h)
    hvox /= np.bincount(vox, minlength=len(v))
    lab = cluster(v)
    # the loop of objects.cluster_statistics (gtree = None), with the member points kept
    order = np.argsort(lab, kind='stable')
    lab_s = lab[order]
    starts = np.flatnonzero(np.r_[True, lab_s[1:] != lab_s[:-1]])
    ends = np.r_[starts[1:], len(lab_s)]
    big = ends - starts >= P['min_points']
    pt_lab = lab[vox]
    pt_order = np.argsort(pt_lab, kind='stable')
    pt_sorted = pt_lab[pt_order]
    xyz, geom, F = [], [], []
    for s, e in zip(starts[big], ends[big]):
        ids = order[s:e]
        c = v[ids]
        xy = c[:, :2] - c[:, :2].mean(0)
        _, vec2 = np.linalg.eigh(np.cov(xy.T) + 1e-9 * np.eye(2))
        proj = xy @ vec2
        ext = proj.max(0) - proj.min(0)
        major, minor = float(ext.max()), float(ext.min())
        ez = float(c[:, 2].max() - c[:, 2].min())
        if major > P['max_footprint'] or ez < P['min_extent_z']:
            continue
        ev3 = np.clip(np.linalg.eigvalsh(np.cov(c.T)), 0, None)[::-1]
        xyz.append(c.mean(0))
        geom.append([np.log1p(major), np.log1p(minor), np.log1p(ez), *(ev3 / max(ev3.sum(), 1e-12)),
                     np.log1p(max(c[:, 2].min() + 3.0, 0))])
        a, b = np.searchsorted(pt_sorted, lab_s[s], 'left'), np.searchsorted(pt_sorted, lab_s[s], 'right')
        pi = pt_order[a:b]
        F.append(object_features(c, hvox[ids], p[pi], h[pi], inten[pi]))
    if not xyz:
        return empty
    return np.asarray(xyz, np.float32), np.asarray(geom), np.asarray(F)


# ---- class keys (scale plan S5, study and prototype) -----------------------------------------------------
def class_sets(F: np.ndarray, names: list, key: dict, query: bool):
    """Per feature of the key: (lowest, highest) class (map: equal; NaN: every class)."""
    out = []
    for f, b, m in zip(key['features'], key['borders'], key['margin']):
        v = F[:, names.index(f)]
        b = np.asarray(b, float)
        mq = float(m) if query else 0.0
        lo = np.where(np.isfinite(v), np.searchsorted(b, v - mq, 'right'), 0)
        hi = np.where(np.isfinite(v), np.searchsorted(b, v + mq, 'right'), len(b))
        out.append((lo, hi, len(b) + 1))
    return out


def class_vectors(sets) -> np.ndarray:
    """Normalised indicator of the class combinations between (lo, hi) per feature (outer product)."""
    vec = None
    for lo, hi, k in sets:
        c = np.arange(k)
        ind = ((c[None] >= lo[:, None]) & (c[None] <= hi[:, None])).astype(np.float32)
        vec = ind if vec is None else (vec[:, :, None] * ind[:, None, :]).reshape(len(ind), -1)
    return vec / np.linalg.norm(vec, axis=1, keepdims=True)
