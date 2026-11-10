"""L1: LiDAR corners from the local structure tensor (the "local Hessian"), 360 degrees.

The scan is voxel-downsampled; for every voxel point the covariance of its
neighbours within a metric radius gives eigenvalues l1 >= l2 >= l3. Corner
response = l3 (the smallest eigenvalue), kept only where the neighbourhood is
not near-isotropic in either pair of eigenvalues (ISS-style ratios, which
reject flat, linear and blob-like symmetric neighbourhoods). Non-maximum
suppression at a metric radius, then the strongest ``n_max`` remain.
Feature ``eig``: normalised eigenvalues at two radii (6-D, L2-normalised).
"""
from __future__ import annotations

import os

import numpy as np
from scipy.spatial import cKDTree

from ..api import Frame
from .base import Extractor, Landmarks, normalise


def voxel_downsample(p: np.ndarray, size: float) -> np.ndarray:
    key = np.floor(p / size).astype(np.int64)
    key -= key.min(axis=0)
    dims = key.max(axis=0) + 1
    lin = (key[:, 0] * dims[1] + key[:, 1]) * dims[2] + key[:, 2]
    _, inv, cnt = np.unique(lin, return_inverse=True, return_counts=True)
    out = np.zeros((len(cnt), 3))
    np.add.at(out, inv, p)
    return out / cnt[:, None]


def structure_eigs(p: np.ndarray, tree: cKDTree, radius: float, k: int = 32, min_n: int = 8):
    """Eigenvalues (descending) and counts of the neighbourhood covariance for every point."""
    workers = int(os.environ.get('LANDMARK_WORKERS', '-1'))   # 1 when extracting in parallel processes
    d, idx = tree.query(p, k=k, distance_upper_bound=radius, workers=workers)
    valid = np.isfinite(d)
    idx = np.where(valid, idx, 0)
    nb = p[idx]
    w = valid[..., None].astype(float)
    n = valid.sum(1)
    mean = (nb * w).sum(1) / np.maximum(n, 1)[:, None]
    c = (nb - mean[:, None]) * w
    cov = np.einsum('nki,nkj->nij', c, c) / np.maximum(n, 1)[:, None, None]
    ev = np.linalg.eigvalsh(cov)[:, ::-1]
    ev[n < min_n] = np.nan
    return np.clip(ev, 0, None), n


def nms(p: np.ndarray, score: np.ndarray, radius: float, n_max: int) -> np.ndarray:
    order = np.argsort(-score)
    order = order[np.isfinite(score[order])]
    tree = cKDTree(p)
    alive = np.ones(len(p), bool)
    keep = []
    for i in order:
        if not alive[i]:
            continue
        keep.append(i)
        if len(keep) >= n_max:
            break
        alive[tree.query_ball_point(p[i], radius)] = False
    return np.asarray(keep, int)


class LidarCorners(Extractor):
    kind = 'lidar_corners'

    def __init__(self, voxel=0.2, radius=0.8, radius2=1.6, nms_radius=1.5, n_max=400, min_range=2.5,
                 max_range=60.0, ratio21=0.9, ratio32=0.9, min_height=-1.5):
        super().__init__(voxel=voxel, radius=radius, radius2=radius2, nms_radius=nms_radius, n_max=n_max,
                         min_range=min_range, max_range=max_range, ratio21=ratio21, ratio32=ratio32,
                         min_height=min_height)

    def extract(self, frame: Frame) -> Landmarks:
        P = self.params
        pts = frame.points.astype(np.float64)
        r = np.linalg.norm(pts[:, :2], axis=1)
        pts = pts[(r > P['min_range']) & (r < P['max_range'])]
        v = voxel_downsample(pts, P['voxel'])
        tree = cKDTree(v)
        e1, n1 = structure_eigs(v, tree, P['radius'])
        e2, _ = structure_eigs(v, tree, P['radius2'], k=64)
        with np.errstate(invalid='ignore', divide='ignore'):
            ok = (e1[:, 1] / e1[:, 0] < P['ratio21']) & (e1[:, 2] / e1[:, 1] < P['ratio32'])
        # ground (below the sensor) is excluded: corners on curbs remain, flat road does not respond anyway
        ok &= v[:, 2] > P['min_height']
        score = np.where(ok, e1[:, 2], np.nan)
        keep = nms(v, score, P['nms_radius'], P['n_max'])
        if not len(keep):
            return Landmarks.empty(self.kind)
        eig = np.concatenate([e1[keep] / np.maximum(e1[keep].sum(1, keepdims=True), 1e-12),
                              e2[keep] / np.maximum(np.nansum(e2[keep], 1, keepdims=True), 1e-12)], axis=1)
        return Landmarks(v[keep].astype(np.float32), score[keep].astype(np.float32),
                         np.zeros(len(keep), np.float32), {'eig': normalise(np.nan_to_num(eig))}, self.kind)
