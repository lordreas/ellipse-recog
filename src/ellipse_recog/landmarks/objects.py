"""L3: objects from the LiDAR, appearance from the camera (plan section 7).

Ground removal (local minimum height on a 2 m grid), voxel downsampling,
Euclidean clustering with a range-adaptive radius, compact clusters only
(footprint up to ``max_footprint``, enough height and points). Position =
cluster centroid. Features:

- ``geom``: log extents (major, minor, height), normalised eigenvalues and
  relative base height; always present;
- ``clip``: CLIP embedding of the object's image crop masked by a SAM mask
  prompted with the projected cluster box; present only where the cluster
  projects into the image and the mask agrees with the projected points
  (enabled with ``clip=True``; needs the ``vision`` extra and a GPU).

The zero-shot ``transient`` flag of the plan is not implemented yet.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..api import Frame
from .base import Extractor, Landmarks, normalise
from .lidar_corners import voxel_downsample


def height_above_ground(p: np.ndarray, cell: float = 2.0) -> np.ndarray:
    key = np.floor(p[:, :2] / cell).astype(np.int64)
    key -= key.min(0)
    w = key[:, 1].max() + 1
    lin = key[:, 0] * w + key[:, 1]
    uniq, inv = np.unique(lin, return_inverse=True)
    low = np.full(len(uniq), np.inf)
    np.minimum.at(low, inv, p[:, 2])
    # neighbourhood minimum (3 x 3 cells) is robust to cells covered only by objects
    grid = dict(zip(uniq.tolist(), low.tolist()))
    ground = np.empty(len(uniq))
    for k, u in enumerate(uniq.tolist()):
        i, j = divmod(u, w)
        ground[k] = min(grid.get((i + di) * w + (j + dj), np.inf) for di in (-1, 0, 1) for dj in (-1, 0, 1))
    return p[:, 2] - ground[inv]


def cluster(p: np.ndarray, base: float = 0.3, slope: float = 0.012, cap: float = 0.9) -> np.ndarray:
    r = np.linalg.norm(p[:, :2], axis=1)
    pairs = cKDTree(p).query_pairs(cap, output_type='ndarray')
    if not len(pairs):
        return np.arange(len(p))
    d = np.linalg.norm(p[pairs[:, 0]] - p[pairs[:, 1]], axis=1)
    lim = np.clip(base + slope * 0.5 * (r[pairs[:, 0]] + r[pairs[:, 1]]), base, cap)
    pairs = pairs[d <= lim]
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(p), len(p)))
    return connected_components(g, directed=False)[1]


class Objects(Extractor):
    kind = 'objects'

    def __init__(self, voxel=0.15, min_height=0.3, max_height=6.0, max_range=60.0, max_footprint=2.0,
                 min_extent_z=0.5, min_points=12, clip=False, clip_model='ViT-B-16', sam_model='facebook/sam-vit-base'):
        super().__init__(voxel=voxel, min_height=min_height, max_height=max_height, max_range=max_range,
                         max_footprint=max_footprint, min_extent_z=min_extent_z, min_points=min_points, clip=clip,
                         clip_model=clip_model if clip else None, sam_model=sam_model if clip else None)

    def extract(self, frame: Frame) -> Landmarks:
        P = self.params
        p = frame.points.astype(np.float64)
        r = np.linalg.norm(p[:, :2], axis=1)
        p = p[(r > 2.5) & (r < P['max_range'])]
        h = height_above_ground(p)
        p = p[(h > P['min_height']) & (h < P['max_height'])]
        if len(p) < P['min_points']:
            return Landmarks.empty(self.kind)
        v = voxel_downsample(p, P['voxel'])
        lab = cluster(v)
        order = np.argsort(lab, kind='stable')
        lab_s = lab[order]
        starts = np.flatnonzero(np.r_[True, lab_s[1:] != lab_s[:-1]])
        ends = np.r_[starts[1:], len(lab_s)]
        xyz, sal, size, geom, members = [], [], [], [], []
        for s, e in zip(starts, ends):
            if e - s < P['min_points']:
                continue
            c = v[order[s:e]]
            xy = c[:, :2] - c[:, :2].mean(0)
            ev2, vec2 = np.linalg.eigh(np.cov(xy.T) + 1e-9 * np.eye(2))
            proj = xy @ vec2
            ext = proj.max(0) - proj.min(0)
            major, minor = float(ext.max()), float(ext.min())
            ez = float(c[:, 2].max() - c[:, 2].min())
            if major > P['max_footprint'] or ez < P['min_extent_z']:
                continue
            ev3 = np.clip(np.linalg.eigvalsh(np.cov(c.T)), 0, None)[::-1]
            xyz.append(c.mean(0))
            sal.append(np.log(len(c)))
            size.append(max(major, ez))
            geom.append([np.log1p(major), np.log1p(minor), np.log1p(ez), *(ev3 / max(ev3.sum(), 1e-12)),
                         np.log1p(max(c[:, 2].min() + 3.0, 0))])
            members.append(c)
        if not xyz:
            return Landmarks.empty(self.kind)
        feats = {'geom': normalise(np.asarray(geom))}
        if P['clip']:
            from .appearance import object_clip
            feats['clip'] = object_clip(frame, members, P['clip_model'], P['sam_model'])
        return Landmarks(np.asarray(xyz, np.float32), np.asarray(sal, np.float32), np.asarray(size, np.float32),
                         feats, self.kind)
