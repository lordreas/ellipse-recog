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

``position = "axis"`` (improvement idea, not the default): the landmark is the
object's vertical axis at ground height instead of the centroid. For thin
objects (poles, trunks) the axis is a circle fit to the horizontal points,
otherwise the centre of the footprint box; z is the local ground. A centroid
moves with the visible side of an object, the axis does not.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..api import Frame
from .base import Extractor, Landmarks, normalise
from .lidar_corners import voxel_downsample


def circle_fit(xy: np.ndarray):
    """Algebraic (Kasa) circle fit; returns centre and radius."""
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:2]
    return c, float(np.sqrt(max(sol[2] + c @ c, 0)))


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


def range_image_clusters(p: np.ndarray, ring: np.ndarray, voxel: float, base: float = 0.3, slope: float = 0.012,
                         cap: float = 0.9, width: int = 1800):
    """Clusters from range-image adjacency (improvement idea: a fast replacement for ``cluster``).

    Points are placed in a rings x azimuth image (one point per cell, the nearest). Cells up to two
    steps apart are linked if their points are closer than the same range-adaptive distance that
    ``cluster`` uses; connected components give the clusters. Returns the voxel-downsampled points
    of every cluster and their labels, the inputs of the per-cluster statistics.
    """
    rows = int(ring.max()) + 1
    col = np.minimum(((np.arctan2(p[:, 1], p[:, 0]) + np.pi) / (2 * np.pi) * width).astype(np.int64), width - 1)
    cell = ring.astype(np.int64) * width + col
    order = np.lexsort((np.einsum('ij,ij->i', p, p), cell))
    rep = order[np.r_[True, cell[order][1:] != cell[order][:-1]]]
    p, cell = p[rep], cell[rep]
    img = np.full(rows * width, -1, np.int64)
    img[cell] = np.arange(len(p))
    img = img.reshape(rows, width)
    r_, c_ = cell // width, cell % width
    rr = np.hypot(p[:, 0], p[:, 1])
    src, dst = [], []
    for dr, dc in ((0, 1), (0, 2), (1, -1), (1, 0), (1, 1), (2, -1), (2, 0), (2, 1)):
        r2 = r_ + dr
        ok = r2 < rows
        j = np.full(len(p), -1, np.int64)
        j[ok] = img[r2[ok], (c_[ok] + dc) % width]
        i = np.flatnonzero(j >= 0)
        j = j[i]
        d = np.linalg.norm(p[i] - p[j], axis=1)
        keep = d <= np.clip(base + slope * 0.5 * (rr[i] + rr[j]), base, cap)
        src.append(i[keep])
        dst.append(j[keep])
    src, dst = np.concatenate(src), np.concatenate(dst)
    lab = connected_components(coo_matrix((np.ones(len(src)), (src, dst)), shape=(len(p), len(p))), directed=False)[1]
    vox = np.floor(p / voxel).astype(np.int64)
    vox -= vox.min(axis=0)
    dims = vox.max(axis=0) + 1
    lin = ((lab.astype(np.int64) * dims[0] + vox[:, 0]) * dims[1] + vox[:, 1]) * dims[2] + vox[:, 2]
    _, inv, cnt = np.unique(lin, return_inverse=True, return_counts=True)
    v = np.zeros((len(cnt), 3))
    np.add.at(v, inv, p)
    lab_v = np.zeros(len(cnt), np.int64)
    lab_v[inv] = lab
    return v / cnt[:, None], lab_v


def cluster_statistics(v: np.ndarray, lab: np.ndarray, P: dict, gtree=None, ground_z=None):
    """Compact clusters -> landmark position, saliency, size, geometric feature and member points.

    ``v`` are the voxel points, ``lab`` their cluster labels. With ``gtree`` (a 2D tree over the
    points that ``ground_z`` belongs to) the position is the object's axis at ground height.
    """
    order = np.argsort(lab, kind='stable')
    lab_s = lab[order]
    starts = np.flatnonzero(np.r_[True, lab_s[1:] != lab_s[:-1]])
    ends = np.r_[starts[1:], len(lab_s)]
    big = ends - starts >= P['min_points']
    xyz, sal, size, geom, members = [], [], [], [], []
    for s, e in zip(starts[big], ends[big]):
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
        if gtree is not None:
            centre = c[:, :2].mean(0) + vec2 @ ((proj.max(0) + proj.min(0)) / 2)
            if major < 0.8 and len(c) >= 8:
                cc, rad = circle_fit(c[:, :2])
                if rad < 0.6 and np.linalg.norm(cc - c[:, :2].mean(0)) < 0.6:
                    centre = cc
            _, gi = gtree.query(centre)
            xyz.append(np.r_[centre, ground_z[gi]])
        else:
            xyz.append(c.mean(0))
        sal.append(np.log(len(c)))
        size.append(max(major, ez))
        geom.append([np.log1p(major), np.log1p(minor), np.log1p(ez), *(ev3 / max(ev3.sum(), 1e-12)),
                     np.log1p(max(c[:, 2].min() + 3.0, 0))])
        members.append(c)
    return xyz, sal, size, geom, members


class Objects(Extractor):
    kind = 'objects'

    def __init__(self, voxel=0.15, min_height=0.3, max_height=6.0, max_range=60.0, max_footprint=2.0,
                 min_extent_z=0.5, min_points=12, clip=False, clip_model='ViT-B-16', sam_model='facebook/sam-vit-base',
                 position='centroid', cluster='euclidean'):
        super().__init__(voxel=voxel, min_height=min_height, max_height=max_height, max_range=max_range,
                         max_footprint=max_footprint, min_extent_z=min_extent_z, min_points=min_points, clip=clip,
                         clip_model=clip_model if clip else None, sam_model=sam_model if clip else None)
        if position != 'centroid':                 # keeps the cache key of the default unchanged
            self.params['position'] = position
        if cluster != 'euclidean':
            self.params['cluster'] = cluster

    def extract(self, frame: Frame) -> Landmarks:
        P = self.params
        p = frame.points.astype(np.float64)
        r = np.linalg.norm(p[:, :2], axis=1)
        sel = (r > 2.5) & (r < P['max_range'])
        p, ring = p[sel], frame.ring[sel]
        h = height_above_ground(p)
        ground_z = p[:, 2] - h
        keep = (h > P['min_height']) & (h < P['max_height'])
        p, ground_z, ring = p[keep], ground_z[keep], ring[keep]
        axis = P.get('position', 'centroid') == 'axis'
        gtree = cKDTree(p[:, :2]) if axis else None
        if len(p) < P['min_points']:
            return Landmarks.empty(self.kind)
        if P.get('cluster', 'euclidean') == 'range_image':
            v, lab = range_image_clusters(p, ring, P['voxel'])
        else:
            v = voxel_downsample(p, P['voxel'])
            lab = cluster(v)
        xyz, sal, size, geom, members = cluster_statistics(v, lab, P, gtree, ground_z)
        if not xyz:
            return Landmarks.empty(self.kind)
        feats = {'geom': normalise(np.asarray(geom))}
        if P['clip']:
            from .appearance import object_clip
            feats['clip'] = object_clip(frame, members, P['clip_model'], P['sam_model'])
        return Landmarks(np.asarray(xyz, np.float32), np.asarray(sal, np.float32), np.asarray(size, np.float32),
                         feats, self.kind)
