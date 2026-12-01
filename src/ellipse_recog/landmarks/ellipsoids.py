"""Ellipsoids of plane patches and objects (TLS bench, docs/spires_tls_bench.md, detector e; the segment ellipsoids
of G3Reg, Qiao et al. 2023). Investigation code; no method uses it.

No step reads the vertical. Covariances come from voxel centroids, not from the raw points, so that the point
density of a sensor does not weight them.

1. Range filter (3D range from the sensor; none for a tile of the terrestrial laser scanner cloud) and voxel
   centroids at ``voxel`` metres.
2. Cells of ``cell`` metres. A cell with at least ``min_cell_points`` centroids is planar if the square root of
   the smallest eigenvalue of its covariance is at most ``max_thickness`` and that of the middle one at least
   ``min_spread``.
3. Plane segments: connected components of neighbouring planar cells (26-neighbourhood) whose normals agree within
   ``angle_deg`` and whose centres lie within ``plane_dist`` of each other's plane. Bounded size: a component is cut
   by cells of ``max_patch`` metres; each piece is one plane patch.
4. Objects: the centroids of the other cells, except those within ``remove_dist`` of the plane of a neighbouring
   planar cell, clustered with the present link (``planes.cluster3d``: ``link_base`` + ``link_slope`` x range, at
   most ``link_cap``). A cluster with at least ``min_points`` centroids and a largest extent of ``min_extent`` to
   ``max_extent`` is one object.
5. Every patch and object: mean and 3 x 3 covariance of its centroids = an ellipsoid. Axis standard deviations
   s1 >= s2 >= s3 (square roots of the eigenvalues). Class (``kind``): 0 line (s2 < ``line_ratio`` s1), 1 plane
   patch (s3 < ``flat_ratio`` s2, not a line), 2 compact (otherwise).
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..api import Frame
from .base import Extractor, Landmarks
from .lidar_corners import voxel_downsample
from .planes import cluster3d

ELL_DEFAULTS = dict(
    voxel=0.15,            # the object voxel
    cell=1.0,              # plane test cells (about 1 m asked)
    min_cell_points=8,
    max_thickness=0.05,    # range noise of the sensors (+-3 cm) and the voxel
    min_spread=0.15,       # more than one scan line in the cell
    angle_deg=15.0,
    plane_dist=0.10,
    max_patch=4.0,         # bounded patch size (metres)
    remove_dist=0.10,
    link_base=0.3, link_slope=0.06, link_cap=0.9,     # hand-held link of docs/extractor_planes.md; 0 slope for a tile
    min_points=6, min_extent=0.25, max_extent=6.0,
    line_ratio=0.35, flat_ratio=0.35,
    min_range=1.0, max_range=60.0,
)
CLASSES = ('line', 'plane', 'compact')


def _cells(v: np.ndarray, cell: float):
    key = np.floor(v / cell).astype(np.int64)
    key -= key.min(0) - 1
    dims = key.max(0) + 2
    lin = (key[:, 0] * dims[1] + key[:, 1]) * dims[2] + key[:, 2]
    u, inv = np.unique(lin, return_inverse=True)
    return u, inv, dims


def group_moments(x: np.ndarray, lab: np.ndarray, n: int):
    """Count, mean and covariance (population) of the points of each label 0..n-1."""
    cnt = np.bincount(lab, minlength=n).astype(np.float64)
    m = np.stack([np.bincount(lab, x[:, i], minlength=n) for i in range(3)], 1) / np.maximum(cnt, 1)[:, None]
    d = x - m[lab]
    C = np.zeros((n, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            C[:, i, j] = C[:, j, i] = np.bincount(lab, d[:, i] * d[:, j], minlength=n) / np.maximum(cnt, 1)
    return cnt, m, C


def classify(C: np.ndarray, line_ratio: float, flat_ratio: float):
    """Axis standard deviations (descending), axes (columns, same order) and class of each covariance."""
    w, U = np.linalg.eigh(C)
    w, U = w[:, ::-1], U[:, :, ::-1]
    s = np.sqrt(np.clip(w, 0, None))
    line = s[:, 1] < line_ratio * s[:, 0]
    flat = ~line & (s[:, 2] < flat_ratio * s[:, 1])
    return s, U, np.where(line, 0, np.where(flat, 1, 2))


class Ellipsoids(Extractor):
    kind = 'ellipsoids'

    def __init__(self, **params):
        unknown = set(params) - set(ELL_DEFAULTS)
        if unknown:
            raise ValueError(f'unknown parameters {sorted(unknown)}')
        super().__init__(**{**ELL_DEFAULTS, **params})

    def run(self, points: np.ndarray):
        """Ellipsoids: centres (M, 3), covariances (M, 3, 3), class (M,), voxel count (M,), source (M,) 0 patch 1 object."""
        P = self.params
        p = np.asarray(points, np.float64)
        r = np.linalg.norm(p, axis=1)
        sel = r >= P['min_range']
        if P['max_range']:
            sel &= r <= P['max_range']
        p = p[sel]
        empty = (np.zeros((0, 3)), np.zeros((0, 3, 3)), np.zeros(0, np.int64), np.zeros(0), np.zeros(0, np.int64))
        if len(p) < 10:
            return empty
        v = voxel_downsample(p, P['voxel'])
        u, inv, dims = _cells(v, P['cell'])
        nc = len(u)
        cnt, cm, cC = group_moments(v, inv, nc)
        w, U = np.linalg.eigh(cC)
        s = np.sqrt(np.clip(w, 0, None))
        planar = (cnt >= P['min_cell_points']) & (s[:, 0] <= P['max_thickness']) & (s[:, 1] >= P['min_spread'])
        normal = U[:, :, 0]
        # neighbouring planar cells (26-neighbourhood) that agree: plane segments
        pc = np.flatnonzero(planar)
        src, dst = [], []
        if len(pc):
            offs = [(dx * dims[1] + dy) * dims[2] + dz for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                    if (dx, dy, dz) > (0, 0, 0)]
            for o in offs:
                j = np.searchsorted(u, u[pc] + o)
                j = np.minimum(j, nc - 1)
                hit = (u[j] == u[pc] + o) & planar[j]
                a, b = pc[hit], j[hit]
                if not len(a):
                    continue
                cos = np.abs((normal[a] * normal[b]).sum(1))
                da = np.abs(((cm[b] - cm[a]) * normal[a]).sum(1))
                db = np.abs(((cm[a] - cm[b]) * normal[b]).sum(1))
                ok = (cos >= np.cos(np.radians(P['angle_deg']))) & (da <= P['plane_dist']) & (db <= P['plane_dist'])
                src.append(a[ok])
                dst.append(b[ok])
        seg = np.full(nc, -1, np.int64)
        if len(pc):
            src = np.concatenate(src) if src else np.zeros(0, np.int64)
            dst = np.concatenate(dst) if dst else np.zeros(0, np.int64)
            g = coo_matrix((np.ones(len(src)), (src, dst)), shape=(nc, nc))
            comp = connected_components(g, directed=False)[1]
            # bounded patch size: cut every component by cells of max_patch
            pk = np.floor(cm[pc] / P['max_patch']).astype(np.int64)
            key = np.c_[comp[pc], pk]
            _, seg_pc = np.unique(key, axis=0, return_inverse=True)
            seg[pc] = seg_pc.ravel()
        xs, Cs, srcs, ns = [], [], [], []
        on_plane = seg[inv] >= 0
        if on_plane.any():
            ns_, m_, C_ = group_moments(v[on_plane], seg[inv][on_plane], int(seg.max()) + 1)
            keep = ns_ >= P['min_points']
            xs.append(m_[keep])
            Cs.append(C_[keep])
            ns.append(ns_[keep])
            srcs.append(np.zeros(int(keep.sum()), np.int64))
        # objects: the other centroids, without those on the plane of a neighbouring planar cell
        rest = np.flatnonzero(~on_plane)
        if len(rest) and len(pc):
            near = np.zeros(len(rest), bool)
            cr = u[inv[rest]]
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        t = cr + (dx * dims[1] + dy) * dims[2] + dz
                        j = np.minimum(np.searchsorted(u, t), nc - 1)
                        hit = (u[j] == t) & planar[j]
                        if hit.any():
                            jj = j[hit]
                            d = np.abs(((v[rest[hit]] - cm[jj]) * normal[jj]).sum(1))
                            near[np.flatnonzero(hit)[d <= P['remove_dist']]] = True
            rest = rest[~near]
        if len(rest) >= P['min_points']:
            q = v[rest]
            lab = cluster3d(q, P['link_base'], P['link_slope'], P['link_cap'])
            n_, m_, C_ = group_moments(q, lab, int(lab.max()) + 1)
            s_, _, _ = classify(C_, P['line_ratio'], P['flat_ratio'])
            ext = 4.0 * s_[:, 0]                       # largest extent: about 4 standard deviations
            keep = (n_ >= P['min_points']) & (ext >= P['min_extent']) & (ext <= P['max_extent'])
            xs.append(m_[keep])
            Cs.append(C_[keep])
            ns.append(n_[keep])
            srcs.append(np.ones(int(keep.sum()), np.int64))
        if not xs:
            return empty
        x, C, n, so = map(np.concatenate, (xs, Cs, ns, srcs))
        _, _, k = classify(C, P['line_ratio'], P['flat_ratio'])
        return x, C, k, n, so

    def extract(self, frame: Frame) -> Landmarks:
        x, C, k, n, _ = self.run(frame.points)
        s, _, _ = classify(C, self.params['line_ratio'], self.params['flat_ratio']) if len(C) else (np.zeros((0, 3)),) * 3
        keep = k != 1
        return Landmarks(x[keep].astype(np.float32), np.log(n[keep]).astype(np.float32),
                         (4 * s[keep, 0]).astype(np.float32) if len(s) else np.zeros(0, np.float32), {}, self.kind)

    def landmark_set(self, points: np.ndarray, with_planes: bool = False):
        """Lines and compact ellipsoids (plane patches too with ``with_planes``) as the engine's input
        (``core/types.py``): ``x`` the centres, ``kind`` the class. The shape covariances go to
        ``meta['shape_cov']``, not to ``cov`` (the position uncertainty; their relation is measured in the bench)."""
        from ..core.types import LandmarkSet
        x, C, k, n, _ = self.run(points)
        keep = np.ones(len(x), bool) if with_planes else k != 1
        return LandmarkSet(x[keep], kind=k[keep], meta=dict(kind=self.kind, count=n[keep], shape_cov=C[keep]))


EXTRACTOR = Ellipsoids
