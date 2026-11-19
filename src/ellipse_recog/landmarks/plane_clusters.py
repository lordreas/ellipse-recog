"""Investigation extractor 1: remove all large planes, cluster the rest (docs/extractor_planes.md).

The general form of "remove the ground, cluster what stands on it" without a vertical: the large planes of the
scan (floor, walls, ceiling, facades, road; :mod:`planes`) and every point within ``remove_dist`` of them are
removed, the remaining voxel points are clustered with the range-adaptive link of ``objects.cluster`` (range in
3D), and every cluster with at least ``min_points`` voxels and a largest extent between ``min_extent`` and
``max_extent`` is one landmark: centroid, size = largest extent along its principal axes.

Feature ``geom``: log extents along the three principal axes and the normalised eigenvalues (no base height:
there is no vertical). Not a default anywhere.
"""
from __future__ import annotations

import numpy as np

from ..api import Frame
from .base import Extractor, Landmarks, normalise
from .planes import PLANE_DEFAULTS, cluster3d, find_planes

CLUSTER_DEFAULTS = dict(
    link_base=0.3,     # objects.cluster
    link_slope=0.012,  # objects.cluster (Boreas, 128 beams); Hesai QT64: 0.06 (the same multiple of its beam spacing)
    link_cap=0.9,      # objects.cluster
    min_points=6,      # today's frozen object value (voxels)
    min_extent=0.25,   # today's frozen min_extent_z, here on the largest extent
    max_extent=4.0,    # today's frozen max_footprint, here on the largest extent
)


def cluster_landmarks(v: np.ndarray, lab: np.ndarray, P: dict):
    """Centroid, voxel count, extents (descending) and eigenvalues of every kept cluster; member indices."""
    order = np.argsort(lab, kind='stable')
    ls = lab[order]
    starts = np.flatnonzero(np.r_[True, ls[1:] != ls[:-1]])
    ends = np.r_[starts[1:], len(ls)]
    out = []
    for s, e in zip(starts, ends):
        if e - s < P['min_points']:
            continue
        idx = order[s:e]
        c = v[idx]
        m = c.mean(0)
        ev, vec = np.linalg.eigh(np.cov((c - m).T) + 1e-12 * np.eye(3))
        proj = (c - m) @ vec
        ext = np.sort(proj.max(0) - proj.min(0))[::-1]
        if ext[0] > P['max_extent'] or ext[0] < P['min_extent']:
            continue
        out.append((m, len(idx), ext, np.clip(ev[::-1], 0, None), idx))
    return out


class PlaneClusters(Extractor):
    kind = 'plane_clusters'

    def __init__(self, **params):
        P = {**PLANE_DEFAULTS, **CLUSTER_DEFAULTS}
        unknown = set(params) - set(P)
        if unknown:
            raise TypeError(f'plane_clusters: unknown parameters {sorted(unknown)}')
        P.update(params)
        super().__init__(**P)

    def run(self, points: np.ndarray, ps=None):
        """Landmarks and the intermediate results (planes, cluster labels) for figures and statistics.
        ``ps``: the planes of ``points`` found before with the same plane parameters (shared with the corners)."""
        P = self.params
        ps = find_planes(points, P) if ps is None else ps
        rest = np.flatnonzero(~ps.removed)
        lab = cluster3d(ps.v[rest], P['link_base'], P['link_slope'], P['link_cap'])
        cl = cluster_landmarks(ps.v[rest], lab, P)
        members = np.full(len(ps.v), -1, np.int64)
        for k, (*_, idx) in enumerate(cl):
            members[rest[idx]] = k
        if not cl:
            return Landmarks.empty(self.kind), ps, members
        xyz = np.array([c[0] for c in cl])
        n = np.array([c[1] for c in cl], np.float64)
        ext = np.array([c[2] for c in cl])
        ev = np.array([c[3] for c in cl])
        geom = np.c_[np.log1p(ext), ev / np.maximum(ev.sum(1, keepdims=True), 1e-12)]
        lm = Landmarks(xyz.astype(np.float32), np.log(n).astype(np.float32), ext[:, 0].astype(np.float32),
                       {'geom': normalise(geom)}, self.kind)
        return lm, ps, members

    def extract(self, frame: Frame) -> Landmarks:
        return self.run(frame.points)[0]


EXTRACTOR = PlaneClusters
