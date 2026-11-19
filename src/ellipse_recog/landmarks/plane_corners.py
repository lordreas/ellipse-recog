"""Investigation extractor 2: corners where three large planes meet (docs/extractor_planes.md).

The large planes of :mod:`planes` (no vertical). Two planes are *adjacent* if they have voxel points within
``adjacent`` of each other (cells of that size, 27-neighbourhood). For every triple of pairwise adjacent planes
whose normals are pairwise at least ``min_angle_deg`` apart and whose normal determinant is at least
``min_det``, the first corner is the intersection point of the whole planes. Each plane needs 6 voxel points
within ``local_radius`` of it; the three planes are fitted again from those points and the corner is solved
again (``refine`` times, the angle tests each time; a move larger than ``local_radius`` rejects it). The corner
is kept only if each of the three planes has at least ``min_support`` voxel points within ``support_radius`` of
it (the corner is real, not an intersection in empty space). Corners closer than ``nms_radius`` are merged (the
best supported one stays).

Lines (pairs of adjacent planes at least ``min_angle_deg`` apart, with both planes within ``support_radius`` of
the line over at least ``min_line`` metres) are recorded as a by-product in ``run`` and not evaluated.

Landmark: the corner point; saliency = log of the support; size 0; feature ``geom``: the three pairwise angles
(sorted) and the determinant.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.spatial import cKDTree

from ..api import Frame
from .base import Extractor, Landmarks, normalise
from .planes import PLANE_DEFAULTS, PlaneSet, find_planes

CORNER_DEFAULTS = dict(
    adjacent=0.8,         # the match radius: planes that come this close can share a corner
    min_angle_deg=30.0,   # pairwise; with min_det the corner error stays below 2 x the plane error
    min_det=0.5,          # |n1 . (n2 x n3)| = sin(30 deg) for two planes at 30 deg and a third normal to both
    support_radius=0.8,   # the match radius: each plane has measured points this close to the corner
    min_support=3,        # voxel points per plane within support_radius
    local_radius=2.0,     # local plane fit around the corner
    refine=2,
    nms_radius=0.4,       # half the match radius
    min_line=0.8,         # by-product lines: shared support of at least the match radius
)


def adjacent_pairs(v: np.ndarray, plane: np.ndarray, cell: float) -> np.ndarray:
    """Pairs (a, b), a < b, of large planes with points in the same or neighbouring cells of size ``cell``."""
    sel = plane >= 0
    if not sel.any():
        return np.zeros((0, 2), np.int64)
    key = np.floor(v[sel] / cell).astype(np.int64)
    key -= key.min(0) - 1
    dims = key.max(0) + 2
    code = (key[:, 0] * dims[1] + key[:, 1]) * dims[2] + key[:, 2]
    pc = np.unique(np.c_[code, plane[sel]], axis=0)
    order = np.argsort(pc[:, 0], kind='stable')
    oc, op = pc[order, 0], pc[order, 1]
    out = []
    for dx, dy, dz in itertools.product((-1, 0, 1), repeat=3):
        cd = pc[:, 0] + (dx * dims[1] + dy) * dims[2] + dz
        lo, hi = np.searchsorted(oc, cd, 'left'), np.searchsorted(oc, cd, 'right')
        n = hi - lo
        if not n.any():
            continue
        a = np.repeat(pc[:, 1], n)
        b = op[np.concatenate([np.arange(l, h) for l, h in zip(lo[n > 0], hi[n > 0])])]
        out.append(np.c_[a, b][a < b])
    if not out:
        return np.zeros((0, 2), np.int64)
    return np.unique(np.concatenate(out), axis=0)


def fit_plane(x: np.ndarray):
    c = x.mean(0)
    _, vec = np.linalg.eigh(np.cov((x - c).T) + 1e-12 * np.eye(3))
    return vec[:, 0], c


class PlaneCorners(Extractor):
    kind = 'plane_corners'

    def __init__(self, **params):
        P = {**PLANE_DEFAULTS, **CORNER_DEFAULTS}
        unknown = set(params) - set(P)
        if unknown:
            raise TypeError(f'plane_corners: unknown parameters {sorted(unknown)}')
        P.update(params)
        super().__init__(**P)

    def _support(self, tree, lab, x, planes, radius):
        idx = tree.query_ball_point(x, radius)
        found = lab[np.asarray(idx, np.int64)] if len(idx) else np.zeros(0, np.int64)
        return np.array([(found == p).sum() for p in planes])

    def _ok(self, n):
        P = self.params
        c = np.abs([n[0] @ n[1], n[0] @ n[2], n[1] @ n[2]])
        return bool((c <= np.cos(np.radians(P['min_angle_deg']))).all() and abs(np.linalg.det(n)) >= P['min_det'])

    def corners(self, ps: PlaneSet):
        """Corner points (K, 3), their planes (K, 3), support (K,), normals (K, 3, 3); and lines (J, 2, 3)."""
        P = self.params
        L = len(ps.plane_n)
        empty = (np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0), np.zeros((0, 3, 3)), np.zeros((0, 2, 3)))
        if L < 2:
            return empty
        on = np.flatnonzero(ps.plane >= 0)
        pts, lab = ps.v[on], ps.plane[on]
        tree = cKDTree(pts)
        pairs = adjacent_pairs(ps.v, ps.plane, P['adjacent'])
        A = np.zeros((L, L), bool)
        A[pairs[:, 0], pairs[:, 1]] = A[pairs[:, 1], pairs[:, 0]] = True
        cos_min = np.cos(np.radians(P['min_angle_deg']))
        lines = self._lines(pts, lab, ps, pairs, cos_min)
        cand = []
        for a, b in pairs:
            if abs(ps.plane_n[a] @ ps.plane_n[b]) > cos_min:
                continue
            for c in np.flatnonzero(A[a] & A[b]):
                if c <= b:
                    continue
                cand.append((a, b, c))
        xs, trip, sup, nrm = [], [], [], []
        for t in cand:
            n = ps.plane_n[list(t)]
            if not self._ok(n):
                continue
            x = np.linalg.solve(n, np.einsum('ij,ij->i', n, ps.plane_c[list(t)]))
            if np.linalg.norm(x) > P['max_range']:
                continue
            # the whole-patch planes give a first corner; the local fits decide (a long or slightly curved
            # patch moves the first intersection by up to a metre)
            s = self._support(tree, lab, x, t, P['local_radius'])
            if (s < 6).any():
                continue
            good = True
            for _ in range(P['refine']):
                near = np.asarray(tree.query_ball_point(x, P['local_radius']), np.int64)
                nn, cc = [], []
                for p in t:
                    q = pts[near[lab[near] == p]]
                    if len(q) < 6:
                        good = False
                        break
                    ni, ci = fit_plane(q)
                    nn.append(ni)
                    cc.append(ci)
                if not good:
                    break
                n = np.array(nn)
                if not self._ok(n):
                    good = False
                    break
                x_new = np.linalg.solve(n, np.einsum('ij,ij->i', n, np.array(cc)))
                if np.linalg.norm(x_new - x) > P['local_radius']:
                    good = False
                    break
                x = x_new
            if not good:
                continue
            s = self._support(tree, lab, x, t, P['support_radius'])
            if (s < P['min_support']).any():
                continue
            xs.append(x)
            trip.append(t)
            sup.append(s.sum())
            nrm.append(n)
        if not xs:
            return (*empty[:4], lines)
        xs, trip, sup, nrm = np.array(xs), np.array(trip), np.array(sup, np.float64), np.array(nrm)
        keep = self._nms(xs, sup, P['nms_radius'])
        return xs[keep], trip[keep], sup[keep], nrm[keep], lines

    @staticmethod
    def _nms(x, score, radius):
        order = np.argsort(-score, kind='stable')
        tree = cKDTree(x)
        alive = np.ones(len(x), bool)
        keep = []
        for i in order:
            if alive[i]:
                keep.append(i)
                alive[tree.query_ball_point(x[i], radius)] = False
        return np.array(keep, np.int64)

    def _lines(self, pts, lab, ps, pairs, cos_min):
        P = self.params
        out = []
        for a, b in pairs:
            na, nb = ps.plane_n[a], ps.plane_n[b]
            if abs(na @ nb) > cos_min:
                continue
            u = np.cross(na, nb)
            u /= np.linalg.norm(u)
            M = np.array([na, nb, u])
            x0 = np.linalg.solve(M, [na @ ps.plane_c[a], nb @ ps.plane_c[b], u @ (ps.plane_c[a] + ps.plane_c[b]) / 2])
            iv = []
            for p in (a, b):
                q = pts[lab == p] - x0
                t = q @ u
                dist = np.linalg.norm(q - t[:, None] * u, axis=1)
                t = t[dist <= P['support_radius']]
                if len(t) < P['min_support']:
                    break
                iv.append((t.min(), t.max()))
            if len(iv) < 2:
                continue
            lo, hi = max(iv[0][0], iv[1][0]), min(iv[0][1], iv[1][1])
            if hi - lo >= P['min_line']:
                out.append([x0 + lo * u, x0 + hi * u])
        return np.array(out).reshape(-1, 2, 3)

    def run(self, points: np.ndarray, ps=None):
        """Landmarks, planes and (corners, their planes, support, normals, lines). ``ps``: as in
        ``PlaneClusters.run``."""
        ps = find_planes(points, self.params) if ps is None else ps
        xs, trip, sup, nrm, lines = self.corners(ps)
        if not len(xs):
            return Landmarks.empty(self.kind), ps, (xs, trip, sup, nrm, lines)
        c = np.abs(np.stack([np.einsum('ij,ij->i', nrm[:, 0], nrm[:, 1]), np.einsum('ij,ij->i', nrm[:, 0], nrm[:, 2]),
                             np.einsum('ij,ij->i', nrm[:, 1], nrm[:, 2])], 1))
        ang = np.sort(np.arccos(np.clip(c, 0, 1)), axis=1) / (np.pi / 2)
        det = np.abs(np.linalg.det(nrm))
        lm = Landmarks(xs.astype(np.float32), np.log(sup).astype(np.float32), np.zeros(len(xs), np.float32),
                       {'geom': normalise(np.c_[ang, det])}, self.kind)
        return lm, ps, (xs, trip, sup, nrm, lines)

    def extract(self, frame: Frame) -> Landmarks:
        return self.run(frame.points)[0]


EXTRACTOR = PlaneCorners
