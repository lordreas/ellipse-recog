"""Edges of the range image (TLS bench, round 4, docs/spires_tls_bench.md section 13). Investigation code; no method
uses it.

Input: one or more scans, each with its points in its sensor frame, its range-image row of every point (the ring of a
Hesai scan; the beam row of a virtual scan) and its column (azimuth bin of ``cols`` per turn, computed from the points
if not given), and the pose of the scan in a common frame; ``R`` levels the common frame (IMU gravity).

1. Range image per scan: the nearest point of every (row, column) cell.
2. Occlusion edges: two neighbours on a ring (next valid column within ``gap``) or in the same column of two
   neighbouring rows whose ranges differ by more than ``occ_abs`` + ``occ_rel`` x the nearer range. Only the
   FOREGROUND (nearer) point is kept: it lies on a real object boundary; the far point is a shadow border.
3. Curvature edges (LOAM): c = |sum_j (p_j - p_i)| / (2 h |p_i|) over ``curv_half`` = h neighbours on each side on
   the ring (contiguous, no range jump in the window); an edge if c > ``curv_thr`` and not an occlusion edge.
4. Segments: edge points of neighbouring cells (same ring up to 2 columns, next ring up to 2 columns) are linked if
   their 3D distance is below ``link_abs`` + ``link_rel`` x range; each connected component with at least
   ``min_points`` points that is a line (second axis below ``line_ratio`` x the first; length = 4 standard deviations
   at least ``min_length``) is a segment: its mean point and its direction (levelled frame).
5. Landmark: a near-vertical segment (within ``vertical_deg`` of the vertical) gives its horizontal position at the
   ground height under it (lowest point of the 3 x 3 cells of ``ground_cell``); another segment gives its mean
   point. ``kind``: 0 occlusion and vertical, 1 occlusion and other, 2 curvature and vertical, 3 curvature and other.
   Landmarks of several scans (a submap) closer than ``merge`` (same kind) are averaged.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .base import Extractor
from .ellipsoids import group_moments
from .topview_corners import ground_at, ground_grid

EDGE_DEFAULTS = dict(
    cols=1200,               # 0.3 deg per column: about the QT64 azimuth step (about 1,200 points per ring and turn)
    occ_abs=0.5, occ_rel=0.1,
    gap=2,
    curv_half=5,             # LOAM: 5 points on each side
    curv_thr=0.01,            # c is divided by the range: a 90 deg crease at 10 m gives about 0.006-0.01
    link_abs=0.3, link_rel=0.02,
    min_points=4, min_length=0.5, line_ratio=0.3,
    vertical_deg=20.0, ground_cell=2.0,
    min_range=1.0, max_range=40.0,
    merge=0.5,
)
_LINKS = ((0, 1), (0, 2), (1, -2), (1, -1), (1, 0), (1, 1), (1, 2))


def range_image(r: np.ndarray, row: np.ndarray, col: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """(rows, cols) index of the nearest point per cell, -1 where empty."""
    key = row.astype(np.int64) * cols + col.astype(np.int64)
    order = np.lexsort((r, key))
    first = order[np.r_[True, key[order][1:] != key[order][:-1]]]
    img = np.full(rows * cols, -1, np.int64)
    img[key[first]] = first
    return img.reshape(rows, cols)


def edge_cells(p: np.ndarray, r: np.ndarray, img: np.ndarray, P: dict):
    """Occlusion (foreground) and curvature edge masks over the image cells."""
    rows, cols = img.shape
    valid = img >= 0
    R = np.where(valid, r[np.maximum(img, 0)], np.inf)
    occ = np.zeros_like(valid)
    curv = np.zeros_like(valid)
    h = int(P['curv_half'])
    for k in range(rows):
        cs = np.flatnonzero(valid[k])
        m = len(cs)
        if m < 3:
            continue
        rr = R[k, cs]
        nxt = np.roll(cs, -1)
        near = ((nxt - cs) % cols) <= P['gap']
        rn = np.roll(rr, -1)
        jump = near & (np.abs(rr - rn) > P['occ_abs'] + P['occ_rel'] * np.minimum(rr, rn))
        occ[k, cs[jump & (rr < rn)]] = True
        occ[k, nxt[jump & (rn < rr)]] = True
        if m > 2 * h + 1:
            q = p[img[k, cs]]
            qp = np.concatenate([q[-h:], q, q[:h]])                   # cyclic
            c = np.cumsum(np.vstack([np.zeros((1, 3)), qp]), 0)
            win = c[2 * h + 1:] - c[:-(2 * h + 1)]                     # sum over i-h .. i+h
            num = np.linalg.norm(win - (2 * h + 1) * q, axis=1)
            cv = num / (2 * h * np.maximum(rr, 1e-6))
            bad = (~near | jump).astype(np.int64)                     # link i -> i+1 broken
            bp = np.concatenate([bad[-h:], bad, bad[:h]])
            cb = np.cumsum(np.r_[0, bp])
            nbad = cb[2 * h:2 * h + m] - cb[:m]                       # links i-h .. i+h-1
            curv[k, cs[(nbad == 0) & (cv > P['curv_thr'])]] = True
    a = valid[:-1] & valid[1:]
    r0, r1 = R[:-1], R[1:]
    with np.errstate(invalid='ignore'):
        jump = a & (np.abs(r0 - r1) > P['occ_abs'] + P['occ_rel'] * np.minimum(r0, r1))
    occ[:-1] |= jump & (r0 < r1)
    occ[1:] |= jump & (r1 < r0)
    return occ, curv & ~occ


def link(mask: np.ndarray, img: np.ndarray, p: np.ndarray, r: np.ndarray, P: dict):
    """Connected components of the edge cells: (point indices, component labels)."""
    rows, cols = mask.shape
    cid = np.full(mask.shape, -1, np.int64)
    kk, cc = np.nonzero(mask)
    cid[kk, cc] = np.arange(len(kk))
    pi = img[kk, cc]
    src, dst = [], []
    for dk, dc in _LINKS:
        k2, c2 = kk + dk, (cc + dc) % cols
        ok = k2 < rows
        j = np.full(len(kk), -1, np.int64)
        j[ok] = cid[k2[ok], c2[ok]]
        i = np.flatnonzero(j >= 0)
        j = j[i]
        d = np.linalg.norm(p[pi[i]] - p[pi[j]], axis=1)
        keep = d <= P['link_abs'] + P['link_rel'] * np.minimum(r[pi[i]], r[pi[j]])
        src.append(i[keep])
        dst.append(j[keep])
    src, dst = np.concatenate(src), np.concatenate(dst)
    n = len(kk)
    lab = connected_components(coo_matrix((np.ones(len(src)), (src, dst)), shape=(n, n)), directed=False)[1] \
        if n else np.zeros(0, np.int64)
    return pi, lab


def segments(x: np.ndarray, lab: np.ndarray, P: dict):
    """Line segments of labelled points ``x`` (levelled frame): mean (S, 3), direction (S, 3), length (S,)."""
    if not len(x):
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
    n = int(lab.max()) + 1
    cnt, m, C = group_moments(x, lab, n)
    w, U = np.linalg.eigh(C)
    s = np.sqrt(np.clip(w, 0, None))
    ok = (cnt >= P['min_points']) & (s[:, 1] < P['line_ratio'] * s[:, 2]) & (4 * s[:, 2] >= P['min_length'])
    return m[ok], U[ok, :, 2], 4 * s[ok, 2]


def merge_points(x: np.ndarray, w: np.ndarray, radius: float) -> np.ndarray:
    """Greedy groups within ``radius`` (largest weight first), weighted means."""
    if not len(x):
        return x
    order = np.argsort(-w)
    tree = cKDTree(x)
    owner = np.full(len(x), -1)
    k = 0
    for i in order:
        if owner[i] >= 0:
            continue
        nb = np.asarray(tree.query_ball_point(x[i], radius), int)
        owner[nb[owner[nb] < 0]] = k
        k += 1
    out = np.zeros((k, 3))
    np.add.at(out, owner, x * w[:, None])
    return out / np.bincount(owner, weights=w, minlength=k)[:, None]


class RangeEdges(Extractor):
    kind = 'range_edges'

    def __init__(self, **params):
        unknown = set(params) - set(EDGE_DEFAULTS)
        if unknown:
            raise ValueError(f'unknown parameters {sorted(unknown)}')
        super().__init__(**{**EDGE_DEFAULTS, **params})

    def run(self, scans, R: np.ndarray):
        """``scans``: list of (points (N, 3) sensor frame, row (N,), col (N,) or None, T (4, 4) to the common frame).
        Returns landmarks (M, 3) and directions (M, 3) in the levelled common frame, kind (M,), length (M,)."""
        P = self.params
        cols = int(P['cols'])
        segs, clouds = [], []
        for p, row, col, T in scans:
            p = np.asarray(p, np.float64)
            r = np.linalg.norm(p, axis=1)
            sel = (r >= P['min_range']) & (r <= P['max_range'])
            p, r, row = p[sel], r[sel], np.asarray(row)[sel]
            if col is None:
                col = np.minimum(((np.arctan2(p[:, 1], p[:, 0]) + np.pi) / (2 * np.pi) * cols).astype(np.int64),
                                 cols - 1)
            else:
                col = np.asarray(col)[sel]
            M = R @ T[:3, :3]
            tl = R @ T[:3, 3]
            clouds.append(p @ M.T + tl)
            if len(p) < 10:
                continue
            img = range_image(r, row, col, int(row.max()) + 1, cols)
            occ, curv = edge_cells(p, r, img, P)
            for e, mask in enumerate((occ, curv)):
                pi, lab = link(mask, img, p, r, P)
                m, d, ln = segments(p[pi] @ M.T + tl, lab, P)
                segs.append((m, d, ln, np.full(len(m), e)))
        empty = (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros(0))
        if not segs:
            return empty
        m, d, ln, e = (np.concatenate(v) for v in zip(*segs))
        if not len(m):
            return empty
        allp = np.concatenate(clouds)
        g, go = ground_grid(allp, P['ground_cell'])
        vert = np.abs(d[:, 2]) >= np.cos(np.radians(P['vertical_deg']))
        gz = ground_at(g, go, P['ground_cell'], m[:, :2])
        x = m.copy()
        x[vert, 2] = gz[vert]
        ok = np.isfinite(x[:, 2])
        x, d, ln, kind = x[ok], d[ok], ln[ok], (2 * e + (~vert).astype(np.int64))[ok]
        xs, ds, ks, ls = [], [], [], []
        for k in range(4):                                            # merge over the scans of a submap
            s = kind == k
            if not s.any():
                continue
            if len(scans) > 1:
                xm = merge_points(x[s], ln[s], P['merge'])
                j = cKDTree(x[s]).query(xm)[1]
                xs.append(xm)
                ds.append(d[s][j])
                ls.append(ln[s][j])
                ks.append(np.full(len(xm), k))
            else:
                xs.append(x[s])
                ds.append(d[s])
                ls.append(ln[s])
                ks.append(np.full(int(s.sum()), k))
        return np.concatenate(xs), np.concatenate(ds), np.concatenate(ks), np.concatenate(ls)

    def extract(self, frame):
        raise NotImplementedError('range edges need rings: use run(scans, R)')


EXTRACTOR = RangeEdges
