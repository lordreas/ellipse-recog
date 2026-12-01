"""Large planes of a LiDAR scan, found without a vertical (shared by ``plane_clusters`` and ``plane_corners``).

Investigation code (docs/extractor_planes.md); no method uses it by default. Every step is rotation invariant:
nothing reads the z axis of the sensor frame.

1. Range filter (3D range) and voxel down-sampling (voxel centroids).
2. Local normals: covariance of the ``nb_k`` nearest voxel points within ``nb_radius``. A point is *planar* if
   the thickness (square root of the smallest eigenvalue) is at most ``max_thickness`` and the spread in the
   second direction (square root of the middle eigenvalue) is at least ``min_spread``. A thin neighbourhood on a
   single scan line (sparse rings of the ground) gets a second, larger neighbourhood (``nb_k2`` within
   ``nb_radius2``) that spans several scan lines.
3. Region growing: connected components of the neighbour graph restricted to edges between planar points
   whose normals agree within ``angle_deg`` and that lie near each other's tangent plane. A component is a
   smooth surface patch.
4. A patch is a *large surface* if both in-plane extents (principal axes) are at least ``min_plane_extent`` and
   it has at least ``min_plane_points`` voxels. A large surface that is not planar (RMS above
   ``max_thickness``: a vault, a sloped road, two walls joined through a curved ceiling) is cut into planar
   pieces by RANSAC with normals (:func:`split_surface`). Large pieces are the *large planes* (corners).
5. Removal mask: every voxel point of a large surface, and every other voxel point that lies within
   ``remove_dist`` of the local tangent plane of a large-surface point within ``remove_radius`` (the general
   form of "height above the ground below ``min_height``").

The output keeps the voxel points, the surface and plane label of every voxel point and the plane statistics,
so that the corner extractor and the figures can use them.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .lidar_corners import voxel_downsample

# Defaults and where they come from (docs/extractor_planes.md, section "Parameters").
PLANE_DEFAULTS = dict(
    voxel=0.15,              # today's object voxel
    min_range=2.5,           # today's object extractor (vehicle body); hand-held: operator within arm's length
    max_range=100.0,         # today's frozen object range (Boreas); Hesai QT64: 60 m (sensor specification)
    nb_k=16,                 # neighbours of the normal estimate
    nb_radius=1.0,           # largest neighbour distance of the normal estimate
    nb_k2=32,                # second neighbourhood for points on a single scan line (0: off)
    nb_radius2=3.0,          # about the ground ring spacing of the 128-beam car LiDAR at 20-30 m
    max_thickness=0.05,      # about the range noise of both sensors (+-3 cm) plus voxel quantisation
    min_spread=0.10,         # second axis of the neighbourhood: more than one scan line
    angle_deg=15.0,          # normals of neighbouring planar points agree
    plane_dist=0.08,         # neighbour within this distance of the tangent plane
    min_plane_extent=1.6,    # 2 x the match radius of 0.8 m in both in-plane directions
    min_plane_points=30,     # a plane of 1.6 m x 1.6 m at 0.15 m voxels has about 110 voxels; 30 at sparse range
    remove_dist=0.3,         # today's min_height above the ground
    remove_radius=1.0,       # support of the local plane for the removal test
    ransac_dist=0.1,         # planar pieces of a curved surface: 2 x max_thickness
)


SLACK_DEG = 5.0              # region growing: tangent-plane distance may grow by sin(5 deg) per metre of edge
RANSAC_HYPOTHESES = 64       # per RANSAC round inside one surface


def workers() -> int:
    """Threads of the k-d tree queries (environment ``EXTRACT_WORKERS``, default 1)."""
    return int(os.environ.get('EXTRACT_WORKERS', '1'))


@dataclass
class PlaneSet:
    v: np.ndarray              # (M, 3) voxel points, sensor frame
    normal: np.ndarray         # (M, 3) local normal (NaN where not planar)
    planar: np.ndarray         # (M,) bool
    patch: np.ndarray          # (M,) patch label of planar points, -1 otherwise
    plane: np.ndarray          # (M,) index of the large plane a voxel point belongs to, -1 otherwise
    removed: np.ndarray        # (M,) bool: on a large plane or within remove_dist of one
    plane_n: np.ndarray        # (L, 3) normal of every large plane (patch principal axes)
    plane_c: np.ndarray        # (L, 3) centroid
    plane_ext: np.ndarray      # (L, 2) in-plane extents (larger first)
    plane_rms: np.ndarray      # (L,) RMS distance of its points to the fitted plane
    plane_count: np.ndarray    # (L,) voxels
    n_points: int = 0          # points after the range filter
    surface: np.ndarray | None = None   # (M,) index of the large smooth surface a voxel point belongs to, -1 otherwise


def range_filter(p: np.ndarray, min_range: float, max_range: float) -> np.ndarray:
    r = np.linalg.norm(p, axis=1)
    return p[(r > min_range) & (r < max_range)]


def _pca(v: np.ndarray, rows: np.ndarray, tree: cKDTree, k: int, radius: float):
    """Eigenvalues (ascending), normals and neighbours (without the point itself) of ``v[rows]``."""
    d, idx = tree.query(v[rows], k=min(k + 1, len(v)), distance_upper_bound=radius, workers=workers())
    d, idx = d[:, 1:], idx[:, 1:]
    valid = np.isfinite(d)
    idx = np.where(valid, idx, 0)
    nb = np.concatenate([v[rows][:, None], v[idx]], axis=1)
    w = np.concatenate([np.ones((len(rows), 1), bool), valid], axis=1)[..., None].astype(np.float64)
    n = w.sum(1)
    mean = (nb * w).sum(1) / n
    c = (nb - mean[:, None]) * w
    cov = np.einsum('nki,nkj->nij', c, c) / n[:, :, None]
    ev, evec = np.linalg.eigh(cov)
    return np.clip(ev, 0, None), evec[:, :, 0], n[:, 0], idx, valid


def local_normals(v: np.ndarray, tree: cKDTree, k: int, radius: float, max_thickness: float, min_spread: float,
                  k2: int = 0, radius2: float = 0.0):
    """Normals, planarity, neighbour indices (M, K) and their validity.

    With ``k2``: points whose first neighbourhood is thin but lies on one scan line (spread below
    ``min_spread``) get a second neighbourhood (``k2`` points within ``radius2``), which spans several scan
    lines; their neighbour lists for the region growing are the second ones (columns beyond ``k`` are only
    used by these points)."""
    rows = np.arange(len(v))
    ev, normal, n, idx, valid = _pca(v, rows, tree, k, radius)
    planar = (n >= 6) & (np.sqrt(ev[:, 0]) <= max_thickness) & (np.sqrt(ev[:, 1]) >= min_spread)
    if k2:
        line = ~planar & (n >= 3) & (np.sqrt(ev[:, 0]) <= max_thickness)
        r2 = np.flatnonzero(line)
        width = max(k, k2)
        idx = np.pad(idx, ((0, 0), (0, width - k)))
        valid = np.pad(valid, ((0, 0), (0, width - k)))
        if len(r2):
            e2, n2, c2, i2, ok2 = _pca(v, r2, tree, k2, radius2)
            p2 = (c2 >= 6) & (np.sqrt(e2[:, 0]) <= max_thickness) & (np.sqrt(e2[:, 1]) >= min_spread)
            r2, n2, i2, ok2 = r2[p2], n2[p2], i2[p2], ok2[p2]
            normal[r2] = n2
            planar[r2] = True
            idx[r2], valid[r2] = 0, False
            idx[r2, :i2.shape[1]], valid[r2, :i2.shape[1]] = i2, ok2
    normal = np.where(planar[:, None], normal, np.nan)
    return normal, planar, idx, valid


def grow_patches(v, normal, planar, idx, valid, angle_deg: float, plane_dist: float) -> np.ndarray:
    """Connected components of planar points with agreeing normals and tangent planes."""
    m = len(v)
    src = np.repeat(np.arange(m), idx.shape[1])
    dst = idx.ravel()
    ok = valid.ravel() & planar[src] & planar[dst] & (src != dst)
    src, dst = src[ok], dst[ok]
    ni, nj = normal[src], normal[dst]
    dv = v[dst] - v[src]
    cos = np.abs(np.einsum('ij,ij->i', ni, nj))
    tol = plane_dist + np.linalg.norm(dv, axis=1) * np.sin(np.radians(SLACK_DEG))
    keep = (cos >= np.cos(np.radians(angle_deg))) & (np.abs(np.einsum('ij,ij->i', ni, dv)) <= tol) & \
        (np.abs(np.einsum('ij,ij->i', nj, dv)) <= tol)
    src, dst = src[keep], dst[keep]
    g = coo_matrix((np.ones(len(src), np.int8), (src, dst)), shape=(m, m))
    _, lab = connected_components(g, directed=False)
    lab = np.where(planar, lab, -1)
    # renumber the planar labels 0..P-1
    u, inv = np.unique(lab[planar], return_inverse=True)
    out = np.full(m, -1, np.int64)
    out[planar] = inv
    return out


def patch_statistics(v: np.ndarray, patch: np.ndarray):
    """Per patch: count, centroid, normal, in-plane axes, extents along them and RMS thickness."""
    sel = patch >= 0
    lab, x = patch[sel], v[sel]
    P = int(lab.max()) + 1 if len(lab) else 0
    cnt = np.bincount(lab, minlength=P).astype(np.float64)
    c = np.stack([np.bincount(lab, x[:, i], minlength=P) for i in range(3)], 1) / np.maximum(cnt, 1)[:, None]
    d = x - c[lab]
    cov = np.zeros((P, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            s = np.bincount(lab, d[:, i] * d[:, j], minlength=P) / np.maximum(cnt, 1)
            cov[:, i, j] = cov[:, j, i] = s
    ev, evec = np.linalg.eigh(cov)
    nrm, a1, a2 = evec[:, :, 0], evec[:, :, 2], evec[:, :, 1]
    u1 = np.einsum('ij,ij->i', d, a1[lab])
    u2 = np.einsum('ij,ij->i', d, a2[lab])
    ext = np.zeros((P, 2))
    for k, u in enumerate((u1, u2)):
        lo = np.full(P, np.inf)
        hi = np.full(P, -np.inf)
        np.minimum.at(lo, lab, u)
        np.maximum.at(hi, lab, u)
        ext[:, k] = hi - lo
    rms = np.sqrt(np.clip(ev[:, 0], 0, None))
    return cnt.astype(np.int64), c, nrm, ext, rms


def _components(sel: np.ndarray, idx: np.ndarray, valid: np.ndarray, m: int) -> np.ndarray:
    """Connected components of the points ``sel`` in the neighbour graph (labels in the order of ``sel``)."""
    local = np.full(m, -1, np.int64)
    local[sel] = np.arange(len(sel))
    src = np.repeat(np.arange(len(sel)), idx.shape[1])
    dst = local[idx[sel].ravel()]
    ok = valid[sel].ravel() & (dst >= 0)
    g = coo_matrix((np.ones(int(ok.sum()), np.int8), (src[ok], dst[ok])), shape=(len(sel), len(sel)))
    return connected_components(g, directed=False)[1]


def split_surface(v, normal, ids, idx, valid, P, rng) -> list[np.ndarray]:
    """Planar pieces of one smooth surface patch (a vault, a sloped road, two walls joined through a curved
    ceiling): repeated RANSAC inside the patch, a hypothesis is one point and its normal, the consensus are the
    points within ``ransac_dist`` of the plane whose normals agree within ``angle_deg``; the consensus is fitted
    again, and every connected part of at least ``min_plane_points`` voxels is one piece."""
    alive = np.ones(len(ids), bool)
    pts, nrm = v[ids], normal[ids]
    cos_t = np.cos(np.radians(P['angle_deg']))
    pieces = []
    while alive.sum() >= P['min_plane_points']:
        cand = np.flatnonzero(alive)
        seeds = rng.choice(cand, size=min(RANSAC_HYPOTHESES, len(cand)), replace=False)
        ns = nrm[seeds]
        D = np.abs(pts[cand] @ ns.T - np.einsum('ij,ij->i', pts[seeds], ns)[None])
        cons = (D <= P['ransac_dist']) & (np.abs(nrm[cand] @ ns.T) >= cos_t)
        best = int(cons.sum(0).argmax())
        if cons[:, best].sum() < P['min_plane_points']:
            break
        q = pts[cand[cons[:, best]]]
        c = q.mean(0)
        n = np.linalg.eigh(np.cov((q - c).T))[1][:, 0]
        ok = (np.abs((pts[cand] - c) @ n) <= P['ransac_dist']) & (np.abs(nrm[cand] @ n) >= cos_t)
        if ok.sum() < P['min_plane_points']:
            ok = cons[:, best]
        sel = cand[ok]
        alive[sel] = False
        lab = _components(ids[sel], idx, valid, len(v))
        cnt = np.bincount(lab)
        for k in np.flatnonzero(cnt >= P['min_plane_points']):
            pieces.append(ids[sel[lab == k]])
    return pieces


def find_planes(points: np.ndarray, P: dict) -> PlaneSet:
    p = range_filter(np.asarray(points, np.float64), P['min_range'], P['max_range'])
    if len(p) < 10:
        z = np.zeros((0, 3))
        return PlaneSet(z, z, np.zeros(0, bool), np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, bool),
                        z, z, np.zeros((0, 2)), np.zeros(0), np.zeros(0, np.int64), len(p), np.zeros(0, np.int64))
    v = voxel_downsample(p, P['voxel'])
    tree = cKDTree(v)
    normal, planar, idx, valid = local_normals(v, tree, P['nb_k'], P['nb_radius'], P['max_thickness'],
                                               P['min_spread'], P['nb_k2'], P['nb_radius2'])
    patch = grow_patches(v, normal, planar, idx, valid, P['angle_deg'], P['plane_dist'])
    cnt, c, nrm, ext, rms = patch_statistics(v, patch)
    large = (cnt >= P['min_plane_points']) & (ext[:, 1] >= P['min_plane_extent'])
    new = np.full(max(len(cnt), 1), -1, np.int64)        # one entry at least: a cloud without any patch
    new[:len(cnt)][large] = np.arange(int(large.sum()))
    surface = np.where(patch >= 0, new[np.maximum(patch, 0)], -1)
    # planar pieces of the large surfaces (the surfaces themselves where they are planar already)
    rng = np.random.default_rng(0)
    plane = np.full(len(v), -1, np.int64)
    n_pieces = 0
    order = np.argsort(patch, kind='stable')
    starts = np.searchsorted(patch[order], np.flatnonzero(large))
    for k, s in zip(np.flatnonzero(large), starts):
        ids = order[s:s + cnt[k]]
        pieces = [ids] if rms[k] <= P['max_thickness'] else split_surface(v, normal, ids, idx, valid, P, rng)
        for piece in pieces:
            plane[piece] = n_pieces
            n_pieces += 1
    pc, pcen, pn, pext, prms = patch_statistics(v, plane)
    keep = (pc >= P['min_plane_points']) & (pext[:, 1] >= P['min_plane_extent'])
    new = np.full(max(len(pc), 1), -1, np.int64)         # one entry at least: a cloud without any large plane
    new[:len(pc)][keep] = np.arange(int(keep.sum()))
    plane = np.where(plane >= 0, new[np.maximum(plane, 0)], -1)
    removed = surface >= 0
    on = np.flatnonzero(removed)
    rest = np.flatnonzero(~removed)
    if len(on) and len(rest):
        # distance of every other point to the local tangent plane of nearby large-plane points
        t2 = cKDTree(v[on])
        k = min(8, len(on))
        d, j = t2.query(v[rest], k=k, distance_upper_bound=P['remove_radius'], workers=workers())
        ok = np.isfinite(d)
        j = np.where(ok, j, 0)
        q = on[j]
        dist = np.abs(np.einsum('nkj,nkj->nk', v[rest][:, None] - v[q], normal[q]))
        dist = np.where(ok, dist, np.inf)
        hit = dist.min(1) <= P['remove_dist']
        removed[rest[hit]] = True
    L = int(keep.sum())
    return PlaneSet(v, normal, planar, patch, plane, removed, pn[keep].reshape(L, 3), pcen[keep].reshape(L, 3),
                    pext[keep].reshape(L, 2), prms[keep], pc[keep], len(p), surface)


def cluster3d(p: np.ndarray, base: float, slope: float, cap: float) -> np.ndarray:
    """Euclidean clusters with the range-adaptive link of ``objects.cluster``, range measured in 3D."""
    if not len(p):
        return np.zeros(0, np.int64)
    r = np.linalg.norm(p, axis=1)
    pairs = cKDTree(p).query_pairs(cap, output_type='ndarray')
    if not len(pairs):
        return np.arange(len(p))
    d = np.linalg.norm(p[pairs[:, 0]] - p[pairs[:, 1]], axis=1)
    lim = np.clip(base + slope * 0.5 * (r[pairs[:, 0]] + r[pairs[:, 1]]), base, cap)
    pairs = pairs[d <= lim]
    g = coo_matrix((np.ones(len(pairs), np.int8), (pairs[:, 0], pairs[:, 1])), shape=(len(p), len(p)))
    return connected_components(g, directed=False)[1]
