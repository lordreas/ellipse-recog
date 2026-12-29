"""Objects after the removal of large planes (detector ``objects_pr``; Spires front-end study, round 2, agent
planeobj, 2026-12-30). Investigation code; no method uses it by default.

Idea (user, 2026-12-29): on cars the ground is removed and what stands on it is an object. Indoors and in
quadrangles the walls join everything into large clusters (rejected by the footprint limit) or hide what stands in
front of them. Here every large plane (floor, ceiling, walls, other planes above an area limit) is fitted and its
points are removed; what remains is clustered into objects.

Input: points of one cloud in a levelled frame (z up), sensor or viewpoint at the origin. The same function and the
same values on the hand-held side and on the virtual submaps of the TLS map. No ground truth, no IMU.

Steps (every step is a voxel reduction or a lookup in a hash of voxel keys; no per-point search tree):
1. Range filter (3D, ``min_range`` .. ``max_range``) and voxel centroids of ``voxel`` m.
2. Cells of ``cell`` m: first and second moments of the voxel centroids per cell (scatter-add), 3 x 3 eigen-solve.
   A cell is planar with at least ``cell_min`` voxels, normal spread sqrt(l0) <= ``thick`` and second spread
   sqrt(l1) >= ``spread``.
3. Plane regions: connected components of planar cells over the 26 neighbours whose normals agree within
   ``grow_deg`` and whose means lie within ``grow_dist`` of the other cell's plane. Area of a region = cells x cell^2.
   Regions of at least ``plane_area`` m^2 are large planes (floor, ceiling, walls, ...).
4. Removal: a voxel is removed if one of the 27 cells around it belongs to a large plane and the voxel lies within
   ``band`` of that cell's local plane. Also removed: voxels below ``min_height`` above the grid ground (lowest voxel
   of the 3 x 3 cells of ``ground_cell`` m, as ``objects``) and above ``max_height``.
5. Clusters: occupancy of the remaining voxels on a ``cl_voxel`` grid, connected components over the neighbours
   within ``cl_reach`` cells (``cl_reach_far`` where both cells are beyond ``far`` m of horizontal range).
6. A cluster with at least ``cl_min`` voxels, a footprint (2 sqrt(3 l_max) of the horizontal covariance) of at most
   ``max_fp`` and a height extent of at least ``min_ez`` (at most ``max_ez``) is one landmark: centroid (3D) of its
   voxels, score log(voxels), size max(footprint, height extent).

GPU path: step 1 and every cell / cluster statistic are scatter-adds over packed int64 keys (sort or hash); the
eigen-solves are closed-form 3 x 3 per cell; the neighbour tests read the key hash at 26 (or 124) offsets; the
connected components are min-label propagation (or union-find) over these edges; scatter-min / max give the ground
grid and the height extents. No step needs a search tree, so it maps onto the kernels of ``frontend_cuda``.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

DEFAULTS = dict(
    voxel=0.10, min_range=1.5, max_range=60.0,
    cell=0.5, cell_min=8, thick=0.04, spread=0.10, grow_deg=12.0, grow_dist=0.08,
    plane_area=3.0, band=0.12,
    ground_cell=2.0, min_height=0.3, max_height=6.0,
    cl_voxel=0.2, cl_reach=1, cl_reach_far=2, far=15.0, cl_min=6, max_fp=3.0, min_ez=0.25, max_ez=None,
    standoff=None, spacing=None,
)
# sparse variant (lead, 2026-12-30): standoff = a kept cluster's centroid lies at least this far from the local plane of
# every large-plane cell among the 27 cells around it, except horizontal cells below it (floor); spacing = no larger
# kept cluster (more voxels) within this distance (greedy, one landmark per thing). None = off (the defaults above).
_OFF = 1 << 20


def _pack(ijk: np.ndarray) -> np.ndarray:
    k = ijk.astype(np.int64) + _OFF
    return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]


def _offsets(r: int, half: bool) -> np.ndarray:
    g = np.arange(-r, r + 1)
    o = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
    o = o[np.any(o != 0, 1)]
    if half:                       # one of each pair +o / -o
        lin = (o[:, 0] * (2 * r + 1) + o[:, 1]) * (2 * r + 1) + o[:, 2]
        o = o[lin > 0]
    return o


def _lookup(sorted_keys: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Index of q in sorted_keys or -1 (hash lookup on the GPU)."""
    i = np.searchsorted(sorted_keys, q)
    i = np.minimum(i, len(sorted_keys) - 1)
    return np.where(sorted_keys[i] == q, i, -1)


def _moments(x: np.ndarray, lab: np.ndarray, n: int):
    cnt = np.bincount(lab, minlength=n).astype(np.float64)
    m = np.stack([np.bincount(lab, x[:, i], minlength=n) for i in range(3)], 1) / np.maximum(cnt, 1)[:, None]
    d = x - m[lab]
    C = np.zeros((n, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            C[:, i, j] = C[:, j, i] = np.bincount(lab, d[:, i] * d[:, j], minlength=n) / np.maximum(cnt, 1)
    return cnt, m, C


def voxelise(p: np.ndarray, size: float) -> np.ndarray:
    ijk = np.floor(p / size).astype(np.int64)
    _, inv = np.unique(_pack(ijk), return_inverse=True)
    n = int(inv.max()) + 1 if len(inv) else 0
    cnt = np.bincount(inv, minlength=n).astype(np.float64)
    return np.stack([np.bincount(inv, p[:, i], minlength=n) for i in range(3)], 1) / cnt[:, None]


def large_planes(v: np.ndarray, P: dict):
    """Removal mask of the voxel centroids v that lie on a large plane, and information."""
    cs = P['cell']
    cijk = np.floor(v / cs).astype(np.int64)
    ck = _pack(cijk)
    uk, inv = np.unique(ck, return_inverse=True)
    nc = len(uk)
    cnt, mu, C = _moments(v, inv, nc)
    w, U = np.linalg.eigh(C)
    sd = np.sqrt(np.clip(w, 0, None))
    nrm = U[:, :, 0]
    planar = (cnt >= P['cell_min']) & (sd[:, 0] <= P['thick']) & (sd[:, 1] >= P['spread'])
    # region growing over the 26 neighbours (13 half offsets)
    uijk = ((uk[:, None] >> np.array([42, 21, 0])) & ((1 << 21) - 1)) - _OFF
    pi = np.flatnonzero(planar)
    src, dst = [], []
    cosg = np.cos(np.radians(P['grow_deg']))
    for o in _offsets(1, True):
        j = _lookup(uk, _pack(uijk[pi] + o))
        ok = j >= 0
        a, b = pi[ok], j[ok]
        ok = planar[b]
        a, b = a[ok], b[ok]
        dv = mu[b] - mu[a]
        ok = (np.abs(np.einsum('ij,ij->i', nrm[a], nrm[b])) >= cosg) & \
             (np.abs(np.einsum('ij,ij->i', nrm[a], dv)) <= P['grow_dist']) & \
             (np.abs(np.einsum('ij,ij->i', nrm[b], dv)) <= P['grow_dist'])
        src.append(a[ok]), dst.append(b[ok])
    src, dst = np.concatenate(src), np.concatenate(dst)
    lab = connected_components(coo_matrix((np.ones(len(src), np.int8), (src, dst)), shape=(nc, nc)),
                               directed=False)[1]
    lab = np.where(planar, lab, -1)
    big = np.zeros(nc, bool)
    if planar.any():
        rc = np.bincount(lab[planar], minlength=nc)
        area = rc * cs * cs
        big = planar & (area[np.maximum(lab, 0)] >= P['plane_area'])
    # removal: the 27 cells around a voxel; within band of a large-plane cell's local plane
    rem = np.zeros(len(v), bool)
    bi = np.flatnonzero(big)
    if len(bi):
        for o in np.r_[np.zeros((1, 3), np.int64), _offsets(1, False)]:
            j = _lookup(uk, _pack(cijk + o))
            ok = (j >= 0) & ~rem
            ok[ok] = big[j[ok]]
            idx = np.flatnonzero(ok)
            jj = j[idx]
            d = np.abs(np.einsum('ij,ij->i', v[idx] - mu[jj], nrm[jj]))
            rem[idx[d <= P['band']]] = True
    geo = (uk, mu, nrm, big)
    info = dict(cells=nc, planar_cells=int(planar.sum()), plane_cells=int(big.sum()),
                planes=int(len(np.unique(lab[big]))) if big.any() else 0, removed=float(rem.mean()) if len(v) else 0.)
    return rem, info, geo


def standoff_ok(c: np.ndarray, geo, cs: float, dmin: float) -> np.ndarray:
    """True where the points c lie at least dmin from the local plane of every large-plane cell among the cells within
    ceil(dmin / cs) around them, horizontal cells below the point (floor) excepted."""
    uk, mu, nrm, big = geo
    ok = np.ones(len(c), bool)
    if not big.any() or not len(c):
        return ok
    cijk = np.floor(c / cs).astype(np.int64)
    r = max(1, int(np.ceil(dmin / cs)))
    for o in np.r_[np.zeros((1, 3), np.int64), _offsets(r, False)]:
        j = _lookup(uk, _pack(cijk + o))
        m = j >= 0
        m[m] = big[j[m]]
        idx = np.flatnonzero(m)
        jj = j[idx]
        floor = (np.abs(nrm[jj, 2]) > np.cos(np.radians(20))) & (mu[jj, 2] < c[idx, 2])
        d = np.abs(np.einsum('ij,ij->i', c[idx] - mu[jj], nrm[jj]))
        ok[idx[(d < dmin) & ~floor]] = False
    return ok


def spaced(c: np.ndarray, cnt: np.ndarray, dmin: float) -> np.ndarray:
    """Greedy: keep a point unless a kept point with more voxels lies within dmin (grid hash on the GPU)."""
    from scipy.spatial import cKDTree
    keep = np.zeros(len(c), bool)
    if not len(c):
        return keep
    tr = cKDTree(c)
    taken = np.zeros(len(c), bool)
    for i in np.argsort(-cnt, kind='stable'):
        if taken[i]:
            continue
        keep[i] = True
        taken[tr.query_ball_point(c[i], dmin)] = True
    return keep


def grid_ground(v: np.ndarray, cell: float) -> np.ndarray:
    """Ground height under each voxel: lowest voxel of the 3 x 3 cells of ``cell`` m around it (scatter-min)."""
    ij = np.floor(v[:, :2] / cell).astype(np.int64)
    k = (ij[:, 0] + _OFF) * (1 << 22) + (ij[:, 1] + _OFF)
    uk, inv = np.unique(k, return_inverse=True)
    low = np.full(len(uk), np.inf)
    np.minimum.at(low, inv, v[:, 2])
    uij = np.stack([uk // (1 << 22), uk % (1 << 22)], 1) - _OFF
    g = low.copy()
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            j = _lookup(uk, (uij[:, 0] + di + _OFF) * (1 << 22) + (uij[:, 1] + dj + _OFF))
            ok = j >= 0
            g[ok] = np.minimum(g[ok], low[j[ok]])
    return g[inv]


def clusters(v: np.ndarray, P: dict):
    """Labels of the voxel centroids v (connected components on the cl_voxel grid)."""
    ijk = np.floor(v / P['cl_voxel']).astype(np.int64)
    uk, inv = np.unique(_pack(ijk), return_inverse=True)
    n = len(uk)
    uijk = ((uk[:, None] >> np.array([42, 21, 0])) & ((1 << 21) - 1)) - _OFF
    rng = np.hypot(*((uijk[:, :2] + 0.5) * P['cl_voxel']).T)
    farc = rng > P['far']
    src, dst = [], []
    rmax = max(int(P['cl_reach']), int(P['cl_reach_far']))
    for o in _offsets(rmax, True):
        need_far = np.abs(o).max() > int(P['cl_reach'])
        j = _lookup(uk, _pack(uijk + o))
        ok = j >= 0
        if need_far:
            ok &= farc & farc[np.maximum(j, 0)]
        a = np.flatnonzero(ok)
        src.append(a), dst.append(j[a])
    src, dst = np.concatenate(src), np.concatenate(dst)
    lab = connected_components(coo_matrix((np.ones(len(src), np.int8), (src, dst)), shape=(n, n)),
                               directed=False)[1]
    return lab[inv]


def detect(points: np.ndarray, params: dict | None = None, return_info: bool = False):
    """Landmarks of one levelled cloud: xyz (K, 3), score (K,), size (K,) [, info]."""
    P = {**DEFAULTS, **(params or {})}
    p = np.asarray(points, np.float64)
    r = np.linalg.norm(p, axis=1)
    p = p[(r >= P['min_range']) & (r <= P['max_range'])]
    empty = (np.zeros((0, 3)), np.zeros(0, np.float32), np.zeros(0, np.float32))
    info = {}
    if len(p) < 50:
        return (*empty, info) if return_info else empty
    v = voxelise(p, P['voxel']) if P['voxel'] else p
    rem, info, geo = large_planes(v, P)
    h = v[:, 2] - grid_ground(v, P['ground_cell'])
    keep = ~rem & (h > P['min_height']) & (h < P['max_height'])
    v = v[keep]
    info['kept'] = int(len(v))
    if len(v) < P['cl_min']:
        return (*empty, info) if return_info else empty
    lab = clusters(v, P)
    n = int(lab.max()) + 1
    cnt, mu, C = _moments(v, lab, n)
    w2 = np.linalg.eigvalsh(C[:, :2, :2])[:, -1]
    fp = 2 * np.sqrt(3 * np.clip(w2, 0, None))
    zmin = np.full(n, np.inf)
    zmax = np.full(n, -np.inf)
    np.minimum.at(zmin, lab, v[:, 2])
    np.maximum.at(zmax, lab, v[:, 2])
    ez = zmax - zmin
    ok = (cnt >= P['cl_min']) & (fp <= P['max_fp']) & (ez >= P['min_ez'])
    if P['max_ez'] is not None:
        ok &= ez <= P['max_ez']
    if P['standoff'] is not None:
        ok &= standoff_ok(mu, geo, P['cell'], float(P['standoff']))
    if P['spacing'] is not None:
        k = np.flatnonzero(ok)
        ok[k[~spaced(mu[k], cnt[k], float(P['spacing']))]] = False
    info['clusters'] = int(n)
    info['objects'] = int(ok.sum())
    out = (mu[ok], np.log(cnt[ok]).astype(np.float32), np.maximum(fp[ok], ez[ok]).astype(np.float32))
    return (*out, info) if return_info else out
