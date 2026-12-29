"""True-3D landmarks from pairs of planes (front-end study on Oxford Spires, agent planes, 2026-12-29). Investigation
code; no method uses it. Input: points in the sensor frame (any tilt within 45 deg of upright); no IMU, no top view,
no ground truth.

1. Range filter and voxel centroids (``voxel``).
2. Normals: covariance of the ``k`` nearest centroids within ``nrad``; a centroid is planar if the square root of
   the smallest eigenvalue is at most ``max_thick`` and that of the middle one at least ``min_spread``.
3. Plane segments: connected components of the neighbour graph restricted to planar pairs whose normals agree within
   ``grow_deg`` and that lie within ``grow_dist`` of each other's tangent plane. A segment is kept with at least
   ``min_seg`` centroids, a second extent (2 sigma) of at least ``min_width`` and a plane RMS of at most ``max_rms``.
4. Vertical and floor from the segments: u minimises sum_walls w (n.u)^2 + sum_horizontal w (1 - (n.u)^2) (smallest
   eigenvector), three rounds with tightening class angles, started from the sensor z (the device is within 45 deg
   of upright, which also fixes the sign). Floor: the near-horizontal segment below the sensor (height 0.8-2.8 m)
   with the largest area / (1 + horizontal distance to the sensor); fallback: a low quantile of the heights of the
   centroids within 4 m.
5. Edges (tag 1): two near-vertical segments (normals within ``wall_deg`` of horizontal) whose normals are at least
   ``pair_deg`` apart, with centroids within ``adj`` of each other; both planes refitted on their centroids within
   ``local`` of the intersection line; each needs ``min_sup`` centroids within ``gap`` of the line, and their
   intervals along the line must overlap. Landmark: the line met with the canonical plane (floor + ``height``).
   Edges closer than ``merge`` are merged.
6. Clusters (tag 0): the non-planar centroids that are not within ``clear`` of a segment plane, above the floor by at
   least ``min_above``, clustered with the range-adaptive link of ``planes.cluster3d``; a cluster with at least
   ``cl_min`` centroids and a largest extent within ``cl_ext`` is one landmark: the axis foot at the canonical plane
   for a pole-like cluster (axis within 25 deg of u, s1 > 2.5 s2), else (``cl_pos``) the centroid ('centroid') or
   the horizontal centroid at the canonical plane ('canon').

Every step is local or per segment, so the GPU path is: voxel hash (sort of packed keys), neighbours in the 27 cells,
per-voxel 3 x 3 covariance and closed-form eigen, label propagation (min-label iterations) for the components,
segment moments by scatter-add, and one thread per candidate pair for the edge test.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .lidar_corners import voxel_downsample
from .ellipsoids import group_moments
from .planes import cluster3d

DEFAULTS = dict(
    voxel=0.10, min_range=1.0, max_range=60.0,
    k=16, nrad=0.25, max_thick=0.03, min_spread=0.06,
    grow_deg=12.0, grow_dist=0.04,
    min_seg=8, min_width=0.15, max_rms=0.15,
    wall_deg=20.0, pair_deg=30.0, adj=1.0, local=1.5, gap=0.6, min_sup=4, min_overlap=-0.5,
    height=1.0, merge=0.2, vertical_walls=False, multi_start=False,
    clear=0.15, min_above=0.25, cl_voxel=0.2, cl_link=(0.3, 0.03, 0.6), cl_min=4, cl_ext=(0.25, 4.0), cl_pos='centroid',
    workers=1,
)


def _eig(C):
    w, U = np.linalg.eigh(C)
    return np.sqrt(np.clip(w, 0, None)), U


def vertical_from_segments(n, area, z0=np.array([0.0, 0.0, 1.0])):
    """Scene vertical from segment normals n (S, 3) with weights area (S,), started from z0."""
    u = z0 / np.linalg.norm(z0)
    for wall_t, hor_t in ((45.0, 45.0), (20.0, 20.0), (10.0, 10.0)):
        c = np.abs(n @ u)
        wall = c < np.sin(np.radians(wall_t))
        hor = c > np.cos(np.radians(hor_t))
        if wall.sum() + hor.sum() < 2:
            break
        I = np.eye(3)
        M = np.einsum('s,si,sj->ij', area * wall, n, n) + \
            np.einsum('s,sij->ij', area * hor, I[None] - np.einsum('si,sj->sij', n, n))
        w, U = np.linalg.eigh(M)
        un = U[:, 0]
        if un @ z0 < 0:
            un = -un
        if np.degrees(np.arccos(np.clip(un @ z0, -1, 1))) > 50:
            break
        u = un
    return u


def vertical_multistart(n, area, z0=np.array([0.0, 0.0, 1.0]), starts=6, max_tilt=60.0, keep=0.8, centre=None):
    """Robust scene vertical: the iteration of vertical_from_segments from the sensor z and from the normals of the
    largest segments within max_tilt of it; score = area of the segments that are walls or horizontal within 5 deg;
    of the results with at least ``keep`` of the best score the one nearest the sensor z wins (results more than max_tilt from the sensor z are refused; the device is held
    within about 45 deg of upright, 2 of 1,294 tuning queries at 46-48 deg)."""
    cand = [z0]
    c = np.abs(n @ z0)
    near = np.flatnonzero(c > np.cos(np.radians(max_tilt)))
    for i in near[np.argsort(-area[near])][:starts]:
        cand.append(n[i] * np.sign(n[i] @ z0))
    res = []
    for c0 in cand:
        u = vertical_from_segments(n, area, c0)
        if u @ z0 < np.cos(np.radians(max_tilt)):
            continue
        a = np.abs(n @ u)
        sc_ = float(area[(a < np.sin(np.radians(5))) | (a > np.cos(np.radians(5)))].sum())
        if centre is not None:        # a floor under the sensor (horizontal, 1.0-2.8 m below, within 4 m) counts twice
            h = centre @ u
            hd = np.linalg.norm(centre - np.outer(h, u), axis=1)
            sc_ += 2 * float(area[(a > np.cos(np.radians(5))) & (h < -1.0) & (h > -2.8) & (hd < 4)].sum())
        res.append((sc_, float(u @ z0), u))
    if not res:
        return z0
    top = max(r[0] for r in res)
    # the result nearest the sensor z among those with at least `keep` of the best score
    return max((r for r in res if r[0] >= keep * top), key=lambda r: r[1])[2]


def extract(points: np.ndarray, params: dict | None = None, up: np.ndarray | None = None, voxelised: bool = False):
    """Landmarks of one cloud in its own frame. Returns dict(xyz, tag, score, size, up, floor, info). ``up``: a
    given vertical (comparison runs only); default: the scene vertical of step 4."""
    P = {**DEFAULTS, **(params or {})}
    p = np.asarray(points, np.float64)
    r = np.linalg.norm(p, axis=1)
    p = p[(r >= P['min_range']) & (r <= P['max_range'])]
    v = p if voxelised else voxel_downsample(p, P['voxel'])
    nv = len(v)
    info = dict(voxels=nv)
    empty = dict(xyz=np.zeros((0, 3)), tag=np.zeros(0, np.int8), score=np.zeros(0, np.float32),
                 size=np.zeros(0, np.float32), up=np.array([0, 0, 1.0]), floor=np.nan, info=info,
                 cent=np.zeros((0, 3)), pole=np.zeros(0, bool))
    if nv < 50:
        return empty
    tree = cKDTree(v)
    d, idx = tree.query(v, k=P['k'], distance_upper_bound=P['nrad'], workers=P['workers'])
    valid = np.isfinite(d)
    idx = np.where(valid, idx, 0)
    cnt = valid.sum(1)
    nb = v[idx]                                                  # (N, k, 3)
    w = valid[..., None]
    mu = (nb * w).sum(1) / np.maximum(cnt, 1)[:, None]
    dd = (nb - mu[:, None]) * w
    C = np.einsum('nki,nkj->nij', dd, dd) / np.maximum(cnt, 1)[:, None, None]
    s, U = _eig(C)
    normal = U[:, :, 0]
    planar = (cnt >= 6) & (s[:, 0] <= P['max_thick']) & (s[:, 1] >= P['min_spread'])
    info['planar'] = float(planar.mean())
    # region growing on planar pairs
    ii = np.repeat(np.arange(nv), P['k'])
    jj = idx.ravel()
    ok = valid.ravel() & (ii < jj)
    ii, jj = ii[ok], jj[ok]
    ok = planar[ii] & planar[jj]
    ii, jj = ii[ok], jj[ok]
    cosg = np.cos(np.radians(P['grow_deg']))
    dv = v[jj] - v[ii]
    ok = (np.abs(np.einsum('ij,ij->i', normal[ii], normal[jj])) >= cosg) & \
         (np.abs(np.einsum('ij,ij->i', normal[ii], dv)) <= P['grow_dist']) & \
         (np.abs(np.einsum('ij,ij->i', normal[jj], dv)) <= P['grow_dist'])
    ii, jj = ii[ok], jj[ok]
    g = coo_matrix((np.ones(len(ii), np.int8), (ii, jj)), shape=(nv, nv))
    lab = connected_components(g, directed=False)[1]
    lab = np.where(planar, lab, -1)
    # segments
    sel = lab >= 0
    ul, inv = np.unique(lab[sel], return_inverse=True)
    scnt, smu, sC = group_moments(v[sel], inv, len(ul))
    ss, sU = _eig(sC)
    keep = (scnt >= P['min_seg']) & (2 * ss[:, 1] >= P['min_width']) & (ss[:, 0] <= P['max_rms'])
    seg = np.full(nv, -1)
    remap = np.full(len(ul), -1)
    remap[keep] = np.arange(keep.sum())
    seg[np.flatnonzero(sel)] = remap[inv]
    sn, sc, scount = sU[keep][:, :, 0], smu[keep], scnt[keep]
    area = 4 * ss[keep][:, 1] * ss[keep][:, 2]
    S = len(sn)
    info['segments'] = S
    if S < 2:
        return empty
    # vertical and floor
    u = (vertical_multistart(sn, area, centre=sc) if P['multi_start'] else vertical_from_segments(sn, area)) \
        if up is None else np.asarray(up, float) / np.linalg.norm(up)
    sn = sn * np.where(sn @ u < 0, -1, 1)[:, None] * 1.0
    hgt = v @ u                                                # height above the sensor
    hor = np.abs(sn @ u) > np.cos(np.radians(10))
    sh = -(sc @ u)                                             # depth of the segment centre below the sensor
    horiz_d = np.linalg.norm(sc - np.outer(sc @ u, u), axis=1)
    hd_all = np.linalg.norm(v - np.outer(hgt, u), axis=1)      # horizontal distance to the sensor
    sv_ = np.flatnonzero(seg >= 0)
    md = np.full(S, np.inf)
    np.minimum.at(md, seg[sv_], hd_all[sv_])
    cand = np.flatnonzero(hor & (sh > 1.0) & (sh < 2.8) & (area >= 1.0))
    near = cand[md[cand] < 3.0]
    if len(near):                     # the floor under the sensor: the nearest horizontal segment, larger on ties
        f = near[np.lexsort((-area[near], np.round(md[near], 0)))[0]]
        mf = sv_[(seg[sv_] == f) & (hd_all[sv_] < md[f] + 3.0)]
        floor = float(np.median(hgt[mf]))           # local height of the floor near the sensor
        info['floor_src'] = 2
    else:                             # no floor segment near the sensor (grass, clutter): the most populated
        nz = np.abs(normal @ u) > np.cos(np.radians(25))     # height bin of near-horizontal centroids within 5 m
        lowh = hgt[(hd_all < 5) & (hgt > -2.8) & (hgt < -1.0) & nz & (cnt >= 6)]
        if len(lowh) > 20:
            hb = np.floor(lowh / 0.1).astype(int)
            ub, cb = np.unique(hb, return_counts=True)
            mode = ub[np.argmax(cb)]
            floor = float(np.median(lowh[np.abs(hb - mode) <= 1]))
            info['floor_src'] = 1
        else:
            floor = -1.8
            info['floor_src'] = 0
    canon = floor + P['height']
    xyz, tag, score, size = [], [], [], []
    # ---- edges of two wall segments
    wall = np.abs(sn @ u) < np.sin(np.radians(P['wall_deg']))
    wv = np.flatnonzero((seg >= 0) & wall[np.maximum(seg, 0)])
    pairs = np.zeros((0, 2), int)
    if len(wv) > 1:
        # one representative per (segment, cell of adj / 2): bounded pair search
        ck = np.floor(v[wv] / (0.5 * P['adj'])).astype(np.int64)
        _, first = np.unique(np.column_stack([seg[wv], ck]), axis=0, return_index=True)
        wv = wv[first]
        t2 = cKDTree(v[wv])
        pp = t2.query_pairs(P['adj'], output_type='ndarray')
        if len(pp):
            a, b = seg[wv[pp[:, 0]]], seg[wv[pp[:, 1]]]
            m = a != b
            pairs = np.unique(np.sort(np.stack([a[m], b[m]], 1), 1), axis=0)
    info['adj_pairs'] = len(pairs)
    if len(pairs):
        c = np.abs(np.einsum('ij,ij->i', sn[pairs[:, 0]], sn[pairs[:, 1]]))
        pairs = pairs[c < np.cos(np.radians(P['pair_deg']))]
    info['angle_pairs'] = len(pairs)
    order = np.argsort(seg)
    bounds = np.searchsorted(seg[order], np.arange(S + 1))
    members = [order[bounds[i]:bounds[i + 1]] for i in range(S)]
    lost = dict(support=0, overlap=0)
    ex = []
    for a, b in pairs:
        n1, n2 = sn[a], sn[b]
        d1, d2 = n1 @ sc[a], n2 @ sc[b]
        good = True
        for _ in range(2):                       # local refit near the line
            dl = np.cross(n1, n2)
            dl /= np.linalg.norm(dl)
            A = np.stack([n1, n2, dl])
            x0 = np.linalg.solve(A, [d1, d2, dl @ sc[a]])
            nn = []
            for sgi in (a, b):
                q = v[members[sgi]]
                rel = q - x0
                dist = np.linalg.norm(rel - np.outer(rel @ dl, dl), axis=1)
                loc = q[dist < P['local']]
                if len(loc) < P['min_sup']:
                    good = False
                    break
                m_ = loc.mean(0)
                _, Ul = np.linalg.eigh(np.cov((loc - m_).T))
                nl = Ul[:, 0] * (1 if Ul[:, 0] @ sn[sgi] > 0 else -1)
                if P['vertical_walls']:          # walls exactly vertical: the edge is a vertical line
                    nl = nl - (nl @ u) * u
                    nl /= np.linalg.norm(nl)
                nn.append((nl, nl @ m_))
            if not good:
                break
            (n1, d1), (n2, d2) = nn
            if abs(n1 @ n2) > np.cos(np.radians(P['pair_deg'])):
                good = False
                break
        if not good:
            lost['support'] += 1
            continue
        dl = np.cross(n1, n2)
        dl /= np.linalg.norm(dl)
        if dl @ u < 0:
            dl = -dl
        x0 = np.linalg.solve(np.stack([n1, n2, dl]), [d1, d2, dl @ sc[a]])
        iv = []
        for sgi in (a, b):
            q = v[members[sgi]]
            rel = q - x0
            t = rel @ dl
            dist = np.linalg.norm(rel - np.outer(t, dl), axis=1)
            t = t[dist < P['gap']]
            if len(t) < P['min_sup']:
                break
            iv.append((np.quantile(t, 0.05), np.quantile(t, 0.95), len(t)))
        if len(iv) < 2:
            lost['support'] += 1
            continue
        lo, hi = max(iv[0][0], iv[1][0]), min(iv[0][1], iv[1][1])
        if hi - lo < P['min_overlap']:
            lost['overlap'] += 1
            continue
        if dl @ u < np.cos(np.radians(45)):
            continue
        tc = (canon - x0 @ u) / (dl @ u)                       # line met with the canonical plane
        ex.append((x0 + tc * dl, iv[0][2] + iv[1][2], hi - lo))
    info.update(lost)
    if ex:
        e = np.array([q[0] for q in ex])
        sco = np.array([q[1] for q in ex], float)
        ln = np.array([q[2] for q in ex], float)
        o = np.argsort(-sco)
        e, sco, ln = e[o], sco[o], ln[o]
        tk = cKDTree(e)
        used = np.zeros(len(e), bool)
        for i in range(len(e)):
            if used[i]:
                continue
            nbi = [j for j in tk.query_ball_point(e[i], P['merge']) if not used[j]]
            used[nbi] = True
            xyz.append(e[nbi].mean(0)), tag.append(1), score.append(sco[i]), size.append(ln[i])
    info['edges'] = int(sum(1 for t_ in tag if t_ == 1))
    # ---- clusters of the non-plane centroids
    if seg.max() >= 0:
        near_plane = np.zeros(nv, bool)
        sv = np.flatnonzero(seg >= 0)
        near_plane[sv] = True
        dn, jn = cKDTree(v[sv]).query(v, k=1, distance_upper_bound=0.5, workers=P['workers'])
        okn = np.isfinite(dn)
        jn = np.where(okn, jn, 0)
        off = np.abs(np.einsum('ij,ij->i', v - sc[seg[sv[jn]]], sn[seg[sv[jn]]]))
        near_plane |= okn & (off < P['clear'])
    else:
        near_plane = np.zeros(nv, bool)
    cent, poles = [], []
    rest = ~near_plane & (hgt - floor > P['min_above'])
    q = v[rest]
    if P['cl_voxel'] > P['voxel'] and len(q):
        q = voxel_downsample(q, P['cl_voxel'])
    if len(q) >= P['cl_min']:
        cl = cluster3d(q, *P['cl_link'])
        uc, ci, cc = np.unique(cl, return_inverse=True, return_counts=True)
        big = cc >= P['cl_min']
        ccnt, cmu, cC = group_moments(q, ci, len(uc))
        cs, cU = _eig(cC)
        ext = 4 * cs[:, 2]
        big &= (ext >= P['cl_ext'][0]) & (ext <= P['cl_ext'][1])
        for i in np.flatnonzero(big):
            ax = cU[i, :, 2]
            pole = abs(ax @ u) > np.cos(np.radians(25)) and cs[i, 2] > 2.5 * cs[i, 1]
            if pole:
                if ax @ u < 0:
                    ax = -ax
                x = cmu[i] + (canon - cmu[i] @ u) / (ax @ u) * ax
            elif P['cl_pos'] == 'canon':
                x = cmu[i] + (canon - cmu[i] @ u) * u
            else:
                x = cmu[i]
            xyz.append(x), tag.append(0), score.append(float(ccnt[i])), size.append(float(ext[i]))
            cent.append(cmu[i]), poles.append(pole)
    info['clusters'] = int(sum(1 for t_ in tag if t_ == 0))
    if not xyz:
        return {**empty, 'up': u, 'floor': floor, 'cent': np.zeros((0, 3)), 'pole': np.zeros(0, bool)}
    return dict(xyz=np.array(xyz), tag=np.array(tag, np.int8), score=np.array(score, np.float32),
                size=np.array(size, np.float32), up=u, floor=floor, info=info,
                cent=np.array(cent).reshape(-1, 3), pole=np.array(poles, bool))
