"""Phase 0d, task B: facade lines and building corners of the walk against three building maps.

  facade0d.py [--procs 6]     -> OUT/foundB.csv (found again), OUT/facade_maps.csv (map facts per window)

Query (per 60 s window and pose source gt / vio; points as top-down E, N, deduplicated on a 0.1 m grid):
  B1       OKVIS landmarks (n_kf >= 3) 1-10 m above the window ground plane, within 20 m of the walk;
  B1d      B1 plus depth points (DA3 metric depth scaled to OKVIS, every 4th pixel of every query frame, 1-10 m above
           the plane, 1-15 m range);
  BD       facade by DINO in SAM: every OKVIS landmark (n_kf >= 3, no height filter) seen in a facade segment
           (protos0d.py nearest prototype, facade_protos.json) in more query frames than in other segments; seen = it
           projects into the image with the OKVIS pose and agrees with the scaled depth there within 25%;
  BDd      BD plus the depth points of the facade segments (every 4th pixel, 1-15 m range).
Lines: sequential RANSAC on the points (inlier band 0.15 m, at least MINPTS cells, PCA refit), each line split into
runs with gaps <= 1.5 m, runs of 2 m or more are facade segments. Corners: two segments whose lines cross at
30-150 deg, the crossing within 1.5 m of an end of both segments; corner angle = angle between the two segments as
seen from the crossing.
Maps (crop of the query plus 40 m; vertices of polygons with a turn: corners at 30-150 deg, both edges >= 1 m;
edges >= 1.5 m: segments):
  roof     swissSURFACE3D class 6 (building) raster of phase 0b (0.2 m, class of the highest point), opened 1 cell,
           contours simplified at 0.25 m: the roof outline;
  wall     the roof edges moved to the peak of the LiDAR band points (classes 1 and 6, 1-5 m above the DTM;
           las_wall.py) within +-3 m of the edge, when the peak holds at least 2 points per m; corners = crossings of
           neighbouring moved edges;
  cad      Amtliche Vermessung building footprints (Bodenbedeckung Gebaeude, data/datasets/av_zh_buildings), union
           rasterised at 0.1 m, contours simplified at 0.15 m.
Found again: segments by the phase 0b rule (a0b_feat.seg_match: 0.3 m / 3 deg, 0.5 m / 5 deg, 1.0 m / 5 deg, overlap
>= 50%); corners: a map corner within 0.5 / 1.0 m with the corner angle within 10 deg. Chance: phase 0 draws.
Label precision (gt rows): share of the selected landmarks within 1 m of the roof outline / of the cadastral
outline (on either side).
"""
from __future__ import annotations

import argparse
import glob
import json
import re

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import a0b_feat as F
import a0common as ac
import d0d_common as dc
import fa0b

MARGIN = 40.0
LTOL = fa0b.LTOL
PROTOS = json.loads((ac.Path(__file__).parent / 'facade_protos.json').read_text())


# ---------------------------------------------------------------- geometry
def dedupe(P, cell=0.1):
    if not len(P):
        return P
    _, i = np.unique(np.floor(P / cell).astype(np.int64), axis=0, return_index=True)
    return P[np.sort(i)]


def fit_lines(P, minpts=8, tol=0.15, gap=1.5, minlen=2.0, max_lines=40, iters=300, seed=0):
    """Sequential RANSAC lines on 2D points -> segments (K, 4) and their support (cells)."""
    rng = np.random.default_rng(seed)
    P = dedupe(P)
    segs, sup = [], []
    alive = np.ones(len(P), bool)
    for _ in range(max_lines):
        Q = P[alive]
        if len(Q) < minpts:
            break
        tree = cKDTree(Q)
        best, bn = None, 0
        a = rng.integers(0, len(Q), iters)
        for i in a:
            nb = tree.query_ball_point(Q[i], 6.0)
            if len(nb) < 2:
                continue
            j = nb[rng.integers(len(nb))]
            dv = Q[j] - Q[i]
            L = np.hypot(*dv)
            if L < 0.5:
                continue
            nrm = np.array([-dv[1], dv[0]]) / L
            inl = np.abs((Q - Q[i]) @ nrm) < tol
            if inl.sum() > bn:
                bn, best = inl.sum(), inl
        if best is None or bn < minpts:
            break
        R = Q[best]
        c = R.mean(0)
        u = np.linalg.svd(R - c)[2][0]
        nrm = np.array([-u[1], u[0]])
        inl = np.abs((Q - c) @ nrm) < tol
        R = Q[inl]
        t = np.sort((R - c) @ u)
        br = np.flatnonzero(np.diff(t) > gap)
        lo = np.r_[0, br + 1]
        hi = np.r_[br, len(t) - 1]
        for a0, b0 in zip(lo, hi):
            if t[b0] - t[a0] >= minlen and b0 - a0 + 1 >= minpts:
                segs.append(np.r_[c + t[a0] * u, c + t[b0] * u])
                sup.append(b0 - a0 + 1)
        idx = np.flatnonzero(alive)
        alive[idx[inl]] = False
    return np.array(segs).reshape(-1, 4), np.array(sup)


def seg_corners(S, amin=30.0, near=1.5):
    """Corners of segment pairs: (K, 3) = E, N, angle (deg)."""
    out = []
    for i in range(len(S)):
        for j in range(i + 1, len(S)):
            a0, a1, b0, b1 = S[i, :2], S[i, 2:], S[j, :2], S[j, 2:]
            u, v = a1 - a0, b1 - b0
            den = u[0] * v[1] - u[1] * v[0]
            ang = np.degrees(np.arccos(np.clip(abs(u @ v) / np.linalg.norm(u) / np.linalg.norm(v), 0, 1)))
            if ang < amin:
                continue
            s = ((b0 - a0)[0] * v[1] - (b0 - a0)[1] * v[0]) / den
            X = a0 + s * u
            da = min(np.hypot(*(X - a0)), np.hypot(*(X - a1)))
            db = min(np.hypot(*(X - b0)), np.hypot(*(X - b1)))
            if da > near or db > near:
                continue
            fa = a1 if np.hypot(*(X - a1)) > np.hypot(*(X - a0)) else a0
            fb = b1 if np.hypot(*(X - b1)) > np.hypot(*(X - b0)) else b0
            va, vb = fa - X, fb - X
            cang = np.degrees(np.arccos(np.clip(va @ vb / np.linalg.norm(va) / np.linalg.norm(vb), -1, 1)))
            if amin <= cang <= 180 - amin:
                bv = va / np.linalg.norm(va) + vb / np.linalg.norm(vb)
                out.append([X[0], X[1], cang, np.degrees(np.arctan2(bv[1], bv[0]))])
    C = np.array(out).reshape(-1, 4)
    if len(C) > 1:
        keep = []
        for k in range(len(C)):
            if all(np.hypot(*(C[k, :2] - C[m, :2])) > 0.5 for m in keep):
                keep.append(k)
        C = C[keep]
    return C


def polys_from_raster(B, e0, n1, eps_m, gsd=0.1):
    """Contours of a binary raster -> list of polygons (K, 2) in E, N (simplified)."""
    cs, _ = cv2.findContours(B.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        if len(c) < 8:
            continue
        a = cv2.approxPolyDP(c, eps_m / gsd, True)[:, 0, :].astype(float)
        if len(a) < 3:
            continue
        out.append(np.c_[e0 + gsd * (a[:, 0] + 0.5), n1 - gsd * (a[:, 1] + 0.5)])
    return out


def poly_items(polys, minseg=1.5, minedge=1.0, amin=30.0):
    segs, corners, info = [], [], []
    for pi, p in enumerate(polys):
        n = len(p)
        for k in range(n):
            a, b = p[k], p[(k + 1) % n]
            if np.hypot(*(b - a)) >= minseg:
                segs.append(np.r_[a, b])
                info.append((pi, k))
            q, r = p[k - 1], p[(k + 1) % n]
            va, vb = q - p[k], r - p[k]
            la, lb = np.linalg.norm(va), np.linalg.norm(vb)
            if la < minedge or lb < minedge:
                continue
            ang = np.degrees(np.arccos(np.clip(va @ vb / la / lb, -1, 1)))
            if amin <= ang <= 180 - amin:
                bv = va / la + vb / lb
                corners.append([p[k, 0], p[k, 1], ang, np.degrees(np.arctan2(bv[1], bv[0]))])
    return np.array(segs).reshape(-1, 4), np.array(corners).reshape(-1, 4), info


# ---------------------------------------------------------------- maps
_CAD = None


def cad_polys():
    global _CAD
    if _CAD is None:
        txt = (ac.MAIN / 'data/datasets/av_zh_buildings/lcsf_raw.gml').read_text()
        ext, hol = [], []
        for mem in txt.split('<wfs:member>')[1:]:
            if '<ms:Art>Gebaeude<' not in mem:
                continue
            for kind, body in re.findall(r'<gml:(exterior|interior)>(.*?)</gml:\1>', mem, re.S):
                for pl in re.findall(r'<gml:posList[^>]*>([^<]*)</gml:posList>', body):
                    v = np.array(pl.split(), float).reshape(-1, 2)
                    (ext if kind == 'exterior' else hol).append(v)
        _CAD = (ext, hol)
    return _CAD


def band_points(e0, n0, e1, n1):
    out = []
    for ek in range(int(e0 // 1000), int(e1 // 1000) + 1):
        for nk in range(int(n0 // 1000), int(n1 // 1000) + 1):
            p = dc.OUT / 'lidar_band' / f'{ek}-{nk}.npz'
            if not p.exists():
                continue
            d = np.load(p)
            k = (d['e'] >= e0) & (d['e'] < e1) & (d['n'] >= n0) & (d['n'] < n1)
            out.append(np.c_[d['e'][k], d['n'][k]])
    return np.concatenate(out) if out else np.zeros((0, 2))


def band_lines(bp, tree, e0, n1, W, H, minlen=2.0):
    if not len(bp):
        return np.zeros((0, 4)), np.zeros((0, 4))
    R = np.zeros((H, W), np.uint8)
    jj = ((bp[:, 0] - e0) / 0.1).astype(int)
    ii = ((n1 - bp[:, 1]) / 0.1).astype(int)
    ok = (ii >= 0) & (ii < H) & (jj >= 0) & (jj < W)
    R[ii[ok], jj[ok]] = 255
    L = cv2.HoughLinesP(R, 1, np.pi / 360, threshold=15, minLineLength=int(minlen / 0.1), maxLineGap=10)
    if L is None:
        return np.zeros((0, 4)), np.zeros((0, 4))
    L = L.reshape(-1, 4).astype(float)
    segs = np.c_[e0 + 0.1 * (L[:, 0] + 0.5), n1 - 0.1 * (L[:, 1] + 0.5), e0 + 0.1 * (L[:, 2] + 0.5),
                 n1 - 0.1 * (L[:, 3] + 0.5)]
    out = []
    for s in segs:
        a, b = s[:2], s[2:]
        Lm = np.hypot(*(b - a))
        u = (b - a) / Lm
        nb = tree.query_ball_point(0.5 * (a + b), Lm / 2 + 0.3)
        Q = bp[nb]
        nrm = np.array([-u[1], u[0]])
        Q = Q[np.abs((Q - a) @ nrm) < 0.2]
        if len(Q) < 6:
            continue
        cq = Q.mean(0)
        uq = np.linalg.svd(Q - cq)[2][0]
        t = (Q - cq) @ uq
        if t.max() - t.min() < minlen:
            continue
        out.append(np.r_[cq + t.min() * uq, cq + t.max() * uq])
    out = np.array(out).reshape(-1, 4)
    order = np.argsort(-np.hypot(out[:, 2] - out[:, 0], out[:, 3] - out[:, 1]))
    keep = []
    for k in order:
        s = out[k]
        dup = False
        for m in keep:
            t = out[m]
            a, b = t[:2], t[2:]
            Lt = np.hypot(*(b - a))
            u = (b - a) / Lt
            nrm = np.array([-u[1], u[0]])
            pa, pb = s[:2] - a, s[2:] - a
            if abs(pa @ nrm) < 0.3 and abs(pb @ nrm) < 0.3 and -0.3 < pa @ u < Lt + 0.3 and -0.3 < pb @ u < Lt + 0.3:
                dup = True
                break
        if not dup:
            keep.append(k)
    S = out[keep]
    return S, seg_corners(S)


def build_maps(e0, n0, e1, n1, walk):
    W, H = int((e1 - e0) / 0.1), int((n1 - n0) / 0.1)
    cls = fa0b.LidarMask('cls').crop(e0, n1, W, H)
    B = (cls == 6).astype(np.uint8)
    B = cv2.morphologyEx(B, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    roof_p = polys_from_raster(B, e0, n1, 0.25)
    ext, hol = cad_polys()
    C = np.zeros((H, W), np.uint8)
    tr = lambda v: np.c_[(v[:, 0] - e0) / 0.1 - 0.5, (n1 - v[:, 1]) / 0.1 - 0.5].round().astype(np.int32)
    for v in ext:
        if v[:, 0].max() < e0 or v[:, 0].min() > e1 or v[:, 1].max() < n0 or v[:, 1].min() > n1:
            continue
        cv2.fillPoly(C, [tr(v)], 1)
    for v in hol:
        if v[:, 0].max() < e0 or v[:, 0].min() > e1 or v[:, 1].max() < n0 or v[:, 1].min() > n1:
            continue
        cv2.fillPoly(C, [tr(v)], 0)
    cad_p = polys_from_raster(C, e0, n1, 0.15)
    maps = {}
    rs, rc, rinfo = poly_items(roof_p)
    maps['roof'] = (rs, rc)
    cs_, cc_, _ = poly_items(cad_p)
    maps['cad'] = (cs_, cc_)
    # wall band: move every roof edge to the peak of the band points
    bp = band_points(e0, n0, e1, n1)
    tree = cKDTree(bp) if len(bp) else None
    shifted = {}
    facts = []
    wtree = cKDTree(walk)
    for (pi, k), s in zip(rinfo, rs):
        a, b = s[:2], s[2:]
        L = np.hypot(*(b - a))
        u = (b - a) / L
        nrm = np.array([-u[1], u[0]])
        mid = 0.5 * (a + b)
        pin = mid + 0.5 * nrm
        ii, jj = int((n1 - pin[1]) / 0.1), int((pin[0] - e0) / 0.1)
        inside = 0 <= ii < H and 0 <= jj < W and B[ii, jj] > 0
        if not inside:
            nrm = -nrm
        near_walk = wtree.query(mid)[0] < 25
        rec = dict(kind='roof', L=L, near=near_walk, off=np.nan, dens=0.0)
        if tree is not None:
            nb = tree.query_ball_point(mid, L / 2 + 3.0)
            if nb:
                Q = bp[nb] - a
                al, pe = Q @ u, Q @ nrm
                k2 = (al > 0.5) & (al < L - 0.5) & (np.abs(pe) <= 3.0)
                pe = pe[k2]
                if len(pe):
                    h, edges = np.histogram(pe, bins=60, range=(-3, 3))
                    hs = np.convolve(h, [1, 2, 3, 2, 1], 'same')
                    pk = edges[np.argmax(hs)] + 0.05
                    sel = np.abs(pe - pk) <= 0.3
                    rec['dens'] = float(sel.sum() / L)
                    if sel.sum() >= max(4, 2 * L):
                        off = float(np.median(pe[sel]))
                        rec['off'] = off
                        shifted[(pi, k)] = np.r_[a + off * nrm, b + off * nrm]
        facts.append(rec)
    ws = np.array(list(shifted.values())).reshape(-1, 4)
    wc = []
    for (pi, k), s in shifted.items():
        nx = (pi, (k + 1) % len(roof_p[pi]))
        if nx in shifted:
            t = shifted[nx]
            cr = seg_corners(np.array([s, t]), near=3.0)
            if len(cr):
                wc.append(cr[0])
    maps['wall_r'] = (ws, np.array(wc).reshape(-1, 4))
    # wall band, direct: line segments of the band points (probabilistic Hough on the 0.1 m occupancy raster,
    # PCA refit on the band points within 0.2 m, collinear duplicates dropped)
    maps['wall'] = band_lines(bp, tree, e0, n1, W, H)
    # cadastral walls near the walk: LiDAR band returns within 0.5 m of the wall (per m), and the offset of the
    # nearest parallel roof edge (within 10 deg, overlap >= 50%, within 3 m; positive = roof edge outside the wall)
    for s in cs_:
        a, b = s[:2], s[2:]
        L = np.hypot(*(b - a))
        mid = 0.5 * (a + b)
        if wtree.query(mid)[0] >= 25:
            continue
        u = (b - a) / L
        nrm = np.array([-u[1], u[0]])
        pin = mid + 0.3 * nrm
        ii, jj = int((n1 - pin[1]) / 0.1), int((pin[0] - e0) / 0.1)
        if 0 <= ii < H and 0 <= jj < W and C[ii, jj] > 0:
            nrm = -nrm                                     # outward normal
        dens = 0.0
        if tree is not None:
            nb = tree.query_ball_point(mid, L / 2 + 0.5)
            if nb:
                Q = bp[nb] - a
                dens = float(np.sum((Q @ u > 0) & (Q @ u < L) & (np.abs(Q @ nrm) <= 0.5)) / L)
        off = np.nan
        if len(rs):
            rm = 0.5 * (rs[:, :2] + rs[:, 2:])
            ru = (rs[:, 2:] - rs[:, :2]) / np.hypot(rs[:, 2] - rs[:, 0], rs[:, 3] - rs[:, 1])[:, None]
            par = np.abs(ru @ u) >= np.cos(np.radians(10))
            d_ = (rm - a) @ nrm
            ta, tb = (rs[:, :2] - a) @ u, (rs[:, 2:] - a) @ u
            ov = np.minimum(np.maximum(ta, tb), L) - np.maximum(np.minimum(ta, tb), 0)
            k2 = par & (np.abs(d_) <= 3) & (ov >= 0.5 * L)
            if k2.any():
                off = float(d_[k2][np.argmin(np.abs(d_[k2]))])
        facts.append(dict(kind='cad', L=L, near=True, off=off, dens=dens))
    outline = {}
    for nm, P in (('roof', roof_p), ('cad', cad_p)):
        R = np.zeros((H, W), np.uint8)
        cv2.polylines(R, [tr(p) for p in P], True, 1, 1)
        outline[nm] = cv2.distanceTransform(1 - R, cv2.DIST_L2, 3) * 0.1
    return maps, facts, outline


# ---------------------------------------------------------------- query
def window_points(S, w, src, pl, seq, facade_ids):
    t0, t1 = w['t0'], w['t1']
    tc = (t0 + t1) // 2
    n, d = pl['n'], pl['d_gt'] if src == 'gt' else pl['d_vio']
    Xw, lm, nkf, tobs = S.landmarks(t0, t1)
    k = nkf >= 3
    Xw, lm, tobs = Xw[k], lm[k], tobs[k]
    Cl = S.corr(tobs) if src == 'gt' else np.repeat(S.corr(tc), len(Xw), 0)
    XG = np.einsum('nij,nj->ni', Cl[:, :3, :3], Xw) + Cl[:, :3, 3]
    h = XG @ n - d
    fr = dc.window_frames(S, w)
    walk = (S.T_GC(fr, 'cam0', src, tc)[:, :3, 3] + S.t_lv)[:, :2]
    en = XG[:, :2] + S.t_lv[:2]
    dw = cKDTree(walk).query(en)[0]
    b1 = (h >= 1) & (h <= 10) & (dw <= 20)
    fac = np.zeros(len(Xw))
    oth = np.zeros(len(Xw))
    d_b1, d_bd = [], []
    for t in fr:
        for cam in dc.CAMS:
            p = dc.CACHE / 'sam' / f'{dc.frame_key(seq, cam, t)}.npz'
            D = dc.load_depth(seq, cam, t, S.size[cam])
            if not p.exists() or D is None:
                continue
            f = np.load(p)
            lab = f['lab'].astype(np.int64)
            isf = np.zeros(len(f['area']) + 1, bool)
            if len(f['area']):
                cl = np.argmax(f['dino'].astype(np.float32) @ facade_ids[0].T, 1)
                isf[1:] = np.isin(cl, facade_ids[1])
            uv, z, _ = S.project_landmarks(t, cam)
            s, _ = dc.depth_scale(D, uv, z)
            if not np.isfinite(s):
                continue
            # landmarks of the window in this image
            T = S.T_WC(t, cam)[0]
            Xc = (Xw - T[:3, 3]) @ T[:3, :3]
            K = S.K[cam]
            zz = Xc[:, 2]
            u = K[0, 0] * Xc[:, 0] / np.maximum(zz, 1e-6) + K[0, 2]
            v = K[1, 1] * Xc[:, 1] / np.maximum(zz, 1e-6) + K[1, 2]
            hh, ww = lab.shape
            ok = (zz > 0.5) & (u >= 0) & (u < ww - 1) & (v >= 0) & (v < hh - 1)
            iu, iv = np.round(u[ok]).astype(int), np.round(v[ok]).astype(int)
            dz = s * D[iv, iu]
            vis = np.abs(dz - zz[ok]) / zz[ok] < 0.25
            idx = np.flatnonzero(ok)[vis]
            L = lab[iv[vis], iu[vis]]
            fac[idx[(L > 0) & isf[L]]] += 1
            oth[idx[(L > 0) & ~isf[L]]] += 1
            # depth points (every 4th pixel)
            TG = S.T_GC(t, cam, src, tc)[0]
            vv, uu = np.mgrid[0:hh:4, 0:ww:4]
            Z = D[0:hh:4, 0:ww:4] * s
            Pc = np.stack([(uu - K[0, 2]) / K[0, 0] * Z, (vv - K[1, 2]) / K[1, 1] * Z, Z], -1).reshape(-1, 3)
            PG = Pc @ TG[:3, :3].T + TG[:3, 3]
            ph = PG @ n - d
            rg = np.hypot(PG[:, 0] - TG[0, 3], PG[:, 1] - TG[1, 3])
            Ls = lab[0:hh:4, 0:ww:4].ravel()
            inr = (rg > 1) & (rg < 15)
            d_b1.append(PG[inr & (ph >= 1) & (ph <= 10), :2])
            d_bd.append(PG[inr & isf[Ls] & (Ls > 0), :2])
    bd = (fac >= 1) & (fac > oth)
    tl = S.t_lv[:2]
    pts = {'B1': en[b1], 'BD': en[bd]}
    pts['B1d'] = np.r_[pts['B1'], np.concatenate(d_b1) + tl] if d_b1 else pts['B1']
    pts['BDd'] = np.r_[pts['BD'], np.concatenate(d_bd) + tl] if d_bd else pts['BD']
    meta = dict(n_lm=int(len(Xw)), n_b1=int(b1.sum()), n_bd=int(bd.sum()), n_seen=int(((fac + oth) > 0).sum()),
                n_bd_low=int((bd & (h < 1)).sum()))
    return pts, walk, meta


MINPTS = {'B1': 8, 'BD': 8, 'B1d': 20, 'BDd': 20}


def work(job):
    seq, w, scene, protos = job
    S = dc.Seq(seq)
    pl = S.plane(w)
    rows, frows = [], []
    if pl is None:
        return rows, frows
    for src in ('gt', 'vio'):
        mf = ac.OUT / 'mosaic' / seq / 'w60' / f"{w['idx']:03d}_{src}.npz"
        if not mf.exists():
            continue
        md = np.load(mf)
        H0, W0 = md['valid'].shape
        c = np.array([float(md['E0']) + W0 * 0.05, float(md['N1']) - H0 * 0.05])
        pts, walk, meta = window_points(S, w, src, pl, seq, protos)
        allp = np.r_[walk, *[p for p in pts.values() if len(p)]]
        e0, n0 = np.floor(allp.min(0) - MARGIN)
        e1, n1 = np.ceil(allp.max(0) + MARGIN)
        maps, facts, outline = build_maps(e0, n0, e1, n1, walk)
        if src == 'gt':
            for r in facts:
                frows.append(dict(seq=seq, idx=w['idx'], scene=scene, **r))
        poses = fa0b.chance_poses(w, 100)
        for qv, P in pts.items():
            segs, sup = fit_lines(P, minpts=MINPTS[qv])
            cor = seg_corners(segs) if len(segs) else np.zeros((0, 4))
            (dc.OUT / 'facq').mkdir(exist_ok=True)
            np.savez(dc.OUT / 'facq' / f"{seq}_{w['idx']:03d}_{src}_{qv}.npz", segs=segs, cor=cor, c=c)
            base = dict(seq=seq, idx=w['idx'], src=src, scene=scene, path_m=w.get('path_m', np.nan), q=qv,
                        n_pts=len(P), n_seg=len(segs), n_cor=len(cor),
                        seg_len=float(np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]).sum()) if len(segs) else 0.0,
                        **meta)
            if qv in ('B1', 'BD') and src == 'gt':
                ii = ((n1 - P[:, 1]) / 0.1).astype(int).clip(0, outline['roof'].shape[0] - 1)
                jj = ((P[:, 0] - e0) / 0.1).astype(int).clip(0, outline['roof'].shape[1] - 1)
                base['prec_roof'] = float(np.mean(outline['roof'][ii, jj] <= 1.0)) if len(P) else np.nan
                base['prec_cad'] = float(np.mean(outline['cad'][ii, jj] <= 1.0)) if len(P) else np.nan
            for mn, (ms, mc) in maps.items():
                row = dict(base, map=mn, n_mseg=len(ms), n_mcor=len(mc))
                acc = []
                mtree = cKDTree(mc[:, :2]) if len(mc) else None
                for R, t in poses:
                    r = {}
                    if len(segs):
                        q = np.c_[(segs[:, :2] - c) @ R.T + c + t, (segs[:, 2:] - c) @ R.T + c + t]
                        for o, a in LTOL:
                            r[f'seg{o}'] = F.seg_match(q, ms, a, o)
                    if len(cor) and mtree is not None:
                        X = (cor[:, :2] - c) @ R.T + c + t
                        for rr in (0.5, 1.0):
                            nb = mtree.query_ball_point(X, rr)
                            r[f'cor{rr}'] = float(np.mean([bool(b) and np.any(np.abs(mc[b, 2] - cor[i, 2]) <= 10)
                                                           for i, b in enumerate(nb)]))
                    acc.append(r)
                row.update(acc[0])
                for k in acc[0]:
                    row[f'ch_{k}'] = float(np.mean([x.get(k, 0.0) for x in acc[1:]]))
                rows.append(row)
            if qv == 'B1' and src == 'gt':     # map against map (sanity): wall band and roof in the cadastral map
                for mn in ('roof', 'wall'):
                    ms = maps[mn][0]
                    near = cKDTree(walk).query(0.5 * (ms[:, :2] + ms[:, 2:]))[0] < 25 if len(ms) else np.zeros(0, bool)
                    rr = dict(seq=seq, idx=w['idx'], src='map', scene=scene, q=f'map_{mn}', map='cad', n_seg=int(near.sum()))
                    for o, a in LTOL:
                        rr[f'seg{o}'] = F.seg_match(ms[near], maps['cad'][0], a, o) if near.any() else np.nan
                    rows.append(rr)
    print(seq, w['idx'], flush=True)
    return rows, frows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seqs', nargs='*', default=ac.SEQS)
    ap.add_argument('--only', nargs='*', type=int, default=None)
    ap.add_argument('--procs', type=int, default=6)
    ap.add_argument('--out', default='foundB.csv')
    a = ap.parse_args()
    scenes = json.loads((ac.Path(__file__).parent / 'scene_labels.json').read_text())
    protos = (np.load(dc.OUT / 'protos' / 'centres.npy'), np.array(PROTOS['facade']))
    jobs = [(s, w, scenes[s][w['idx']], protos) for s in a.seqs for w in dc.windows([s])
            if a.only is None or w['idx'] in a.only]
    if a.procs <= 1:
        res = [work(j) for j in jobs]
    else:
        from multiprocessing import Pool
        with Pool(a.procs) as p:
            res = list(p.imap(work, jobs))
    pd.DataFrame([r for rr, _ in res for r in rr]).to_csv(dc.OUT / a.out, index=False)
    pd.DataFrame([r for _, ff in res for r in ff]).to_csv(dc.OUT / a.out.replace('foundB', 'facade_maps'), index=False)


if __name__ == '__main__':
    main()
