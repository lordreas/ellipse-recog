"""Top-down structure from the dense depth: wall lines with eave height, building corners, eave lines.

Library (used by found.py, handover.py, figs.py). Frames:
  F  : C1 final-BA frame (gravity-aligned); a depth frame k is placed with the final-BA keyframe pose: X_F = T_F(t_k)
       T_SC P_c (the relative geometry of the depth step);
  W  : C1 causal odometry frame; a piece (or window) is placed rigidly with its anchor keyframe a (last keyframe of
       the piece): X_W = T_causal(t_a) T_F(t_a)^-1 X_F (the phase 0e rule for landmarks, one anchor per piece);
  G  : truth frame (evaluation only): 'gt' = X_G = C_F(t_k) X_F per depth frame, C_F = truth correction of the final-BA
       keyframe trajectory; 'c1' = X_G = C_F(t_c) X_F with t_c the window centre (shape of the odometry, aligned at the
       centre only). LV95 = G + t_lv.
Structure (any gravity-aligned frame; points P (N, 3), frame index fid (N,), pixel uv (N, 2), walk (M, 3)):
  ground plane: robust plane through the dense points 0.8-2.5 m below the walk within 6 m of it (mosaic.fit_plane);
  wall cells (0.1 m top-down grid) of the points 1-10 m above the plane within 20 m of the walk: >= CMIN points from
  >= FMIN depth frames over >= HBIN height bins of 0.5 m (noise of single frames does not stack in one cell);
  wall lines: sequential RANSAC on the wall cells (facade0d.fit_lines, band TOL, >= MINPTS cells, gaps 1.5 m, >= 2 m);
  eave (upper end of the facade): points 1-30 m above the plane within 0.25 m of the line and inside its extent;
  top = 98th percentile height; seen when >= 30 points and the top points lie >= 25 px inside the image border (the
  facade ends inside the view); eave line = the line moved to the median top-down offset of the top points (top 1 m);
  corners: facade0d.seg_corners (crossing at 30-150 deg within 1.5 m of an end of both lines).
"""
from __future__ import annotations

import json

import numpy as np
from scipy.spatial import cKDTree

import dcommon as D
import common as lc
import facade0d as fd
import mosaic as mo

PAR = json.loads((D.HERE / 'params_dense.json').read_text())
SP = dict(CMIN=4, FMIN=2, HBIN=3, MINPTS=12, TOL=0.15, HMIN=1.0, HMAX=10.0, RW=20.0)
SP.update(PAR.get('struct', {}))


class Run:
    """Depth frames and poses of a sequence (no truth)."""

    def __init__(self, seq, cams=D.CAMS, min_agree=None):
        min_agree = PAR.get('consist', {}).get('NAGREE', 2) if min_agree is None else min_agree
        self.seq = seq
        self.O = D.Odo(seq)
        import depth_run as dr
        self.kf, self.TF = dr.keyframes(seq)
        self.kidx = {int(t): i for i, t in enumerate(self.kf)}
        self.fr = []                                  # (t, cam, X_c float16, uv)
        self.na = {}                                  # (t, cam) -> number of agreeing frames per kept point
        for cam in cams:
            for p in sorted((D.DEPTH / seq).glob(f'{cam}_[0-9][0-9][0-9].npz')):
                d = np.load(p)
                pk = p.with_name(p.name.replace('.npz', '.keep.npz'))
                keep = np.load(pk)['n_agree'] >= min_agree if (pk.exists() and min_agree > 0) else \
                    np.ones(len(d['X']), bool)
                tt, ptr, X, UV = d['t'], d['ptr'], d['X'], d['uv']
                NA = np.load(pk)['n_agree'] if pk.exists() else None
                for i, t in enumerate(tt):
                    a, b = ptr[i], ptr[i + 1]
                    kk = keep[a:b]
                    if kk.sum() > 0:
                        self.fr.append((int(t), cam, X[a:b][kk], UV[a:b][kk]))
                        if pk.exists():
                            self.na[(int(t), cam)] = NA[a:b][kk]
        self.fr.sort(key=lambda x: x[0])
        self.ft = np.array([f[0] for f in self.fr], np.int64)

    def T_F(self, t):
        return lc.interp_poses(self.kf, self.TF, np.atleast_1d(t))[0]

    def points_F(self, t0, t1):
        """Points in F of the depth frames in [t0, t1]: P (N, 3), fid (N,), uv (N, 2), frame times (K,)."""
        sel = np.flatnonzero((self.ft >= t0) & (self.ft <= t1))
        P, fid, uv = [], [], []
        self.last_na = []
        for j, k in enumerate(sel):
            t, cam, X, u = self.fr[k]
            self.last_na.append(self.na.get((t, cam), np.zeros(len(X), np.int16)))
            T = self.TF[self.kidx[t]] @ self.O.T_SC[cam]
            P.append(X.astype(np.float32) @ T[:3, :3].T + T[:3, 3])
            fid.append(np.full(len(X), j, np.int32))
            uv.append(u)
        if not P:
            return np.zeros((0, 3)), np.zeros(0, np.int32), np.zeros((0, 2), np.int16), self.ft[sel]
        return np.concatenate(P), np.concatenate(fid), np.concatenate(uv), self.ft[sel]

    def walk_F(self, t0, t1, step=4):
        m = (self.kf >= t0) & (self.kf <= t1)
        return self.TF[m][::1, :3, 3], self.kf[m]

    def anchor_W(self, t_a):
        """4x4 F -> W of the anchor time (causal pose times the inverse final-BA pose)."""
        Tc = self.O.T_WS_at(t_a)[0]
        return Tc @ np.linalg.inv(self.T_F(t_a)[0])


class Truth:
    """Truth correction of the final-BA keyframe trajectory (evaluation only)."""

    def __init__(self, R: Run):
        import a0common as ac
        tg, T_GS, _ = ac.truth_imu(R.seq)
        ok = (tg >= R.kf[0]) & (tg <= R.kf[-1])
        self.t_g = tg[ok]
        self.C = T_GS[ok] @ np.linalg.inv(R.T_F(self.t_g))
        g = json.loads((ac.OUT / 'georef.json').read_text())[R.seq]
        self.t_lv = np.array(g['t'])

    def corr(self, t):
        return lc.interp_poses(self.t_g, self.C, np.atleast_1d(t))[0]


def apply(T, P):
    return P @ T[:3, :3].T + T[:3, 3]


def plane(P, walk, rng):
    if len(P) < 50:
        return None
    dh, j = cKDTree(walk[:, :2]).query(P[:, :2])
    below = walk[j, 2] - P[:, 2]
    cand = (dh < 6) & (below > 0.8) & (below < 2.5)
    Q = P[cand]
    if len(Q) > 5000:                     # mosaic.fit_plane takes a full SVD of the inliers (N x N)
        Q = Q[rng.choice(len(Q), 5000, replace=False)]
    return mo.fit_plane(Q, rng)


def side_normals(segs, walk2):
    if not len(segs):
        return np.zeros((0, 2))
    mid = 0.5 * (segs[:, :2] + segs[:, 2:])
    u = segs[:, 2:] - segs[:, :2]
    u /= np.linalg.norm(u, axis=1)[:, None]
    n = np.c_[-u[:, 1], u[:, 0]]
    _, j = cKDTree(walk2).query(mid)
    s = np.sign(np.einsum('ij,ij->i', walk2[j] - mid, n))
    s[s == 0] = 1
    return n * s[:, None]


def merge_parallel(segs, sup, off, ang=8.0, ov=0.5):
    """Suppress lines parallel (<= ang deg) to a line of larger support whose line lies within off m of the
    mid point and that overlaps >= ov of the shorter one (one facade seen as a band gives a stack of lines)."""
    order = np.argsort(-sup)
    keep = []
    L = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    U = (segs[:, 2:] - segs[:, :2]) / L[:, None]
    for i in order:
        mi = 0.5 * (segs[i, :2] + segs[i, 2:])
        dup = False
        for k in keep:
            if abs(U[i] @ U[k]) < np.cos(np.radians(ang)):
                continue
            nk = np.array([-U[k, 1], U[k, 0]])
            if abs((mi - segs[k, :2]) @ nk) > off:
                continue
            ta, tb = (segs[i, :2] - segs[k, :2]) @ U[k], (segs[i, 2:] - segs[k, :2]) @ U[k]
            o = min(max(ta, tb), L[k]) - max(min(ta, tb), 0)
            if o >= ov * min(L[i], L[k]):
                dup = True
                break
        if not dup:
            keep.append(i)
    return segs[sorted(keep)]


def structure(P, fid, uv, walk, seed=0, sp=None, size=(758, 572)):
    """Wall lines etc. of points P in a gravity-aligned frame. Returns dict or None (no plane)."""
    sp = dict(SP, **(sp or {}))
    rng = np.random.default_rng(seed)
    pl = plane(P, walk, rng)
    if pl is None:
        return None
    n, d = pl['n'], pl['d']
    h = P @ n - d
    dw = cKDTree(walk[:, :2]).query(P[:, :2])[0]
    near = (dw <= sp['RW']) & (dw >= sp.get('RMIN', 1.0))
    m = near & (h >= sp['HMIN']) & (h <= sp['HMAX'])
    Q, fq, hq = P[m, :2], fid[m], h[m]
    out = dict(plane=pl, n_pts=int(len(P)), n_wallpts=int(m.sum()))
    if len(Q) == 0:
        out.update(segs=np.zeros((0, 4)), cells=np.zeros((0, 2)), info=[], corners=np.zeros((0, 4)),
                   side=np.zeros((0, 2)))
        return out
    c = np.floor(Q / 0.1).astype(np.int64)
    key = (c[:, 0] - c[:, 0].min()) * 1_000_003 + (c[:, 1] - c[:, 1].min())
    o = np.argsort(key)
    key, c, fq, hq = key[o], c[o], fq[o], hq[o]
    uk, st, cnt = np.unique(key, return_index=True, return_counts=True)
    good = cnt >= sp['CMIN']
    cells = []
    for s0, nn in zip(st[good], cnt[good]):
        sl = slice(s0, s0 + nn)
        if len(np.unique(fq[sl])) >= sp['FMIN'] and len(np.unique(np.floor(hq[sl] / 0.5))) >= sp['HBIN']:
            cells.append(c[s0])
    cells = (np.array(cells).reshape(-1, 2) + 0.5) * 0.1
    out['cells'] = cells
    segs, sup = fd.fit_lines(cells, minpts=sp['MINPTS'], tol=sp['TOL']) if len(cells) >= sp['MINPTS'] else \
        (np.zeros((0, 4)), np.zeros(0))
    segs = np.asarray(segs).reshape(-1, 4)
    if sp.get('MERGE', 0) > 0 and len(segs) > 1:
        segs = merge_parallel(segs, np.asarray(sup), sp['MERGE'])
    # eave per line
    ok_e = near & (h >= 1.0) & (h <= 30.0)
    E2, Eh, Euv = P[ok_e, :2], h[ok_e], uv[ok_e]
    tree = cKDTree(E2) if len(E2) else None
    w_, h_ = size
    info = []
    for s in segs:
        a, b = s[:2], s[2:]
        L = np.hypot(*(b - a))
        u = (b - a) / L
        nr = np.array([-u[1], u[0]])
        rec = dict(len=float(L), n_points=0, eave=np.nan, eave_seen=False, eave_off=np.nan, top_n=0)
        if tree is not None:
            idx = np.array(tree.query_ball_point(0.5 * (a + b), L / 2 + 0.5), int)
            if len(idx):
                rel = E2[idx] - a
                al, pe = rel @ u, rel @ nr
                k = (al >= 0) & (al <= L) & (np.abs(pe) <= 0.25)
                rec['n_points'] = int(k.sum())
                if k.sum() >= 30:
                    hh = Eh[idx[k]]
                    top = float(np.percentile(hh, 98))
                    tp = hh >= top - 1.0
                    uvt = Euv[idx[k]][tp].astype(float)
                    border = np.minimum.reduce([uvt[:, 0], uvt[:, 1], w_ - 1 - uvt[:, 0], h_ - 1 - uvt[:, 1]])
                    rec.update(eave=top, eave_seen=bool(np.median(border) >= 25), top_n=int(tp.sum()))
                    # top-down offset of the top points (wide band: overhang up to 1.5 m)
                    k2 = (al >= 0) & (al <= L) & (np.abs(pe) <= 1.5) & (Eh[idx] >= top - 1.0)
                    if k2.sum() >= 10:
                        rec['eave_off'] = float(np.median(pe[k2]))
        info.append(rec)
    out['segs'] = segs
    out['info'] = info
    out['side'] = side_normals(segs, walk[:, :2])
    out['corners'] = fd.seg_corners(segs) if len(segs) >= 2 else np.zeros((0, 4))
    return out
