"""Phase 0e shared code: map walls of the whole area, facade-line queries of the 60 s windows, GNSS prior.

Frames. LV = LV95 (E, N). A query lives in its own 2D frame F (gravity-aligned top view of the pose source):
  c1  : OKVIS C1 run (colleague's configuration, online extrinsics; data/work/demos/lamaria_colcfg/r1/<seq>/C1),
        causal trajectory; the landmarks of the final map re-expressed with the causal pose of their last observing
        keyframe in the window: X = T_causal(t_k) T_finalBA(t_k)^-1 X_final (the run exports no causal snapshots);
  c0  : OKVIS run of phases 0-0d (state 'log': VIO, loop closures off; causal landmark snapshots), "old C0 VIO";
  gt  : the C1 landmarks placed with the truth (truth correction at the anchor keyframe), then moved by a random
        2D rigid transform (seeded per window): the truth-shaped upper bound.
Truth pose of a window: (yaw, t) with LV = R(yaw) x_F + t; for c1 / c0 the truth correction at the window centre
(yaw of its rotation), for gt the inverse of the random transform. Read only by the evaluation.
Query: OKVIS landmarks (>= 3 observing keyframes up to the window end) 1-10 m above the window ground plane, within
20 m of the walk, top view; facade lines by facade0d.fit_lines (sequential RANSAC, band 0.15 m, >= 8 cells, gaps
1.5 m, >= 2 m). Walker side of a line: sign towards the walk point nearest to its midpoint.
"""
from __future__ import annotations

import json
import re

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import a0common as ac
import common as lc
import d0d_common as dc
import facade0d as fd
import mosaic as mo

OUT = ac.MAIN / 'data' / 'work' / 'demos' / 'lamaria_aerial0e'
COLCFG = ac.MAIN / 'data' / 'work' / 'demos' / 'lamaria_colcfg'
REP = 'r1'                                   # C1 repetition (r2 of R_12_10cp diverged; r1 is fine on all four)
BOX = (2683030.0, 1246870.0, 2684510.0, 1248500.0)   # whole area of phase 0c (2.41 km2)
O = np.array(BOX[:2])                        # local origin of the vote (LV - O)
DEV = ['sequence_2_11', 'R_11_5cp']
HELD = ['sequence_1_19', 'R_12_10cp']


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def R2(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def yaw_of(T):
    return float(np.arctan2(T[1, 0], T[0, 0]))


# ---------------------------------------------------------------- map
def _merge_poly(v, eps):
    a = cv2.approxPolyDP(v.astype(np.float32).reshape(-1, 1, 2), eps, True)[:, 0, :].astype(float)
    return a


_BM = None


def building_mask():
    """Raster (0.1 m, whole box) of the cadastral buildings (1 inside); row 0 = north edge."""
    global _BM
    if _BM is None:
        e0, n0, e1, n1 = BOX
        W, H = int((e1 - e0) / 0.1), int((n1 - n0) / 0.1)
        C = np.zeros((H, W), np.uint8)
        ext, hol = fd.cad_polys()
        tr = lambda v: np.c_[(v[:, 0] - e0) / 0.1 - 0.5, (n1 - v[:, 1]) / 0.1 - 0.5].round().astype(np.int32)
        for v in ext:
            cv2.fillPoly(C, [tr(v)], 1)
        for v in hol:
            cv2.fillPoly(C, [tr(v)], 0)
        _BM = C
    return _BM


def inside_share(P):
    """Share of the LV points P (N, 2) inside a building (points outside the box count as outside)."""
    C = building_mask()
    e0, n0, e1, n1 = BOX
    jj = ((P[:, 0] - e0) / 0.1).astype(int)
    ii = ((n1 - P[:, 1]) / 0.1).astype(int)
    ok = (ii >= 0) & (ii < C.shape[0]) & (jj >= 0) & (jj < C.shape[1])
    v = np.zeros(len(P), bool)
    v[ok] = C[ii[ok], jj[ok]] > 0
    return float(v.mean()) if len(P) else np.nan


def map_walls(form='merged'):
    """Walls of the cadastral footprints in the box: dict(seg (J, 4) in LV - O, nrm (J, 2) outward, len (J,)).
    merged  : union of all buildings rasterised at 0.1 m, contours simplified at 0.15 m (facade0d rule), so the
              collinear edges of adjoining buildings form one wall; edges >= 1.5 m;
    unmerged: the edges of each building polygon (rings of the survey), collinear vertices removed (0.05 m),
              edges >= 1.5 m; walls between two buildings stay (they are not visible from outside)."""
    p = OUT / f'walls_{form}.npz'
    if p.exists():
        d = np.load(p)
        return {k: d[k] for k in d.files}
    e0, n0, e1, n1 = BOX
    W, H = int((e1 - e0) / 0.1), int((n1 - n0) / 0.1)
    C = np.zeros((H, W), np.uint8)
    ext, hol = fd.cad_polys()
    tr = lambda v: np.c_[(v[:, 0] - e0) / 0.1 - 0.5, (n1 - v[:, 1]) / 0.1 - 0.5].round().astype(np.int32)
    inbox = lambda v: not (v[:, 0].max() < e0 or v[:, 0].min() > e1 or v[:, 1].max() < n0 or v[:, 1].min() > n1)
    for v in ext:
        if inbox(v):
            cv2.fillPoly(C, [tr(v)], 1)
    for v in hol:
        if inbox(v):
            cv2.fillPoly(C, [tr(v)], 0)
    segs = []
    if form == 'merged':
        for P in fd.polys_from_raster(C, e0, n1, 0.15):
            segs += [np.r_[P[k], P[(k + 1) % len(P)]] for k in range(len(P))]
    else:
        for v in ext + hol:
            if not inbox(v):
                continue
            P = _merge_poly(v[:-1] if np.allclose(v[0], v[-1]) else v, 0.05)
            segs += [np.r_[P[k], P[(k + 1) % len(P)]] for k in range(len(P))]
    S = np.array(segs)
    L = np.hypot(S[:, 2] - S[:, 0], S[:, 3] - S[:, 1])
    S, L = S[L >= 1.5], L[L >= 1.5]
    u = (S[:, 2:] - S[:, :2]) / L[:, None]
    nrm = np.c_[-u[:, 1], u[:, 0]]
    mid = 0.5 * (S[:, :2] + S[:, 2:])
    for sgn in (1,):
        q = mid + 0.3 * nrm
        jj = ((q[:, 0] - e0) / 0.1).astype(int).clip(0, W - 1)
        ii = ((n1 - q[:, 1]) / 0.1).astype(int).clip(0, H - 1)
        inside = C[ii, jj] > 0
        nrm[inside] *= -1                              # outward = away from the building
    out = dict(seg=np.c_[S[:, :2] - O, S[:, 2:] - O], nrm=nrm, len=L)
    np.savez(p, **out)
    return out


# ---------------------------------------------------------------- C1 run
def c1_load(seq):
    """C1 final map and trajectories (cached): lm ids, X (final frame), obs (sid, lm), frame times, causal and final
    BA trajectories."""
    p = OUT / 'c1' / f'{seq}.npz'
    if p.exists():
        d = np.load(p)
        return {k: d[k] for k in d.files}
    raw = COLCFG / REP / seq / 'C1' / 'raw'
    lm_id, X, o_sid, o_lm = [], [], [], []
    mode, sid = 0, -1
    with open(raw / 'final_map.csv') as f:
        for line in f:
            if line.startswith('landmarks:'):
                mode = 1
                continue
            if line.startswith('frame:'):
                mode = 2
                sid = int(line.split(',')[0].split(':')[1])
                continue
            if mode == 1:
                a = line.split(',')
                lm_id.append(int(a[0]))
                X.append((float(a[1]), float(a[2]), float(a[3])))
            elif mode == 2:
                a = line.split(',', 3)
                o_sid.append(sid)
                o_lm.append(int(a[1]))
    c = pd.read_csv(raw / 'causal_trajectory.csv')
    sidc = c['state_id'].to_numpy()
    drops = np.flatnonzero(np.diff(sidc) < 0)
    if len(drops):
        c = c.iloc[drops[-1] + 1:]
    c = c.drop_duplicates('state_id', keep='first').sort_values('t_ns').reset_index(drop=True)
    fb = pd.read_csv(raw / 'final_ba_trajectory.csv', skipinitialspace=True, index_col=False)
    fb.columns = [x.strip() for x in fb.columns]
    out = dict(lm_id=np.array(lm_id, np.int64), X=np.array(X), o_sid=np.array(o_sid, np.int64),
               o_lm=np.array(o_lm, np.int64),
               tc=c['t_ns'].to_numpy(np.int64), Tc=lc.T_of(c[['px', 'py', 'pz']].to_numpy(float),
                                                          c[['qx', 'qy', 'qz', 'qw']].to_numpy(float)),
               tf=fb['timestamp'].to_numpy(np.int64), sidf=fb['SID'].to_numpy(np.int64),
               Tf=lc.T_of(fb[['p_WS_W_x', 'p_WS_W_y', 'p_WS_W_z']].to_numpy(float),
                          fb[['q_WS_x', 'q_WS_y', 'q_WS_z', 'q_WS_w']].to_numpy(float)))
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, **out)
    return out


class C1Seq:
    """C1 run of a sequence with the truth correction C(t) = T_GS_truth(t) T_WS_C1(t)^-1 (truth samples)."""

    def __init__(self, seq):
        self.seq = seq
        d = c1_load(seq)
        self.d = d
        self.t_w, self.T_WS = d['tc'], d['Tc']
        tg, T_GS, _ = ac.truth_imu(seq)
        ok = (tg >= self.t_w[0]) & (tg <= self.t_w[-1])
        self.t_g = tg[ok]
        self.C = T_GS[ok] @ lc.inv(lc.interp_poses(self.t_w, self.T_WS, self.t_g)[0])
        g = json.loads((ac.OUT / 'georef.json').read_text())[seq]
        self.t_lv = np.array(g['t'])
        self.t_of_sid = dict(zip(d['sidf'].tolist(), d['tf'].tolist()))
        self.Tf_of_sid = dict(zip(d['sidf'].tolist(), range(len(d['sidf']))))
        self.lm_row = {k: i for i, k in enumerate(d['lm_id'].tolist())}
        self.o_t = np.array([self.t_of_sid.get(s, -1) for s in d['o_sid'].tolist()], np.int64)

    def corr(self, t):
        return lc.interp_poses(self.t_g, self.C, np.atleast_1d(t))[0]

    def T_WS_at(self, t):
        return lc.interp_poses(self.t_w, self.T_WS, np.atleast_1d(t))[0]

    def landmarks(self, t0, t1):
        """Landmarks observed by a keyframe in [t0, t1] with >= 3 observing keyframes up to t1, re-expressed with the
        causal pose of the last observing keyframe in the window: X (N, 3) in the causal W, anchor times (N,)."""
        d = self.d
        m = (self.o_t >= t0) & (self.o_t <= t1)
        lms = np.unique(d['o_lm'][m])
        upto = self.o_t <= t1
        cnt = pd.Series(d['o_lm'][upto]).value_counts()
        lms = lms[cnt.reindex(lms).fillna(0).to_numpy() >= 3]
        sel = m & np.isin(d['o_lm'], lms)
        df = pd.DataFrame(dict(lm=d['o_lm'][sel], t=self.o_t[sel], sid=d['o_sid'][sel])).sort_values('t')
        last = df.drop_duplicates('lm', keep='last')
        rows = np.array([self.lm_row[k] for k in last['lm'].tolist()], np.int64)
        Xf = d['X'][rows]
        ta = last['t'].to_numpy(np.int64)
        fi = np.array([self.Tf_of_sid[s] for s in last['sid'].tolist()], np.int64)
        A = self.T_WS_at(ta) @ lc.inv(d['Tf'][fi])
        X = np.einsum('nij,nj->ni', A[:, :3, :3], Xf) + A[:, :3, 3]
        return X, ta


# ---------------------------------------------------------------- query
def _plane(Xw, pw, rng):
    dh, j = cKDTree(pw[:, :2]).query(Xw[:, :2])
    below = pw[j, 2] - Xw[:, 2]
    cand = (dh < 6) & (below > 0.8) & (below < 2.5)
    return mo.fit_plane(Xw[cand], rng)


def _select(X, walk3, pl):
    h = X @ pl['n'] - pl['d']
    dw = cKDTree(walk3[:, :2]).query(X[:, :2])[0]
    return X[(h >= 1) & (h <= 10) & (dw <= 20), :2]


def _side(segs, walk):
    if not len(segs):
        return np.zeros((0, 2))
    mid = 0.5 * (segs[:, :2] + segs[:, 2:])
    u = segs[:, 2:] - segs[:, :2]
    u /= np.linalg.norm(u, axis=1)[:, None]
    n = np.c_[-u[:, 1], u[:, 0]]
    _, j = cKDTree(walk).query(mid)
    s = np.sign(np.einsum('ij,ij->i', walk[j] - mid, n))
    s[s == 0] = 1
    return n * s[:, None]


def build_query(seq, w, src, S=None):
    """Query of a window: dict(segs (K, 4) F, side (K, 2) unit normal towards the walker, walk (M, 2) F, cF (2,),
    walk_t (M,), truth (yaw, tE, tN) LV = R(yaw) x + t) or None (no ground plane)."""
    t0, t1 = w['t0'], w['t1']
    tc = (t0 + t1) // 2
    rng = np.random.default_rng(w['idx'])
    if src == 'c0':
        S = S or dc.Seq(seq)
        Xw, _, nkf, _ = S.landmarks(t0, t1)
        Xw = Xw[nkf >= 3]
    else:
        S = S or C1Seq(seq)
        Xw, ta = S.landmarks(t0, t1)
    fr = S.frames[(S.frames >= t0) & (S.frames <= t1)][::4] if src == 'c0' else \
        S.t_w[(S.t_w >= t0) & (S.t_w <= t1)][::4]
    TW = S.T_WS_at(fr)
    if src == 'gt':
        Xw = np.einsum('nij,nj->ni', S.corr(ta)[:, :3, :3], Xw) + S.corr(ta)[:, :3, 3]
        TW = S.corr(fr) @ TW
    pw = TW[:, :3, 3]
    if len(Xw) < 20:
        return None
    pl = _plane(Xw, pw, rng)
    if pl is None:
        return None
    P = _select(Xw, pw, pl)
    walk = pw[:, :2]
    tcen = S.T_WS_at(tc)
    if src == 'gt':
        tcen = S.corr(tc) @ tcen
    cF = tcen[0, :2, 3]
    if src == 'gt':
        yaw_r = rng.uniform(-np.pi, np.pi)
        t_r = rng.uniform(-500, 500, 2)
        Rr = R2(yaw_r)
        P = P @ Rr.T + t_r
        walk = walk @ Rr.T + t_r
        cF = Rr @ cF + t_r
        truth = (wrap(-yaw_r), *(-(Rr.T @ t_r) + S.t_lv[:2]))
    else:
        Cc = S.corr(tc)[0]
        truth = (yaw_of(Cc), *(Cc[:2, 3] + S.t_lv[:2]))
    segs, _ = fd.fit_lines(P, minpts=8) if len(P) >= 8 else (np.zeros((0, 4)), None)
    segs = np.asarray(segs).reshape(-1, 4)
    return dict(segs=segs, side=_side(segs, walk), walk=walk, walk_t=fr, cF=cF, truth=np.array(truth),
                n_pts=len(P), n_lm=len(Xw))


# ---------------------------------------------------------------- GNSS prior
def gnss(seq):
    return pd.read_csv(OUT / 'gnss' / f'{seq}.csv')


def gnss_prior(q, w, G, inl=8.0, min_fix=10, seed=0):
    """2D rigid fit of the window trajectory (F) to the GNSS fixes of the window (LV): RANSAC on fix pairs >= 10 m
    apart (inlier 8 m), least squares on the inliers. Returns (yaw, tE, tN, n_fix, n_inl) or (nan..., n_fix, n_inl)
    when fewer than min_fix inliers. No truth."""
    m = (G['t_ns'] >= w['t0']) & (G['t_ns'] <= w['t1'])
    t = G['t_ns'].to_numpy()[m]
    Y = G[['E', 'N']].to_numpy()[m]
    nf = int(m.sum())
    if nf < 3:
        return (np.nan, np.nan, np.nan, nf, 0)
    X = np.c_[np.interp(t, q['walk_t'], q['walk'][:, 0]), np.interp(t, q['walk_t'], q['walk'][:, 1])]
    rng = np.random.default_rng(seed)
    best, bi = None, -1
    for _ in range(300):
        i, j = rng.choice(nf, 2, replace=False)
        dx, dy = X[j] - X[i], Y[j] - Y[i]
        if np.hypot(*dx) < 10:
            continue
        a = np.arctan2(dy[1], dy[0]) - np.arctan2(dx[1], dx[0])
        t_ = Y[i] - R2(a) @ X[i]
        r = np.hypot(*(X @ R2(a).T + t_ - Y).T)
        k = r < inl
        if k.sum() > bi:
            bi, best = k.sum(), k
    if best is None or bi < min_fix:
        return (np.nan, np.nan, np.nan, nf, int(max(bi, 0)))
    for _ in range(2):
        A, B = X[best], Y[best]
        ca, cb = A.mean(0), B.mean(0)
        Hm = (A - ca).T @ (B - cb)
        a = np.arctan2(Hm[0, 1] - Hm[1, 0], Hm[0, 0] + Hm[1, 1])
        t_ = cb - R2(a) @ ca
        r = np.hypot(*(X @ R2(a).T + t_ - Y).T)
        best = r < inl
        if best.sum() < min_fix:
            return (np.nan, np.nan, np.nan, nf, int(best.sum()))
    return (float(a), float(t_[0]), float(t_[1]), nf, int(best.sum()))


def pose_error(pose, truth, cF):
    """Position error at the window centre (m) and heading error (deg) of pose (yaw, tE, tN) against the truth."""
    p = R2(pose[0]) @ cF + pose[1:3]
    g = R2(truth[0]) @ cF + truth[1:3]
    return float(np.hypot(*(p - g))), float(abs(np.degrees(wrap(pose[0] - truth[0]))))


def seg_on_wall(q, M, dist=0.5, ang=5.0):
    """Per query segment (LV - O frame): index of the wall it lies on (both ends within dist of the wall line,
    direction within ang, overlap of the projection >= 50% of the query) with the largest overlap, else -1."""
    S, L = M['seg'], M['len']
    u = (S[:, 2:] - S[:, :2]) / L[:, None]
    n = np.c_[-u[:, 1], u[:, 0]]
    mid = 0.5 * (S[:, :2] + S[:, 2:])
    tree = cKDTree(mid)
    out = []
    for s in q:
        a, b = s[:2], s[2:]
        ql = np.hypot(*(b - a))
        uq = (b - a) / ql
        c = tree.query_ball_point(0.5 * (a + b), ql / 2 + L.max() / 2 + 1)
        c = np.array(c, int)
        if not len(c):
            out.append(-1)
            continue
        ok = np.abs(u[c] @ uq) >= np.cos(np.radians(ang))
        da = np.abs(np.einsum('ij,ij->i', a - S[c, :2], n[c]))
        db = np.abs(np.einsum('ij,ij->i', b - S[c, :2], n[c]))
        ta = np.einsum('ij,ij->i', a - S[c, :2], u[c])
        tb = np.einsum('ij,ij->i', b - S[c, :2], u[c])
        ov = np.minimum(np.maximum(ta, tb), L[c]) - np.maximum(np.minimum(ta, tb), 0)
        ok &= (da <= dist) & (db <= dist) & (ov >= 0.5 * ql)
        out.append(int(c[ok][np.argmax(ov[ok])]) if ok.any() else -1)
    return np.array(out, int)
