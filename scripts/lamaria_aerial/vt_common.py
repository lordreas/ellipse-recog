"""Vote over time (agent lamaria_votetime): shared code. Reads no truth.

Frame G = truth frame = LV95 minus the fixed offset OFF (gnss_prep.py of the GNSS-OKVIS study); a datum shift, not a
use of the truth. All map rasters and GNSS fixes are given in G.

- Odo: the C1 odometry run (colcfg r1, causal trajectory; loop-closure times from lc_applied.csv) without truth.
- steps(): the time steps of the filter (every DT s) with the odometry increment of each step; a step with a jump
  (loop closure applied, or speed above VMAX) gets the increment of the step before (constant velocity); its
  frame rotation is not estimated (dyaw = 0).
- pieces(): the walk cut into pieces of LP m of path; per piece the facade lines (phase 0e rule, landmarks of the final
  map re-expressed with the causal pose of their last observing keyframe in the piece) and the walk points, in the
  odometry frame W (top view).
- Map rasters at RES = 0.25 m (row = north index, y up): cadastral walls (merged form of phase 0e) and building masks
  (LiDAR swissSURFACE3D class 6 = building of phase 0b; cadastral footprints).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

import a0common as ac
import common as lc
import facade0d as fd
import l0e_common as L

MAIN = ac.MAIN
OUT = MAIN / 'data' / 'work' / 'demos' / 'lamaria_votetime'
GNS = MAIN / 'data' / 'work' / 'demos' / 'lamaria_gnssokvis'
OFF = np.array([2683594.413, 1247727.747])          # G = LV95 - OFF (horizontal)
RES = 0.25
BOXG = (L.BOX[0] - OFF[0], L.BOX[1] - OFF[1], L.BOX[2] - OFF[0], L.BOX[3] - OFF[1])
DEV = ['sequence_2_11', 'R_11_5cp']
HELD = ['sequence_1_19', 'R_12_10cp']
TEST = ['R_13_15cp', 'sequence_1_20']
GROUP = {**{s: 'dev' for s in DEV}, **{s: 'held' for s in HELD}, **{s: 'test' for s in TEST}}
DT = 1.0          # filter step (s)
VMAX = 3.0        # m/s; a faster step is a jump


def R2(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------- odometry
class Odo:
    def __init__(self, seq):
        self.seq = seq
        d = L.c1_load(seq)
        self.d = d
        self.t, self.T = d['tc'], d['Tc']
        self.t_of_sid = dict(zip(d['sidf'].tolist(), d['tf'].tolist()))
        self.Tf_of_sid = dict(zip(d['sidf'].tolist(), range(len(d['sidf']))))
        self.lm_row = {k: i for i, k in enumerate(d['lm_id'].tolist())}
        self.o_t = np.array([self.t_of_sid.get(s, -1) for s in d['o_sid'].tolist()], np.int64)
        f = L.COLCFG / L.REP / seq / 'C1' / 'raw' / 'lc_applied.csv'
        x = pd.read_csv(f) if f.exists() else pd.DataFrame(dict(frame_t_ns=[], status=[]))
        self.t_lc = np.sort(x.loc[x['status'] == 'applied', 'frame_t_ns'].to_numpy(np.int64))

    def T_at(self, t):
        return lc.interp_poses(self.t, self.T, np.atleast_1d(t))[0]

    def p_at(self, t):
        t = np.atleast_1d(t).astype(float)
        return np.c_[np.interp(t, self.t, self.T[:, 0, 3]), np.interp(t, self.t, self.T[:, 1, 3])]

    def landmarks(self, t0, t1):
        """C1Seq.landmarks of phase 0e without the truth: landmarks observed by a keyframe in [t0, t1] with >= 3
        observing keyframes up to t1, re-expressed with the causal pose of their last observing keyframe."""
        d = self.d
        m = (self.o_t >= t0) & (self.o_t <= t1)
        lms = np.unique(d['o_lm'][m])
        if not len(lms):
            return np.zeros((0, 3))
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
        A = self.T_at(ta) @ lc.inv(d['Tf'][fi])
        return np.einsum('nij,nj->ni', A[:, :3, :3], Xf) + A[:, :3, 3]


def steps(o: Odo, dt=DT):
    """Filter steps: times ts (K,), odometry walker positions pW (K, 2) and the increments used by the filter:
    dW (K, 2) (W frame; zero for k = 0), dyaw (K,) heading shift of the frame at a jump (rad), jump flag (K,)."""
    ts = np.arange(o.t[0], o.t[-1], int(dt * 1e9), dtype=np.int64)
    T = o.T_at(ts)
    pW = T[:, :2, 3]
    dW = np.zeros_like(pW)
    dyaw = np.zeros(len(ts))
    jump = np.zeros(len(ts), bool)
    lci = np.searchsorted(o.t_lc, ts)
    for k in range(1, len(ts)):
        d = pW[k] - pW[k - 1]
        lc_in = lci[k] > lci[k - 1]
        if lc_in or np.hypot(*d) > VMAX * dt:
            # jump: the walker increment is taken from the step before (constant velocity); the frame rotation of the
            # jump is not known (a prediction of the head rotation over 1 s is worse than none): dyaw stays 0 and the
            # filter widens its blur instead
            jump[k] = True
            dW[k] = dW[k - 1]
        else:
            dW[k] = d
    return dict(ts=ts, pW=pW, dW=dW, dyaw=dyaw, jump=jump)


# ---------------------------------------------------------------- pieces (facade lines, walk)
def pieces(seq, lp=25.0, o: Odo | None = None):
    """Pieces of lp m of path (cached). Each: t0, t1 (step times), segs (K, 4) W, side (K, 2), walk (M, 2) W every
    0.5 m of path, n_pts. The piece ends at a filter step."""
    p = OUT / 'pieces' / f'{seq}_lp{int(lp)}.npz'
    if p.exists():
        z = np.load(p, allow_pickle=True)
        return list(z['pieces'])
    o = o or Odo(seq)
    S = steps(o)
    ts, dW = S['ts'], S['dW']
    path = np.r_[0, np.cumsum(np.hypot(*dW[1:].T))]
    out, k0 = [], 0
    rng = np.random.default_rng(0)
    for k in range(1, len(ts)):
        if path[k] - path[k0] < lp and k < len(ts) - 1:
            continue
        t0, t1 = ts[k0], ts[k]
        fr = o.t[(o.t >= t0) & (o.t <= t1)]
        TW = o.T_at(fr[::2]) if len(fr) > 2 else o.T_at(np.array([t0, t1]))
        pw = TW[:, :3, 3]
        segs = np.zeros((0, 4))
        npts = 0
        Xw = o.landmarks(t0, t1)
        if len(Xw) >= 20:
            pl = L._plane(Xw, pw, rng)
            if pl is not None:
                P = L._select(Xw, pw, pl)
                npts = len(P)
                if len(P) >= 8:
                    segs = np.asarray(fd.fit_lines(P, minpts=8)[0]).reshape(-1, 4)
        walk = pw[:, :2]
        # resample the walk every 0.5 m of path
        sl = np.r_[0, np.cumsum(np.hypot(*np.diff(walk, axis=0).T))]
        q = np.arange(0, sl[-1] + 1e-9, 0.5) if sl[-1] > 0 else np.zeros(1)
        wk = np.c_[np.interp(q, sl, walk[:, 0]), np.interp(q, sl, walk[:, 1])]
        out.append(dict(t0=int(t0), t1=int(t1), k1=k, segs=segs, side=L._side(segs, walk), walk=wk, n_pts=npts,
                        path=float(path[k] - path[k0])))
        k0 = k
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, pieces=np.array(out, dtype=object))
    return out


# ---------------------------------------------------------------- GNSS
def fixes(seq):
    """Kept GNSS fixes of gnss_prep.py (filter without truth): t_ns, E, N (G frame), acc."""
    x = pd.read_csv(GNS / 'gnss' / seq / 'fixes.csv')
    x = x[x.kept == 1]
    return x.t_ns.to_numpy(np.int64), x[['E', 'N']].to_numpy(float), x.accuracy.to_numpy(float)


# ---------------------------------------------------------------- map rasters (G frame, 0.25 m, row 0 = south edge)
def _shape():
    x0, y0, x1, y1 = BOXG
    return int(round((y1 - y0) / RES)), int(round((x1 - x0) / RES))


def mask_lidar():
    """LiDAR building mask (class of the highest point == 6, swissSURFACE3D, phase 0b rasters), 0.25 m, y up."""
    p = OUT / 'map' / 'bld_lidar.npy'
    if p.exists():
        return np.load(p)
    src = MAIN / 'data' / 'work' / 'demos' / 'lamaria_aerial0b' / 'lidar'
    e0, n0, e1, n1 = L.BOX
    H, W = _shape()
    yy = n0 + (np.arange(H) + 0.5) * RES
    xx = e0 + (np.arange(W) + 0.5) * RES
    M = np.zeros((H, W), bool)
    for f in sorted(src.glob('*_cls.png')):
        ek, nk = map(int, f.name.split('_')[0].split('-'))
        C = np.asarray(Image.open(f)) == 6
        jx = ((xx - ek * 1000.0) / 0.2).astype(int)
        iy = (4999 - ((yy - nk * 1000.0) / 0.2).astype(int))
        okx = (jx >= 0) & (jx < 5000)
        oky = (iy >= 0) & (iy < 5000)
        if okx.any() and oky.any():
            M[np.ix_(oky, okx)] |= C[np.ix_(iy[oky], jx[okx])]
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, M)
    return M


def mask_cad():
    """Cadastral building mask (footprints), 0.25 m, y up."""
    p = OUT / 'map' / 'bld_cad.npy'
    if p.exists():
        return np.load(p)
    B = L.building_mask()[::-1]                        # 0.1 m, now row 0 = south
    H, W = _shape()
    yy = ((np.arange(H) + 0.5) * RES / 0.1).astype(int).clip(0, B.shape[0] - 1)
    xx = ((np.arange(W) + 0.5) * RES / 0.1).astype(int).clip(0, B.shape[1] - 1)
    M = B[np.ix_(yy, xx)] > 0
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, M)
    return M


_W = {}


def _lidar_segs():
    """Outline of the LiDAR building mask (mask_lidar) as segments in G: contours (holes included), simplified at
    0.3 m (approxPolyDP), components < 10 m2 dropped, edges >= 1.5 m. Cached."""
    p = OUT / 'map' / 'walls_lidar.npy'
    if p.exists():
        return np.load(p)
    M = mask_lidar().astype(np.uint8)
    cs, _ = cv2.findContours(M, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    segs = []
    for c in cs:
        if abs(cv2.contourArea(c)) * RES * RES < 10.0:
            continue
        a = cv2.approxPolyDP(c, 0.3 / RES, True)[:, 0, :].astype(float)
        P = np.c_[BOXG[0] + (a[:, 0] + 0.5) * RES, BOXG[1] + (a[:, 1] + 0.5) * RES]
        segs += [np.r_[P[k], P[(k + 1) % len(P)]] for k in range(len(P))]
    S = np.array(segs)
    S = S[np.hypot(S[:, 2] - S[:, 0], S[:, 3] - S[:, 1]) >= 1.5]
    np.save(p, S)
    return S


def walls(src='cad'):
    """Walls in G: seg (J, 4), dir (J,) in [0, pi), nang (J,) outward normal angle (cad only; zeros for lidar),
    mid (J, 2). src 'cad': merged cadastral walls of phase 0e; 'lidar': outline of the LiDAR building mask."""
    if src not in _W:
        if src == 'cad':
            M = L.map_walls('merged')
            S = M['seg'] + np.r_[L.O - OFF, L.O - OFF]
            nang = np.arctan2(M['nrm'][:, 1], M['nrm'][:, 0])
        else:
            S = _lidar_segs()
            nang = np.zeros(len(S))
        _W[src] = dict(seg=S, dir=np.arctan2(S[:, 3] - S[:, 1], S[:, 2] - S[:, 0]) % np.pi, nang=nang,
                       mid=0.5 * (S[:, :2] + S[:, 2:]))
    return _W[src]


def crop_mask(M, x0, y0, n):
    """n x n crop of a global mask with its lower-left cell corner at (x0, y0) (G, multiples of RES)."""
    bx, by = BOXG[0], BOXG[1]
    j0 = int(round((x0 - bx) / RES))
    i0 = int(round((y0 - by) / RES))
    out = np.zeros((n, n), M.dtype)
    a0, b0 = max(i0, 0), max(j0, 0)
    a1, b1 = min(i0 + n, M.shape[0]), min(j0 + n, M.shape[1])
    if a1 > a0 and b1 > b0:
        out[a0 - i0:a1 - i0, b0 - j0:b1 - j0] = M[a0:a1, b0:b1]
    return out


class WallRasters:
    """Per piece: dilated wall rasters (band +-band m) of the walls within tol of a direction bin (1 deg), drawn lazily
    on an n x n crop with lower-left corner (x0, y0). side=False: bins of the wall direction mod 180 deg; side=True:
    bins of the outward normal (360 deg)."""

    def __init__(self, x0, y0, n, side, band=0.5, tol_deg=5.0, src='cad'):
        Wl = walls(src)
        c = np.array([x0 + n * RES / 2, y0 + n * RES / 2])
        near = (np.abs(Wl['mid'] - c) <= n * RES / 2 + 60).all(1)
        S = Wl['seg'][near]
        self.pix = np.round(np.c_[(S[:, 0] - x0) / RES, (S[:, 1] - y0) / RES, (S[:, 2] - x0) / RES,
                                  (S[:, 3] - y0) / RES]).astype(np.int32)
        self.ang = Wl['nang'][near] if side else Wl['dir'][near]
        self.side, self.n, self.th = side, n, 2 * int(round(band / RES)) + 1
        self.tol = np.radians(tol_deg)
        self.cache = {}

    def get(self, a):
        """Raster for direction angle a (rad): line direction (side False) or outward normal (side True)."""
        per = 360 if self.side else 180
        b = int(np.round(np.degrees(a))) % per
        if b not in self.cache:
            ac_ = np.radians(b)
            if self.side:
                ok = np.abs(wrap(self.ang - ac_)) <= self.tol
            else:
                dd = (self.ang - ac_) % np.pi
                ok = np.minimum(dd, np.pi - dd) <= self.tol
            m = np.zeros((self.n, self.n), np.uint8)
            for s in self.pix[ok]:
                cv2.line(m, (int(s[0]), int(s[1])), (int(s[2]), int(s[3])), 1, self.th)
            self.cache[b] = m
        return self.cache[b]


def scene_of(seq):
    """(t0, t1, label) of the phase 0 60 s windows (only development and held-out runs have labels)."""
    lab = json.loads((Path(__file__).parent / 'scene_labels.json').read_text())
    if seq not in lab:
        return []
    f = ac.OUT / 'mosaic' / f'windows_{seq}.jsonl'
    ws = [json.loads(x) for x in open(f)]
    ws = [w for w in ws if w['win'] == 60]
    return [(w['t0'], w['t1'], lab[seq][w['idx']]) for w in ws if w['idx'] < len(lab[seq])]


# ---------------------------------------------------------------- dense wall cells (lamaria_dense hand-over, version 2)
DENSE = MAIN / 'data' / 'work' / 'demos' / 'lamaria_dense' / 'cells'


def cells(seq, res=RES):
    """Dense wall cells per piece (lamaria_dense/cells/<seq>.npz, no truth): list of (t_end, X (M, 2) in W). Filter (the
    hand-over's suggestion): >= 2 frames, >= 2 height bins of 0.5 m, highest point >= 3 m, lowest <= 10 m above the
    ground plane; then one point per res x res cell."""
    z = np.load(DENSE / f'{seq}.npz')
    m = (z['n_frames'] >= 2) & (z['n_hbins'] >= 2) & (z['h_max'] >= 3.0) & (z['h_min'] <= 10.0)
    out = []
    for i, te in enumerate(z['p_t_end']):
        k = m & (z['piece'] == i)
        X = np.c_[z['x'][k], z['y'][k]]
        if len(X):
            X = np.unique(np.round(X / res), axis=0) * res
        out.append((int(te), X))
    return out


class AllWalls:
    """Raster of all cadastral walls (any direction), band +-band m, on an n x n crop with lower-left corner (x0, y0)."""

    def __init__(self, x0, y0, n, band=0.5, src='cad'):
        Wl = walls(src)
        c = np.array([x0 + n * RES / 2, y0 + n * RES / 2])
        near = (np.abs(Wl['mid'] - c) <= n * RES / 2 + 60).all(1)
        S = Wl['seg'][near]
        pix = np.round(np.c_[(S[:, 0] - x0) / RES, (S[:, 1] - y0) / RES, (S[:, 2] - x0) / RES,
                             (S[:, 3] - y0) / RES]).astype(np.int32)
        m = np.zeros((n, n), np.uint8)
        th = 2 * int(round(band / RES)) + 1
        for q in pix:
            cv2.line(m, (int(q[0]), int(q[1])), (int(q[2]), int(q[3])), 1, th)
        self.r = m.astype(np.float32)
