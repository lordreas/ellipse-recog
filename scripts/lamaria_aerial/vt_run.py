"""Vote over time: one vote space over the correction of the odometry frame, filled by GNSS fixes, facade lines on
cadastral walls and free space of the LiDAR building raster as the walk goes on. Reads no truth.

  vt_run.py --seq S --tag T [--ev gfb] [--set key=value ...]   -> OUT/runs/<tag>/<seq>.csv (+ .json)

Vote space V[k, i, j] (log score): heading correction theta_k = k deg (map = R(theta) W, W = odometry frame) and the map
position of the walker at the current time on a grid of 0.5 m cells (+-HALF m around a centre that follows the peak).
Each step (DT = 1 s):
  1. motion: every slice k moves by R(theta_k) dW (odometry increment of the step; sub-cell rest kept per slice); at an
     odometry jump the theta axis turns by the frame change of the jump and the blur grows by JUMP_XY / JUMP_TH;
  2. drift: blur of exp(V) (Gaussian, x-y variance k_drift^2 * D0 per m walked; heading variance q_th^2 per m), applied
     when the accumulated variance passes a quarter cell;
  3. fade: V <- V * exp(-DT / tau) after V -= max(V) (old votes count less);
  4. votes: GNSS fixes of the step: - w_g * log(1 + d^2 / (2 sigma^2)), sigma = max(accuracy, floor), d = distance of the
     walker at the fix time; at the end of a piece of the walk (LP m): facade lines + w_f * S (S = line length within
     +-0.5 m of a cadastral wall with direction within 5 deg; side rule as an option) and free space - w_b * (path of the
     piece inside an eroded building mask, m);
  5. answer: the peak of V (3x3 weighted refinement), confidence = share of exp(V) within 2 m and 3 deg of the peak.
Slices whose maximum is more than ALIVE below the global maximum are not scored by map votes; they take the smallest
vote of the scored slices.
"""
from __future__ import annotations

import argparse
import json
import time

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, gaussian_filter1d

import vt_common as V

# Frozen version 1 (chosen on sequence_2_11 and R_11_5cp, sweeps s1-s3) and version 2 = version 1 + dense wall cells
# (w_c, band_c; sweeps s4-s5 on the same runs); docs/lamaria_votetime.md
P0 = dict(half=40.0, cell=0.5, nth=360, alive=30.0, floor=80.0,
          w_g=0.3, g_floor=4.0, tau=120.0, k_drift=0.015, D0=100.0, q_th=0.1, jump_xy=0.5, jump_th=1.0,
          lp=25.0, w_f=1.0, side=0, step_f=0.25, band=1.0, tol_f=5.0, w_b=1.0, mask='lidar', erode=1.0, center_f=0, recentre_g=25.0,
          w_c=0.3, band_c=0.5, walls='cad')


def shift2d(A, di, dj, fill):
    """A shifted by (di, dj) cells (content moves to higher index for positive), new cells = fill."""
    if di == 0 and dj == 0:
        return A
    out = np.full_like(A, fill)
    n0, n1 = A.shape
    si0, si1 = max(0, -di), min(n0, n0 - di)
    sj0, sj1 = max(0, -dj), min(n1, n1 - dj)
    if si1 > si0 and sj1 > sj0:
        out[si0 + di:si1 + di, sj0 + dj:sj1 + dj] = A[si0:si1, sj0:sj1]
    return out


class Filter:
    def __init__(self, prm, ev):
        self.p, self.ev = prm, ev
        self.n2 = int(round(prm['half'] / prm['cell']))
        self.n = 2 * self.n2 + 1
        self.th = np.radians(np.arange(prm['nth']) * 360.0 / prm['nth'])
        self.cs, self.sn = np.cos(self.th), np.sin(self.th)
        self.Vs = None
        self.res = np.zeros((prm['nth'], 2))
        self.var_xy = 0.0
        self.var_th = 0.0
        self.rth = 0.0
        self.off = (np.arange(self.n) - self.n2) * prm['cell']
        self.bm = {'lidar': V.mask_lidar, 'cad': V.mask_cad}[prm['mask']]() if 'b' in ev else None

    # ------------------------------------------------------------ state
    def init(self, xy):
        c = self.p['cell']
        self.c = np.round(np.asarray(xy) / c) * c
        self.Vs = np.zeros((self.p['nth'], self.n, self.n), np.float32)

    def lo(self):
        return float(self.Vs.max() - self.p['floor'])

    def alive(self):
        m = self.Vs.reshape(len(self.th), -1).max(1)
        return np.flatnonzero(m >= m.max() - self.p['alive'])

    # ------------------------------------------------------------ prediction
    def predict(self, dW, dyaw, jump, dist):
        p, c = self.p, self.p['cell']
        lo = self.lo()
        if dyaw != 0.0:
            self.rth += np.degrees(dyaw) * p['nth'] / 360.0
            r = int(np.round(self.rth))
            if r:
                self.Vs = np.roll(self.Vs, -r, axis=0)     # theta_new = theta_old - dyaw
                self.res = np.roll(self.res, -r, axis=0)
                self.rth -= r
        mv = np.c_[self.cs * dW[0] - self.sn * dW[1], self.sn * dW[0] + self.cs * dW[1]] / c + self.res
        ints = np.round(mv).astype(int)
        self.res = mv - ints
        for k in range(len(self.th)):
            if ints[k, 0] or ints[k, 1]:
                self.Vs[k] = shift2d(self.Vs[k], ints[k, 1], ints[k, 0], lo)
        self.var_xy += p['k_drift'] ** 2 * p['D0'] * dist + (p['jump_xy'] ** 2 if jump else 0.0)
        self.var_th += p['q_th'] ** 2 * dist + (p['jump_th'] ** 2 if jump else 0.0)
        bx = self.var_xy >= (0.5 * c) ** 2
        bt = self.var_th >= (0.5 * 360.0 / p['nth']) ** 2
        if bx or bt:
            m = self.Vs.max()
            E = np.exp(self.Vs - m)
            if bx:
                E = gaussian_filter(E, (0, np.sqrt(self.var_xy) / c, np.sqrt(self.var_xy) / c), mode='constant',
                                    truncate=3.0)
                self.var_xy = 0.0
            if bt:
                E = gaussian_filter1d(E, np.sqrt(self.var_th) / (360.0 / p['nth']), axis=0, mode='wrap',
                                      truncate=3.0)
                self.var_th = 0.0
            self.Vs = (np.log(np.maximum(E, 1e-30)) + m).astype(np.float32)
        f = np.exp(-V.DT / p['tau'])
        self.Vs -= self.Vs.max()
        self.Vs *= f
        np.maximum(self.Vs, -p['floor'], out=self.Vs)

    def recentre(self, peak_xy, thr=5.0):
        c = self.p['cell']
        d = np.round((np.asarray(peak_xy) - self.c) / c).astype(int)
        if np.abs(d).max() * c <= thr:
            return
        lo = self.lo()
        for k in range(len(self.th)):
            self.Vs[k] = shift2d(self.Vs[k], -d[1], -d[0], lo)
        self.c = self.c + d * c

    # ------------------------------------------------------------ votes
    def vote_gnss(self, fix, acc, rel):
        """fix (2,) G; rel (2,) = pW(now) - pW(t_fix) in W."""
        p = self.p
        cx = fix[0] + self.cs * rel[0] - self.sn * rel[1] - self.c[0]
        cy = fix[1] + self.sn * rel[0] + self.cs * rel[1] - self.c[1]
        sig = max(acc, p['g_floor'])
        d2 = (self.off[None, None, :] - cx[:, None, None]) ** 2 + (self.off[None, :, None] - cy[:, None, None]) ** 2
        self.Vs -= (p['w_g'] * np.log1p(d2 / (2 * sig * sig))).astype(np.float32)

    def vote_piece(self, pc, pW_now):
        p, c = self.p, self.p['cell']
        ks = self.alive()
        out = np.zeros((len(ks), self.n, self.n), np.float32)
        segs = pc['segs']
        use_f = 'f' in self.ev and len(segs)
        use_b = 'b' in self.ev and len(pc['walk'])
        if not (use_f or use_b):
            return
        pts = [pc['walk'] - pW_now] if use_b else []
        if use_f:
            Ls = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
            fpts, fw = [], []
            for s, l_ in zip(segs, Ls):
                m = int(np.floor(l_ / p['step_f'])) + 1
                tt = (np.arange(m) + 0.5) * (l_ / m)
                fpts.append(s[:2] + tt[:, None] * (s[2:] - s[:2]) / l_ - pW_now)
                fw.append(l_ / m)
            pts += fpts
            phi = np.arctan2(segs[:, 3] - segs[:, 1], segs[:, 2] - segs[:, 0])
            sig = np.arctan2(pc['side'][:, 1], pc['side'][:, 0])
        rmax = max(np.hypot(*q.T).max() for q in pts)
        hb = self.n2 * c + rmax + 1.0
        x0 = np.floor((self.c[0] - hb) / V.RES) * V.RES
        y0 = np.floor((self.c[1] - hb) / V.RES) * V.RES
        nr = int(np.ceil(2 * hb / V.RES)) + 2
        st = int(round(c / V.RES))
        span = st * (self.n - 1) + 1
        bx = (self.c[0] - x0 - self.n2 * c) / V.RES
        by = (self.c[1] - y0 - self.n2 * c) / V.RES
        if use_b:
            B = V.crop_mask(self.bm, x0, y0, nr).astype(np.uint8)
            e = int(round(p['erode'] / V.RES))
            if e > 0:
                B = cv2.erode(B, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1, 2 * e + 1)))
            Bf = B.astype(np.float32)
        if use_f:
            WR = V.WallRasters(x0, y0, nr, bool(p['side']), p['band'], p['tol_f'], p['walls'])
        for a, k in enumerate(ks):
            Rk = np.array([[self.cs[k], -self.sn[k]], [self.sn[k], self.cs[k]]])
            acc = out[a]
            if use_b:
                r = pts[0] @ Rk.T
                oy = np.round(by + r[:, 1] / V.RES).astype(int)
                ox = np.round(bx + r[:, 0] / V.RES).astype(int)
                pen = np.zeros((self.n, self.n), np.float32)
                for u, v in zip(oy, ox):
                    pen += Bf[u:u + span:st, v:v + span:st]
                acc -= p['w_b'] * 0.5 * pen
            if use_f:
                fs = np.zeros((self.n, self.n), np.float32)
                for g in range(len(segs)):
                    ang = (sig[g] if p['side'] else phi[g]) + self.th[k]
                    Rg = WR.get(ang)
                    r = pts[(1 if use_b else 0) + g] @ Rk.T
                    oy = np.round(by + r[:, 1] / V.RES).astype(int)
                    ox = np.round(bx + r[:, 0] / V.RES).astype(int)
                    tmp = np.zeros((self.n, self.n), np.float32)
                    for u, v in zip(oy, ox):
                        tmp += Rg[u:u + span:st, v:v + span:st]
                    fs += tmp * fw[g]
                if p['center_f']:
                    fs -= fs.mean()
                acc += p['w_f'] * fs
        self.Vs[ks] += out
        if len(ks) < len(self.th):
            dead = np.setdiff1d(np.arange(len(self.th)), ks)
            self.Vs[dead] += out.min()

    def vote_cells(self, X, pW_now):
        """Version 2: dense wall cells (W) vote for the corrections that put them on a cadastral wall (any direction):
        + w_c * RES * (cells within +-band_c of a wall). Correlation per alive slice by cv2.matchTemplate."""
        p, c = self.p, self.p['cell']
        if not len(X):
            return
        ks = self.alive()
        rW = X - pW_now
        rmax = np.hypot(*rW.T).max()
        hb = self.n2 * c + rmax + 1.0
        x0 = np.floor((self.c[0] - hb) / V.RES) * V.RES
        y0 = np.floor((self.c[1] - hb) / V.RES) * V.RES
        nr = int(np.ceil(2 * hb / V.RES)) + 2
        st = int(round(c / V.RES))
        span = st * (self.n - 1) + 1
        bx = (self.c[0] - x0 - self.n2 * c) / V.RES
        by = (self.c[1] - y0 - self.n2 * c) / V.RES
        Wr = V.AllWalls(x0, y0, nr, p['band_c'], p['walls']).r
        out = np.zeros((len(ks), self.n, self.n), np.float32)
        for a, k in enumerate(ks):
            r = rW @ np.array([[self.cs[k], -self.sn[k]], [self.sn[k], self.cs[k]]]).T
            u = np.round(r[:, 1] / V.RES).astype(int)
            v = np.round(r[:, 0] / V.RES).astype(int)
            u0, v0 = u.min(), v.min()
            T = np.zeros((u.max() - u0 + 1, v.max() - v0 + 1), np.float32)
            np.add.at(T, (u - u0, v - v0), 1.0)
            Rm = cv2.matchTemplate(Wr, T, cv2.TM_CCORR)
            iy = int(round(by)) + u0
            ix = int(round(bx)) + v0
            out[a] = Rm[iy:iy + span:st, ix:ix + span:st]
        out *= p['w_c'] * V.RES
        self.Vs[ks] += out
        if len(ks) < len(self.th):
            dead = np.setdiff1d(np.arange(len(self.th)), ks)
            self.Vs[dead] += out.min()

    # ------------------------------------------------------------ answer
    def answer(self):
        p, c = self.p, self.p['cell']
        k, i, j = np.unravel_index(int(np.argmax(self.Vs)), self.Vs.shape)
        m = self.Vs[k, i, j]
        i0, i1, j0, j1 = max(i - 1, 0), min(i + 2, self.n), max(j - 1, 0), min(j + 2, self.n)
        w = np.exp(self.Vs[k, i0:i1, j0:j1] - m)
        ii, jj = np.mgrid[i0:i1, j0:j1]
        fi, fj = (w * ii).sum() / w.sum(), (w * jj).sum() / w.sum()
        xy = self.c + np.array([(fj - self.n2) * c, (fi - self.n2) * c])
        E = np.exp(self.Vs - m)
        r = int(np.ceil(2.0 / c))
        dk = int(np.ceil(3.0 * p['nth'] / 360.0))
        kk = np.arange(k - dk, k + dk + 1) % p['nth']
        yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
        disk = (yy ** 2 + xx ** 2) * c * c <= 4.0
        sub = E[np.ix_(kk, np.arange(max(i - r, 0), min(i + r + 1, self.n)),
                       np.arange(max(j - r, 0), min(j + r + 1, self.n)))]
        dm = disk[max(r - i, 0):max(r - i, 0) + sub.shape[1], max(r - j, 0):max(r - j, 0) + sub.shape[2]]
        conf = float((sub * dm[None]).sum() / E.sum())
        return xy, float(self.th[k]), conf


def run(seq, prm, ev):
    o = V.Odo(seq)
    S = V.steps(o)
    ts, pW, dW, dyaw, jump = S['ts'], S['pW'], S['dW'], S['dyaw'], S['jump']
    tf, Pf, af = V.fixes(seq)
    pcs = {pc['k1']: pc for pc in V.pieces(seq, prm['lp'], o)} if ('f' in ev or 'b' in ev) else {}
    pWf = o.p_at(tf)
    cel = {}
    if 'c' in ev:
        for te, X in V.cells(seq):
            k = int(np.searchsorted(ts, te))
            if k < len(ts):
                cel.setdefault(k, []).append(X)
    F = Filter(prm, ev)
    rows = []
    t_start = time.time()
    tvote = 0.0
    for k, t in enumerate(ts):
        tprev = ts[k - 1] if k else ts[0] - int(V.DT * 1e9)
        fi = np.flatnonzero((tf > tprev) & (tf <= t))
        if F.Vs is None:
            if not len(fi):
                rows.append((t, np.nan, np.nan, np.nan, np.nan))
                continue
            F.init(Pf[fi[-1]])
        else:
            F.predict(dW[k], dyaw[k], bool(jump[k]), float(np.hypot(*dW[k])))
        for f in fi:
            F.recentre(Pf[f], thr=prm['recentre_g'])         # keep the newest fix inside the grid
            F.vote_gnss(Pf[f], af[f], pW[k] - pWf[f])
        if k in pcs:
            t0 = time.time()
            F.vote_piece(pcs[k], pW[k])
            tvote += time.time() - t0
        if k in cel:
            t0 = time.time()
            for X in cel[k]:
                F.vote_cells(X, pW[k])
            tvote += time.time() - t0
        xy, th, conf = F.answer()
        F.recentre(xy)
        rows.append((t, xy[0], xy[1], th, conf))
    wall = time.time() - t_start
    df = pd.DataFrame(rows, columns=['t_ns', 'x', 'y', 'th', 'conf'])
    info = dict(seq=seq, ev=ev, prm=prm, wall_s=wall, piece_s=tvote, walk_s=float((ts[-1] - ts[0]) * 1e-9),
                n_pieces=len(pcs), n_lines=int(sum(len(p['segs']) for p in pcs.values())), n_fix=int(len(tf)),
                n_jump=int(jump.sum()))
    return df, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', nargs='+', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--ev', default='gfb')
    ap.add_argument('--set', nargs='*', default=[])
    a = ap.parse_args()
    prm = dict(P0)
    for kv in a.set:
        k, v = kv.split('=')
        prm[k] = type(P0[k])(float(v)) if not isinstance(P0[k], str) else v
    od = V.OUT / 'runs' / a.tag
    od.mkdir(parents=True, exist_ok=True)
    for s in a.seq:
        df, info = run(s, prm, a.ev)
        df.to_csv(od / f'{s}.csv', index=False, float_format='%.4f')
        (od / f'{s}.json').write_text(json.dumps(info, indent=1))
        print(s, a.tag, a.ev, 'wall %.0f s for %.0f s walk' % (info['wall_s'], info['walk_s']), flush=True)


if __name__ == '__main__':
    main()
