"""Step 2: ground-plane mosaics (inverse perspective mapping) of the Aria grey cameras for windows of a walk.

  mosaic.py [--seqs ...] [--win 30 60] [--hz 5] [--rmax 10]

For each window (non-overlapping, length --win seconds) and each pose source:
  gt : truth poses, densified with the OKVIS relative motion between the truth samples (4-5 Hz): T_GS(t) = C(t) T_WS(t),
       C = truth correction at the truth samples, interpolated (upper bound; isolates the change of view);
  gts: as gt, but the OKVIS device height divided by the OKVIS / truth path ratio of the window (truth-scaled plane;
       diagnosis of the OKVIS scale error);
  vio: OKVIS2-X causal poses aligned to the truth at the window centre only: T_GS(t) = C(tc) T_WS(t) (local drift and
       the OKVIS scale error stay).
Ground plane: robust plane fit to the OKVIS landmarks 0.8-2.5 m below the device within 6 m of the walk (no truth).
  vio: that plane, moved with C(tc); gt: its normal (moved with C(tc)) at the median OKVIS device height below the
  truth device positions. Images (pinhole, cam0 and cam1, every 20/hz-th frame) are normalised to a median grey of 100
  and warped onto the plane at 0.1 m per pixel (LV95 grid, the pixel grid of the orthophoto); kept: ground points 1 m
  to rmax from the camera; blend: the nearest view per pixel ('best') and a 1/range^2 weighted mean ('mean').
Writes OUT/mosaic/<seq>/w<win>/<idx>_<src>.npz (best, mean as uint8, valid, origin) and OUT/mosaic/windows_<seq>.jsonl.
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
import pandas as pd

import a0common as ac
import common as lc

GSD = 0.1


def okvis_traj(seq):
    c = pd.read_csv(lc.WORK / seq / lc.state_of(seq) / 'raw' / 'causal_trajectory.csv')
    sid = c['state_id'].to_numpy()
    drops = np.flatnonzero(np.diff(sid) < 0)
    if len(drops):
        c = c.iloc[drops[-1] + 1:]
    c = c.drop_duplicates('state_id', keep='first').sort_values('t_ns').reset_index(drop=True)
    return c['t_ns'].to_numpy(np.int64), lc.T_of(c[['px', 'py', 'pz']].to_numpy(float), c[['qx', 'qy', 'qz', 'qw']].to_numpy(float))


class Seq:
    def __init__(self, seq):
        self.seq = seq
        self.t_w, self.T_WS = okvis_traj(seq)
        tg, T_GS, _ = ac.truth_imu(seq)
        ok = (tg >= self.t_w[0]) & (tg <= self.t_w[-1])
        self.t_g, T_GS = tg[ok], T_GS[ok]
        T_WS_g, _ = lc.interp_poses(self.t_w, self.T_WS, self.t_g)
        self.C = T_GS @ lc.inv(T_WS_g)                       # truth correction G <- W at the truth samples
        g = json.loads((ac.OUT / 'georef.json').read_text())[seq]
        self.t_lv = np.array(g['t'])                          # G -> LV95 (translation only, see georef.py)
        self.cps = [(np.array(c['X']), c['lv95']) for c in g['cps']]
        cal = lc.calibration(seq)
        self.K = {c: np.array([[cal[c]['params'][0], 0, cal[c]['params'][2]], [0, cal[c]['params'][1], cal[c]['params'][3]],
                               [0, 0, 1]]) for c in ('cam0', 'cam1')}
        self.size = {c: (cal[c]['resolution']['width'], cal[c]['resolution']['height']) for c in ('cam0', 'cam1')}
        self.T_SC = {c: lc.T_S_C(seq, c) for c in ('cam0', 'cam1')}
        root = ac.DATA / seq / 'asl_folder' / seq / 'aria'
        self.img_dir = {c: root / c / 'data' for c in ('cam0', 'cam1')}
        fr = pd.read_csv(root / 'cam0' / 'data.csv', header=None, comment='#', names=['t', 'f'])
        self.frames = fr['t'].to_numpy(np.int64)
        prep = lc.LAM / 'prep' / seq / lc.state_of(seq)
        self.kf = np.load(prep / 'keyframes.npz')
        self.snaps = np.load(prep / 'snaps.npz')

    def corr(self, t):
        return lc.interp_poses(self.t_g, self.C, np.atleast_1d(t))[0]

    def T_WS_at(self, t):
        return lc.interp_poses(self.t_w, self.T_WS, np.atleast_1d(t))[0]

    def landmarks(self, t0, t1):
        """Landmarks (W) of the snapshots of the selected keyframes in [t0, t1]: latest record per landmark."""
        tk = self.kf['t_ns'][self.snaps['kf']]
        ks = np.flatnonzero((tk >= t0) & (tk <= t1))
        if not len(ks):
            return np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros(0, int), np.zeros(0, np.int64)
        p = self.snaps['ptr']
        rows = np.concatenate([np.arange(p[k], p[k + 1]) for k in ks])
        lm = self.snaps['lm'][rows]
        _, last = np.unique(lm[::-1], return_index=True)
        rows = rows[::-1][last]
        return (self.snaps['x'][rows], self.snaps['lm'][rows], self.snaps['n_kf'][rows],
                self.snaps['last_obs_t'][rows])


def fit_plane(P, rng, iters=300, tol=0.08):
    """RANSAC plane n.x = d with a near-vertical normal (< 20 deg); least squares on the inliers. None if too few."""
    if len(P) < 20:
        return None
    best, bi = None, 0
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n = n / np.linalg.norm(n)
        if n[2] < 0:
            n = -n
        if n[2] < np.cos(np.radians(20)):
            continue
        inl = np.abs(P @ n - n @ s[0]) < tol
        if inl.sum() > bi:
            bi, best = inl.sum(), inl
    if best is None or bi < 15:
        return None
    Q = P[best]
    c = Q.mean(0)
    n = np.linalg.svd(Q - c)[2][-1]
    n = n if n[2] > 0 else -n
    d = n @ c
    r = Q @ n - d
    return dict(n=n, d=float(d), n_inl=int(bi), n_cand=int(len(P)), rms=float(np.sqrt(np.mean(r ** 2))))


def build(S: Seq, t0, t1, src, plane_G, rmax, hz):
    """Mosaic of the window for pose source src with the plane (n, d) in G. Returns dict or None."""
    fr = S.frames[(S.frames >= t0) & (S.frames <= t1)]
    fr = fr[::max(1, int(round(20 / hz)))]
    tc = (t0 + t1) // 2
    T_WS = S.T_WS_at(fr)
    C = S.corr(fr) if src in ('gt', 'gts') else np.repeat(S.corr(tc), len(fr), 0)
    T_GS = C @ T_WS
    n, d = plane_G
    pos = T_GS[:, :3, 3] + S.t_lv
    m = rmax + 1.0
    E0 = np.floor((pos[:, 0].min() - m) / GSD) * GSD
    N1 = np.ceil((pos[:, 1].max() + m) / GSD) * GSD
    W = int(np.ceil((pos[:, 0].max() + m - E0) / GSD))
    H = int(np.ceil((N1 - (pos[:, 1].min() - m)) / GSD))
    best = np.zeros((H, W), np.float32)
    bw = np.zeros((H, W), np.float32)
    brng = np.zeros((H, W), np.float32)
    acc = np.zeros((H, W), np.float32)
    accw = np.zeros((H, W), np.float32)
    rp = int(np.ceil(rmax / GSD)) + 1
    for i, t in enumerate(fr):
        for cam in ('cam0', 'cam1'):
            T_GC = T_GS[i] @ S.T_SC[cam]
            cpos = T_GC[:3, 3] + S.t_lv
            cc, rr = int((cpos[0] - E0) / GSD), int((N1 - cpos[1]) / GSD)
            c0, c1, r0, r1 = max(cc - rp, 0), min(cc + rp, W), max(rr - rp, 0), min(rr + rp, H)
            if c0 >= c1 or r0 >= r1:
                continue
            cg, rg = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
            x = E0 + GSD * (cg + 0.5) - S.t_lv[0]
            y = N1 - GSD * (rg + 0.5) - S.t_lv[1]
            z = (d - n[0] * x - n[1] * y) / n[2]
            X = np.stack([x, y, z], -1)
            R_CG = T_GC[:3, :3].T
            Xc = (X - T_GC[:3, 3]) @ R_CG.T
            rng_h = np.hypot(x - T_GC[0, 3], y - T_GC[1, 3])
            K = S.K[cam]
            zc = np.maximum(Xc[..., 2], 1e-6)
            u = (K[0, 0] * Xc[..., 0] / zc + K[0, 2]).astype(np.float32)
            v = (K[1, 1] * Xc[..., 1] / zc + K[1, 2]).astype(np.float32)
            w_, h_ = S.size[cam]
            ok = (Xc[..., 2] > 0.3) & (rng_h > 1.0) & (rng_h < rmax) & (u >= 1) & (u < w_ - 2) & (v >= 1) & (v < h_ - 2)
            if ok.sum() < 50:
                continue
            img = cv2.imread(str(S.img_dir[cam] / f'{t}.png'), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            val = cv2.remap(img, u, v, cv2.INTER_LINEAR).astype(np.float32)
            med = np.median(val[ok])
            if med < 3:
                continue
            val = np.clip(val * (100.0 / med), 0, 255)
            wgt = np.where(ok, 1.0 / (rng_h ** 2 + 1.0), 0).astype(np.float32)
            sl = (slice(r0, r1), slice(c0, c1))
            upd = wgt > bw[sl]
            best[sl] = np.where(upd, val, best[sl])
            bw[sl] = np.where(upd, wgt, bw[sl])
            brng[sl] = np.where(upd, rng_h, brng[sl])
            acc[sl] += wgt * val
            accw[sl] += wgt
    valid = bw > 0
    if valid.sum() * GSD * GSD < 50:
        return None
    mean = np.where(valid, acc / np.maximum(accw, 1e-9), 0)
    return dict(best=best.astype(np.uint8), mean=mean.astype(np.uint8), valid=valid,
                rng=np.clip(np.round(brng * 10), 0, 255).astype(np.uint8), E0=float(E0), N1=float(N1),
                pos=pos[:, :2], n_img=int(len(fr)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seqs', nargs='*', default=ac.SEQS)
    ap.add_argument('--win', nargs='*', type=int, default=[30, 60])
    ap.add_argument('--hz', type=float, default=5.0)
    ap.add_argument('--rmax', type=float, default=10.0)
    ap.add_argument('--fresh', action='store_true')
    ap.add_argument('--srcs', nargs='*', default=['gt', 'vio', 'gts'])
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    out = ac.OUT / 'mosaic'
    out.mkdir(parents=True, exist_ok=True)
    for seq in a.seqs:
        S = Seq(seq)
        log = open(out / f'windows{a.tag}_{seq}.jsonl', 'w' if a.fresh else 'a')
        rng = np.random.default_rng(0)
        tA, tB = max(S.t_g[0], S.t_w[0]), min(S.t_g[-1], S.t_w[-1])
        for win in a.win:
            od = out / seq / f'w{win}'
            od.mkdir(parents=True, exist_ok=True)
            nwin = int((tB - tA) // int(win * 1e9))
            for k in range(nwin):
                t0 = tA + k * int(win * 1e9)
                t1 = t0 + int(win * 1e9)
                tc = (t0 + t1) // 2
                # ground plane from OKVIS landmarks below the device (W), no truth
                Xw, lm, nkf, tobs = S.landmarks(t0, t1)
                fr = S.frames[(S.frames >= t0) & (S.frames <= t1)][::4]
                pw = S.T_WS_at(fr)[:, :3, 3]
                rec = dict(seq=seq, win=win, idx=k, t0=int(t0), t1=int(t1), n_lm=int(len(Xw)))
                plane = None
                if len(Xw):
                    from scipy.spatial import cKDTree
                    dh, j = cKDTree(pw[:, :2]).query(Xw[:, :2])
                    below = pw[j, 2] - Xw[:, 2]
                    cand = (dh < 6) & (below > 0.8) & (below < 2.5)
                    plane = fit_plane(Xw[cand], rng)
                if plane is None:
                    rec['skip'] = 'no plane'
                    log.write(json.dumps(rec) + '\n')
                    continue
                nW, dW = plane['n'], plane['d']
                h_okvis = float(np.median(pw @ nW - dW))
                Cc = S.corr(tc)[0]
                nG = Cc[:3, :3] @ nW
                dG_vio = float(dW + nG @ Cc[:3, 3])
                # gt: same normal at the median OKVIS device height below the truth device positions
                pg = (S.corr(fr) @ S.T_WS_at(fr))[:, :3, 3]
                dG_gt = float(np.median(pg @ nG) - h_okvis)
                # gts (truth-scaled, diagnosis): the OKVIS height divided by the OKVIS / truth path ratio of the window
                s_win = float(np.sum(np.linalg.norm(np.diff(pw, axis=0), axis=1)) /
                              max(np.sum(np.linalg.norm(np.diff(pg, axis=0), axis=1)), 1e-6))
                dG_gts = float(np.median(pg @ nG) - h_okvis / s_win)
                # truth comparison: device height above the surveyed control points passed within 2 m
                h_truth = []
                for Xcp, lv in S.cps:
                    if lv[2] is None:
                        continue
                    dd = np.hypot(pg[:, 0] - Xcp[0], pg[:, 1] - Xcp[1])
                    if dd.min() < 2.0:
                        h_truth.append(float(pg[dd.argmin(), 2] - (lv[2] - S.t_lv[2])))
                cp_res = [float(Xcp @ nG - dG_gt) for Xcp, lv in S.cps
                          if np.min(np.hypot(pg[:, 0] - Xcp[0], pg[:, 1] - Xcp[1])) < 8]
                rec.update(plane_rms=plane['rms'], plane_inl=plane['n_inl'], plane_cand=plane['n_cand'],
                           tilt_deg=float(np.degrees(np.arccos(min(1, nW[2])))), h_okvis=h_okvis,
                           h_truth_cp=h_truth, cp_plane_res=cp_res, s_win=s_win, path_m=float(np.sum(np.linalg.norm(np.diff(pg[:, :2], axis=0), axis=1))))
                # ground landmarks (second query type): plane inliers within the mosaic range of the walk
                dpl = Xw @ nW - dW
                gnd = (np.abs(dpl) < 0.15) & (cKDTree(pw[:, :2]).query(Xw[:, :2])[0] < a.rmax)
                for src, dG in (('gt', dG_gt), ('vio', dG_vio), ('gts', dG_gts)):
                    if src not in a.srcs:
                        continue
                    M = build(S, t0, t1, src, (nG, dG), a.rmax, a.hz)
                    if M is None:
                        rec[f'skip_{src}'] = 'empty'
                        continue
                    if src in ('gt', 'gts'):
                        Cl = S.corr(tobs[gnd])
                    else:
                        Cl = np.repeat(Cc[None], int(gnd.sum()), 0)
                    lmG = np.einsum('nij,nj->ni', Cl[:, :3, :3], Xw[gnd]) + Cl[:, :3, 3] + S.t_lv
                    np.savez_compressed(od / f'{k:03d}_{src}.npz', best=M['best'], mean=M['mean'], valid=M['valid'], rng=M['rng'],
                                        E0=M['E0'], N1=M['N1'], pos=M['pos'], lm=lmG[:, :2], lm_nkf=nkf[gnd])
                    rec[f'area_m2_{src}'] = float(M['valid'].sum() * GSD * GSD)
                    rec['n_img'] = M['n_img']
                rec['n_lm_ground'] = int(gnd.sum())
                log.write(json.dumps(rec) + '\n')
                log.flush()
                print(seq, win, k, f"h_okvis {h_okvis:.2f} h_truth {np.round(h_truth, 2)} rms {plane['rms']:.3f} "
                      f"area {rec.get('area_m2_gt', 0):.0f} m2 lm {int(gnd.sum())}", flush=True)


if __name__ == '__main__':
    main()
