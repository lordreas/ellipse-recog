"""Phase 0d shared code: windows, query frames, poses, ground plane and OKVIS landmarks per frame.

Windows: the 60 s windows of phase 0 (ac.OUT/mosaic/windows_<seq>.jsonl, no skip). Query frames: every STEP-th frame
of the window (20 Hz -> 0.5 Hz with STEP 40), cam0 and cam1 (pinhole, 758 x 572 / 757 x 569).
Pose sources: gt = truth densified with OKVIS motion (mosaic.py), vio = OKVIS aligned to the truth at the window
centre only. Ground plane: phase 0 rule (OKVIS landmarks 0.8-2.5 m below the device within 6 m of the walk; RANSAC
seeded per window), gt: OKVIS normal at the OKVIS device height below the truth positions, vio: the OKVIS plane.
"""
from __future__ import annotations

import json

import numpy as np
from scipy.spatial import cKDTree

import a0common as ac
import common as lc
import mosaic as mo

OUT = ac.MAIN / 'data' / 'work' / 'demos' / 'lamaria_aerial0d'
CACHE = OUT / 'cache'
STEP = 40
CAMS = ('cam0', 'cam1')


def windows(seqs=None):
    seqs = seqs or ac.SEQS
    return [w for s in seqs for w in (json.loads(x) for x in open(ac.OUT / 'mosaic' / f'windows_{s}.jsonl'))
            if w['win'] == 60 and 'skip' not in w]


def frame_key(seq, cam, t):
    return f'{seq}__{cam}__{t}'


def window_frames(S, w, step=STEP):
    fr = S.frames[(S.frames >= w['t0']) & (S.frames <= w['t1'])]
    return fr[step // 2::step]


class Seq(mo.Seq):
    def T_GC(self, t, cam, src, tc):
        """Camera poses (N, 4, 4) in G at the times t for pose source src (gt / vio)."""
        t = np.atleast_1d(t)
        T_WS = self.T_WS_at(t)
        C = self.corr(t) if src == 'gt' else np.repeat(self.corr(tc), len(t), 0)
        return C @ T_WS @ self.T_SC[cam]

    def T_WC(self, t, cam):
        return self.T_WS_at(np.atleast_1d(t)) @ self.T_SC[cam]

    def plane(self, w):
        """Ground plane in G: dict(n, d_gt, d_vio, nW, dW, h) or None."""
        t0, t1 = w['t0'], w['t1']
        tc = (t0 + t1) // 2
        Xw, *_ = self.landmarks(t0, t1)
        fr = self.frames[(self.frames >= t0) & (self.frames <= t1)][::4]
        pw = self.T_WS_at(fr)[:, :3, 3]
        if not len(Xw):
            return None
        dh, j = cKDTree(pw[:, :2]).query(Xw[:, :2])
        below = pw[j, 2] - Xw[:, 2]
        cand = (dh < 6) & (below > 0.8) & (below < 2.5)
        pl = mo.fit_plane(Xw[cand], np.random.default_rng(w['idx']))
        if pl is None:
            return None
        nW, dW = pl['n'], pl['d']
        h = float(np.median(pw @ nW - dW))
        Cc = self.corr(tc)[0]
        nG = Cc[:3, :3] @ nW
        d_vio = float(dW + nG @ Cc[:3, 3])
        pg = (self.corr(fr) @ self.T_WS_at(fr))[:, :3, 3]
        d_gt = float(np.median(pg @ nG) - h)
        return dict(n=nG, d_gt=d_gt, d_vio=d_vio, nW=nW, dW=dW, h=h)

    def kf_landmarks(self, t):
        """Landmarks (W) of the snapshot of the keyframe nearest to t: x (N, 3), n_kf, lm id."""
        tk = self.kf['t_ns'][self.snaps['kf']]
        k = int(np.argmin(np.abs(tk - t)))
        p = self.snaps['ptr']
        sl = slice(p[k], p[k + 1])
        return self.snaps['x'][sl], self.snaps['n_kf'][sl], self.snaps['lm'][sl]

    def project_landmarks(self, t, cam, min_kf=3, zmin=0.5, zmax=40.0):
        """OKVIS landmarks of the nearest keyframe snapshot in the camera at t: uv (N, 2), z (N,), X_W (N, 3)."""
        X, nkf, lm = self.kf_landmarks(t)
        X = X[nkf >= min_kf]
        T = self.T_WC(t, cam)[0]
        Xc = (X - T[:3, 3]) @ T[:3, :3]
        K = self.K[cam]
        z = Xc[:, 2]
        ok = (z > zmin) & (z < zmax)
        u = K[0, 0] * Xc[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
        v = K[1, 1] * Xc[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
        w_, h_ = self.size[cam]
        ok &= (u >= 0) & (u < w_ - 1) & (v >= 0) & (v < h_ - 1)
        return np.c_[u, v][ok], z[ok], X[ok]


def depth_scale(D, uv, z, min_n=10):
    """Per-image scale s with z ~ s * D(uv): median ratio, then the median over ratios within 25% of it.
    Returns (s, n_inliers) or (nan, n)."""
    if len(uv) < min_n:
        return np.nan, len(uv)
    d = D[np.round(uv[:, 1]).astype(int), np.round(uv[:, 0]).astype(int)]
    ok = np.isfinite(d) & (d > 0.1)
    if ok.sum() < min_n:
        return np.nan, int(ok.sum())
    r = z[ok] / d[ok]
    s = np.median(r)
    inl = np.abs(r / s - 1) < 0.25
    if inl.sum() >= min_n:
        s = np.median(r[inl])
    return float(s), int(inl.sum())


def load_depth(seq, cam, t, size):
    """DA3 metric depth of a frame, resized to the image size (w, h); None if missing."""
    import cv2
    k = frame_key(seq, cam, t)
    p = CACHE / 'depth' / k[:2] / f'{k}.npz'
    if not p.exists():
        return None
    d = np.load(p)['depth'].astype(np.float32)
    return cv2.resize(d, size, interpolation=cv2.INTER_LINEAR)
