"""Agreement between frames: a depth point of reference frame k is kept when the depth maps of at least NAGREE other
reference frames of the same camera (within +-NB grid steps, about +-1.4 s) see the same surface: the point moved into
frame j (final-BA keyframe poses) projects to a pixel whose depth in frame j is within REL * z + ABS of the point's
depth in j. Frames j with no depth at that pixel do not vote. No truth.

  consist.py --seq <seq>   -> OUT/depth/<seq>/<cam>_<i>.keep.npz (keep mask, n_agree, n_vote per point)
"""
from __future__ import annotations

import argparse
import json

import numpy as np

import dcommon as D
import depth_run as dr

PAR = json.loads((D.HERE / 'params_dense.json').read_text()).get('consist', {})
NB = PAR.get('NB', 3)
NAGREE = PAR.get('NAGREE', 2)
REL = PAR.get('REL', 0.05)
ABS = PAR.get('ABS', 0.05)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    a = ap.parse_args()
    O = D.Odo(a.seq)
    kf, TT = dr.keyframes(a.seq)
    kidx = {int(t): i for i, t in enumerate(kf)}
    for cam in D.CAMS:
        files = sorted((D.DEPTH / a.seq).glob(f'{cam}_[0-9][0-9][0-9].npz'))
        fr = []
        for p in files:
            d = np.load(p)
            for i, t in enumerate(d['t']):
                fr.append((p, i, int(t), d['X'][d['ptr'][i]:d['ptr'][i + 1]].astype(np.float32),
                           d['uv'][d['ptr'][i]:d['ptr'][i + 1]]))
        w, h = O.size[cam]
        K = O.K[cam]
        Tc = [TT[kidx[f[2]]] @ O.T_SC[cam] for f in fr]
        maps = []
        for f in fr:
            Dm = np.full(((h + 1) // 2, (w + 1) // 2), np.nan, np.float32)
            if len(f[3]):
                Dm[f[4][:, 1] // 2, f[4][:, 0] // 2] = f[3][:, 2]
            maps.append(Dm)
        res = {}
        for k, f in enumerate(fr):
            X = f[3]
            na = np.zeros(len(X), np.int16)
            nv = np.zeros(len(X), np.int16)
            if len(X):
                Xw = X @ Tc[k][:3, :3].T + Tc[k][:3, 3]
                for j in range(max(0, k - NB), min(len(fr), k + NB + 1)):
                    if j == k or abs(fr[j][2] - f[2]) > 2e9:
                        continue
                    Tj = Tc[j]
                    Xj = (Xw - Tj[:3, 3]) @ Tj[:3, :3]
                    z = Xj[:, 2]
                    ok = z > 0.5
                    u = K[0, 0] * Xj[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
                    v = K[1, 1] * Xj[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
                    ok &= (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
                    iu = np.clip(np.round(u / 2).astype(int), 0, maps[j].shape[1] - 1)
                    iv = np.clip(np.round(v / 2).astype(int), 0, maps[j].shape[0] - 1)
                    dj = np.where(ok, maps[j][iv, iu], np.nan)
                    has = np.isfinite(dj)
                    nv += has
                    na += has & (np.abs(dj - z) <= REL * z + ABS)
            res.setdefault(f[0], {})[f[1]] = (na, nv)
        for p, dd in res.items():
            n = len(np.load(p)['t'])
            na = np.concatenate([dd[i][0] for i in range(n)]) if n else np.zeros(0, np.int16)
            nv = np.concatenate([dd[i][1] for i in range(n)]) if n else np.zeros(0, np.int16)
            np.savez(str(p).replace('.npz', '.keep.npz'), n_agree=na, n_vote=nv)
        print(a.seq, cam, len(fr), 'frames', flush=True)


if __name__ == '__main__':
    main()
