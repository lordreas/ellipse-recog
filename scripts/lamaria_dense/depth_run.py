"""Dense depth of the two grey cameras by a multi-view plane sweep with the C1 keyframe poses (GPU).

  depth_run.py --seq <seq> --shard <i> [--nshard-size 400]   -> OUT/depth/<seq>/<cam>_<i:03d>.npz

Reference frames: C1 keyframes (final_state_flags.csv) thinned to >= 0.45 s apart (about 2 Hz), both cameras.
Relative poses: the C1 final-BA keyframe poses (the causal states of non-keyframes jump by up to 0.15 m between
frames, section 2 of docs/lamaria_dense.md); neighbours: per side the keyframes whose camera centre is nearest to
0.5 m and 1.0 m away (within 40%, within 3 s). Depth: dcommon.joint_depth (fronto-parallel planes, inverse depth
uniform 1.5-40 m, 128 planes, ZNCC 7x7, mean of the best 3 of 4 neighbour costs, parabola), kept when ZNCC >= 0.6,
local grey std >= 4, parallax score >= PAR (pixels per unit relative depth change) and z <= 25 m.
Stored per reference frame (every 2nd pixel): points in the camera frame (float16), pixel (u, v) (int16). No truth.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

import dcommon as D

import os
P = json.loads((D.HERE / 'params_dense.json').read_text())
if os.environ.get('LAMARIA_DENSE_SWEEP'):                          # variant of the depth check
    P['sweep'].update(json.loads(os.environ['LAMARIA_DENSE_SWEEP']))


def keyframes(seq):
    d = np.load(D.OUT / 'c1' / f'{seq}.npz') if (D.OUT / 'c1' / f'{seq}.npz').exists() else None
    if d is None:
        import l0e_common as L
        L.OUT = D.OUT                      # parse into this study's folder (c1/<seq>.npz), not into phase 0e's
        dd = L.c1_load(seq)
        (D.OUT / 'c1').mkdir(parents=True, exist_ok=True)
        d = np.load(D.OUT / 'c1' / f'{seq}.npz')
    fl = pd.read_csv(D.COLCFG / D.REP / seq / 'C1' / 'raw' / 'final_state_flags.csv')
    kt = set(fl['t_ns'].to_numpy(np.int64).tolist())
    m = np.array([t in kt for t in d['tf'].tolist()])
    return d['tf'][m], d['Tf'][m]


def grid_of(kf, dt=0.45e9):
    g, last = [], -1e30
    for i, t in enumerate(kf):
        if t - last >= dt:
            g.append(i)
            last = t
    return np.array(g)


def neighbours(kf, TT, k, tgs=(0.5, 1.0), max_dt=3e9):
    out = []
    for direc in (-1, 1):
        for tg in tgs:
            best = None
            jj = k + direc
            while 0 <= jj < len(kf) and abs(kf[jj] - kf[k]) <= max_dt:
                b = np.linalg.norm(TT[jj][:3, 3] - TT[k][:3, 3])
                if abs(b - tg) < 0.4 * tg and (best is None or abs(b - tg) < best[0]):
                    best = (abs(b - tg), jj)
                jj += direc
            if best and best[1] not in out:
                out.append(best[1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    ap.add_argument('--shard', type=int, default=-1, help='-1: print the number of shards')
    ap.add_argument('--size', type=int, default=300)
    a = ap.parse_args()
    O = D.Odo(a.seq)
    kf, TT = keyframes(a.seq)
    g = grid_of(kf)
    ns = int(np.ceil(len(g) / a.size))
    if a.shard < 0:
        print(ns)
        return
    sw = {c: D.Sweeper(O.size[c], O.K[c], p=P['sweep']) for c in D.CAMS}
    od = D.DEPTH / a.seq
    od.mkdir(parents=True, exist_ok=True)
    gi = g[a.shard * a.size:(a.shard + 1) * a.size]
    for cam in D.CAMS:
        fo = od / f'{cam}_{a.shard:03d}.npz'
        if fo.exists():
            continue
        t0 = time.time()
        T_SC = O.T_SC[cam]
        ts, ptr, X, UV, nnb = [], [0], [], [], []
        for k in gi:
            nb = neighbours(kf, TT, k)
            ts.append(int(kf[k]))
            nnb.append(len(nb))
            if len(nb) < 3:
                ptr.append(ptr[-1])
                continue
            Ti = TT[k] @ T_SC
            nbs = [(O.image(cam, int(kf[j])), np.linalg.inv(TT[j] @ T_SC) @ Ti) for j in nb]
            z, _, _ = D.joint_depth(sw[cam], O.image(cam, int(kf[k])), nbs, P['best_k'])
            h, w = z.shape
            vv, uu = np.mgrid[0:h:2, 0:w:2]
            Z = z[0:h:2, 0:w:2]
            ok = np.isfinite(Z) & (Z <= P['zmax'])
            Z, uu, vv = Z[ok], uu[ok], vv[ok]
            K = O.K[cam]
            Pc = np.c_[(uu - K[0, 2]) / K[0, 0] * Z, (vv - K[1, 2]) / K[1, 1] * Z, Z]
            X.append(Pc.astype(np.float16))
            UV.append(np.c_[uu, vv].astype(np.int16))
            ptr.append(ptr[-1] + len(Pc))
        X = np.concatenate(X) if X else np.zeros((0, 3), np.float16)
        UV = np.concatenate(UV) if UV else np.zeros((0, 2), np.int16)
        np.savez(fo, t=np.array(ts, np.int64), ptr=np.array(ptr, np.int64), X=X, uv=UV, n_nb=np.array(nnb))
        print(a.seq, cam, a.shard, len(gi), 'frames', len(X), 'points', f'{time.time() - t0:.1f} s', flush=True)


if __name__ == '__main__':
    main()
