"""Keyframes of an MCD sequence for the Commerge comparison (task C3): one Livox Mid-70 sweep per metre of travel,
de-skewed to the middle of the sweep and given in the query frame Q (mcd_lib.py), with the true pose T_W_Q.

Keyframes: the first sweep, then every sweep whose true position is at least 1 m from the last keyframe (the paper's
keyframe spacing, Table 1). Sweeps outside the ground-truth time span are skipped. Writes
data/work/demos/commerge/mcd/<sequence>/keyframes.npz: stamp (s), T (W <- Q), off, xyz (float32, Q frame).

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/commerge/mcd_prep.py --seq ntu_day_01
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import cm_lib as L  # noqa: E402
import mcd_lib as M  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    ap.add_argument('--step', type=float, default=1.0)
    ap.add_argument('--accumulate', type=int, default=1,
                    help='query form: the keyframe sweep plus the N - 1 sweeps before it, moved into the keyframe frame '
                         'with the TRUE relative poses (ORACLE odometry), voxel 0.05 m; written as <seq>_acc<N>')
    a = ap.parse_args()
    root = M.MCD / a.seq
    gt = M.GroundTruth.load(root / 'pose_inW.csv')
    T_B_L = M.load_extrinsic(M.MCD / 'calib' / 'calib_atv.yaml')
    t0 = time.time()
    stamps, Ts, xs, n_sweeps = [], [], [], 0
    last = None
    buf = []                                    # the last N - 1 sweeps before the current one (accumulated form)
    for t, xyz, dt in M.read_livox(root / f'{a.seq}_mid70.bag'):
        n_sweeps += 1
        if not gt.covers(t, t + 0.1) or len(xyz) < 100:
            continue
        p = gt.at(t + 0.05)[0][:3, 3]
        key = last is None or np.linalg.norm(p - last) >= a.step
        if a.accumulate > 1 or key:
            q, T = M.deskew_to_query(xyz, dt, t, gt, T_B_L)
        if key:
            if a.accumulate > 1:                # the sweeps before, moved into this keyframe's frame (true poses)
                Ti = np.linalg.inv(T)
                parts = [q] + [(x.astype(np.float64) @ (Ti @ Tj)[:3, :3].T + (Ti @ Tj)[:3, 3]).astype(np.float32)
                               for x, Tj in buf]
                c = np.concatenate(parts)
                keys = np.floor(c / 0.05).astype(np.int64)
                _, first = np.unique(keys, axis=0, return_index=True)
                q_out = c[np.sort(first)]
            else:
                q_out = q
            stamps.append(t)
            Ts.append(T)
            xs.append(q_out)
            last = p
        if a.accumulate > 1:
            buf.append((q, T))
            buf = buf[-(a.accumulate - 1):]
    n = np.array([len(x) for x in xs])
    name = a.seq if a.accumulate == 1 else f'{a.seq}_acc{a.accumulate}'
    out = L.WORK / 'mcd' / name / 'keyframes.npz'
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, stamp=np.array(stamps), T=np.stack(Ts), off=np.r_[0, np.cumsum(n)],
             xyz=np.concatenate(xs).astype(np.float32), T_B_L=T_B_L, step=a.step, n_sweeps=n_sweeps,
             accumulate=a.accumulate)
    pos = np.stack(Ts)[:, :3, 3]
    km = np.linalg.norm(np.diff(pos, axis=0), axis=1).sum() / 1000
    print(f'{name}: {n_sweeps} sweeps, {len(xs)} keyframes ({km:.2f} km), points per keyframe median '
          f'{np.median(n):.0f}; {time.time() - t0:.0f} s -> {out}')


if __name__ == '__main__':
    main()
