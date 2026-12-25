"""docs/odo_fix.md section "Adoption (2026-12-25)": the odometry of the accumulated query with repair A (default
from 2026-12-25) against the odometry before (initial guess = previous step) on data with regular scan times. Both
computed now by the same code (lc.odometry / xs.odometry_at with repair=True / False) into a scratch folder; the
stored file of the earlier runs is compared as well where it exists.

  identity_check.py kitti 13 [--n N]  (lc.odometry, every scan or the first N)
  identity_check.py nclt 2012-05-26 --n 4000   (xs.odometry_at on scans 1..n-1)
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'lidar_benchmarks'))
import data as Dm  # noqa: E402
import lc as L  # noqa: E402
import xs as X  # noqa: E402


def diff(a, b):
    d = np.abs(a - b)
    return dict(bit_identical=bool(np.array_equal(a, b)), steps_differ=int((d.reshape(len(d), -1).max(1) > 0).sum()),
                max_abs=float(d.max()), max_trans_m=float(np.linalg.norm(a[:, :3, 3] - b[:, :3, 3], axis=1).max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data')
    ap.add_argument('seq')
    ap.add_argument('--n', type=int, default=0)
    ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args()
    D = Dm.dataset(a.data)
    t = L.ref_times(D, a.seq)
    k = np.diff(t)[1:] / np.diff(t)[:-1]
    res = dict(data=a.data, seq=a.seq, scans=int(D.n(a.seq)), time_step_ratio_min=float(k.min()),
               time_step_ratio_max=float(k.max()), ratio_exactly_1=float(np.mean(k == 1.0)))
    with tempfile.TemporaryDirectory(dir='/media/leonard/T9/ellipse-recog/odo_fix') as tmp:
        root = Path(tmp)
        if a.data == 'kitti':
            if a.n:                                   # first n scans only (a view of D with n scans)
                n0, Dn = a.n, D

                class Dv:
                    def __getattr__(self, k):
                        return getattr(Dn, k)

                    def n(self, s):
                        return min(n0, Dn.n(s))
                D = Dv()
                res['scans_used'] = int(D.n(a.seq))
            new = L.odometry(D, root, a.seq, threads=a.threads, repair=True)
            old = L.odometry(D, root, a.seq, threads=a.threads, repair=False)
            stored = L.out_root(a.data) / 'kf' / a.seq / 'rel.npy'
            st = np.load(stored) if stored.exists() else None
        else:
            need = np.arange(1, a.n or D.n(a.seq))
            new = X.odometry_at(D, root, a.seq, need, threads=a.threads, repair=True)[:len(need) + 1]
            old = X.odometry_at(D, root, a.seq, need, threads=a.threads, repair=False)[:len(need) + 1]
            stored = X.out_root(a.data) / 'kf' / a.seq / 'rel.npz'
            st = None
            if stored.exists():
                z = np.load(stored)
                if np.isin(need, z['done']).all():
                    st = z['rel'][:len(need) + 1]
            res['steps'] = int(len(need))
    res['A_vs_before'] = diff(new, old)
    if st is not None:
        res['before_vs_stored_file'] = diff(old, st)
        res['A_vs_stored_file'] = diff(new, st)
    print(json.dumps(res), flush=True)
    with open('/media/leonard/T9/ellipse-recog/odo_fix/identity_check.jsonl', 'a') as f:
        f.write(json.dumps(res) + '\n')


if __name__ == '__main__':
    main()
