"""Calibration of the landmark covariance on the tune part (V1 pairs only): at the true pose, residual r between a
query landmark and its nearest map landmark (pairs closer than 0.2 m), S = R Sq R^T + Sm. Model
S' = k^2 S + 2 s0^2 I. For each floor s0 the factor k that puts the median of r^T S'^-1 r at the chi-square(3)
median; reported: share inside the 95% gate (7.81) and inside 3 sigma (sqrt 9), against the chi-square(3)
values 0.95 and 0.971. The export covariance is the triangulation covariance with poses held fixed.

Usage: env -u PYTHONPATH uv run python scripts/vio/calib_cov.py --source okvis --version final
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import euroc as E  # noqa: E402
from sets import Seq  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', default='okvis')
    ap.add_argument('--version', default='final')
    ap.add_argument('--T', type=float, default=3.0)
    ap.add_argument('--min-obs', type=int, default=3)
    args = ap.parse_args()
    seqs = ['V1_01_easy', 'V1_02_medium', 'V1_03_difficult']
    S = {s: Seq(s, args.source) for s in seqs}
    R_all, Sx = [], []
    for a, b in itertools.permutations(seqs, 2):
        m = S[a].map_set(3, max_sd=0.3)
        tree = cKDTree(m.x)
        for t_end in S[b].window_ends(args.T, 4.0, args.version):
            q = S[b].query(t_end, args.T, args.min_obs, args.version, map_seq=S[a], max_sd=0.3)
            if q is None:
                continue
            Tt = q.true_T
            p = E.apply(Tt, q.set.x)
            d, j = tree.query(p)
            ok = d < 0.2
            Rq = Tt[:3, :3]
            R_all.append(m.x[j[ok]] - p[ok])
            Sx.append(Rq @ q.set.cov[ok] @ Rq.T + m.cov[j[ok]])
    r = np.concatenate(R_all)
    Sc = np.concatenate(Sx)
    print(f'{len(r)} pairs within 0.2 m; residual norm median {np.median(np.linalg.norm(r, axis=1)):.3f} m; '
          f'sqrt(trace S) median {np.median(np.sqrt(np.trace(Sc, axis1=1, axis2=2))):.3f} m')
    med = 2.366
    for k in (0.0, 0.5, 1.0, 1.5):
        def d2s(s0):
            Sp = k * k * Sc + 2 * s0 * s0 * np.eye(3)
            return np.einsum('ka,kab,kb->k', r, np.linalg.inv(Sp), r)
        s0 = brentq(lambda s0: np.median(d2s(s0)) - med, 1e-3, 1.0)
        v = d2s(s0)
        print(f'k = {k:.2f}: s0 = {s0:.4f} m; inside 95% gate {np.mean(v <= 7.815):.3f} (chi2: 0.95), inside 3 sigma '
              f'{np.mean(v <= 9):.3f} (0.971), 90% quantile {np.quantile(v, 0.9):.2f} (chi2: 6.25)')
    for s0 in (0.0, 0.01):
        def d2(k):
            Sp = k * k * Sc + 2 * s0 * s0 * np.eye(3)
            return np.einsum('ka,kab,kb->k', r, np.linalg.inv(Sp), r)
        try:
            k = brentq(lambda k: np.median(d2(k)) - med, 0.05, 50)
        except ValueError:
            print(f's0 {s0}: no k')
            continue
        v = d2(k)
        print(f's0 = {s0:.2f} m: k = {k:.2f}; inside 95% gate {np.mean(v <= 7.815):.3f} (chi2: 0.95), inside 3 sigma '
              f'{np.mean(v <= 9):.3f} (0.971), 90% quantile {np.quantile(v, 0.9):.2f} (chi2: 6.25)')


if __name__ == '__main__':
    main()
