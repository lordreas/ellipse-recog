"""Drone-to-drone repeatability of each detector (no satellite needed; an upper bound for the satellite case).

Pairs of processed frames from different passes (more than ``--min-dt`` s apart, nadir points within
``--max-dist`` m; mostly neighbouring or opposite flight lines): the landmarks of frame j are moved into frame i
with the two true poses; found again = share of the landmarks of i inside the common footprint that have a
landmark of j within ``--radius`` m. Chance = the same share after a random turn and shift of j's landmarks.
Tune part only.

    scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/repeat_drone.py --variants kp_superpoint
"""
from __future__ import annotations

import argparse
import os
import sys
import tomllib

import numpy as np
from matplotlib.path import Path
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import part_frames  # noqa: E402

from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial.data import Frames, Mount  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def footprint(d, s, R, t, g):
    h, w = d['shape']
    nad = d['nadir']
    c = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    q = np.c_[c[:, 0] - nad[0], -(c[:, 1] - nad[1])] * g
    return Path(s * q @ R.T + t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', nargs='+', required=True)
    ap.add_argument('--radius', type=float, default=2.0)
    ap.add_argument('--min-dt', type=float, default=60.0)
    ap.add_argument('--max-dist', type=float, default=50.0)
    ap.add_argument('--pairs', type=int, default=150)
    a = ap.parse_args()
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    F, M = Frames(), Mount.load()
    fr = part_frames(F, 'tune', Q.cached_frames())
    t = F.z['t'][fr]
    P = F.enu[fr, :2]
    pairs = [(fr[i], fr[j]) for i in range(len(fr)) for j in range(i + 1, len(fr))
             if abs(t[j] - t[i]) > a.min_dt and np.linalg.norm(P[j] - P[i]) < a.max_dist]
    rng = np.random.default_rng(0)
    if len(pairs) > a.pairs:
        pairs = [pairs[k] for k in rng.choice(len(pairs), a.pairs, replace=False)]
    for vname in a.variants:
        var = V[vname]
        sh, ch, n = [], [], []
        for i, j in pairs:
            out = []
            for f in (i, j):
                q, _, _ = Q.frame_points(int(f), var)
                R, tt, s = F.true_similarity(int(f), M, 80.0)
                d = Q._load(int(f))
                out.append((s * q @ R.T + tt, footprint(d, s, R, tt, float(d['gsd']))))
            (pi, fi), (pj, fj) = out
            if not len(pi) or not len(pj):
                continue
            ci = pi[fj.contains_points(pi, radius=-5.0)]    # landmarks of i inside the footprint of j
            cj = pj[fi.contains_points(pj, radius=-5.0)]
            if len(ci) < 3 or len(cj) < 3:
                continue
            tree = cKDTree(cj)
            dd, _ = tree.query(ci, distance_upper_bound=a.radius)
            sh.append(np.isfinite(dd).mean())
            n.append(len(ci))
            cc = []
            for _ in range(20):
                th = rng.uniform(0, 2 * np.pi)
                Rr = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
                m = cj.mean(0)
                cr = (cj - m) @ Rr.T + m + rng.uniform(-30, 30, 2)
                dd, _ = cKDTree(cr).query(ci, distance_upper_bound=a.radius)
                cc.append(np.isfinite(dd).mean())
            ch.append(np.mean(cc))
        print(f'{vname}: {len(sh)} pairs (of {len(pairs)}), landmarks in the common part median {np.median(n):.0f}, '
              f'found again within {a.radius} m {np.mean(sh):.3f}, chance {np.mean(ch):.3f}', flush=True)


if __name__ == '__main__':
    main()
