"""ORACLE check (tune, truth side; night 2026-11-23): a likelihood-ratio score of a pose instead of a count.
Score = sum over query landmarks of max(0, log(p_true(d, delta) / p_chance(d, delta))) for the nearest map landmark
within 3 m (d its distance, delta the edge-direction difference modulo 90 deg under the pose's heading). p_true from
the nearest pairs at the true pose, p_chance from random poses (uniform heading, the query centroid on a random map
landmark); 2D histograms of 0.5 m x 2.5 deg with a pseudo-count of 0.5. Fitted on the even-numbered tune queries,
measured on the odd-numbered ones against the pieces agent's verified hypotheses (pc-hyp file, > 50 m from the
truth), next to the count with radius 2 m and the 5 deg direction test on the same queries.

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/aerial/ft_lr_score.py --hyp pc-tune-B5km-single-g512-s0
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import tomllib

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ft_oracle_count import pose3  # noqa: E402

from ellipse_recog.aerial import maps as MP  # noqa: E402
from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial.data import Frames, Mount  # noqa: E402
from ellipse_recog.aerial.satmap import map_dirs  # noqa: E402
from ellipse_recog.aerial.tri_gpu import DirCount, wrap  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB, AB, DMAX, AMAX = 0.5, math.radians(2.5), 3.0, math.pi / 4


def pairs(tree, mdir, R, t, x, qd):
    """(d, delta) of the nearest map landmark within DMAX of every query landmark (NaN rows where none)."""
    p = (x @ R.T + t)[:, :2]
    d, j = tree.query(p, distance_upper_bound=DMAX)
    ok = np.isfinite(d)
    out = np.full((len(p), 2), np.nan)
    head = math.atan2(R[1, 0], R[0, 0])
    out[ok, 0] = d[ok]
    out[ok, 1] = wrap(qd[ok] + head - mdir[j[ok]], math.pi / 2)
    return out


def hist(samples):
    s = samples[np.isfinite(samples[:, 0])]
    h, _, _ = np.histogram2d(s[:, 0], np.minimum(s[:, 1], AMAX - 1e-9), bins=[int(DMAX / DB), int(round(AMAX / AB))],
                             range=[[0, DMAX], [0, AMAX]])
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hyp', default='pc-tune-B5km-single-g512-s0')
    ap.add_argument('--map', default='big_d_harris05_d5k_z19')
    ap.add_argument('--half', type=float, default=5000.0)
    ap.add_argument('--variant', default='d_harris05_d5k_ow4_z19')
    ap.add_argument('--map-dir', default='harris05_d5k_ow4')
    ap.add_argument('--random', type=int, default=64, help='random poses per query (chance samples)')
    a = ap.parse_args()
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    var = V[a.variant]
    z = np.load(f'{Q.WORK}/demos/aerial/results/pc-hyp-{a.hyp}.npz')
    F, M = Frames(), Mount.load()
    mp = MP.build_map(a.map, a.half, V)
    md = map_dirs(a.map, a.half, a.map_dir)
    xm = mp.x[:, :2]
    tree = cKDTree(xm)
    counter = DirCount(mp.x, md, 2.0, math.pi / 2)
    rng = np.random.default_rng(0)
    Q_ = []
    for k, i in enumerate(z['frame']):
        q, _, _ = Q.frame_points(int(i), var)
        qd = Q.frame_dirs(int(i), var)
        if len(q) < 4:
            continue
        R2, t2, s = F.true_similarity(int(i), M, 80.0)
        x = np.c_[s * q, np.zeros(len(q))]
        Rt, tt = pose3(math.atan2(R2[1, 0], R2[0, 0]), t2)
        ok = z['count'][k] > 0
        hyp = [pose3(h, t[:2]) for h, t in zip(z['head'][k][ok], z['t'][k][ok])
               if np.linalg.norm(t[:2] - t2) > 50]
        Q_.append(dict(frame=int(i), k=len(Q_), x=x, qd=qd, true=(Rt, tt), hyp=hyp))
    fit = [d for d in Q_ if d['k'] % 2 == 0]
    test = [d for d in Q_ if d['k'] % 2 == 1]
    T, C = [], []
    for d in fit:
        T.append(pairs(tree, md, *d['true'], d['x'], d['qd']))
        c = d['x'][:, :2].mean(0)
        for _ in range(a.random):
            ang = rng.uniform(0, 2 * np.pi)
            Rr, _ = pose3(ang, np.zeros(2))
            tr = np.r_[xm[rng.integers(len(xm))] - Rr[:2, :2] @ c, 0.0]
            C.append(pairs(tree, md, Rr, tr, d['x'], d['qd']))
    nt = sum(len(t) for t in T)
    nc = sum(len(c) for c in C)
    pt = (hist(np.concatenate(T)) + 0.5) / nt                    # per query landmark: P(nearest in this bin)
    pc = (hist(np.concatenate(C)) + 0.5) / nc
    llr = np.log(pt / pc)
    print('log likelihood ratio per bin (rows: distance 0-3 m by 0.5 m; columns: direction 0-45 deg by 2.5 deg)')
    print(np.array2string(llr, precision=1, max_line_width=200))

    def score(R, t, d):
        pr = pairs(tree, md, R, t, d['x'], d['qd'])
        ok = np.isfinite(pr[:, 0])
        if not ok.any():
            return 0.0
        i = np.minimum((pr[ok, 0] / DB).astype(int), llr.shape[0] - 1)
        j = np.minimum((pr[ok, 1] / AB).astype(int), llr.shape[1] - 1)
        return float(np.maximum(llr[i, j], 0).sum())
    rows = []
    for d in test:
        r = dict(frame=d['frame'], n=len(d['x']))
        r['true_lr'] = score(*d['true'], d)
        r['wrong_lr'] = max([score(R, t, d) for R, t in d['hyp']] or [0.0])
        tol = math.radians(5.0)
        r['true_dir5'] = counter.count(*d['true'], d['x'], d['qd'], tol)[0]
        r['wrong_dir5'] = max([counter.count(R, t, d['x'], d['qd'], tol)[0] for R, t in d['hyp']] or [0])
        rows.append(r)
    df = pd.DataFrame(rows)
    out = f'{Q.WORK}/demos/aerial/diag/ft_lr_{a.hyp}.csv'
    df.to_csv(out, index=False)
    for nm in ('lr', 'dir5'):
        tv, wv = df[f'true_{nm}'], df[f'wrong_{nm}']
        print(f'{nm} (test half, {len(df)} queries): true median {tv.median():.1f}, best wrong median {wv.median():.1f}; '
              f'true > wrong {int((tv > wv).sum())}; true >= 1.5 x wrong {int((tv >= 1.5 * wv).sum())}', flush=True)
    print(out)


if __name__ == '__main__':
    main()
