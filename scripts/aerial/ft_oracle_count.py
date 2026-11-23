"""ORACLE diagnosis (truth side, tune part; night 2026-11-23, agent features): the count at the TRUE pose against the
best count over many random wrong poses, for several count rules: radius 2 m / 1.5 m, with or without the edge
direction test (10 deg, modulo 90), and a distance weight (sum of 1 - (d / r)^2 over the unique matches).
A random pose: uniform heading, the query centroid on a random map landmark (as attr_study.py). The count rule is
that of the engine (aerial/tri_gpu.DirCount: unique matches). No method uses this.

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/aerial/ft_oracle_count.py --map big_d_harris05_d5k_z19 \
        --half 5000 --poses 512 [--strip 3]
Output: data/work/demos/aerial/diag/ft_oracle_<map>_h<half>_s<strip>.csv (one row per query) and a summary.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import tomllib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import part_frames  # noqa: E402

from ellipse_recog.aerial import maps as MP  # noqa: E402
from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial.data import Frames, Mount  # noqa: E402
from ellipse_recog.aerial.satmap import map_dirs  # noqa: E402
from ellipse_recog.aerial.tri_gpu import DirCount  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RULES = [('r2', 2.0, None), ('r2_dir10', 2.0, 10.0), ('r2_dir5', 2.0, 5.0), ('r15', 1.5, None),
         ('r15_dir10', 1.5, 10.0), ('r15_dir5', 1.5, 5.0), ('r1', 1.0, None), ('r1_dir10', 1.0, 10.0),
         ('r25_dir5', 2.5, 5.0), ('r3_dir5', 3.0, 5.0), ('r3_dir7', 3.0, 7.5)]
WEIGHTED = ('r2', 'r2_dir10')                     # also the distance-weighted count of these rules


def pose3(ang, t2):
    c, s = math.cos(ang), math.sin(ang)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]), np.r_[t2, 0.0]


def weighted(counter, R, t, x, pairs):
    if not len(pairs):
        return 0.0
    p = (x[pairs[:, 0]] @ R.T + t)[:, :2]
    d2 = np.sum((p - counter.xm[pairs[:, 1]]) ** 2, 1)
    return float(np.sum(1 - d2 / counter.r ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', default='big_d_harris05_d5k_z19')
    ap.add_argument('--half', type=float, default=5000.0)
    ap.add_argument('--variant', default='d_harris05_d5k_ow4_z19')
    ap.add_argument('--map-dir', default='harris05_d5k_ow4')
    ap.add_argument('--poses', type=int, default=512)
    ap.add_argument('--strip', type=int, default=0)
    ap.add_argument('--every', type=int, default=1)
    a = ap.parse_args()
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    var = V[a.variant]
    F, M = Frames(), Mount.load()
    cf = Q.cached_frames()
    frames = part_frames(F, 'tune', cf)[::a.every]
    allf = list(cf)
    motion = Q.motion_table() if a.strip else None
    mp = MP.build_map(a.map, a.half, V)
    md = map_dirs(a.map, a.half, a.map_dir)
    counters = {r: DirCount(mp.x, md, r, math.pi / 2) for r in sorted({r[1] for r in RULES})}
    rng = np.random.default_rng(0)
    rows = []
    for k, i in enumerate(frames):
        if a.strip:
            j = allf.index(i)
            fs = allf[max(0, j - a.strip):j + a.strip + 1]
            q, _, _, _, qd = Q.strip_points(fs, int(i), var, motion, with_dir=True)
        else:
            q, _, _ = Q.frame_points(int(i), var)
            qd = Q.frame_dirs(int(i), var)
        if len(q) < 4:
            continue
        R, t, s = F.true_similarity(int(i), M, 80.0)
        x = np.c_[s * q, np.zeros(len(q))]          # metres (the true scale), z = 0
        ang_t = math.atan2(R[1, 0], R[0, 0])
        Rt, tt = pose3(ang_t, t)
        row = dict(frame=int(i), n=len(q))
        c = x[:, :2].mean(0)
        poses = []
        for _ in range(a.poses):
            ang = rng.uniform(0, 2 * np.pi)
            Rr, _ = pose3(ang, np.zeros(2))
            poses.append((Rr, np.r_[mp.x[rng.integers(len(mp.x))] - Rr[:2, :2] @ c, 0.0]))
        for name, r, tol in RULES:
            cnt = counters[r]
            tl = None if tol is None else math.radians(tol)
            n_t, pr = cnt.count(Rt, tt, x, qd, tl)
            row[f'true_{name}'] = n_t
            wt = name in WEIGHTED
            if wt:
                row[f'true_w_{name}'] = weighted(cnt, Rt, tt, x, pr)
            best = bestw = 0
            for Rr, tr in poses:
                n_c, pc = cnt.count(Rr, tr, x, qd, tl)
                best = max(best, n_c)
                if wt:
                    bestw = max(bestw, weighted(cnt, Rr, tr, x, pc))
            row[f'rand_{name}'] = best
            if wt:
                row[f'rand_w_{name}'] = bestw
        rows.append(row)
        if k % 25 == 0:
            print(k, row, flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(f'{Q.WORK}/demos/aerial/diag', exist_ok=True)
    out = f'{Q.WORK}/demos/aerial/diag/ft_oracle_{a.map}_h{int(a.half)}_s{a.strip}.csv'
    df.to_csv(out, index=False)
    print(out)
    for name in [r[0] for r in RULES] + [f'w_{n}' for n in WEIGHTED]:
        tv, rv = df[f'true_{name}'], df[f'rand_{name}']
        print(f'{name}: count at the true pose median {tv.median():.1f} (quartiles {tv.quantile(.25):.1f}-'
              f'{tv.quantile(.75):.1f}); best of {a.poses} random poses median {rv.median():.1f}; '
              f'queries with true > best random: {int((tv > rv).sum())} of {len(df)}; '
              f'true >= 1.5 x best random: {int((tv >= 1.5 * rv).sum())}', flush=True)


if __name__ == '__main__':
    main()
