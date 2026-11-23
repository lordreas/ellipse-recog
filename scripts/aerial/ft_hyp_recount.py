"""ORACLE diagnosis (tune, truth side; night 2026-11-23, agent features): the verified hypotheses of the pieces agent
(results/pc-hyp-<run>.npz: per query the best 100 verified groups, t and heading) counted again with other count rules
(radius, edge-direction test, distance weight; aerial/tri_gpu.DirCount), against the count at the true pose with the
same rule. "Best wrong" = the best count of a hypothesis more than 50 m from the truth.

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/aerial/ft_hyp_recount.py \
        --hyp pc-tune-B5km-single-g512-s0 --map big_d_harris05_d5k_z19 --half 5000 [--strip 0]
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
from ft_oracle_count import RULES, WEIGHTED, pose3, weighted  # noqa: E402

from ellipse_recog.aerial import maps as MP  # noqa: E402
from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial.data import Frames, Mount  # noqa: E402
from ellipse_recog.aerial.satmap import map_dirs  # noqa: E402
from ellipse_recog.aerial.tri_gpu import DirCount  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = f'{Q.WORK}/demos/aerial/results'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hyp', required=True)
    ap.add_argument('--map', default='big_d_harris05_d5k_z19')
    ap.add_argument('--half', type=float, default=5000.0)
    ap.add_argument('--variant', default='d_harris05_d5k_ow4_z19')
    ap.add_argument('--map-dir', default='harris05_d5k_ow4')
    ap.add_argument('--strip', type=int, default=0)
    a = ap.parse_args()
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    var = V[a.variant]
    z = np.load(f'{R}/pc-hyp-{a.hyp}.npz')
    F, M = Frames(), Mount.load()
    allf = list(Q.cached_frames())
    motion = Q.motion_table() if a.strip else None
    mp = MP.build_map(a.map, a.half, V)
    md = map_dirs(a.map, a.half, a.map_dir)
    counters = {r: DirCount(mp.x, md, r, math.pi / 2) for r in sorted({r[1] for r in RULES})}
    rows = []
    for k, i in enumerate(z['frame']):
        if a.strip:
            j = allf.index(int(i))
            fs = allf[max(0, j - a.strip):j + a.strip + 1]
            q, _, _, _, qd = Q.strip_points(fs, int(i), var, motion, with_dir=True)
        else:
            q, _, _ = Q.frame_points(int(i), var)
            qd = Q.frame_dirs(int(i), var)
        if len(q) < 4:
            continue
        Rt2, tt2, s = F.true_similarity(int(i), M, 80.0)
        x = np.c_[s * q, np.zeros(len(q))]
        ang_t = math.atan2(Rt2[1, 0], Rt2[0, 0])
        Rt, tt = pose3(ang_t, tt2)
        ok = z['count'][k] > 0
        hyp = [(pose3(h, t[:2]), np.linalg.norm(t[:2] - tt2)) for h, t in zip(z['head'][k][ok], z['t'][k][ok])]
        row = dict(frame=int(i), n=len(q), hyps=len(hyp))
        for name, r, tol in RULES:
            cnt = counters[r]
            tl = None if tol is None else math.radians(tol)
            n_t, pr = cnt.count(Rt, tt, x, qd, tl)
            row[f'true_{name}'] = n_t
            if name in WEIGHTED:
                row[f'true_w_{name}'] = weighted(cnt, Rt, tt, x, pr)
            bw = bww = 0
            for (Rh, th), dist in hyp:
                if dist <= 50:
                    continue
                n_c, pc = cnt.count(Rh, th, x, qd, tl)
                bw = max(bw, n_c)
                if name in WEIGHTED:
                    bww = max(bww, weighted(cnt, Rh, th, x, pc))
            row[f'wrong_{name}'] = bw
            if name in WEIGHTED:
                row[f'wrong_w_{name}'] = bww
        rows.append(row)
        if k % 50 == 0:
            print(k, row, flush=True)
    df = pd.DataFrame(rows)
    out = f'{Q.WORK}/demos/aerial/diag/ft_hyp_{a.hyp}{"" if a.map_dir == "harris05_d5k_ow4" else "_" + a.map_dir}.csv'
    df.to_csv(out, index=False)
    print(out)
    for name in [r[0] for r in RULES] + [f'w_{n}' for n in WEIGHTED]:
        tv, wv = df[f'true_{name}'], df[f'wrong_{name}']
        print(f'{name}: true pose median {tv.median():.1f} ({tv.quantile(.25):.1f}-{tv.quantile(.75):.1f}); best wrong of the '
              f'verified hypotheses median {wv.median():.1f} ({wv.quantile(.25):.1f}-{wv.quantile(.75):.1f}); true > wrong in '
              f'{int((tv > wv).sum())} of {len(df)}; true >= 1.5 x wrong in {int((tv >= 1.5 * wv).sum())}', flush=True)


if __name__ == '__main__':
    main()
