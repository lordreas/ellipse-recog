"""ORACLE check of the query scale (brief "tuples"; tune part, diagnosis only): the scale-free runs fit a scale of 0.976
times the rangefinder scale (median). Here: the count with the direction test (dense count set, 2 m, 10 deg) at the
true pose with the rangefinder scale multiplied by f, for f in a range; per query the best f.

    env -u PYTHONPATH uv run python scripts/aerial/tk_scalecheck.py [--every 1]
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import tomllib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pc_run import queries  # noqa: E402
from run import REPO, load_config  # noqa: E402

from ellipse_recog.aerial import pieces as PC  # noqa: E402


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--half', type=float, default=5000.0)
    a = ap.parse_args()
    cfg, run = load_config('configs/aerial/ft/c64_h25_f10n10.toml')
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    Qs = queries('tune', [0], V['d_harris05_d5k_ow4_z19'], 80.0, run.get('height_source'), every=a.every,
                 with_dir=True, cvar=V['d_harris05_d12k_ow4_z19'])[0]
    lo, hi = PC.box_of('big_d_harris05_d5k_z19', a.half)
    cx, cd = PC.piece_count_set(lo, hi, 0.0, a.half, 'd_harris05_d12k_ow4_z19')
    gc = GpuCount = PC.GpuCount(cx, cd, 2.0, math.pi / 2)
    del GpuCount
    fs = np.round(np.arange(0.90, 1.051, 0.01), 3)
    C = []
    for r in Qs:
        R3 = np.zeros((len(fs), 3, 3))
        R3[:, :2, :2] = fs[:, None, None] * np.asarray(r['R'])[None]
        R3[:, 2, 2] = 1.0
        t3 = np.repeat(np.r_[r['t'], 0.0][None], len(fs), 0)
        xq = torch.as_tensor(PC.lift(r['cq']), device='cuda')
        qd = torch.as_tensor(np.asarray(r['cqd'], np.float64), device='cuda')
        C.append(gc.count(R3, t3, xq, qd, math.radians(10.0)))
    C = np.array(C)
    best = fs[np.argmax(C, 1)]
    ok = C.max(1) >= 20
    print('scale factors', fs.tolist())
    print('median count over queries per factor', np.median(C, 0).tolist())
    print(f'queries {len(C)}, with a count >= 20 at the best factor: {int(ok.sum())}; best factor median '
          f'{np.median(best[ok]):.3f}, quartiles {np.percentile(best[ok], 25):.3f} {np.percentile(best[ok], 75):.3f}; '
          f'count at 1.00 vs at the best factor (median): {np.median(C[ok][:, list(fs).index(1.0)]):.0f} vs '
          f'{np.median(C[ok].max(1)):.0f}')


if __name__ == '__main__':
    main()
