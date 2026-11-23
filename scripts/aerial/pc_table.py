"""Table of piece runs (brief "pieces", M3 / M4; tune part only): per run id the counts and the per-query numbers.

    env -u PYTHONPATH uv run python scripts/aerial/pc_table.py 'pc-tune-B12.5km-P5-dir-g*gc-s*'

Found / near / wrong place / answered; true group first and anywhere (ORACLE); medians of candidates (before and
after the direction filter), fits, engine ms (under load), GPU peak; the true group's count and its rank among all
kept groups of all pieces by count and by votes (ORACLE, queries where it is kept); the best wrong count of every
piece (pc-pw file: median over queries of the median over pieces, and of the largest).
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

from ellipse_recog.aerial.data import OUT

R = f'{OUT}/results'
for pat in sys.argv[1:]:
    for f in sorted(glob.glob(f'{R}/{pat}.csv')):
        run = os.path.basename(f)[:-4]
        d = pd.read_csv(f)
        kept = d.true_rank >= 0
        line = (f'{run}: found {int(d.found.sum())} near {int(d.near.sum())} wrong {int(d.wrong_place.sum())} '
                f'answered {int(d.answered.sum())} | true first {int((d.true_rank == 0).sum())} kept {int(kept.sum())} '
                f'| cand {d.candidates.median() / 1e6:.1f}M')
        if 'candidates_dir' in d and (d.candidates_dir >= 0).all():
            line += f' after filter {d.candidates_dir.median() / 1e6:.2f}M'
        line += (f' fits {d.fits.median() / 1e6:.2f}M | ms {d.engine_ms.median():.0f} | gpu {d.gpu_peak_mb.max():.0f} MB'
                 f' | true count {np.median(d.true_count[kept]) if kept.any() else -1:.0f}, rank by count 25/50/75 '
                 f'{np.percentile(d.true_rank[kept], [25, 50, 75]).round(0).tolist() if kept.any() else []}, by votes '
                 f'{np.percentile(d.true_rank_votes[kept], [25, 50, 75]).round(0).tolist() if kept.any() else []}')
        pw = f'{R}/pc-pw-{run}.npz'
        if os.path.exists(pw):
            z = np.load(pw)
            b = np.where(z['best_wrong'] >= 0, z['best_wrong'], np.nan)
            line += (f' | best wrong per piece: median {np.nanmedian(np.nanmedian(b, 1)):.0f}, largest '
                     f'{np.nanmedian(np.nanmax(b, 1)):.0f} (medians over queries)')
        print(line)
