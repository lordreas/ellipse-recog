"""What predicts that a query landmark is found again (nearest map landmark within 0.1 m at the true pose)?
From the per-landmark rows of ``diag.py`` (landmarks.csv): AUC of each predictor per room (0.5 = no information;
the sign is chosen so that AUC >= 0.5 means "larger value -> found more often" for track length and quality and
"smaller value -> found more often" for range and sd), and the hit rate per quintile.

Usage: env -u PYTHONPATH uv run python scripts/vio/predictors.py okvis_final okvis_causal
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
import euroc as E  # noqa: E402

PRED = [('n_win', +1, 'observations in the window (final: keyframe obs.; causal: track frames)'),
        ('n_tot', +1, 'keyframe observations over the whole run (not causal)'),
        ('quality', +1, 'OKVIS landmark quality'), ('range', -1, 'range from the body at the window end'),
        ('sd', -1, 'largest sd of the export covariance')]


def auc(score, y):
    r = rankdata(score)
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def main():
    for tag in sys.argv[1:] or ['okvis_final']:
        d = pd.read_csv(E.WORK / 'diag' / tag / 'landmarks.csv')
        d = d[d['T'] == 3.0]
        d = d[d['min_obs'] == d['min_obs'].min()]
        d['room'] = d['map'].str[:2]
        print(f'## {tag} (T = 3 s, min_obs = {d["min_obs"].min()}, {len(d)} query landmarks)')
        print('| predictor | ' + ' | '.join(f'AUC {r}' for r in ('V1', 'V2', 'MH')) + ' | hit rate by quintile, all rooms (low -> high value) |')
        print('|---|---|---|---|---|')
        for col, sign, name in PRED:
            if col not in d or d[col].isna().all():
                continue
            a = [auc(sign * d.loc[d.room == r, col].to_numpy(float), d.loc[d.room == r, 'hit'].to_numpy(bool))
                 for r in ('V1', 'V2', 'MH')]
            q = pd.qcut(d[col].rank(method='first'), 5, labels=False)
            rates = d.groupby(q)['hit'].mean().round(2).tolist()
            print(f'| {name} | ' + ' | '.join(f'{x:.2f}' for x in a) + f' | {rates} |')


if __name__ == '__main__':
    main()
