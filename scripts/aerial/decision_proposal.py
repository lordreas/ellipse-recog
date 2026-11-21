"""Proposal only (no engine change): the ratio rule on the counts ABOVE the 3 pairs every triple brings, replayed on
the per-query result files (count of the top group, best count of a group more than 5 m away, log10 NFA, whether the
top group is the true pose). The bound (eps) stays as it is.

    env -u PYTHONPATH uv run python scripts/aerial/decision_proposal.py aerial-tune-... [more run ids]
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

WORK = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')


def main():
    for rid in sys.argv[1:]:
        d = pd.read_csv(f'{WORK}/demos/aerial/results/{rid}.csv')
        top_true = d.true_rank == 0
        print(f'{rid}: {len(d)} queries, true group first {int(top_true.sum())}; as run: found {int(d.found.sum())}, '
              f'wrong {int(d.wrong_place.sum())}')
        for base in (0, 3):
            for r in (1.5, 2.0, 3.0):
                for eps in (0.01, 0.001):
                    ok = (d['count'] - base >= r * np.maximum(d['count_other'] - base, 1)) & \
                         (d['log10_nfa'] < np.log10(eps)) & (d['count'] > 0)
                    print(f'   counts above {base}: ratio {r}, eps {eps}: answered {int(ok.sum())}, of them the true '
                          f'pose {int((ok & top_true).sum())}, another pose {int((ok & ~top_true).sum())}')


if __name__ == '__main__':
    main()
