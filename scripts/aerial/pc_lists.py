"""Hypothesis lists of the piece method (ORACLE, evaluation only; tune part): the true group among the first 1, 5,
20, 100, 300, 1,000 merged hypotheses, and for the queries whose true group is not in the list of 100 (and of
1,000), where it is lost: the true vote bin is not among the verified bins of any piece (the vote loses it); it is
verified but no verified group lies within 10 m and 5 deg of the truth (the verification loses it); a true group is
verified but ranks behind the list (the ordering by count loses it).

    env -u PYTHONPATH uv run python scripts/aerial/pc_lists.py pc-tune-B24.8km-P5o200-dir-g512-s0 ...
"""
import sys

import numpy as np
import pandas as pd

from ellipse_recog.aerial.data import OUT

for run in sys.argv[1:]:
    d = pd.read_csv(f'{OUT}/results/{run}.csv')
    r = d.true_rank_merged
    cov = [int(((r >= 0) & (r < k)).sum()) for k in (1, 5, 20, 100, 300, 1000)]
    line = f'{run}: true group among the first 1/5/20/100/300/1000: {cov}'
    for L in (100, 1000):
        out = ~((r >= 0) & (r < L))
        vote = out & (d.rank_chosen < 0)
        verify = out & (d.rank_chosen >= 0) & (d.true_rank < 0)
        order = out & (d.true_rank >= 0)
        line += (f' | not in {L}: {int(out.sum())} = vote {int(vote.sum())} + verification {int(verify.sum())} + '
                 f'ordering {int(order.sum())}')
    print(line)
