"""Table of the corner vote rules (brief "dims", the lead's question of 2026-11-24 23:40; ORACLE on the true side):
for each construction and tolerance, per rule (tuples = today's vote; a = distinct query corners; b = distinct
(query corner, map corner) pairs; c = distinct first corners A of the ordered query tuples): the 512th chosen chance bin
of a piece (median over queries), the true bin's value for found and lost queries (median), the predicted queries with
the true bin verified at 512 and 2,048 bins per piece.

    env -u PYTHONPATH uv run python scripts/aerial/dm_rules_table.py --tags rl_k3 rl_k4c0
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dm_vote as V  # noqa: E402

from ellipse_recog.aerial.data import OUT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', nargs='+', default=['rl_k3', 'rl_k4c0'])
    a = ap.parse_args()
    frames = pd.read_csv(f'{OUT}/results/{V.REF}.csv').frame.astype(int).to_numpy()
    rows = []
    for tag in a.tags:
        T = pd.read_csv(f'{OUT}/diag/dm_true_{tag}.csv')
        R, files = V.load_chance(tag)
        if not R:
            continue
        qids = sorted({k[-1] for res in R for k in res if k[0] == 'cand'})
        for (v, r, an), tt in T[T.votes_a.notna()].groupby(['variant', 'r', 'a']):
            tt = tt.set_index('frame')
            for rule in ('tuples', 'a', 'b', 'c'):
                V.CH[0] = 'chosen' if rule == 'tuples' else 'chosen_' + rule
                V.VT[0] = 'votes_true' if rule == 'tuples' else 'votes_' + rule
                if not any((V.CH[0], v, r, an, qids[0]) in res for res in R):
                    continue
                ver = {512: 0, 2048: 0}
                thr = []
                for qi, fr in enumerate(frames):
                    qs = qids[int(np.argmin(np.abs(np.array(qids) - qi)))]
                    nb, vmin, allv = V.tail_counts(R, v, r, an, qs)
                    tv = int(tt.loc[fr, V.VT[0]])
                    for B in ver:
                        ver[B] += int(V.verified(tv, nb, vmin, allv, B)[0])
                    thr.append(V.threshold(nb, vmin, allv))
                rows.append(dict(tag=tag, variant=v, r=r, a=an, rule=rule, blocks=len(R), chance_queries=len(qids),
                                 bin512_med=float(np.nanmedian(thr)),
                                 true_found_med=float(tt[tt.in300][V.VT[0]].median()),
                                 true_lost_med=float(tt[~tt.in300][V.VT[0]].median()),
                                 verified_512=ver[512], verified_2048=ver[2048]))
    df = pd.DataFrame(rows)
    df.to_csv(f'{OUT}/diag/dm_rules_table.csv', index=False)
    pd.set_option('display.width', 200)
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
