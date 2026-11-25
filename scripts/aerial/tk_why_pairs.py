"""ORACLE: why do the pairs gain on the triples as the map grows (lead's point 5 of 2026-11-25 01:15; tune part,
diagnosis only). Per map size: the queries whose true place is among the best 300 (tail order) of the pair list only,
of the triple list only, of both; for each group the median votes of the true bin and of the 512th chosen bin of the
piece of the truth (results/tk-votes-<name>.csv of scripts/aerial/tk_votes.py), for pairs and triples.

    env -u PYTHONPATH uv run python scripts/aerial/tk_why_pairs.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tk_cover import first_true  # noqa: E402

OUT = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work') + '/demos/aerial'
R = f'{OUT}/results'
CASES = [  # map, truth tag, pair list, triple list, pair votes, triple votes
    ('100 km2', 'tk_h5000_single_k3-fit', 'tk-tune-B5km-single-k2-rel01-key', 'tk-tune-B5km-single-k3-fit',
     'tk_h5000_single_k2-rel01-key', 'tk_h5000_single_k3-fit'),
    ('625 km2', 'tk_h12500_p5_k2-rel01-key', 'tk-tune-B12.5km-P5-k2-rel01-key', 'tk-ref-B12.5km-P5-dircd12k-h25',
     'tk_h12500_p5_k2-rel01-key', 'pc-tune-B12.5km-P5-dircd12k-h25'),
    ('2,460 km2', 'tk_h24800_p5o200_k2-rel01-key', 'tk-tune-B24.8km-P5o200-k2-rel01-key',
     'pc-tune-B24.8km-P5o200-dircd12k-h25', 'tk_h24800_p5o200_k2-rel01-key', 'pc-tune-B24.8km-P5o200-dircd12k-h25'),
]


def main():
    for name, tag, lp, lt, vp, vt in CASES:
        qz = np.load(f'{OUT}/pieces_runs/{tag}/s0/queries.npz')
        rp = first_true(f'{R}/pc-hyp1000-{lp}-g512-s0-ordnfa.npz', qz)
        rt = first_true(f'{R}/pc-hyp1000-{lt}-g512-s0-ordnfa.npz', qz)
        P = pd.read_csv(f'{R}/tk-votes-{vp}.csv').set_index('frame')
        T = pd.read_csv(f'{R}/tk-votes-{vt}.csv').set_index('frame')
        fr = sorted(set(rp) & set(rt) & set(P.index) & set(T.index))
        groups = {'pairs only': [f for f in fr if rp[f] < 300 <= rt[f]],
                  'triples only': [f for f in fr if rt[f] < 300 <= rp[f]],
                  'both': [f for f in fr if rp[f] < 300 and rt[f] < 300]}
        print(f'{name} ({len(fr)} queries):')
        for g, fs in groups.items():
            if not fs:
                print(f'  {g}: 0')
                continue
            m = lambda D, c: float(D.loc[fs, c].median())  # noqa: E731
            print(f'  {g}: {len(fs)} queries; pairs true / 512th bin {m(P, "votes_true"):.1f} / {m(P, "votes_last"):.1f}, '
                  f'verified {int(P.loc[fs, "verified"].sum())}; triples {m(T, "votes_true"):.1f} / '
                  f'{m(T, "votes_last"):.1f}, verified {int(T.loc[fs, "verified"].sum())}')


if __name__ == '__main__':
    main()
