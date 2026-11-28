"""Round 4, B1 table (agent "desc"): true tuples against chance candidates per flight and density.

    env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_r4_b1_table.py
Output: results/ds-r4-b1-summary.csv and markdown on stdout. True: median per query (all queries) and the share of
queries with at least 3 true tuples; chance: median per query of the candidates in 1 km2, times 625 (the 625 km2 map).
"""
from __future__ import annotations

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_lib as D  # noqa: E402

SEQS = ['AMtown01-tune', 'AMtown02', 'AMvalley01']


def main():
    rows = []
    for k in (12, 30):
        for s in SEQS:
            d = pd.read_csv(f'{D.RES}/ds-r4-b1-{s}-{k}k.csv')
            c = d.dropna(subset=['c3_m8_dir'])
            for take in (8, 16):
                for tup, tcol, ccol in (('triples (cap 4,096)', f't3cap_m{take}', f'c3_m{take}'),
                                        ('pairs', f't2_m{take}', f'c2_m{take}')):
                    r = dict(k=k, seq=s, map_take=take, tuple=tup, corners=float(d.n.median()),
                             repeated=float(d.repeated.median()), q_tuples=float(d['q_triples_capped' if 'tri' in tup
                                                                                     else 'q_pairs'].median()))
                    for lvl, suf in (('dir', ''), ('1/8', '_c8'), ('1/64', '_c64')):
                        t = d[f'{tcol}{suf}'] if suf else d[tcol]
                        ch = c[f'{ccol}_{"dir" if not suf else suf[1:]}'] * 625.0
                        r[f'true_{lvl}'] = float(t.median())
                        r[f'true3_{lvl}'] = float((t >= 3).mean())
                        r[f'chance625_{lvl}'] = float(ch.median())
                        r[f'ratio_{lvl}'] = float(t.median() / max(ch.median(), 1e-9))
                    rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(f'{D.RES}/ds-r4-b1-summary.csv', index=False)
    print('| Corners per km2 | Flight | Map take | Tuples | True, direction (share >= 3) | True with code 1/8 | '
          'True with code 1/64 | Chance at 625 km2: direction / 1/8 / 1/64 | True per chance at 1/8 (x 1e-6) |')
    print('|---|---|---|---|---|---|---|---|---|')
    for _, r in df.iterrows():
        print(f"| {r.k},000 | {r.seq} | {r.map_take} | {r.tuple} | {r['true_dir']:.0f} ({r['true3_dir']:.2f}) | "
              f"{r['true_1/8']:.0f} ({r['true3_1/8']:.2f}) | {r['true_1/64']:.0f} ({r['true3_1/64']:.2f}) | "
              f"{r['chance625_dir'] / 1e6:.0f} M / {r['chance625_1/8'] / 1e6:.2f} M / {r['chance625_1/64'] / 1e3:.1f} k | "
              f"{r['ratio_1/8'] * 1e6:.1f} |")


if __name__ == '__main__':
    main()
