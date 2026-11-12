"""Tables of the floor-plan demo: F3 per run (``f3/<tag>_*.json``) and engine results per run
(``results/<variant>.csv``).

    env -u PYTHONPATH uv run python scripts/floorplan/tables.py --f3 C_ratio_r05 --engine C2_final
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from common import WORK


def f3_table(tag: str):
    rows = []
    for p in sorted((WORK / 'f3').glob(f'{tag}_floor_*.json')):
        d = json.loads(p.read_text())
        rows.append(dict(seq=d['seq'], map=d['map'], queries=d['queries'], n_med=d['n_median'],
                         n_ge15=round(d['n_ge15'], 2), fa_raw=round(d['fa03_raw_median'], 2),
                         fa_best=round(d['fa03_best_median'], 2), fa_3s=round(d['fa3s_raw_median'], 2),
                         chance_med=round(d['chance03_median'], 2), chance_mean=round(d['chance03_mean'], 2),
                         bound=round(d.get('bound_share', np.nan), 2), h_diag=round(d['h_est_median'], 2),
                         radius=d.get('radius')))
    df = pd.DataFrame(rows)
    print(f'F3 ({tag}): medians over queries; fa = found-again share at the true pose (raw = image scale)')
    print(df.to_string(index=False))
    return df


def engine_table(variant: str):
    d = pd.read_csv(WORK / 'results' / f'{variant}.csv')
    rows = []
    for (seq, mp), g in d.groupby(['seq', 'map'], sort=False):
        im = bool(g['in_map'].iloc[0])
        rows.append(dict(seq=seq, map=mp, part=g['part'].iloc[0], in_map=im, n=len(g), answered=int(g['answered'].sum()),
                         found=int(g['found'].sum()), wrong=int(g['wrong'].sum()),
                         best_group_correct=int(g['best_found'].sum()) if im else 0,
                         same_place=int(g['same_place'].sum()) if not im and 'same_place' in g else 0,
                         n_med=float(g['n'].median()), ms_med=round(float(g['time_ms'].median())),))
    df = pd.DataFrame(rows)
    print(f'engine ({variant}); best_group_correct = best group within 0.5 m / 5 deg (no rejection); '
          f'same_place = answer to another floor at the true x, y, heading')
    print(df.to_string(index=False))
    for part, g in df.groupby('part'):
        a = g[g.in_map]
        b = g[~g.in_map]
        print(f'  {part}: in map n {a.n.sum()} found {a.found.sum()} wrong {a.wrong.sum()} best-group-correct '
              f'{a.best_group_correct.sum()} | other floor n {b.n.sum()} answered {b.answered.sum()} '
              f'(same place {b.same_place.sum()})')
    return df


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--f3', nargs='*', default=[])
    ap.add_argument('--engine', nargs='*', default=[])
    a = ap.parse_args()
    for t in a.f3:
        f3_table(t)
    for v in a.engine:
        engine_table(v)
