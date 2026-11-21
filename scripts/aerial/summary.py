"""Markdown table of aerial runs, recomputed from the per-query result files (not from summary.json).

    env -u PYTHONPATH uv run python scripts/aerial/summary.py aerial-report-...  [more run ids or globs]
"""
from __future__ import annotations

import fnmatch
import json
import os
import sys

import numpy as np
import pandas as pd

WORK = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
RES = f'{WORK}/demos/aerial/results'


def main():
    summ = json.load(open(f'{RES}/summary.json'))
    import glob as _g                                     # per-run files win (written by every run since part 3)
    for f in _g.glob(f'{RES}/aerial-*.json'):
        summ[os.path.basename(f)[:-5]] = json.load(open(f))
    ids = []
    for pat in sys.argv[1:]:
        ids += sorted(k for k in summ if fnmatch.fnmatch(k, pat))
    print('| run | map | km2 | queries | landmarks | found 10 m | 5 m | 25 m | near | wrong place | refused | '
          'true group first | candidates | engine ms | map MB/km2 |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for rid in ids:
        s = summ[rid]
        df = pd.read_csv(f'{RES}/{rid}.csv')
        print(f"| {rid} | {s['map']} | {s['km2']:.0f} | {len(df)} | {df.n.median():.0f} | {int(df.found.sum())} | "
              f"{int(df.found_5.sum())} | {int(df.found_25.sum())} | {int(df.near.sum())} | {int(df.wrong_place.sum())} | "
              f"{int((~df.answered).sum())} | {int((df.true_rank == 0).sum())} | {df.candidates.median():.0f} | "
              f"{df.engine_ms.median():.1f} | {s['map_mb_per_km2']:.3f} |")


if __name__ == '__main__':
    main()
