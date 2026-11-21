"""Table of the distractor and mixed-map runs from the per-query files (answers in a copy counted per row).

    env -u PYTHONPATH uv run python scripts/aerial/distract_table.py 'aerial-report-D*' 'aerial-report-M*'
"""
from __future__ import annotations

import fnmatch
import json
import os
import sys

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
    print('| run | map km2 | copies | map landmarks | map tuples | map MB | queries | found 10 m | near | wrong place in the '
          'real part | answers in a copy | refused | candidates median / max | engine ms median / p95 |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for rid in ids:
        s = summ[rid]
        d = pd.read_csv(f'{RES}/{rid}.csv')
        copy = d['in_copy'].astype(bool) if 'in_copy' in d else pd.Series(False, index=d.index)
        wrong_real = d.wrong_place & ~copy
        print(f"| {rid} | {s['km2']:.0f} | {s.get('copies', 0)} | {s['map_landmarks']:,} | {s['map_tuples']:,} | "
              f"{s['map_mb']:.0f} | {len(d)} | {int(d.found.sum())} | {int(d.near.sum())} | {int(wrong_real.sum())} | "
              f"{int(copy.sum())} | {int((~d.answered).sum())} | {d.candidates.median():,.0f} / {d.candidates.max():,.0f} | "
              f"{d.engine_ms.median():.1f} / {d.engine_ms.quantile(0.95):.1f} |")


if __name__ == '__main__':
    main()
