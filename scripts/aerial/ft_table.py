"""Table of the night's runs (agent features) from the per-query files: found (10 m, 5 deg), near, wrong place,
true group first, candidates per query (median; after the direction test when on), the count of the true group and
the best count of a group more than 50 m from the truth (medians over the queries that have such a group; the counts
are those of the decision: with the direction test when it is on; '_geo' = the backend's count without it).

    env -u PYTHONPATH uv run python scripts/aerial/ft_table.py 'ft-tune-*' [more patterns]
"""
from __future__ import annotations

import fnmatch
import glob
import os
import sys

import numpy as np
import pandas as pd

R = '/home/leonard/git/ellipse-recog/data/work/demos/aerial/results'


def row(df: pd.DataFrame, rid: str) -> dict:
    t = df[df.true_count > 0] if 'true_count' in df else df.iloc[:0]
    w = df[df.wrong_count > 0] if 'wrong_count' in df else df.iloc[:0]
    cd = df.candidates_dir if 'candidates_dir' in df and (df.candidates_dir >= 0).any() else None
    return dict(run=rid, queries=len(df), found=int(df.found.sum()), near=int(df.near.sum()),
                wrong=int(df.wrong_place.sum()), first=int((df.true_rank == 0).sum()),
                verified=int((df.true_rank >= 0).sum()),
                cand=float(df.candidates.median()), cand_dir=float(cd.median()) if cd is not None else np.nan,
                true_cnt=float(t.true_count.median()) if len(t) else np.nan,
                wrong_cnt=float(w.wrong_count.median()) if len(w) else np.nan,
                true_geo=float(t.true_count_geo.median()) if len(t) else np.nan,
                wrong_geo=float(w.wrong_count_geo.median()) if len(w) else np.nan,
                ms=float(df.engine_ms.median()))


def main():
    pats = sys.argv[1:] or ['ft-tune-*']
    ids = sorted({os.path.basename(f)[:-4] for p in pats for f in glob.glob(f'{R}/*.csv')
                  if fnmatch.fnmatch(os.path.basename(f)[:-4], p)})
    rows = []
    for i in ids:
        r = row(pd.read_csv(f'{R}/{i}.csv'), i)
        js = f'{R}/{i}.json'
        if os.path.exists(js):
            import json
            j = json.load(open(js))
            r['tuples_km2'] = float(j.get('map_tuples', 0)) / max(float(j.get('km2', 1)), 1e-9)
        rows.append(r)
    t = pd.DataFrame(rows)
    with pd.option_context('display.width', 250, 'display.max_rows', 500):
        print(t.to_string(index=False, float_format=lambda v: f'{v:,.0f}' if abs(v) >= 100 else f'{v:.1f}'))


if __name__ == '__main__':
    main()
