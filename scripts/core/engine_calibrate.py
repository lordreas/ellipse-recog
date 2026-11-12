"""Acceptance line for an engine variant from its validation CSV (``scripts/core/engine_eval.py``).

Same procedure as for ``ours_vote``: the line ``count >= a + b N`` that accepts the most in-map queries at the
true place while lying at least ``margin`` times above the count of every group away from the true place
(more than 15 m; in-map and not-in-map queries). Uses the per-query columns ``top_count``, ``top_te``,
``far_count`` and ``n``.

    env -u PYTHONPATH uv run python scripts/core/engine_calibrate.py data/work/demos/boreas/results/2d_q20.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def calibrate(df: pd.DataFrame, margin: float = 1.5):
    n = df.n.to_numpy(float)
    top = df.top_count.fillna(0).to_numpy(float)
    ok = (df.top_te <= 15.0).to_numpy() & df.in_map.to_numpy()
    far = df.far_count.fillna(0).to_numpy(float)
    best = None
    for b in np.arange(0.0, 1.51, 0.01):
        # smallest a with margin over every far group: a + b n >= margin * far
        a = max(float(np.max(margin * far - b * n)), 0.0)
        a = np.ceil(a)
        thr = a + b * n
        found = int((ok & (top >= thr)).sum())
        wrong = int((~ok & (top >= thr)).sum())
        if best is None or found > best[2]:
            best = (a, round(b, 2), found, wrong)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv', type=Path, nargs='+')
    ap.add_argument('--margin', type=float, default=1.5)
    a = ap.parse_args()
    for p in a.csv:
        df = pd.read_csv(p)
        acc, slope, found, wrong = calibrate(df, a.margin)
        print(f'{p.stem}: count >= {acc:g} + {slope:g} N accepts {found} of {int(df.in_map.sum())} in-map queries at the '
              f'true place, {wrong} wrong (margin {a.margin})')


if __name__ == '__main__':
    main()
