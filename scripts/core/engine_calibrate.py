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


def calibrate_exact(df: pd.DataFrame, margin: float = 1.5):
    """The procedure of ``ours_vote`` (``scripts/bench/vote_first.py``): accepted at the true pose = top group
    within 2 m and 5 deg of the truth (in-map queries); false groups = groups of in-map queries farther than
    15 m and EVERY group of a not-in-map query (set E); the line ``count >= a + b N`` (a whole number, b in
    steps of 0.01) that accepts the most top groups at the true pose with a margin of at least ``margin``
    over every false group. Needs the columns ``top_count``, ``top_te``, ``top_re``, ``far_count``, ``n``."""
    n = df.n.to_numpy(float)
    top = df.top_count.fillna(0).to_numpy(float)
    inmap = df.in_map.to_numpy()
    true = inmap & (df.top_te <= 2.0).to_numpy() & (df.top_re <= 5.0).to_numpy()
    false_max = np.where(inmap, df.far_count.fillna(0), df.top_count.fillna(0)).astype(float)
    best = None
    for b in np.arange(0.0, 1.51, 0.01):
        a = np.ceil(max(float(np.max(margin * false_max - b * n)), 0.0))
        thr = a + b * n
        acc = top >= thr
        found = int((acc & true).sum())
        if best is None or found > best['true']:
            m = float(np.min(thr[false_max > 0] / false_max[false_max > 0])) if (false_max > 0).any() else np.inf
            best = dict(a=float(a), b=round(float(b), 2), true=found, margin=m,
                        near=int((acc & inmap & ~true & (df.top_te <= 15).to_numpy()).sum()),
                        false=int((acc & ~true & ~((df.top_te <= 15).to_numpy() & inmap)).sum()),
                        per_set={s_: int((acc & true & (df.set == s_).to_numpy()).sum()) for s_ in sorted(df.set.unique())})
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv', type=Path, nargs='+')
    ap.add_argument('--margin', type=float, default=1.5)
    a = ap.parse_args()
    for p in a.csv:
        df = pd.read_csv(p)
        if 'top_re' in df:
            r = calibrate_exact(df, a.margin)
            print(f"{p.stem} (procedure of ours_vote): count >= {r['a']:g} + {r['b']:g} N accepts {r['true']} at the true "
                  f"pose (2 m, 5 deg), {r['near']} near (< 15 m), {r['false']} false; margin {r['margin']:.2f}; "
                  f"per set {r['per_set']}")
        acc, slope, found, wrong = calibrate(df, a.margin)
        print(f'{p.stem}: count >= {acc:g} + {slope:g} N accepts {found} of {int(df.in_map.sum())} in-map queries at the '
              f'true place, {wrong} wrong (margin {a.margin})')


if __name__ == '__main__':
    main()
