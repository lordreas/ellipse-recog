"""Zero-wrong acceptance lines from an open-acceptance run (tune part): for slopes b, the smallest a with
count >= a + b N above every wrong answer (in-map wrong and out-of-map answered), and the queries found.
Also the same with a ratio rule count >= r * count_other (best group at another pose, engine stats).

    env -u PYTHONPATH uv run python scripts/vigor/g4_calib.py results/<tag>__tune.csv [...]
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd


def lines(d, ratio=None):
    a = d[d.answered]
    if ratio is not None and 'count_other' in a:
        a = a[(a['count'] >= ratio * a['count_other'].fillna(0))]
    w, fo = a[~a.found], a[a.found]
    out = []
    for b in (0, 0.1, 0.2, 0.3, 0.4, 0.5):
        amin = float(np.max(w['count'] - b * w.n) + 1) if len(w) else 0.0
        out.append((b, round(amin, 1), int((fo['count'] >= amin + b * fo.n).sum())))
    return len(fo), out


def main():
    for f in sys.argv[1:]:
        d = pd.read_csv(f)
        n_open, out = lines(d)
        best = max(out, key=lambda z: z[2])
        print(f'{f}: open found {n_open}, true group present {int((d["true_rank"] >= 0).sum()) if "true_rank" in d else "-"}; '
              f'best zero-wrong line {best}; all {out}')
        if 'count_other' in d and d['count_other'].notna().any():
            for r in (1.2, 1.5, 2.0):
                n_open, out = lines(d, r)
                best = max(out, key=lambda z: z[2])
                print(f'   ratio >= {r}: found before line {n_open}, best zero-wrong line {best}')


if __name__ == '__main__':
    main()
