"""Identity check of an engine change with the option off: the stored runs against a rerun, row by row.

    env -u PYTHONPATH uv run python scripts/aerial/identity_check.py aerial-tune aerial-tune-ident
Compares every aerial-tune-{A,B}-* file with aerial-tune-ident-{A,B}-*: same frames, same status (answered, found,
wrong place), largest difference of the answer position.
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

WORK = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
RES = f'{WORK}/demos/aerial/results'


def main():
    a, b = sys.argv[1], sys.argv[2]
    tot = same = 0
    worst = 0.0
    for f in sorted(glob.glob(f'{RES}/{a}-[AB]-*.csv')):
        g = f.replace(f'/{a}-', f'/{b}-')
        if not os.path.exists(g):
            print('missing', os.path.basename(g))
            continue
        x, y = pd.read_csv(f), pd.read_csv(g)
        ok = len(x) == len(y) and (x.frame.values == y.frame.values).all()
        st = ['answered', 'found', 'wrong_place']
        eq = (x[st].values == y[st].values).all(1) if ok else np.zeros(len(x), bool)
        both = x.answered.values & y.answered.values if ok else np.zeros(len(x), bool)
        d = float(np.nanmax(np.abs(x.te.values[both] - y.te.values[both]))) if both.any() else 0.0
        worst = max(worst, d)
        tot += len(x)
        same += int(eq.sum())
        print(f'{os.path.basename(f)[:-4]}: {int(eq.sum())} of {len(x)} rows with the same status; '
              f'largest difference of the error to the truth {d:.2e} m')
    print(f'TOTAL {same} of {tot} rows with the same status; largest difference {worst:.2e} m')


if __name__ == '__main__':
    main()
