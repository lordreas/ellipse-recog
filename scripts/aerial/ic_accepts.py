"""Image check: every wrong place and every control acceptance of a protocol run, with its place and score.

    env -u PYTHONPATH uv run python scripts/aerial/ic_accepts.py <id> <control id> [N ...]
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

RES = '/home/leonard/git/ellipse-recog/data/work/demos/aerial/results'


def main():
    rid, ctl = sys.argv[1], sys.argv[2]
    Ns = [int(x) for x in sys.argv[3:]] or [100, 300, 1000]
    for lst, kind in ((rid, 'in-map list'), (ctl, 'control list')):
        z = np.load(f'{RES}/ic-scores-h1000-{lst}-gpu05.npz')
        for n in Ns:
            p = f'{RES}/ic-h1000-{lst}-gpu05-mean_z-thrall100-n{n}.csv'
            try:
                df = pd.read_csv(p)
            except FileNotFoundError:
                continue
            for _, r in df[df.wrong_place].iterrows():
                k = int(np.flatnonzero(z['frame'] == r.frame)[0])
                t = z['t'][k, int(r.chosen), :2]
                print(f'{kind} N={n}: WRONG/CONTROL accepted: frame {int(r.frame)}, hypothesis rank {int(r.chosen)}, '
                      f'mean z {r.score:.3f} (threshold {r.thr:.3f}), {r.te / 1000:.1f} km from the truth, '
                      f'place E {t[0]:.0f} N {t[1]:.0f} m')
            for _, r in df[df.nim_accepted].iterrows():
                k = int(np.flatnonzero(z['frame'] == r.frame)[0])
                t = z['t'][k, int(r.nim_chosen), :2]
                print(f'{kind} N={n}: own control accepted: frame {int(r.frame)}, hypothesis rank {int(r.nim_chosen)}, '
                      f'mean z {r.nim_score:.3f}, place E {t[0]:.0f} N {t[1]:.0f} m')


if __name__ == '__main__':
    main()
