"""Round 10: compare two vote lists (same frames): share of the best 300 bins of run A found in run B (same bin
within 1 m and 1 deg), equal vote counts of the first bins, for the full and the control list.

    env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_r10_cmp.py r10-a-AMvalley01 r10-b-AMvalley01
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_lib as D  # noqa: E402


def main():
    ra, rb = sys.argv[1:3]
    for suf in ('', '-nim'):
        A = np.load(f'{D.RES}/ds-dev-hyp1000-{ra}{suf}.npz')
        B = np.load(f'{D.RES}/ds-dev-hyp1000-{rb}{suf}.npz')
        fa, fb = list(A['frame']), list(B['frame'])
        found, tot, first = 0, 0, 0
        for ka, f in enumerate(fa):
            if f not in fb:
                continue
            kb = fb.index(f)
            ta, tb = A['t'][ka, :300, :2], B['t'][kb, :1000, :2]
            ha, hb = A['head'][ka, :300], B['head'][kb, :1000]
            va, vb = A['votes'][ka, :300], B['votes'][kb, :1000]
            m = np.isfinite(ha)
            d = np.hypot(ta[m, None, 0] - tb[None, :, 0], ta[m, None, 1] - tb[None, :, 1])
            dh = np.abs((ha[m, None] - hb[None] + np.pi) % (2 * np.pi) - np.pi)
            hit = ((d < 1.0) & (dh < np.radians(1.0)) & (va[m, None] == vb[None])).any(1)
            found += int(hit.sum())
            tot += int(m.sum())
            first += int(np.hypot(*(ta[0] - tb[0])) < 1.0 and va[0] == vb[0])
        print(f'{suf or "full"}: {found} of {tot} best-300 bins of {ra} in {rb}; first bin equal {first} of {len(fa)}')


if __name__ == '__main__':
    main()
