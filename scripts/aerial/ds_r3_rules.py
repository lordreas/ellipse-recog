"""Round 3, S3 (agent "desc"): the per-query tail rule at several levels, from the decision tables of ``ds_r3.py
decide --rule perq`` (labels and two-view acceptances; they do not depend on the one-view threshold) and the ordered
lists. p* of a query = the chance of its first score under the 1e-3 tail fitted on the rest of its own list.

    env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_r3_rules.py RUN:SEQ [...]
Output: results/ds-r3-rules.csv (one row per run, rule and level).
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_lib as D  # noqa: E402

LEVELS = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]


def pstar(score, t, N=300, q_u=0.9, away=50.0):
    out = np.ones(len(score))
    for k in range(len(score)):
        s = score[k, :N]
        far = np.hypot(*(t[k, :N] - t[k, 0]).T) > away
        v = s[1:][np.isfinite(s[1:]) & far[1:]]
        if len(v) < 20 or not np.isfinite(s[0]):
            continue
        u = float(np.quantile(v, q_u))
        beta = max(float((v[v > u] - u).mean()) if (v > u).any() else 0.0, 1e-6)
        out[k] = min(1.0, len(v) * (1 - q_u) * math.exp(-(s[0] - u) / beta))
    return out


def main():
    rows = []
    for arg in sys.argv[1:]:
        run, seq = arg.split(':')
        P = {}
        for suf in ('', '-nim'):
            z = np.load(f'{D.RES}/ds-dev-ord-{run}{suf}-rts.npz')
            P[suf] = pstar(z['score'], z['t'][..., :2]), z['score'][:, 0]
        df = pd.read_csv(f'{D.RES}/ni-ds-dev-{run}-perq-past.csv')
        cf = pd.read_csv(f'{D.RES}/ni-ds-dev-{run}-perq-past-nim.csv')
        tf, far = df.true_first.to_numpy(), (df.te > 15.0).to_numpy()
        rules = [(f'per-query tail {lv:g}', P[''][0] < lv, P['-nim'][0] < lv) for lv in LEVELS]
        rules.append(('fixed 74.75', P[''][1] > 74.75394213623343, P['-nim'][1] > 74.75394213623343))
        for lv in (1e-3, 1e-4):
            rules.append((f'fixed and per-query {lv:g}', (P[''][1] > 74.75394213623343) & (P[''][0] < lv),
                          (P['-nim'][1] > 74.75394213623343) & (P['-nim'][0] < lv)))
        for name, a1, c1 in rules:
            r = dict(run=run, seq=seq, rule=name)
            for part, acc, cacc in (('one_view', a1, c1), ('causal', a1 | df.two_views.to_numpy(),
                                                            c1 | cf.two_views.to_numpy())):
                r[part] = f'{int((acc & tf).sum())} / {int((acc & ~tf & ~far).sum())} / {int((acc & far).sum())} / ' \
                          f'{int(cacc.sum())}'
            rows.append(r)
    out = pd.DataFrame(rows)
    p = f'{D.RES}/ds-r3-rules.csv'
    old = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()
    if len(old):
        old = old[~old.run.isin(out.run)]
    pd.concat([old, out], ignore_index=True).to_csv(p, index=False)
    print(out.to_string(index=False))


if __name__ == '__main__':
    main()
