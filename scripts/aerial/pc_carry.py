"""Thresholds calibrated on one map (not-in-map control: 0 and at most 2 answers), applied unchanged on a larger map:
found and wrong place on its normal run and answers on its control (tune part only).

    env -u PYTHONPATH uv run python scripts/aerial/pc_carry.py --calib pc-decide-h5000_single_dir_b512 \
        --apply pc-decide-h12500_p5_dir_b512 [pc-decide-...]

Inputs are the per-query score files of scripts/aerial/pc_decide.py. A threshold holds on the larger map if its
control there gives no more answers than the calibration allowed.
"""
import argparse

import numpy as np
import pandas as pd

from ellipse_recog.aerial.data import OUT

RULES = dict(bound=('log10_nfa', -1), bound_nolocal=('log10_nfa_nolocal', -1), gap1=('gap1', 1), gap10=('gap10', 1),
             tail=('tailz', 1), gumbel=('gumbel', 1), margin=('margin', 1))

ap = argparse.ArgumentParser()
ap.add_argument('--calib', required=True)
ap.add_argument('--apply', nargs='+', required=True)
ap.add_argument('--rules', nargs='+', default=['bound', 'gap1', 'gap10'])
a = ap.parse_args()
cal = pd.read_csv(f'{OUT}/results/{a.calib}.csv')
for name in a.apply:
    d = pd.read_csv(f'{OUT}/results/{name}.csv')
    print(f'--- thresholds of {a.calib} applied to {name}')
    for (st, B), x in d.groupby(['strip', 'B']):
        c = cal[(cal.strip == st) & (cal.B == B)]
        if not len(c):
            continue
        m, n = x[x.run == 'map'], x[x.run == 'control']
        pres = (int((m.present & m.true).sum()), int((m.present & m.wrong).sum()), int(n.present.sum()))
        line = f's{st} B={B:4d} true top {int(m.true.sum()):3d} | today found {pres[0]} wrong {pres[1]} control {pres[2]}'
        for r in a.rules:
            col, sign = RULES[r]
            sc = np.sort((sign * c[c.run == 'control'][col]).fillna(-np.inf).to_numpy())[::-1]
            for allowed in (0, 2):
                thr = sc[allowed] if len(sc) > allowed else -np.inf
                s_m = (sign * m[col]).fillna(-np.inf).to_numpy()
                s_n = (sign * n[col]).fillna(-np.inf).to_numpy()
                acc = s_m > thr
                line += (f' | {r}<= {allowed}: thr {thr:.2f} found {int((acc & m.true.to_numpy()).sum())} wrong '
                         f'{int((acc & m.wrong.to_numpy()).sum())} control {int((s_n > thr).sum())}')
        print(line)
