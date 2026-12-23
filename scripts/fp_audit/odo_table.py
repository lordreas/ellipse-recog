"""False-answer audit, section 10.1 (docs/fp_audit.md): tables of odo_windows.pkl (odo_check.py all).

Bad window: a view of the accumulated window is more than 2 m from its true place relative to the query scan
(ground truth, evaluator side). Checks without ground truth: (A) the speed of the GICP odometry (step length over the
scan time difference) changes by more than a factor 1.5 between two successive scan steps of the window, both
faster than 2 m/s; (D) two successive scan steps both faster than 1.5 times the step before them
(a step of double length that persists; a single long step is a scan whose stamp is one period late); (C) the
window holds a missing scan (time step above 1.5 times the median); (B) the accumulated answer is more
than 2 m or 5 deg from the single-scan pick of the same scan.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fp_frames as F  # noqa: E402

x = pd.read_pickle(F.OUT / 'odo_windows.pkl')
f = F.load()
u = f[f['set'].str.startswith('rt_') & (f['row'] == 'ours_uf')][['set', 'seq', 'stamp', 'est']]
x = x.merge(u.rename(columns={'est': 'est_single'}), on=['set', 'seq', 'stamp'], how='left')
a = f[f['set'].str.startswith('rt_') & (f['row'] == 'ours_ufa')][['set', 'seq', 'stamp', 'est', 'answered']]
x = x.merge(a, on=['set', 'seq', 'stamp'], how='left')


def dpose(A, B):
    if A is None or B is None or (isinstance(A, float)) or (isinstance(B, float)):
        return np.inf, np.inf
    A, B = np.asarray(A, float).reshape(4, 4), np.asarray(B, float).reshape(4, 4)
    R = A[:3, :3].T @ B[:3, :3]
    return np.linalg.norm(A[:3, 3] - B[:3, 3]), np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


d = np.array([dpose(p, q) for p, q in zip(x['est'], x['est_single'])])
x['bad'] = x['max_off'] > 2.0
x['A'] = x['speed_jump'] > 1.5
x['C'] = x['gap']
x['D'] = x['persist']
x['B'] = (d[:, 0] > 2.0) | (d[:, 1] > 5.0)
x['lab2'] = x['lab'].where(x['lab'].isin(['found', 'near', 'wrong']), 'no answer')
x['inmap'] = x['d_map'] <= 5.0
print('bad windows', int(x['bad'].sum()), 'of', len(x))
print(pd.crosstab([x['set'], x['bad']], x['lab2']).to_string())
print('\nin-map queries (truth within 5 m of the map drive): found share, good against bad window')
for s, g in x[x['inmap']].groupby('set'):
    gg, bb = g[~g['bad']], g[g['bad']]
    print(f"{s}: good {len(gg)} found {100 * (gg['lab'] == 'found').mean():.1f} %; bad {len(bb)} "
          f"found {100 * (bb['lab'] == 'found').mean():.1f} % near {int((bb['lab'] == 'near').sum())}")
print('\nchecks without ground truth (answered queries only)')
y = x[x['lab'].isin(['found', 'near', 'wrong'])]
for c in ('A', 'B', 'C', 'D'):
    print(f'check {c}: catches bad windows {int((y[c] & y["bad"]).sum())} of {int(y["bad"].sum())}; '
          f'near {int((y[c] & (y["lab"] == "near")).sum())} of {int((y["lab"] == "near").sum())}; '
          f'wrong {int((y[c] & (y["lab"] == "wrong")).sum())} of {int((y["lab"] == "wrong").sum())}')
    for s in ('rt_glen', 'rt_short'):
        z = y[y['set'] == s]
        print(f'   {s}: refuses {int((z[c] & (z["lab"] == "found")).sum())} of {int((z["lab"] == "found").sum())} found, '
              f'{int((z[c] & (z["lab"] != "found")).sum())} of {int((z["lab"] != "found").sum())} near or wrong')
w = x[(x['set'] == 'rt_l1204') & (x['lab'] == 'wrong')]
print(w[['seq', 'frame', 'max_off', 'ratio', 'speed_jump', 'A', 'B', 'C', 'D']].to_string())
for c in ('A', 'D'):
    print(f'bad windows, check {c}, all sets:', int((x['bad'] & x[c]).sum()), 'of', int(x['bad'].sum()),
          f'; good windows flagged by {c}:', int((~x['bad'] & x[c]).sum()), 'of', int((~x['bad']).sum()))
    for s, g in x.groupby('set'):
        print(f'   {s}: bad {int((g["bad"] & g[c]).sum())} of {int(g["bad"].sum())}; good flagged '
              f'{int((~g["bad"] & g[c]).sum())} of {int((~g["bad"]).sum())}')
