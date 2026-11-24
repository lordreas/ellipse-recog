"""Counts of the report-part runs (second pass; thresholds frozen on tune, no choice on report data):
today's rule at 8 bins per piece, the scaled bound at 128 bins with the threshold of the TUNE 100 km2 control, and the
ORACLE coverage of the hypothesis lists (true group among the first 1, 5, 20, 100, 300, 1,000).

    env -u PYTHONPATH uv run python scripts/aerial/pc_report_table.py
"""
import os

import numpy as np
import pandas as pd

from ellipse_recog.aerial.data import OUT

R = f'{OUT}/results'
ROWS = [(0, 'dircd12k', 'pc-decide-h5000_single_dircd12k_b512'), (3, 'dircd12kq4k', 'pc-decide-h5000_single_dircd12kq4k_b512')]
MAPS = [('100 km2', 'B5km-single', '-nimmap', 'h5000_single'), ('625 km2', 'B12.5km-P5', '', 'h12500_p5'),
        ('2,460 km2', 'B24.8km-P5o200', '', 'h24800_p5o200')]


def csv(name):
    p = f'{R}/{name}.csv'
    return pd.read_csv(p) if os.path.exists(p) else None


def scaled(d, href):
    lnfa, lbin = d.log10_nfa.to_numpy(), d.log10_nfa_nolocal.to_numpy()
    with np.errstate(divide='ignore', invalid='ignore'):
        loc = np.log10(np.maximum(10.0 ** lnfa - 10.0 ** lbin, 0.0))
        return -np.log10(10.0 ** lbin + 10.0 ** (loc + np.log10(d.fits.to_numpy().astype(float)) - np.log10(href)))


print('| Query | Map | today (8 bins): found / near / wrong / control answers | scaled bound (128 bins): found / wrong / '
      'control | true group in the first 1 / 5 / 20 / 100 / 300 / 1,000 |')
print('|---|---|---|---|---|')
for st, var, calib in ROWS:
    c = pd.read_csv(f'{R}/{calib}.csv')
    c = c[(c.strip == st) & (c.B == 128) & (c.run == 'control')]
    href = float(c.fits.median())
    thr = np.sort(scaled(c, href))[::-1][0]
    for area, m, ctl, tag in MAPS:
        d8 = csv(f'pc-report-{m}-{var}-g8-s{st}')
        if d8 is None:
            continue
        n8 = csv(f'pc-report-{m}-{var}{ctl}-g8-s{st}' if ctl else f'pc-report-{m}-{var}-g8-s{st}-nim')
        today = (f'{int(d8.found.sum())} / {int(d8.near.sum())} / {int(d8.wrong_place.sum())} / '
                 f'{int(n8.answered.sum()) if n8 is not None else "-"}')
        sb = '-'
        p = f'{R}/pc-decide-rep_{tag}_{var}-s{st}.csv'
        if os.path.exists(p):
            x = pd.read_csv(p)
            x = x[(x.strip == st) & (x.B == 128)]
            mm, nn = x[x.run == 'map'], x[x.run == 'control']
            acc, accn = scaled(mm, href) > thr, scaled(nn, href) > thr
            sb = f'{int((acc & mm.true.to_numpy()).sum())} / {int((acc & mm.wrong.to_numpy()).sum())} / {int(accn.sum())}'
        d = csv(f'pc-report-{m}-{var}-g512-s{st}')
        cov = '-'
        if d is not None:
            r = d.true_rank_merged
            cov = ' / '.join(str(int(((r >= 0) & (r < k)).sum())) for k in (1, 5, 20, 100, 300, 1000))
        print(f'| {"images" if st == 0 else "strips"} | {area} | {today} | {sb} | {cov} |')
    print(f'(threshold of {calib}: scaled bound -log10 NFA > {thr:.2f}, H_ref = {href:.0f}; 203 report queries)')
