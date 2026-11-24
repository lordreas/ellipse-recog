"""The three geometry-only rules side by side (tune part only): today's rule (ratio 1.5 and bound, 8 bins per piece),
gap1 and the bound with the local term scaled by H / H_ref (both at 128 bins per piece), each with the threshold of
the 100 km2 control (0 answers), at 100 / 625 / 2,460 km2: found, wrong place, control answers.

    env -u PYTHONPATH uv run python scripts/aerial/pc_rules.py
"""
import numpy as np
import pandas as pd

from ellipse_recog.aerial.data import OUT

R = f'{OUT}/results'
PASSES = [
    ('first pass (direction)', 0, 'h5000_single_dir_b512', 'h12500_p5_dir_b512', 'h24800_p5o200_dir_b512'),
    ('first pass (direction)', 3, 'h5000_single_dir_b512', 'h12500_p5_dir_b512', 'h24800_p5o200_dir_b512'),
    ('second pass (dense count)', 0, 'h5000_single_dircd12k_b512', 'h12500_p5_dircd12k_b512',
     'h24800_p5o200_dircd12k_b512'),
    ('second pass (dense count, query cap 4,096)', 3, 'h5000_single_dircd12kq4k_b512', 'h12500_p5_dircd12kq4k_b512',
     'h24800_p5o200_dircd12kq4k_b512'),
    ('third pass (dense count, tolerance 2.5 m)', 0, 'h5000_single_dircd12k_h25_b512', 'h12500_p5_dircd12k_h25_b512',
     'h24800_p5o200_dircd12k_h25_b512'),
    ('third pass (dense count, cap 4,096, tolerance 3 m)', 3, 'h5000_single_dircd12kq4k_h30_b512',
     'h12500_p5_dircd12kq4k_h30_b512', 'h24800_p5o200_dircd12kq4k_h30_b512'),
]


def load(tag):
    try:
        return pd.read_csv(f'{R}/pc-decide-{tag}.csv')
    except FileNotFoundError:
        return None


def scaled(d, href):
    lnfa, lbin = d.log10_nfa.to_numpy(), d.log10_nfa_nolocal.to_numpy()
    with np.errstate(divide='ignore', invalid='ignore'):
        loc = np.log10(np.maximum(10.0 ** lnfa - 10.0 ** lbin, 0.0))
        return np.log10(10.0 ** lbin + 10.0 ** (loc + np.log10(d.fits.to_numpy().astype(float)) - np.log10(href)))


print('| Pass | Query | Map | today (8 bins): found / wrong / control | gap1 (128 bins) | scaled bound (128 bins) |')
print('|---|---|---|---|---|---|')
for name, st, t100, t625, t2460 in PASSES:
    cal = load(t100)
    if cal is None:
        continue
    c = cal[(cal.strip == st) & (cal.B == 128) & (cal.run == 'control')]
    href = float(c.fits.median())
    thr_gap = np.sort(c.gap1.fillna(-np.inf).to_numpy())[::-1][0]
    thr_b = np.sort(-scaled(c, href))[::-1][0]
    for area, tag in (('100 km2', t100), ('625 km2', t625), ('2,460 km2', t2460)):
        d = load(tag)
        if d is None:
            continue
        x = d[d.strip == st]
        m8, n8 = x[(x.B == 8) & (x.run == 'map')], x[(x.B == 8) & (x.run == 'control')]
        m, n = x[(x.B == 128) & (x.run == 'map')], x[(x.B == 128) & (x.run == 'control')]
        today = f'{int((m8.present & m8.true).sum())} / {int((m8.present & m8.wrong).sum())} / {int(n8.present.sum())}'
        ag, an = m.gap1.fillna(-np.inf) > thr_gap, n.gap1.fillna(-np.inf) > thr_gap
        gap = f'{int((ag & m.true).sum())} / {int((ag & m.wrong).sum())} / {int(an.sum())}'
        bm, bn = -scaled(m, href) > thr_b, -scaled(n, href) > thr_b
        bnd = f'{int((bm & m.true.to_numpy()).sum())} / {int((bm & m.wrong.to_numpy()).sum())} / {int(bn.sum())}'
        print(f'| {name} | {"images" if st == 0 else "strips"} | {area} | {today} | {gap} | {bnd} |')
    print(f'(thresholds of {t100}, strip {st}: gap1 > {thr_gap:.0f}, scaled bound -log10 NFA > {thr_b:.2f}, '
          f'H_ref = {href:.0f} fits)')
