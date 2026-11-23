"""The bound across map sizes (decision study, tune part only; lead's question of 2026-11-23).

    env -u PYTHONPATH uv run python scripts/aerial/pc_bound.py --calib pc-decide-h5000_single_dir_b512 \
        --apply pc-decide-h12500_p5_dir_b512 pc-decide-h24800_p5o200_dir_b512

log10 NFA of ``core.decision.decide_nfa`` = log10(H * tail + local): H = the fits of all pieces of the query (checked),
tail = binomial tail of the top count with the chance p of the map, local = the sum over the 32 shifted poses of the top
group (no factor for the number of places tested). Here: (1) which term is larger for the best control answers; (2) a
variant with the local term multiplied by H / H_ref (H_ref = median H of the calibration map's control), i.e. the
local term counted once per place tested in proportion to the fits; threshold from the calibration control (0 and at
most 2 answers), applied unchanged to the larger maps (found, wrong place, control answers).
"""
import argparse

import numpy as np
import pandas as pd

from ellipse_recog.aerial.data import OUT

ap = argparse.ArgumentParser()
ap.add_argument('--calib', required=True)
ap.add_argument('--apply', nargs='+', required=True)
a = ap.parse_args()


def terms(d):
    lnfa, lbin = d.log10_nfa.to_numpy(), d.log10_nfa_nolocal.to_numpy()
    with np.errstate(divide='ignore', invalid='ignore'):
        loc = np.log10(np.maximum(10.0 ** lnfa - 10.0 ** lbin, 0.0))
    return lnfa, lbin, loc


def scaled(d, href):
    lnfa, lbin, loc = terms(d)
    lh = np.log10(d.fits.to_numpy().astype(float))
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.log10(10.0 ** lbin + 10.0 ** (loc + lh - np.log10(href)))


cal = pd.read_csv(f'{OUT}/results/{a.calib}.csv')
for (st, B), c in cal.groupby(['strip', 'B']):
    cc = c[c.run == 'control']
    href = float(cc.fits.median())
    lnfa, lbin, loc = terms(cc)
    top = np.argsort(lnfa)[:3]
    print(f's{st} B={B}: calibration control, the 3 best answers: log10 NFA {np.round(lnfa[top], 2).tolist()}, '
          f'binomial term {np.round(lbin[top], 2).tolist()}, local term {np.round(loc[top], 2).tolist()}')
    thr = {}
    for name, f in (('bound', lambda d: d.log10_nfa.to_numpy()), ('bound_scaled', lambda d: scaled(d, href))):
        sc = np.sort(-f(cc))[::-1]
        thr[name] = (sc[0], sc[2])
    for name in a.apply:
        d = pd.read_csv(f'{OUT}/results/{name}.csv')
        x = d[(d.strip == st) & (d.B == B)]
        m, n = x[x.run == 'map'], x[x.run == 'control']
        line = f'   {name}:'
        lnfa_n, lbin_n, loc_n = terms(n)
        tb = np.argsort(lnfa_n)[:1]
        line += f' best control answer: binomial {lbin_n[tb][0]:.2f}, local {loc_n[tb][0]:.2f};'
        for nm, f in (('bound', lambda d: d.log10_nfa.to_numpy()), ('bound_scaled', lambda d: scaled(d, href))):
            for k, t in zip((0, 2), thr[nm]):
                acc = -f(m) > t
                line += (f' {nm}<={k}: thr {t:.2f} found {int((acc & m.true.to_numpy()).sum())} wrong '
                         f'{int((acc & m.wrong.to_numpy()).sum())} control {int((-f(n) > t).sum())};')
        print(line)
