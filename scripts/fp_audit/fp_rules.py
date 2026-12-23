"""False-answer audit (docs/fp_audit.md): offline re-decision of the stored rows under candidate rules.

  fp_rules.py table [--locked]     found / near / wrong per set for every candidate (development sets; --locked: the
                                   locked sets, once, after the choice)

Rules change only the decision; the stored count s, lead g and the map-only files are used as they are. Candidates
that need new values (split counts by landmark type) read the outputs of objcount.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'lidar_benchmarks'))
import fp_frames as F  # noqa: E402
import map_null as MN  # noqa: E402

MN.groups = lru_cache(maxsize=None)(MN.groups)     # the block-map groups are read once per data set

DEV_SETS = ['dev_kitti', 'dev_mulran_lc', 'dev_mulran_xs', 'dev_nclt', 'rt_glen', 'rt_short']
LOCKED_SETS = ['kgl', 'klc', 'mlc', 'mxs', 'nclt', 'sejong', 'rt_farm', 'rt_farm_control', 'rt_freeway', 'rt_l0718',
               'rt_l0806', 'rt_l1204']
DATA = {'dev_kitti': 'kitti', 'dev_mulran_lc': 'mulran', 'dev_mulran_xs': 'mulran', 'dev_nclt': 'nclt', 'kgl': 'kitti',
        'klc': 'kitti', 'mlc': 'mulran', 'mxs': 'mulran', 'nclt': 'nclt', 'sejong': 'mulran'}
MODE = {'ours_uf': ('final', 20), 'ours_ufa': ('final_accrw', 100)}
RT_STATS = {'ours_uf': [F.RT_OLD / 'stats', F.RT_FULL / 'stats'], 'ours_ufa': [F.RT_FULL / 'stats']}


@lru_cache(maxsize=None)
def sample(set_, row, mkey, drop=30.0):
    """(best, lead) of the map views of one map (the simulated rule with exclusion radius `drop`)."""
    if set_.startswith('rt_'):
        suf = '_final.npz' if row == 'ours_uf' else '_final_accrw.npz'
        key = mkey
        f = next(d / f'{key}{suf}' for d in RT_STATS[row] if (d / f'{key}{suf}').exists())
        r = MN.file_rule(np.load(f), drop, window=row == 'ours_ufa')
        ok = np.isfinite(r['best'])
        return r['best'][ok], r['lead'][ok]
    mode, _ = MODE[row]
    MN.set_mode(mode)
    try:
        b = MN.bg(DATA[set_], mkey, drop)
    finally:
        MN.set_mode('')
    return b['best'], b['lead']


def scores(f, q=0.9, drop=30.0, kind='lomax'):
    """S, G of the rows of f under the tail form (q, kind) and the exclusion radius drop; maps below the minimum of
    views: 0."""
    S, G = np.zeros(len(f)), np.zeros(len(f))
    for (st, row, mk), idx in f.groupby(['set', 'row', 'mkey']).groups.items():
        if mk in ('None', 'nan') or mk is None:
            continue
        try:
            b, l = sample(st, row, mk, drop)
        except (StopIteration, FileNotFoundError, KeyError, ValueError):
            continue
        if len(b) < MODE[row][1]:
            continue
        ii = f.index.get_indexer(idx)
        s, g = f['s'].to_numpy(float)[ii], f['g'].to_numpy(float)[ii]
        if kind == 'rank':
            for v, smp, out in ((s, b, S), (g, l, G)):
                smp = np.sort(smp)
                p = (len(smp) - np.searchsorted(smp, v, 'left') + 1) / (len(smp) + 1)
                out[ii] = np.where(np.isfinite(v), -np.log10(p), 0.0)
        else:
            tb, tl = MN.tail_model(b, q), MN.tail_model(l, q)
            S[ii] = -np.log10(MN.tail_p(s, tb, kind))
            G[ii] = -np.log10(MN.tail_p(g, tl, kind))
    return S, G


def labels(f):
    """found / near / wrong / control / none from the stored labels (development rows: lab_dev of map_null)."""
    if 'lab_dev' in f and f['lab_dev'].notna().any():
        lab = f['lab_dev'].map({'true': 'found', 'near': 'near', 'wrong': 'wrong', 'control': 'control',
                                'none': 'none'}).fillna('none').to_numpy(object)
        return lab
    te, re_ = f['te'].to_numpy(float), f['re'].to_numpy(float)
    own = f['own'].to_numpy(bool)
    lab = np.where((te <= 2) & (re_ <= 5), 'found', np.where(te <= 15, 'near', 'wrong')).astype(object)
    lab[~own & (lab != 'found')] = 'control'
    if f['set'].iloc[0] == 'rt_farm_control':           # control on the freeway map: right only on the shared part
        lab[~own] = np.where((te <= 2) & (re_ <= 5), 'found', np.where(te <= 15, 'near', 'control'))[~own]
    return lab


def count(f, acc):
    lab = labels(f)
    acc = acc & f['answered'].to_numpy(bool)
    return {k: int((acc & (lab == k)).sum()) for k in ('found', 'near', 'wrong', 'control')}


def load_all():
    f = F.load()
    d = F.load('dev')
    f = f[~f['set'].isin(['rt_farm_control_full'])]
    return pd.concat([d, f], ignore_index=True)


def cmd_table(a):
    f = load_all()
    sets = LOCKED_SETS if a.locked else DEV_SETS
    res = {}
    for st in sets:
        for row in ('ours_uf', 'ours_ufa'):
            x = f[(f['set'] == st) & (f['row'] == row)].reset_index(drop=True)
            if not len(x):
                continue
            out = {}
            S0, G0 = x['S'].to_numpy(float), x['G'].to_numpy(float)
            out['final (1e-3)'] = count(x, (S0 >= 3) & (G0 >= 3))
            for lv in (3.5, 4.0, 4.5, 5.0):
                out[f'rate 1e-{lv:g}'] = count(x, (S0 >= lv) & (G0 >= lv))
            S, G = scores(x, kind='rank')
            out['rank p, 1e-3'] = count(x, (S >= 3) & (G >= 3))
            for q in (0.8, 0.95):
                S, G = scores(x, q=q)
                out[f'tail start {q}'] = count(x, (S >= 3) & (G >= 3))
            for dr in (15.0, 50.0, 100.0):
                S, G = scores(x, drop=dr)
                out[f'exclusion {dr:g} m'] = count(x, (S >= 3) & (G >= 3))
            res[f'{st}/{row}'] = out
            print(st, row, json.dumps(out), flush=True)
    (F.OUT / f'rules{"_locked" if a.locked else ""}.json').write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['table'])
    ap.add_argument('--locked', action='store_true')
    a = ap.parse_args()
    {'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
