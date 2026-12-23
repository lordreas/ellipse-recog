"""False-answer audit (docs/fp_audit.md): table of the object-count candidates (single scan and accumulated query)
on the development sets, with the split counts of objcount.py.

  fp_table.py dev      found / near / wrong / control per development set and rule (markdown)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import obj_rule as O  # noqa: E402

LABS = ('found', 'near', 'wrong', 'control')


def rules(d):
    ok = np.isfinite(d['s'].to_numpy(float))
    S, G, Ob = d['S'].to_numpy(float), d['G'].to_numpy(float), d['O'].to_numpy(float)
    base = ok & (S >= 3) & (G >= 3)
    F = O.fisher(S, Ob)
    return {'final (S, G at 1e-3)': base, 'rate 1e-3.5': ok & (S >= 3.5) & (G >= 3.5),
            'rate 1e-4': ok & (S >= 4) & (G >= 4), 'rate 1e-4.5': ok & (S >= 4.5) & (G >= 4.5),
            'objects: O >= 1': base & (Ob >= 1), 'combined F >= 3': base & (F >= 3),
            'combined F >= 3.5': base & (F >= 3.5), 'combined F >= 3.7 (policy)': base & (F >= 3.7),
            'combined F >= 4': base & (F >= 4)}


def sets():
    out = []
    for st in ('dev_kitti', 'dev_mulran_lc', 'dev_mulran_xs', 'dev_nclt'):
        d = O.dev_rows(st)
        d['lab'] = d['lab_dev'].map({'true': 'found'}).fillna(d['lab_dev'])
        out.append((st, 'single', d))
    for key in ('rt_glen_map', 'rt_short_map'):
        T = O.tails_of([O.OBJ / f'{key}_views.npz'])
        x = O.rt_rows(key)
        x['O'] = O.O(x['o'].fillna(-np.inf), T['o'])
        out.append((key, 'single', x))
        a, _ = O.acc_rows(key)
        out.append((key, 'accumulated (sample)', a))
    return out


def cmd_dev(a):
    res = {}
    for st, row, d in sets():
        for name, acc in rules(d).items():
            lab = d['lab'].to_numpy(object)
            res.setdefault(name, {})[f'{st} {row}'] = {k: int((acc & (lab == k)).sum()) for k in LABS}
        neg = d['lab'].isin(['wrong', 'control']).to_numpy() & np.isfinite(d['s'].to_numpy(float))
        base = rules(d)['final (S, G at 1e-3)']
        F = O.fisher(d['S'].to_numpy(float), d['O'].to_numpy(float))
        print(st, row, 'split counts', int(d['o'].notna().sum()), 'of', len(d),
              'largest F of a negative that passes S, G:', round(float(F[neg & base].max()), 2) if (neg & base).any() else None,
              flush=True)
    cols = list(next(iter(res.values())))
    print('| Rule | ' + ' | '.join(cols) + ' |')
    print('|---|' + '---|' * len(cols))
    for name, r in res.items():
        print(f'| {name} | ' + ' | '.join(f"{v['found']} / {v['near']} / {v['wrong']}, c {v['control']}" for v in r.values()) + ' |')
    (O.F.OUT / 'obj_table_dev.json').write_text(json.dumps(res, indent=1))


def lc_locked(st, data):
    """Single-scan rows of a locked loop-closure set with o and O, for the sequences whose split counts exist."""
    import map_null as MN
    d = O.F.load()
    d = d[(d['set'] == st) & (d['row'] == 'ours_uf')].copy()
    d['o'], d['O'] = np.nan, 0.0
    keep = np.zeros(len(d), bool)
    for seq in d['seq'].unique():
        root = O.OBJ / 'lc' / data / str(seq)
        if not (root / 'done').exists():
            continue
        blk = {int(p.name.split('_b')[-1][:3]): p for p in sorted(root.glob('*_views.npz'))}
        keep |= (d['seq'] == seq).to_numpy()
        for qf in sorted(root.glob('q_b*.npy')):
            b = int(qf.stem[3:])
            a = np.load(qf)
            v = O.view_sample_files([p for k, p in blk.items() if k <= b])
            if len(v) < 20:
                continue
            o = dict(zip(a[:, 0].astype(int), a[:, 6]))
            m = (d['seq'] == seq) & d['own'] & d['frame'].isin(list(o))
            d.loc[m, 'o'] = [o[int(x)] for x in d.loc[m, 'frame']]
            d.loc[m, 'O'] = O.O(d.loc[m, 'o'].fillna(-np.inf), MN.tail_model(v[:, 2]))
    return d[keep]


TESTQ = {'mxs': [('mulran_xs__runs__ours_uf__DCC02_own.npy', 'DCC02', 'ours_u_DCC01'),
                 ('mulran_xs__runs__ours_uf__Riverside02_own.npy', 'Riverside02', 'ours_u_Riverside01')],
         'nclt': [(f'nclt_xs__runs__ours_uf__{s}_own.npy', s, 'lm_test2')
                  for s in ('2012-02-04', '2012-03-17', '2012-06-15', '2012-09-28', '2012-11-16', '2013-02-23')]}


def xs_locked(st):
    import map_null as MN
    d = O.F.load()
    d = d[(d['set'] == st) & (d['row'] == 'ours_uf') & d['own']].copy()
    d['o'], d['O'] = np.nan, 0.0
    keep = np.zeros(len(d), bool)
    for fn, seq, key in TESTQ[st]:
        p = O.OBJ / ('dev__' + fn)
        if not p.exists():
            continue
        a = np.load(p)
        v = O.view_sample_files([O.OBJ / f'{key}_views.npz'])
        o = dict(zip(a[:, 0].astype(int), a[:, 6]))
        m = (d['seq'] == seq)
        keep |= m.to_numpy()
        d.loc[m, 'o'] = [o.get(int(x), np.nan) for x in d.loc[m, 'frame']]
        d.loc[m, 'O'] = O.O(d.loc[m, 'o'].fillna(-np.inf), MN.tail_model(v[:, 2]))
    return d[keep]


def count(d, acc):
    lab = d['lab'].to_numpy(object)
    return {k: int((acc & (lab == k)).sum()) for k in ('found', 'near', 'wrong')}


def cmd_locked(a):
    """Final rule against the recommended rule (F >= 3.7) on the locked sets: computed once, after the choice."""
    rows = []
    for key, st in (('rt_l1204_map', 'rt_l1204'), ('rt_l0806_map', 'rt_l0806'), ('rt_l0718_map', 'rt_l0718'),
                    ('rt_farm_map', 'rt_farm'), ('rt_freeway_map', 'rt_freeway')):
        if not (O.OBJ / f'{key}_views.npz').exists():
            continue
        T = O.tails_of([O.OBJ / f'{key}_views.npz'])
        x = O.rt_rows(key)
        x = x[x['set'] == st]
        x['O'] = O.O(x['o'].fillna(-np.inf), T['o'])
        rows.append((st, 'single', x))
        if (O.OBJ / f'{key}_accq.npy').exists():
            y, _ = O.acc_rows(key)
            rows.append((st, 'accumulated (sample)', y[y['set'] == st]))
    for st, data in (('mlc', 'mulran'), ('klc', 'kitti')):
        x = lc_locked(st, data)
        if len(x):
            rows.append((st + ' (' + ', '.join(map(str, sorted(x['seq'].unique()))) + ')', 'single', x))
    for st in ('mxs', 'nclt'):
        x = xs_locked(st)
        if len(x):
            rows.append((st, 'single', x))
    print('| Set | Row | queries | final: found / near / wrong | F >= 3.7: found / near / wrong | found lost |')
    print('|---|---|---|---|---|---|')
    res = {}
    for st, row, d in rows:
        ok = np.isfinite(d['s'].to_numpy(float))
        S, G, Ob = d['S'].to_numpy(float), d['G'].to_numpy(float), d['O'].to_numpy(float)
        base = ok & (S >= 3) & (G >= 3)
        new = base & (O.fisher(S, Ob) >= 3.7)
        c0, c1 = count(d, base), count(d, new)
        miss = int((base & ~np.isfinite(d['o'].to_numpy(float))).sum())
        lost = 100.0 * (c0['found'] - c1['found']) / max(c0['found'], 1)
        res[f'{st} {row}'] = dict(final=c0, new=c1, no_split=miss)
        print(f"| {st} | {row} | {len(d)} | {c0['found']} / {c0['near']} / {c0['wrong']} | "
              f"{c1['found']} / {c1['near']} / {c1['wrong']} | {lost:.1f} % |" + (f' (no split count: {miss})' if miss else ''))
        w = d[base & (d['lab'] == 'wrong').to_numpy()]
        for _, r in w.iterrows():
            print(f"    wrong: {r['seq']} {r['frame']} S {r['S']:.2f} G {r['G']:.2f} o {r['o']:.2f} O {r['O']:.2f} "
                  f"F {O.fisher(r['S'], r['O']):.2f}")
    (O.F.OUT / 'obj_table_locked.json').write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['dev', 'figure', 'locked'])
    a = ap.parse_args()
    {'dev': cmd_dev, 'figure': cmd_figure, 'locked': cmd_locked}[a.cmd](a)


def cmd_figure(a):
    """Count evidence S against object evidence O on the city route (single scan): right answers, out-of-map
    queries, false answers; the line of the combined level F = 3.7."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    T = O.tails_of([O.OBJ / 'rt_glen_map_views.npz'])
    x = O.rt_rows('rt_glen_map')
    x['O'] = O.O(x['o'].fillna(-np.inf), T['o'])
    fig, ax = plt.subplots(figsize=(6.5, 5))
    fo = x[x['lab'] == 'found']
    out = x[(x['d_map'] > 200) & (x['lab'] != 'wrong')]
    w = x[x['lab'] == 'wrong']
    ax.scatter(np.minimum(fo['S'], 12), np.minimum(fo['O'], 8), s=3, c='tab:blue', alpha=0.25, label='right answers (2 m, 5 deg)')
    ax.scatter(out['S'], out['O'], s=3, c='0.55', alpha=0.4, label='queries more than 200 m from the map, no answer')
    ax.scatter(w['S'], w['O'], s=40, c='tab:red', marker='x', label='false answers')
    s = np.linspace(0, 12, 400)
    for lv, ls in ((3.7, '-'),):
        o = np.array([next((v for v in np.linspace(0, 8, 801) if O.fisher(si, v) >= lv), np.nan) for si in s])
        ax.plot(s, o, 'k', ls=ls, lw=1, label='combined level F = 3.7')
    ax.axvline(3, c='k', ls=':', lw=1, label='count level S = 3 (frozen)')
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.1, 8)
    ax.set_xlabel('count evidence S = -log10 P(count) (capped at 12)')
    ax.set_ylabel('object evidence O = -log10 P(object count) (capped at 8)')
    ax.set_title('City route, single scan: count and object evidence')
    ax.legend(loc='upper right', fontsize=7)
    fig.savefig(Path('/home/leonard/git/ellipse-recog/docs/figures/fp_audit/glen_S_O.png'), dpi=90, bbox_inches='tight')


if __name__ == '__main__':
    main()
