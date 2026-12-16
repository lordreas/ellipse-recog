"""Tables and route figures of the Boreas Road Trip runs (docs/boreas_rt.md) from OUT/runs/*.jsonl (evaluation).

  rt_report.py    markdown tables to stdout, OUT/report.json, figures OUT/fig_route_<map>.png
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path('/home/leonard/git/ellipse-recog/data/work/demos/boreas_rt')
ROUTE = {'rt_farm_map': 'Farm loop', 'rt_farm_control': 'Farm loop, control (freeway map)', 'rt_short_map': 'Short road',
         'rt_glen_map': 'Glen Shields (2020 map)', 'rt_l0806_map': 'Loop of 2025-08-06',
         'rt_l1204_map': 'Loop of 2024-12-04', 'rt_l0718_map': 'Loop of 2025-07-18'}
BINS = [0, 5, 15, 30, 50, 200, 1e9]
BLAB = ['0-5', '5-15', '15-30', '30-50', '50-200', '>200']


def load():
    rows = [json.loads(x) for f in sorted(glob.glob(str(OUT / 'runs' / '*.jsonl'))) for x in open(f)]
    f = pd.DataFrame(rows)
    f['bin'] = pd.cut(f['d_map'], BINS, labels=BLAB, right=False)
    return f


def maps_meta():
    out = {}
    for p in OUT.glob('*/result.json'):
        r = json.loads(p.read_text())
        for k in ('map', 'control_map'):
            if k in r:
                key = {'map': f'rt_{p.parent.name.replace("_more", "")}_map', 'control_map': 'rt_farm_control'}[k]
                out.setdefault(key, r[k])
    return out


def table(f):
    g = f.groupby(['map', 'seq', 'direction'])
    t = g.agg(queries=('label', 'size'), found=('label', lambda x: (x == 'found').sum()),
              near=('label', lambda x: (x == 'near').sum()), wrong=('label', lambda x: (x == 'wrong').sum()),
              none=('label', lambda x: (x == 'none').sum()), positives=('d_map', lambda x: (x <= 5).sum()))
    fp = f[(f['d_map'] <= 5) & (f['label'] == 'found')].groupby(['map', 'seq', 'direction']).size()
    t['found_pos'] = fp.reindex(t.index).fillna(0).astype(int)
    t['recall'] = 100 * t['found_pos'] / t['positives'].clip(lower=1)
    return t.reset_index()


def falloff(f):
    o = f[f['map'] != 'rt_farm_control']
    t = o.groupby(['map', 'direction', 'bin'], observed=True).agg(
        queries=('label', 'size'), found=('label', lambda x: (x == 'found').sum()),
        false=('label', lambda x: x.isin(['wrong']).sum()))
    t['found_pct'] = 100 * t['found'] / t['queries']
    return t.reset_index()


def landmarks(f):
    k = f[f['kinds'].notna()].copy()
    for c in ('corner', 'pole', 'tree / bush', 'low object'):
        k[c] = [d[c] for d in k['kinds']]
    k['objects'] = k['pole'] + k['tree / bush'] + k['low object']
    t = f.groupby('map').agg(n_lm=('n_lm', 'median'), wall_ms=('wall_s', lambda x: 1e3 * np.median(x)))
    t2 = k.groupby('map')[['corner', 'objects', 'pole', 'tree / bush', 'low object', 'ground']].median()
    return t.join(t2).reset_index()


def offsets(f):
    """Median along / across error of the found answers per drive (a truth-pose error shows as a constant offset)."""
    a = f[f['label'] == 'found']
    return a.groupby(['map', 'seq']).agg(n=('te', 'size'), along=('along', 'median'), across=('across', 'median'),
                                         te=('te', 'median')).reset_index()


def figures(f):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    col = {'found': 'tab:green', 'near': 'tab:orange', 'wrong': 'tab:red', 'none': '0.75'}
    for m, g in f.groupby('map'):
        fig, ax = plt.subplots(figsize=(7, 7))
        T = np.asarray(g['truth'].tolist()).reshape(-1, 4, 4)
        for lab in ('none', 'found', 'near', 'wrong'):
            s = (g['label'] == lab).to_numpy()
            if s.any():
                ax.scatter(T[s, 0, 3], T[s, 1, 3], s=10 if lab != 'wrong' else 40, c=col[lab],
                           label=f'{lab} ({int(s.sum())})', zorder=3 if lab == 'wrong' else 2)
        ax.set_aspect('equal')
        ax.set_xlabel('east (m)'), ax.set_ylabel('north (m)')
        ax.legend(loc='best', fontsize=8)
        ax.set_title(f'{ROUTE.get(m, m)}: query scans by result ({g["seq"].nunique()} drives)')
        fig.tight_layout()
        fig.savefig(OUT / f'fig_route_{m}.png', dpi=120)
        plt.close(fig)


def main():
    f = load()
    rep = dict(table=table(f).round(1).to_dict('records'), falloff=falloff(f).round(1).to_dict('records'),
               landmarks=landmarks(f).round(3).to_dict('records'), offsets=offsets(f).round(3).to_dict('records'),
               maps=maps_meta(),
               wrong=f[f['label'].isin(['wrong', 'near'])][['map', 'seq', 'i', 'label', 'te', 're', 'along', 'across',
                                                             'd_map', 'ans_d_map', 'ans_dyaw_query', 'count', 'lead',
                                                             'S', 'G', 'true_in_list', 'true_in_top5', 'n_lm']]
               .round(2).to_dict('records'))
    (OUT / 'report.json').write_text(json.dumps(rep, indent=1, default=float))
    figures(f)
    for k in ('table', 'falloff', 'landmarks', 'offsets', 'wrong'):
        print(f'## {k}')
        print(pd.DataFrame(rep[k]).to_string(index=False))
    print(json.dumps(rep['maps'], indent=1, default=float))


if __name__ == '__main__':
    main()
