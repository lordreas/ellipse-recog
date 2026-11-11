"""Tables for the condition sets (C same view, D opposite view; per sequence) and the not-in-map set E.

Usage: condition_table.py RUN_DIR [RUN_DIR ...] [--split test] [--methods ...]
C/D: success rate before / after ICP per condition sequence. E: share of absent queries that got an
answer (every answer is a false accept), without a threshold and at the operating threshold chosen on
the validation split of all sets in the given runs (lowest score threshold with place-level precision
>= 0.99 there; A/B/B2 validation rows are used if their runs are given).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ellipse_recog.boreas.paths import NIGHT, RAIN, SNOW, SUMMER
from ellipse_recog.eval import metrics as M
from ellipse_recog.eval.runner import load_results

NAMES = {SNOW: 'snow', RAIN: 'rain', SUMMER: 'summer', NIGHT: 'night'}


def pct(v):
    return '–' if v is None or not np.isfinite(v) else f'{100 * v:.0f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', type=Path, nargs='+')
    ap.add_argument('--split', default='test')
    ap.add_argument('--methods', nargs='*')
    a = ap.parse_args()
    allrows = pd.concat([load_results(r) for r in a.runs], ignore_index=True)
    allrows = allrows.drop_duplicates(['method', 'uid'], keep='last')
    methods = a.methods or list(dict.fromkeys(allrows['method']))
    allrows = allrows[allrows['method'].isin(methods)]
    df = allrows if a.split == 'all' else allrows[allrows['split'] == a.split]
    for st, title in (('C', 'same view'), ('D', 'opposite view')):
        sub = df[df['set'] == st]
        n = {NAMES[s]: int(sub[sub['sequence'] == s]['uid'].nunique()) for s in NAMES}
        print(f'\nSet {st} ({title}), {a.split} split; n = ' + ', '.join(f'{k} {v}' for k, v in n.items()) + '.')
        print('Each cell: place / (0.5 m, 5°) / (0.25 m, 2°) before ICP; in brackets (0.25 m, 2°) after ICP.\n')
        print('| method | ' + ' | '.join(NAMES.values()) + ' | all |')
        print('|---|' + '---|' * (len(NAMES) + 1))
        for m in methods:
            cells = []
            for s in list(NAMES) + [None]:
                g = sub[(sub['method'] == m)] if s is None else sub[(sub['method'] == m) & (sub['sequence'] == s)]
                if g.empty:
                    cells.append('–')
                    continue
                c = [M.correct(g, L).mean() for L in ('place', '0.5m5d', '0.25m2d')]
                icp = M.correct(g, '0.25m2d', True).mean() if 'te_icp' in g else np.nan
                cells.append(f'{pct(c[0])} / {pct(c[1])} / {pct(c[2])} [{pct(icp)}]')
            print(f'| {m} | ' + ' | '.join(cells) + ' |')
    print(f'\nWrong answers on in-map queries (C and D, {a.split} split) and answers on not-in-map queries (E):\n')
    print('| method | C+D answered | C+D wrong of answered | E answered (false accepts) | threshold (val. precision >= 0.99) | '
          'C+D recall at threshold | C+D precision at threshold | E accepted at threshold |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for m in methods:
        g = df[df['method'] == m]
        cd = g[g['set'].isin(['C', 'D'])]
        e = g[g['set'] == 'E']
        ans = cd['status'] == 'ok'
        wrong = ans & ~M.correct(cd, 'place')
        val = allrows[(allrows['method'] == m) & (allrows['split'] == 'validation')]
        th, p, _ = M.pr_curve(val, 'place')
        ok = np.flatnonzero(p >= 0.99)
        tau = float(th[ok[-1]]) if len(ok) else np.inf
        s_cd = pd.to_numeric(cd['score'], errors='coerce').to_numpy(float)
        acc = ans.to_numpy() & (s_cd >= tau)
        good = M.correct(cd, 'place')
        s_e = pd.to_numeric(e['score'], errors='coerce').to_numpy(float)
        e_acc = (e['status'] == 'ok').to_numpy() & (s_e >= tau)
        prec = (acc & good).sum() / max(acc.sum(), 1) if acc.sum() else np.nan
        print(f"| {m} | {pct(ans.mean())} | {int(wrong.sum())} of {int(ans.sum())} | "
              f"{int((e['status'] == 'ok').sum())} of {len(e)} | {tau:.3g} | {pct((acc & good).mean())} | {pct(prec)} | "
              f"{int(e_acc.sum())} of {len(e)} |")


if __name__ == '__main__':
    main()
