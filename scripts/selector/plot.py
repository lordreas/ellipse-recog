"""Plots and feature check of the selector study (docs/selector.md; offline, labels of seldata.py).

  plot.py budget       found-again triples per query against the budget, one figure per validation set
  plot.py importance   held-out found-again count at 1,024 when one feature is shuffled (mlp_gr)
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import seldata as SD  # noqa: E402
import train as TR  # noqa: E402
from ellipse_recog.gpu import select_tri as ST  # noqa: E402

FIG = SD.SEL / 'figures'


def budget():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    models = {n: TR.load_npz_model(TR.MODELS / f'{n}.npz') for n in ('lr', 'mlp_g', 'mlp_gr')}
    FIG.mkdir(parents=True, exist_ok=True)
    budgets = (128, 256, 512, 768, 1024, 1536, 2048)
    for v in SD.VAL:
        d = TR.load(v)
        sets = {v: d}
        ql = [(v, q) for q in range(len(d['off']) - 1)]
        R = TR.rules(sets, models)
        R['mlp_gr, cost 1.0'] = lambda s, a, b: TR.np_score(models['mlp_gr'], d['F'][a:b]) - \
            np.log1p(d['reads'][a:b].astype(np.float64))
        names = {'span': 'present rule (largest span)', 'rare': 'rarity rule', 'lr': 'logistic regression (5 features)',
                 'mlp_g': 'MLP, geometry', 'mlp_gr': 'MLP, geometry + map reads',
                 'mlp_gr, cost 1.0': 'MLP, geometry + map reads, cost term 1.0'}
        plt.figure(figsize=(6.4, 4.4))
        for k, fn in R.items():
            y = [TR.topk_metric(sets, ql, fn, B)['found'] / len(ql) for B in budgets]
            plt.plot(budgets, y, marker='o', label=names[k])
        y = [TR.topk_metric(sets, ql, lambda s, a, b: d['y'][a:b].astype(float), B)['found'] / len(ql) for B in budgets]
        plt.plot(budgets, y, 'k--', label='all found-again triples first (ORACLE)')
        plt.xlabel('query triples kept (budget)')
        plt.ylabel('found-again triples per query')
        plt.title(f'Found-again triples against the budget, {"KITTI 13" if v == "k13" else "NCLT 2012-05-26"}')
        plt.legend(fontsize=8)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(FIG / f'budget_{v}.png', dpi=130)
        plt.close()
        print(FIG / f'budget_{v}.png')


def importance():
    m = TR.load_npz_model(TR.MODELS / 'mlp_gr.npz')
    tsets = {s: TR.load(s) for s in SD.TRAIN}
    _, ho = TR.split_queries(tsets)
    base = TR.topk_metric(tsets, ho, lambda s, a, b: TR.np_score(m, tsets[s]['F'][a:b]), 1024)['found']
    rng = np.random.default_rng(1)
    out = []
    for j, f in enumerate(ST.ALL):
        def fn(s, a, b, j=j):
            F = tsets[s]['F'][a:b].copy()
            F[:, j] = F[rng.permutation(len(F)), j]
            return TR.np_score(m, F)
        out.append((TR.topk_metric(tsets, ho, fn, 1024)['found'] / base, f))
    print(f'held-out found-again at 1,024 with all features: {base}')
    for r, f in sorted(out):
        print(f'| {f} | {r:.3f} |')


if __name__ == '__main__':
    {'budget': budget, 'importance': importance}[sys.argv[1]]()
