"""The engine's calibrated third test (map_statistics.decide_f, object_tail, f_tail) against variant V3 of the study
docs/proof/f_from_map.md, row by row, on the development rows of that study. DEVELOPMENT data only.

  f_calibrated_check.py     prints per row group: rows, answers of V3, answers of the engine, rows that differ

For each map of the study the engine path is: tail models of best and lead from the views, object_tail(views) (which
fits the tail of F over the views), then decide_f(s, g, o, ...) on the stored s, g, o of every row. The study path is
f_from_map.MapStat / evaluate (variant V3). Evaluation side only; no engine run.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f_from_map as FM  # noqa: E402
from ellipse_recog.core import map_statistics as MS  # noqa: E402


def engine_tails(m):
    v = m.v
    return MS.tail_model(v[:, 0]), MS.tail_model(v[:, 1]), MS.object_tail(dict(best=v[:, 0], obj=v[:, 2]))


def main():
    checks = []
    groups = FM.rt_groups(checks) + FM.car_dev_groups(checks)
    cache = {}
    tot = dict(rows=0, v3=0, eng=0, differ=0)
    tot_kind = {}
    for g in groups:
        r, _ = FM.evaluate(g)
        v3 = FM.decide(g['acc2'], g['S'], g['G'], g['O'], g['F'], np.where(np.isfinite(g['Fc']), g['Fc'], -np.inf))['V3']
        n = len(v3)
        eng = np.zeros(n, bool)
        dS = 0.0
        for i, m in enumerate(g['maps']):
            if m is None:
                continue
            if m.name not in cache:
                cache[m.name] = engine_tails(m)
            tb, tl, to = cache[m.name]
            s, gg, o = g['raw'][i]
            S, G, O, F, Fc, a = MS.decide_f(np.array([s]), np.array([gg]), np.array([o]), tb, tl, to)
            eng[i] = bool(a[0])
            if g['acc2'][i]:
                dS = max(dS, abs(float(Fc[0]) - float(g['Fc'][i])), abs(float(S[0]) - float(g['S'][i])))
        nd = int((eng != v3).sum())
        kind = 'accumulated' if 'accumulated' in g['name'] else 'single'
        t = tot_kind.setdefault(kind, dict(rows=0, v3=0, eng=0, differ=0, found_v3=0, wrong_v3=0, found_eng=0,
                                           wrong_eng=0))
        own, lab = g['own'], g['lab']
        for k, a in (('v3', v3), ('eng', eng)):
            t[f'found_{k}'] += int((a & own & (lab == 'found')).sum())
            t[f'wrong_{k}'] += int((a & own & (lab == 'wrong')).sum()) + int((a & ~own).sum())
        for k, x in (('rows', n), ('v3', int(v3.sum())), ('eng', int(eng.sum())), ('differ', nd)):
            t[k] += x
            tot[k] += x
        print(f"{g['name']}: rows {n}, answers V3 {int(v3.sum())}, engine {int(eng.sum())}, differ {nd}, "
              f"largest |S|, |Fc| difference on rows passing S and G {dS:.2e}")
    for k, t in tot_kind.items():
        print(k, t)
    print('all', tot)


if __name__ == '__main__':
    main()
