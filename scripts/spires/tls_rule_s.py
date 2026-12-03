"""Round 13 of the TLS bench (tuning only, offline): rule S, the present ratio rule with the one-to-one count at a
tight radius and a binomial bound (docs/spires_tls_bench.md, section 23). Uses the round-10 scores (tls_lmrules.py).

  table      all variants and sensitivity rows (e2e/r13report_tune.md)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tls_dense as D  # noqa: E402
import tls_lmrules as LR  # noqa: E402

E, B = LR.E, LR.B


def log10_h(var):
    from ellipse_recog.core.decision import log10_nfa
    spec, groups, grow, suf = LR.VARIANTS[var]
    out = {}
    for form in LR.FORMS:
        Hd = pd.read_pickle(D.DENSE / f"{D.stem('tune', spec, groups)}_{form}_hyps{'_grow' if grow else ''}{suf}.pkl")
        for h in Hd.to_dict('records'):
            if isinstance(h.get('t'), np.ndarray):
                out[(form, h['uid'])] = float(h['bound'][0]) - log10_nfa(int(h['count'][0]), int(h['n']),
                                                                        float(h['p'][0]), 1)
    return out


def rule(L, S, lh, r='03', ratio=3.0, use1=True, use2=True, rerank=True, eps=1e-2):
    """Per query: (accepted, label of the candidate)."""
    acc, lab = [], []
    for q in L.to_dict('records'):
        k = min(5, q['k'])
        if not k:
            acc.append(False), lab.append('none')
            continue
        rows = [S.loc[(q['form'], q['uid'], i)] for i in range(k)]
        c = np.array([x[f'c{r}'] for x in rows])
        i = int(np.argmax(c)) if rerank else 0
        d = np.hypot(*(q['t'][:k, :2] - q['t'][i, :2]).T)
        m = d > 5.0
        m[i] = False
        co = c[m].max() if m.any() else 0.0
        n = max(int(rows[i]['n']), 1)
        p0 = max(rows[i][f'ch{r}'], 0.5) / n
        ok1 = c[i] >= ratio * co
        ok2 = lh[(q['form'], q['uid'])] + np.log10(max(binom.sf(c[i] - 1, n, min(p0, 1.0)), 1e-300)) <= np.log10(eps)
        acc.append(bool((ok1 or not use1) and (ok2 or not use2) and c[i] > 0))
        lab.append(q['lab'][i])
    return np.array(acc), np.array(lab, dtype=object)


def kind(q, lab):
    if lab == 'wrong':
        return 'Christ Church turn' if q['site'] == B.CC else f"own site {q['site']}"
    return 'Keble look-alike' if q['site'] == B.CC and q['map_site'] == B.KC else \
        f"control {q['site']} on {q['map_site']}"


ROWS = [('S main: r 0.3, ratio 3, (1) and (2)', {}), ('r 0.5', dict(r='05')), ('ratio 2', dict(ratio=2.0)),
        ('ratio 4', dict(ratio=4.0)), ('(1) alone', dict(use2=False)), ('(2) alone', dict(use1=False)),
        ('no re-ranking', dict(rerank=False))]


def main():
    out = ['| variant | row | found / near / wrong | control | indoor / outdoor found | wrong and control types |',
           '|---|---|---|---|---|---|']
    for var in ('A', 'B', 'C', 'D'):
        L = LR.lists(var)
        S = pd.read_pickle(D.DENSE / f'r10_{var}.pkl').set_index(['form', 'uid', 'i'])
        lh = log10_h(var)
        env = L['env'].to_numpy()
        for name, kw in ROWS:
            a, lab = rule(L, S, lh, **kw)
            o = {k: int((a & (lab == k)).sum()) for k in ('true', 'near', 'wrong', 'control')}
            fi = int((a & (lab == 'true') & (env == 'indoor')).sum())
            bad = np.flatnonzero(a & np.isin(lab, ['wrong', 'control']))
            ty = pd.Series([kind(L.iloc[j], lab[j]) for j in bad]).value_counts().to_dict() if len(bad) else {}
            out.append(f"| {var} | {name} | {o['true']} / {o['near']} / {o['wrong']} | {o['control']} | "
                       f"{fi} / {o['true'] - fi} | {'; '.join(f'{k} {v}' for k, v in ty.items())} |")
    txt = '\n'.join(out)
    (E.E2E / 'r13report_tune.md').write_text(txt)
    print(txt)


if __name__ == '__main__':
    main()
