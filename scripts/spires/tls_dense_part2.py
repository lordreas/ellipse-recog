"""Round 9, part 2 (tuning only): enlarged negatives, two-sided score, minimum evidence, margin policy
(docs/spires_tls_bench.md, section 18.8). ``tls_dense.py table2 --spec ... --groups ... [--grow]``.

Negatives: every hypothesis of the top 5 more than 15 m from the truth at the own site (evaluation label), and every
hypothesis of the top 5 of the control queries against BOTH other sites (forms Bc and Bc2).

Rule (re-ranking, one threshold): accept the hypothesis with the highest score S among the top 5 if its vote bound
holds, the query has the minimum evidence, and S >= theta; theta = the largest negative S of the calibration
sequences + a stated safety margin.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import tls_dense as D
import tls_e2e as E

B = E.B
FORMS = ('B', 'Bc', 'Bc2')
MARGINS = (0.05, 0.10)


def load2(split, spec, groups, grow, cloud="sub"):
    """One row per hypothesis (top 5) with the part-2 scores, the evidence of its query and its label."""
    from ellipse_recog.geometry import pose_errors
    T = B.truth()
    tag = '_grow' if grow else ''
    st = D.stem(split, spec, groups, cloud)
    Q = E.queries(split).set_index('uid')
    out = []
    for form in FORMS:
        H = pd.read_pickle(D.DENSE / f'{st}_{form}_hyps{tag}.pkl').set_index('uid')
        S = pd.read_pickle(D.DENSE / f'{st}_{form}_two{tag}.pkl')
        rows = []
        for r in S.to_dict('records'):
            h = H.loc[r['uid']]
            i = int(r['k'])
            P = E._pose_scan(dict(R=h['R'][i].tolist(), t=h['t'][i].tolist(), Rlev=np.asarray(h['Rlev'])))
            te, re = pose_errors(P, T[r['uid']])
            if form != 'B':
                lab = 'control'
            else:
                lab = 'true' if (te <= 2.0 and re <= 5.0) else ('wrong' if te > 15.0 else 'near')
            rows.append(dict(r, form=form, label=lab, te=te, re=re, bound=float(h['bound'][i]),
                             t=np.asarray(h['t'][i]), sequence=Q.loc[r['uid'], 'sequence'],
                             env=Q.loc[r['uid'], 'env']))
        out.append(pd.DataFrame(rows))
    d = pd.concat(out, ignore_index=True)
    n = (d['conf'] + d['free'] + d['noret']).clip(lower=1)
    d['conf_sh'] = d['conf'] / n                     # map points the query should see, confirmed by a query point
    d['free_sh'] = (d['free'] + d['noret']) / n      # ... in free space of the query (looked through or no return)
    d['S1'] = d['s1_30']
    return d


def scores(d):
    """Combined scores of the rule: S1 one-sided; S2 = min(s1, confirmed share); S3 = s1 x (1 - free share)."""
    d['S2'] = np.minimum(d['s1_30'], d['conf_sh'])
    d['S3'] = d['s1_30'] * (1.0 - d['free_sh'])
    d['S1t'] = d['s1tol_30']
    d['S3t'] = d['s1tol_30'] * (1.0 - d['free_sh'])
    d['S4'] = np.minimum(d['s1_30'], d['s1_hi'])          # the high points too (asymmetric tall structure)
    d['S4t'] = np.minimum(d['s1tol_30'], d['s1_hi'])
    return d


def _q(x, f='{:.3f}'):
    x = pd.Series(x).dropna()
    return '-' if not len(x) else f"{f.format(x.median())} ({f.format(x.quantile(0.1))}, {f.format(x.quantile(0.9))})"


def decide(d, key, theta, ev):
    """Per (form, uid): the accepted hypothesis row index or None (re-ranking by key, bound, evidence, theta)."""
    acc = {}
    for (form, uid), g in d.groupby(['form', 'uid'], sort=False):
        j = g[key].idxmax()
        r = d.loc[j]
        ok = r['bound'] < -2 and r[key] >= theta and r['n_above'] >= ev[0] and r['sectors'] >= ev[1]
        acc[(form, uid)] = j if ok else None
    return acc


def outcome(d, acc):
    o = dict(found=0, near=0, wrong=0, control=0, found_in=0, found_out=0)
    for (form, uid), j in acc.items():
        if j is None:
            continue
        lab = d.at[j, 'label']
        if lab == 'control':
            o['control'] += 1
        else:
            o[{'true': 'found', 'near': 'near', 'wrong': 'wrong'}[lab]] += 1
            if lab == 'true':
                o['found_in' if d.at[j, 'env'] == 'indoor' else 'found_out'] += 1
    return o


def neg_max(d, key, ev, keep=None):
    m = d['label'].isin(['wrong', 'control']) & (d['n_above'] >= ev[0]) & (d['sectors'] >= ev[1]) & (d['bound'] < -2)
    if keep is not None:
        m &= keep
    return float(d.loc[m, key].max()) if m.any() else 0.0


def cmd_table2(a):
    d = scores(load2(a.split, a.spec, a.groups, a.grow, a.clouds[0]))
    name = f"{a.spec}, {a.groups} groups, {'growing horizon' if a.grow else 'single view'}"
    L = [f'# Round 9 part 2 ({a.split}): {name}', '']
    feats = [('s1_30', 's1 (0.3 m)'), ('s1_15', 's1 (0.15 m)'), ('s1tol_30', 's1 with tolerance'),
             ('s1_hi', 's1 of points 4 m above the ground'), ('conf_sh', 'map points confirmed'),
             ('free_sh', 'map points in free space or without return'), ('n_above', 'query points above the ground'),
             ('sectors', 'azimuth sectors with points'), ('eig_ratio', 'horizontal spread ratio'),
             ('S2', 'S2 = min(s1, confirmed)'), ('S3', 'S3 = s1 x (1 - free)')]
    groups_ = [('true', d['label'] == 'true'), ('near', d['label'] == 'near'), ('wrong (own site)', d['label'] == 'wrong'),
               ('control (both sites)', d['label'] == 'control')]
    L += ['## Hypotheses of the top 5 by label (median (p10, p90); max for negatives)', '',
          '| quantity | ' + ' | '.join(f'{n} ({int(m.sum())})' for n, m in groups_) + ' | largest negative |',
          '|---|' + '---|' * (len(groups_) + 1)]
    neg = d['label'].isin(['wrong', 'control'])
    for k, n in feats:
        L.append(f'| {n} | ' + ' | '.join(_q(d.loc[m, k]) for _, m in groups_) + f" | {d.loc[neg, k].max():.3f} |")
    # high-scoring negatives
    hi = neg & (d['s1_30'] >= 0.6)
    tr = (d['label'] == 'true') & (d['s1_30'] >= 0.6)
    turned = hi & (d['label'] == 'wrong') & ((d['re'] >= 150) | ((d['re'] >= 70) & (d['re'] <= 110)))
    L += ['', f"## Negatives with s1 >= 0.6: {int(hi.sum())} (own site {int((hi & (d['label'] == 'wrong')).sum())}, of "
          f"them turned by 90 or 180 deg {int(turned.sum())}; control {int((hi & (d['label'] == 'control')).sum())}); "
          f"by sequence: " + ', '.join(f'{s[11:]} {n}' for s, n in d.loc[hi, 'sequence'].value_counts().items()), '',
          '| quantity | true with s1 >= 0.6 | negatives with s1 >= 0.6 |', '|---|---|---|']
    for k, n in feats:
        L.append(f'| {n} | {_q(d.loc[tr, k])} | {_q(d.loc[hi, k])} |')
    # rules: evidence choices x scores x margins; leave-one-sequence-out
    seqs = sorted(d['sequence'].unique())
    L += ['', '## Rules (re-ranking of the top 5; theta = largest negative + margin)', '',
          '| score | evidence (points, sectors) | margin | largest negative | theta | found / near / wrong | indoor / '
          'outdoor found | control | leave-one-out: found / near / wrong, control | largest negative per fold |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for key in a.keys2:
        for ev in a.evidence:
            for mg in MARGINS:
                nm = neg_max(d, key, ev)
                th = nm + mg
                o = outcome(d, decide(d, key, th, ev))
                tot = dict(found=0, near=0, wrong=0, control=0)
                per = []
                for s in seqs:
                    nf = neg_max(d, key, ev, keep=d['sequence'] != s)
                    per.append(f'{nf:.2f}')
                    ds = d[d['sequence'] == s]
                    ob = outcome(ds, decide(ds, key, nf + mg, ev))
                    for k2 in tot:
                        tot[k2] += ob[k2]
                L.append(f"| {key} | {ev[0]}, {ev[1]} | {mg:g} | {nm:.3f} | {th:.3f} | {o['found']} / {o['near']} / "
                         f"{o['wrong']} | {o['found_in']} / {o['found_out']} | {o['control']} | {tot['found']} / "
                         f"{tot['near']} / {tot['wrong']}, {tot['control']} | {', '.join(per)} |")
    L += ['', f'Folds: {", ".join(s[11:] for s in seqs)}. Queries: {d.loc[d.form == "B", "uid"].nunique()}.', '']
    txt = '\n'.join(L)
    out = E.E2E / f"r9p2_{D.stem(a.split, a.spec, a.groups, a.clouds[0])}{'_grow' if a.grow else ''}.md"
    out.write_text(txt)
    print(txt)
