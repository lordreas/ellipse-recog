"""Round 8 of the TLS bench: the correct first hypotheses that the decision rule refuses (docs/spires_tls_bench.md,
section 17). Analysis of stored runs only; no engine change, no new rule in the engine.

Input: the decision quantities of the frozen row of round 7 (growing horizon, L_max 60 m, d 10 m, 1 s submaps,
triples ``ours_gpu_tri_comb``, TLS virtual-scan map), ``tls_e2e.py seqwin --rich --tag _r8`` (forms B and Bc). The
quantities are those the method has without ground truth; the truth gives the labels only (evaluation).

Candidate rules (the bound of the reference rule is kept in all of them; reasons in section 17.1):

  merge     ratio 3 against the groups farther than D from the first (reference: D = 5 m)
  support   reference, or the first hypothesis has >= 2 verified landmarks in at least k views of the joined query
  fraction  reference, or the verified count is at least the fraction f of the query landmarks
  ratio     ratio r against the groups farther than 5 m (reference: r = 3)

  table  --split tune     distributions per label, cause split of the refusals, candidates, leave-one-sequence-out
  apply  --split val      the frozen rule (FROZEN, section 17.0) on the stored quantities
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tls_e2e as E  # noqa: E402

B = E.B
DETS = ('ss_tsdf@D030', 'objects')
NAMES = {'ss_tsdf@D030': 'scale space', 'objects': 'objects'}
EPS_LOG10 = -2.0                     # the bound of the reference rule: log10 NFA < log10(0.01)
REF_DIST, REF_RATIO = 5.0, 3.0       # the ratio of the reference rule: count >= 3 x the best count farther than 5 m
GRIDS = {                            # most permissive value last; written before the numbers were seen
    'merge': [5.0, 7.5, 10.0, 12.5, 15.0, 20.0, 25.0, 30.0],
    'support': [7, 6, 5, 4, 3, 2],
    'fraction': [0.30, 0.25, 0.20, 0.15, 0.125, 0.10, 0.075, 0.05],
    'ratio': [3.0, 2.5, 2.0, 1.75, 1.5, 1.25],
}
UNIT = {'merge': 'D (m)', 'support': 'k (views)', 'fraction': 'f', 'ratio': 'r'}
FROZEN = ('fraction', 0.30)          # (rule, value): written into section 17.0 before the validation run


def quantities(split: str, det: str, form: str) -> pd.DataFrame:
    """One row per query with a first hypothesis: the decision quantities (no ground truth)."""
    W = pd.read_pickle(E.SEQ / f'{split}_{det}_sub_{form}_win_r8.pkl')
    rows = []
    for r in W.to_dict('records'):
        if not isinstance(r.get('t'), list) or not isinstance(r.get('counts_all'), list):
            rows.append(dict(uid=r['uid'], sequence=r['sequence'], has=False, accepted=False))
            continue
        c = np.asarray(r['counts_all'], float)
        t = np.asarray(r['gt_all'], float)
        yaw = np.asarray(r['yaw_all'], float)
        k1, n = c[0], float(r['n'])
        d = np.hypot(t[:, 0] - t[0, 0], t[:, 1] - t[0, 1])
        far = d > REF_DIST
        kfar = c[far].max() if far.any() else 0.0
        jf = int(np.flatnonzero(far)[np.argmax(c[far])]) if far.any() else -1
        strong = (3.0 * c[1:] > k1)                       # groups that refuse the first at ratio 3 if not merged
        d_need = d[1:][strong].max() if strong.any() else 0.0
        vc = np.asarray(r['view_count'], float)
        vn = np.asarray(r['view_n'], float)
        dyaw = lambda j: abs((yaw[j] - yaw[0] + 180.0) % 360.0 - 180.0)  # noqa: E731
        rows.append(dict(
            uid=r['uid'], sequence=r['sequence'], has=True, accepted=bool(r['accepted']), n=n,
            views=len(vn), k1=k1, k2=c[1] if len(c) > 1 else 0.0, d12=d[1] if len(c) > 1 else np.nan,
            kfar=kfar, dfar=d[jf] if jf >= 0 else np.nan, yawfar=dyaw(jf) if jf >= 0 else np.nan,
            ratio=k1 / max(kfar, 1.0), d_need=d_need, frac=k1 / n,
            log10_bound=r['log10_bound'], log10_local=r['log10_local'], log10_nfa=r['log10_nfa'],
            bound_ok=bool(r['bound_ok']), ratio_ok=bool(r['ratio_ok']),
            sup1=int((vc >= 1).sum()), sup2=int((vc >= 2).sum()), vmin=vc.min(), vmed=float(np.median(vc)),
            vfrac_med=float(np.median(vc / np.maximum(vn, 1))), votes1=float(r['votes_all'][0]),
            vratio=r['votes_all'][0] / max(r['votes_all'][1], 1) if len(c) > 1 else np.nan,
            check=int(vc.sum()) == int(k1) == int(r['n_match_top']), row=r))
    return pd.DataFrame(rows)


def label(Qd: pd.DataFrame, T: dict, env: dict, control: bool) -> pd.DataFrame:
    """Labels (evaluation only): class of the first hypothesis against the truth."""
    Qd = Qd.copy()
    Qd['env'] = Qd['uid'].map(env)
    cls = []
    for r in Qd.itertuples():
        if not r.has:
            cls.append('none')
            continue
        c, _, _ = E._class(E._pose_scan(r.row), T[r.uid])
        cls.append(c)
    Qd['cls'] = cls
    if control:
        Qd['label'] = np.where(Qd['has'], 'control', 'none')
    else:
        Qd['label'] = [('none' if c == 'none' else 'true, accepted' if (c == 'found' and a) else
                        'true, refused' if c == 'found' else 'false first') for c, a in zip(Qd['cls'], Qd['accepted'])]
    return Qd


def accept(D: pd.DataFrame, rule: str, v) -> np.ndarray:
    """The candidate rule with value v on the stored quantities (rows without a hypothesis: refused)."""
    h = D['has'].to_numpy(bool)
    bound = h & D['bound_ok'].fillna(False).to_numpy(bool)
    ref = bound & D['ratio_ok'].fillna(False).to_numpy(bool)
    k1 = D['k1'].fillna(0).to_numpy(float)
    if rule == 'reference':
        return ref
    if rule == 'merge':
        return bound & (k1 >= 3) & (D['d_need'].fillna(np.inf).to_numpy(float) <= v)
    if rule == 'support':
        return ref | (bound & (D['sup2'].fillna(0).to_numpy(float) >= v))
    if rule == 'fraction':
        return ref | (bound & (D['frac'].fillna(0).to_numpy(float) >= v))
    if rule == 'ratio':
        return bound & (k1 > 0) & (D['ratio'].fillna(0).to_numpy(float) >= v)
    raise ValueError(rule)


def outcome(Db: pd.DataFrame, Dc: pd.DataFrame, rule: str, v) -> dict:
    a = accept(Db, rule, v)
    cls = Db['cls'].to_numpy()
    return dict(found=int((a & (cls == 'found')).sum()), near=int((a & (cls == 'near')).sum()),
                wrong=int((a & (cls == 'wrong')).sum()), control=int(accept(Dc, rule, v).sum()))


def choose(data: dict, rule: str, keep=None):
    """The value of the grid with the most found answers (both front-ends together) at 0 wrong places and 0 control
    answers for both front-ends; ``keep``: a sequence mask per front-end (leave-one-out)."""
    best = None
    for v in GRIDS[rule]:
        tot, ok = 0, True
        for det, (Db, Dc) in data.items():
            if keep is not None:
                Db, Dc = Db[keep(Db)], Dc[keep(Dc)]
            o = outcome(Db, Dc, rule, v)
            ok &= o['wrong'] == 0 and o['control'] == 0
            tot += o['found']
        if ok and (best is None or tot > best[1]):
            best = (v, tot)
    return None if best is None else best[0]


def first_false(Db: pd.DataFrame, Dc: pd.DataFrame, rule: str):
    """The value of the rule's quantity at which the first wrong place or control answer appears (exact)."""
    F = pd.concat([Db[Db['cls'] == 'wrong'], Dc[Dc['has']]])
    F = F[F['bound_ok'].fillna(False).astype(bool)]
    if rule == 'merge':
        F = F[F['k1'] >= 3]
        return F['d_need'].min() if len(F) else np.inf
    if rule == 'ratio':
        return F['ratio'].max() if len(F) else 0.0
    F = F[~F['ratio_ok'].fillna(False).astype(bool)]
    if rule == 'support':
        return F['sup2'].max() if len(F) else 0
    return F['frac'].max() if len(F) else 0.0


def load(split: str):
    T = B.truth()
    Q = E.queries(split)
    env = dict(zip(Q['uid'], Q['env']))
    return {det: (label(quantities(split, det, 'B'), T, env, False), label(quantities(split, det, 'Bc'), T, env, True))
            for det in DETS}


def _q(x, f='{:.2f}'):
    x = pd.Series(x).dropna()
    if not len(x):
        return '-'
    return f"{f.format(x.median())} ({f.format(x.quantile(0.1))}, {f.format(x.quantile(0.9))})"


QUANT = [('k1', 'count of the first', '{:.0f}'), ('k2', 'count of the second', '{:.0f}'),
         ('d12', 'distance first to second (m)', '{:.1f}'), ('kfar', 'best count farther than 5 m', '{:.0f}'),
         ('ratio', 'ratio (count / count farther than 5 m)', '{:.2f}'), ('dfar', 'distance of that group (m)', '{:.1f}'),
         ('log10_bound', 'log10 bound (no local term)', '{:.1f}'), ('log10_local', 'log10 local term', '{:.1f}'),
         ('log10_nfa', 'log10 NFA (bound with local term)', '{:.1f}'), ('views', 'views in the joined query', '{:.0f}'),
         ('n', 'landmarks in the joined query', '{:.0f}'), ('frac', 'verified fraction (count / landmarks)', '{:.3f}'),
         ('sup1', 'views with >= 1 verified', '{:.0f}'), ('sup2', 'views with >= 2 verified', '{:.0f}'),
         ('vmin', 'smallest verified count per view', '{:.0f}'), ('vmed', 'median verified count per view', '{:.1f}'),
         ('vfrac_med', 'median verified fraction per view', '{:.3f}'), ('votes1', 'votes of the first', '{:.0f}'),
         ('vratio', 'votes first / second', '{:.2f}')]
LABELS = ['true, refused', 'true, accepted', 'false first', 'control']


def cmd_table(a):
    data = load(a.split)
    L = [f'# Round 8: refused correct first hypotheses ({a.split}; growing horizon L_max 60 m, d 10 m, submaps)', '']
    for det, (Db, Dc) in data.items():
        bad = int((~Db.loc[Db['has'], 'check'].astype(bool)).sum() + (~Dc.loc[Dc['has'], 'check'].astype(bool)).sum())
        L += [f'## {NAMES[det]}', '', f'Rows: {len(Db)} queries, {len(Dc)} control queries; per-view counts that do '
              f'not add up to the count: {bad}.', '']
        A = pd.concat([Db, Dc])
        L += ['| label | all | outdoor | indoor |', '|---|---|---|---|']
        for lab in LABELS + ['none']:
            g = A[A['label'] == lab]
            L.append(f"| {lab} | {len(g)} | {(g['env'] == 'outdoor').sum()} | {(g['env'] == 'indoor').sum()} |")
        L.append('')
        R = Db[Db['label'] == 'true, refused']
        ro = R['bound_ok'] & ~R['ratio_ok']
        bo = ~R['bound_ok'] & R['ratio_ok']
        bb = ~R['bound_ok'] & ~R['ratio_ok']
        L += ['Cause of the refusal (true first hypotheses):', '',
              '| cause | all | outdoor | indoor |', '|---|---|---|---|']
        for name, m in (('ratio only', ro), ('bound only', bo), ('ratio and bound', bb)):
            L.append(f"| {name} | {int(m.sum())} | {int((m & (R['env'] == 'outdoor')).sum())} | "
                     f"{int((m & (R['env'] == 'indoor')).sum())} |")
        rr = R[~R['ratio_ok']]
        bins = [5, 10, 15, 30, 60, 1e9]
        cut = pd.cut(rr['dfar'], bins, right=False, labels=['5-10 m', '10-15 m', '15-30 m', '30-60 m', '60 m or more'])
        L += ['', 'Ratio refusals: distance of the best group farther than 5 m from the first:', '',
              '| distance | refusals | heading within 20 deg of the first | heading 160-200 deg | other |',
              '|---|---|---|---|---|']
        for b, g in rr.groupby(cut, observed=False):
            L.append(f"| {b} | {len(g)} | {int((g['yawfar'] <= 20).sum())} | {int((g['yawfar'] >= 160).sum())} | "
                     f"{int(((g['yawfar'] > 20) & (g['yawfar'] < 160)).sum())} |")
        L += ['', f"Second group (any distance) within 2 m of the first: {int((R['d12'] <= 2).sum())} of {len(R)} "
              f"refusals; within 5 m: {int((R['d12'] <= 5).sum())} (merged by the reference rule, not a cause).", '']
        for envn in ('outdoor', 'indoor'):
            L += [f'Quantities, {envn}: median (p10, p90)', '',
                  '| quantity | ' + ' | '.join(LABELS) + ' |', '|---|' + '---|' * len(LABELS)]
            for key, name, f in QUANT:
                cells = [_q(A.loc[(A['label'] == lab) & (A['env'] == envn), key], f) for lab in LABELS]
                L.append(f'| {name} | ' + ' | '.join(cells) + ' |')
            L.append('')
    # candidates: whole tuning set, then leave one sequence out
    seqs = sorted(set(pd.concat([data[d][0]['sequence'] for d in data])))
    L += ['## Candidate rules (both front-ends; one shared value)', '',
          '| rule | value | front-end | found / near / wrong | control answers | first false answer at | '
          'leave-one-sequence-out: found / near / wrong, control | values chosen in the folds |',
          '|---|---|---|---|---|---|---|---|']
    for rule in ['reference'] + list(GRIDS):
        v = None if rule == 'reference' else choose(data, rule)
        folds = {}
        if rule != 'reference':
            for s in seqs:
                vs = choose(data, rule, keep=lambda D, s=s: D['sequence'] != s)
                folds[s] = vs
        for det, (Db, Dc) in data.items():
            o = outcome(Db, Dc, rule, v) if (rule == 'reference' or v is not None) else None
            ff = '-' if rule == 'reference' else f'{first_false(Db, Dc, rule):g}'
            if folds:
                tot = dict(found=0, near=0, wrong=0, control=0)
                for s, vs in folds.items():
                    if vs is None:
                        continue
                    ob = outcome(Db[Db['sequence'] == s], Dc[Dc['sequence'] == s], rule, vs)
                    for k in tot:
                        tot[k] += ob[k]
                lo = f"{tot['found']} / {tot['near']} / {tot['wrong']}, {tot['control']}"
                fv = ', '.join('-' if x is None else f'{x:g}' for x in folds.values())
            else:
                lo, fv = '-', '-'
            cell = f"{o['found']} / {o['near']} / {o['wrong']} | {o['control']}" if o else 'none at 0 wrong | -'
            L.append(f"| {rule} | {'-' if v is None else f'{v:g}'} | {NAMES[det]} | {cell} | {ff} | {lo} | {fv} |")
    L += ['', f'Folds (sequences): {", ".join(seqs)}.', '']
    txt = '\n'.join(L)
    (E.E2E / f'r8report_{a.split}.md').write_text(txt)
    print(txt)


def cmd_apply(a):
    if FROZEN is None:
        raise SystemExit('no frozen rule (section 17.0)')
    rule, v = FROZEN
    data = load(a.split)
    L = [f'# Round 8: frozen rule {rule} = {v:g} on {a.split}', '',
         '| rule | front-end | all | indoor | outdoor | control answers | reference rule |', '|---|---|---|---|---|---|---|']
    for det, (Db, Dc) in data.items():
        for rr, vv in ((rule, v), ('reference', None)):
            acc = accept(Db, rr, vv)
            cls = np.where(acc, Db['cls'], 'none')
            cells = [E._tab_counts(cls), E._tab_counts(cls[Db['env'] == 'indoor']),
                     E._tab_counts(cls[Db['env'] == 'outdoor']), f"{int(accept(Dc, rr, vv).sum())} of {len(Dc)}"]
            L.append(f"| {rr} {'' if vv is None else f'{vv:g}'} | {NAMES[det]} | " + ' | '.join(cells) + ' | |')
    txt = '\n'.join(L)
    (E.E2E / f'r8apply_{a.split}.md').write_text(txt)
    print(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['table', 'apply'])
    ap.add_argument('--split', default='tune')
    a = ap.parse_args()
    {'table': cmd_table, 'apply': cmd_apply}[a.cmd](a)


if __name__ == '__main__':
    main()
