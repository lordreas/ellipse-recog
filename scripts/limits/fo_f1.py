"""F1: loss funnel of the reference with the object check on the tuning part (agent "fwopp", ORACLE diagnosis; the
truth is read only here, for the labels and the stages).

Input: the GPU pass ``fo_run.py --set tune`` (``<OUT>/runs/<tag>-tune.csv``). Stages of a refused scan, in order:
  L  no vote bin near the truth (one cell in x, y, z and one heading step), among all candidates without a cap;
  V  a true bin exists but is not among the reference's 8 chosen bins;
  X  a true bin is chosen but its verified group is not within 2 m and 5 deg (the pooled fit moved away);
  O  a true group is verified but another group has a higher count;
  D  the true group is first and the decision refuses it (ratio / bound; the bound split into its base term and the
     local term; the object check did not rescue it).
Per scan also the ORACLE evidence at the truth: query objects with a map object within 1 m at the true pose, the count
of the pooled fit started from the truth (``oc_count``), and whether the decision would accept that count if the true
group were first (bound with the local term at the true pose; ratio against the best other group of the reference).

    env -u PYTHONPATH uv run python scripts/limits/fo_f1.py --tag l512
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fo_lib as L  # noqa: E402

STAGES = ['found', 'near', 'wrong', 'L', 'V', 'X', 'O', 'D']
NAMES = {'found': 'found', 'near': 'near (2-15 m)', 'wrong': 'wrong place', 'L': 'L: no true vote bin (landmarks)',
         'V': 'V: true bin not among the 8 chosen (vote)', 'X': 'X: true bin chosen, group fit not true (verification)',
         'O': 'O: true group verified, not first (order)', 'D': 'D: true group first, refused (decision)'}


def stage(r) -> str:
    if r.ref_cls in ('found', 'near', 'wrong'):
        return r.ref_cls
    if r.votes_true <= 0:
        return 'L'
    if r.ref_bin_true < 0:
        return 'V'
    if r.ref_group_true < 0:
        return 'X'
    if r.ref_group_true > 0:
        return 'O'
    return 'D'


def oracle_decision(r, n_views: int, col: str = 'oc_count') -> tuple[bool, bool]:
    """Would the decision accept the oracle count ``col`` (bound with the local term at the truth; ratio against the
    best count of the reference's groups that are not true)? ORACLE."""
    from ellipse_recog.core.decision import log10_local, log10_nfa
    v = getattr(r, col)
    k, n = int(v) if np.isfinite(v) else 0, int(r.n)
    if k <= 0:
        return False, False
    base = log10_nfa(k, n, float(r.p_true), max(int(r.ref_fits), n_views))
    shc = np.array([int(v) for v in str(r.shc_true).split()])
    loc = log10_local(k, n, shc)
    lnfa = float(np.logaddexp(base * math.log(10), loc * math.log(10)) / math.log(10)) if np.isfinite(loc) else base
    other = int(r.ref_count_other) if np.isfinite(r.ref_count_other) else 0
    return bool(lnfa < -2.0), bool(k >= 3 * max(other, 1))


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='l512')
    ap.add_argument('--n-views', type=int, default=0, help='map views (default: from the run log)')
    a = ap.parse_args()
    d = pd.read_csv(L.OUT / 'runs' / f'{a.tag}-tune.csv')
    n_views = a.n_views or 22003
    # the best count of the reference's groups farther than 5 m from the truth (for the oracle ratio), from the stored
    # debug files of the reference run
    d['ref_count_other'] = np.nan
    from ellipse_recog.cross import data as D
    P = D.Pack.load('fw')
    at = {u: i for i, u in enumerate(P.uid)}
    for i, r in enumerate(d.itertuples()):
        T = P.T_gt[at[r.uid]]
        z = np.load(L.STORED_RUN / 'debug' / L.OBJ / f'{r.uid}.npz')
        if 'group_t_cm' not in z.files:
            d.loc[i, 'ref_count_other'] = 0
            continue
        gt = z['group_t_cm'].astype(np.float64) / 100.0         # cm, int64 (the stored group_t is float16)
        far = np.linalg.norm(gt[:, :2] - T[:2, 3], axis=1) > 5.0
        gc = z['group_count']
        d.loc[i, 'ref_count_other'] = int(gc[far].max()) if far.any() else 0
    d['stage'] = [stage(r) for r in d.itertuples()]
    ob = [oracle_decision(r, n_views) for r in d.itertuples()]
    d['oracle_bound_ok'] = [int(b) for b, _ in ob]
    d['oracle_ratio_ok'] = [int(c) for _, c in ob]
    d['oracle_accept'] = d.oracle_bound_ok & d.oracle_ratio_ok
    ob = [oracle_decision(r, n_views, 'count_true') for r in d.itertuples()]
    d['truth_bound_ok'] = [int(b) for b, _ in ob]                 # the count at the true pose passes the bound
    d['stretch'] = np.where(d.s >= 45000, '45-50 km', '20-25 km')
    # decision terms of the stage D scans
    term = []
    for r in d.itertuples():
        if r.stage != 'D':
            term.append('')
            continue
        ratio_ok, bound_ok = bool(r.ref_ratio_ok), bool(r.ref_bound_ok)
        base_ok = bool(r.ref_base < -2.0)
        if not bound_ok:
            b = 'bound (base term)' if not base_ok else 'bound (local term)'
            term.append(b if ratio_ok else 'ratio and ' + b)
        else:
            term.append('ratio (object check refused too)')
    d['refused_by'] = term
    out = L.TABLES / f'fo-f1-tune.csv'
    cols = ['uid', 'set', 's', 'near_map_m', 'stretch', 'n', 'rep08', 'rep10', 'n_near40', 'rep10_near40', 'count_true',
            'ref_cls', 'ref_te', 'ref_re', 'ref_obj_answered', 'ref_count', 'ref_count_far', 'ref_lnfa', 'ref_base',
            'ref_local', 'ref_ratio_ok', 'ref_bound_ok', 'ref_fits', 'ref_cands', 'ref_bin_true', 'ref_group_true',
            'ref_true_count', 'ref_count_other', 'candidates', 'fits', 'bins', 'votes_true', 'n_more', 'rank_chosen',
            'list_true', 'oc_pairs', 'oc_count', 'oc_te', 'oc_he', 'p_true', 'shc_true_max', 'oracle_bound_ok',
            'oracle_ratio_ok', 'oracle_accept', 'truth_bound_ok', 'stage', 'refused_by', 'ref_keep_same']
    d[[c for c in cols if c in d.columns]].to_csv(out, index=False)
    lines = [f'# F1 funnel of the reference with the object check, tuning part ({len(d)} scans; ORACLE)', '']
    lines += ['| Stage | all | 20-25 km | 45-50 km | median objects within 1 m at the truth | median count at the true '
              'pose | median oracle count | the bound passes at the true pose | decision would accept the oracle count |',
              '|---|---|---|---|---|---|---|---|---|']
    for s in STAGES:
        m = d.stage == s
        if not m.any():
            continue
        c1 = int((m & (d.stretch == '20-25 km')).sum())
        c2 = int((m & (d.stretch == '45-50 km')).sum())
        lines.append(f'| {NAMES[s]} | {int(m.sum())} | {c1} | {c2} | {np.median(d.rep10[m]):.0f} of '
                     f'{np.median(d.n[m]):.0f} | {np.median(d.count_true[m]):.0f} | {np.nanmedian(d.oc_count[m]):.0f} | '
                     f'{int(d.truth_bound_ok[m].sum())} | {int(d.oracle_accept[m].sum())} |')
    lines += ['', 'Refused by (stage D):', '']
    for k, v in d[d.stage == 'D'].refused_by.value_counts().items():
        lines.append(f'- {k}: {v}')
    lines += ['', 'Stage V: rank of the true bin among all bins (bins with more votes), quartiles: ' +
              ' / '.join(f'{v:.0f}' for v in np.percentile(d.n_more[d.stage == 'V'], [25, 50, 75])) if (d.stage == 'V').any() else '']
    lines += ['Stage V: true bin among the first 512 chosen (stable order): '
              f"{int(((d.stage == 'V') & (d.rank_chosen >= 0)).sum())} of {int((d.stage == 'V').sum())}"]
    lines += ['Stage V and L: true group in the 512-list after verification: '
              f"{int(((d.stage.isin(['V', 'L'])) & (d.list_true >= 0)).sum())}"]
    (L.OUT / 'fo-f1.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'-> {out}')


if __name__ == '__main__':
    main()
