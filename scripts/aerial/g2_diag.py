"""ORACLE diagnosis of the second geometric check (agent geo2; tune part; the truth is used for the diagnosis only).

    env -u PYTHONPATH uv run python scripts/aerial/g2_diag.py --name tk2460-t12-s0-rts --score llr_sym [--N 300]

For every query whose true place is in the first N of the list (list pose within 10 m and 5 deg of the truth) but is
not the answer after the check: the statistics of the best true hypothesis against the answer, and the reason:
  pose    the refit of the true hypothesis ends away from the truth (list pose error, heading);
  weak    the true place holds few corners found again: even the check started from the true pose (ORACLE run
          g2-oracle-*) scores below the answer;
  rank    the check at the true hypothesis scores below the answer, but the check from the true pose would win
          (the refit from the list pose does not reach the optimum);
  near    the answer is within 50 m of the truth (same place, pose or heading outside the found limits).
Writes results/g2-diag-<name>-<score>-n<N>.csv.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g2_eval as E  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--score', required=True)
    ap.add_argument('--N', type=int, default=300)
    a = ap.parse_args()
    d = E.load(a.name)
    base = a.name.rsplit('-', 1)[0]                    # tk2460-t12-s0 of tk2460-t12-s0-rts
    o = np.load(f'{E.RES}/g2-oracle-{base}.npz')
    od = {k: o[k] for k in o.files}
    assert np.array_equal(od['frame'], d['frame'])
    sc = E.score_of(d, a.score)
    so = E.score_of({**{k: v[:, None] for k, v in od.items()}, 'valid': np.ones((len(od['frame']), 1), bool),
                     'k': np.zeros((len(od['frame']), 1))}, a.score)[:, 0]
    j, s1, _ = E.choose(d, sc, a.N)
    rows = []
    for q in range(len(j)):
        lt = np.flatnonzero(d['ltrue'][q, :a.N])
        if not len(lt) or d['rtrue'][q, j[q]]:
            continue
        # the best true hypothesis after the check (by score), else the first true one of the list
        rt = lt[d['rtrue'][q, lt]]
        k = int(rt[np.argmax(sc[q, rt])]) if len(rt) else int(lt[0])
        if d['rdist'][q, j[q]] <= E.WRONG_M:
            why = 'near'
        elif not d['rtrue'][q, k]:
            why = 'pose'
        elif so[q] <= s1[q]:
            why = 'weak'
        else:
            why = 'rank'
        rows.append(dict(frame=int(d['frame'][q]), why=why, answer=int(j[q]), answer_score=s1[q],
                         answer_dist=d['rdist'][q, j[q]], answer_c2=d['c2'][q, j[q]], answer_rho=d['rho'][q, j[q]],
                         answer_fdir=d.get('fdir', np.full_like(sc, np.nan))[q, j[q]],
                         true_index=k, true_score=sc[q, k], true_c2=d['c2'][q, k], true_scale=d['scale'][q, k],
                         true_list_te=d['ldist'][q, k], true_list_re=d['ldang'][q, k],
                         true_ref_te=d['rdist'][q, k], true_ref_re=d['rdang'][q, k], true_rho=d['rho'][q, k],
                         oracle_score=so[q], oracle_c2=od['c2'][q], oracle_scale=od['scale'][q],
                         oracle_c2_norefit=od['c2_norefit'][q], n=int(d['n'][q, 0])))
    df = pd.DataFrame(rows)
    path = f'{E.RES}/g2-diag-{a.name}-{a.score}-n{a.N}.csv'
    df.to_csv(path, index=False)
    print(f'{a.name} {a.score} N={a.N}: {len(df)} queries with the true place in the list but not first after the '
          f'check; reasons {df.why.value_counts().to_dict() if len(df) else {}}')
    pd.set_option('display.width', 250)
    if len(df):
        print(df[['frame', 'why', 'answer', 'answer_score', 'answer_dist', 'answer_c2', 'true_index', 'true_score',
                  'true_c2', 'true_scale', 'true_list_te', 'true_list_re', 'true_ref_te', 'true_ref_re',
                  'oracle_score', 'oracle_c2', 'oracle_scale', 'n']].round(2).to_string(index=False))
    print('wrote', path)


if __name__ == '__main__':
    main()
