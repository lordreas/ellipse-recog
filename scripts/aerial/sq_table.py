"""Compact tables of the summaries of scripts/aerial/sq_eval.py (results/sq-*.json; brief "seq").

    env -u PYTHONPATH uv run python scripts/aerial/sq_table.py sq-s0-2460-oracle-pair sq-s0-2460-oracle-pair-long \
        --where "tol_m == 10 and N == 300"

The summaries are counts over the per-query files results/sq-<run>.csv and -nim.csv (written by the same script).
``--recount``: recount found / near / wrong place / control acceptances of the no-threshold rule from the CSVs.
"""
import argparse
import json
import os

import pandas as pd

from ellipse_recog.aerial.data import OUT

COLS = {'pair': ['gap', 'N', 'tol_m', 'tol_rel', 'tol_deg', 'queries', 'true_in_list', 'both_true_in_list',
                 'true_pair_agrees', 'queries_with_false_agreement', 'control_queries_with_agreement',
                 'found', 'near', 'wrong_place', 'control_accepted', 'thr_found', 'thr_near', 'thr_wrong',
                 'thr_control'],
        'other': ['members', 'ov_max', 'n', 'step', 'k', 'N', 'tol_m', 'tol_rel', 'tol_deg', 'queries',
                  'first_gap_median', 'delay_median', 'true_in_list', 'true_supported', 'found', 'near',
                  'wrong_place', 'control_accepted', 'thr_found', 'thr_wrong', 'thr_control']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--where', default=None)
    ap.add_argument('--recount', action='store_true')
    a = ap.parse_args()
    for run in a.runs:
        s = json.load(open(f'{OUT}/results/{run}.json'))
        df = pd.DataFrame(s['rows'])
        if a.where:
            df = df.query(a.where)
        cols = [c for c in COLS['pair' if s['mode'] == 'pair' else 'other'] if c in df]
        print(f'== {run} ({s["list"]}, motion {s["motion"]}, {len(df)} settings)')
        print(df[cols].to_string(index=False))
        if a.recount:
            d = pd.read_csv(f'{OUT}/results/{run}.csv')
            c = pd.read_csv(f'{OUT}/results/{run}-nim.csv')
            keys = [k for k in ('gap', 'members', 'ov_max', 'n', 'step', 'k', 'N', 'tol_m', 'tol_rel', 'tol_deg')
                    if k in d]
            g = d.groupby(keys).agg(found=('found', 'sum'), near=('near', 'sum'), wrong=('wrong_place', 'sum'))
            g['control'] = c.groupby(keys).accepted.sum()
            g = g.reset_index()
            if a.where:
                g = g.query(' and '.join(x for x in a.where.split(' and ') if x.split()[0] in g))
            print('recount from the CSVs:')
            print(g.to_string(index=False))
    if not a.runs:
        print(os.listdir(f'{OUT}/results'))


if __name__ == '__main__':
    main()
