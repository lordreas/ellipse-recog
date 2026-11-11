"""Retrieval-only recall of the image baselines, from the candidate lists stored in the debug records.

Usage: retrieval_recall.py RUN_DIR [RUN_DIR ...] --method visual_megaloc [--split test] [--radius 15 25]
Recall@k: share of in-map queries with at least one of the first k retrieved map keyframes within
the radius of the true position. No local matching and no pose are involved.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ellipse_recog.eval import metrics as M
from ellipse_recog.eval.runner import load_results

REPO = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', type=Path, nargs='+')
    ap.add_argument('--method', required=True)
    ap.add_argument('--split', default='test')
    ap.add_argument('--map', default='outbound')
    ap.add_argument('--radius', type=float, nargs='*', default=[15.0, 25.0])
    ap.add_argument('--k', type=int, nargs='*', default=[1, 5, 50])
    ap.add_argument('--by', default='set', choices=['set', 'sequence'])
    a = ap.parse_args()
    kf = pd.read_csv(REPO / 'configs' / 'splits' / a.map / 'map.csv')[['x', 'y']].to_numpy()
    rows = []
    for run in a.runs:
        df = load_results(run)
        df = df[(df['method'] == a.method) & df['label'].isin(M.IN_MAP)]
        if a.split != 'all':
            df = df[df['split'] == a.split]
        for r in df.itertuples():
            p = run / 'debug' / a.method / f'{r.uid}.npz'
            if not p.exists():
                continue
            m = re.match(r'top \[([^\]]*)\]', str(np.load(p, allow_pickle=True)['text']))
            if not m:
                continue
            top = np.array([int(v) for v in m.group(1).split(',')])
            d = np.linalg.norm(kf[top] - np.array([r.gt[3], r.gt[7]]), axis=1)
            rows.append({'uid': r.uid, 'set': r.set, 'sequence': f'{r.set} {r.sequence}', **{f'{rad:g}m@{k}': bool((d[:k] <= rad).any()) for rad in a.radius for k in a.k}})
    out = pd.DataFrame(rows).drop_duplicates('uid', keep='last')
    cols = [c for c in out.columns if c not in ('uid', 'set', 'sequence')]
    print(f'{a.method}, {a.split} split, retrieval only (%):\n')
    print(f'| {a.by} | n | ' + ' | '.join(cols) + ' |')
    print('|---|---:|' + '---:|' * len(cols))
    for s, g in out.groupby(a.by, sort=True):
        print(f'| {s} | {len(g)} | ' + ' | '.join(f'{100 * g[c].mean():.0f}' for c in cols) + ' |')


if __name__ == '__main__':
    main()
