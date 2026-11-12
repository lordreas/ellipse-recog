"""Query-by-query comparison of two standard-runner runs (same queries, one method each): status, pose before the
common ICP (translation and rotation difference), score. Prints the differing queries and the totals.

    env -u PYTHONPATH uv run python scripts/bench/compare_runs.py data/work/runs/engine-tri-val data/work/runs/gpu-tri-val
    env -u PYTHONPATH uv run python scripts/bench/compare_runs.py data/work/runs/engine-tri-test-{ab,c,de} -- \
        data/work/runs/gpu-tri-test-{ab,c,de}
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ellipse_recog.eval.runner import load_results


def load(runs: list[Path]) -> pd.DataFrame:
    df = pd.concat([load_results(r) for r in runs], ignore_index=True)
    if df['method'].nunique() != 1:
        raise SystemExit(f'one method per side expected, got {sorted(df.method.unique())}')
    return df.drop_duplicates('uid', keep='last').set_index('uid')


def compare(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    common = a.index.intersection(b.index)
    out = dict(queries_a=len(a), queries_b=len(b), common=len(common))
    sa, sb = a.loc[common, 'status'], b.loc[common, 'status']
    diff = common[sa.to_numpy() != sb.to_numpy()]
    out['status_differ'] = len(diff)
    both = common[(sa == 'ok').to_numpy() & (sb == 'ok').to_numpy()]
    dt, dr, ds = [], [], []
    for u in both:
        A = np.asarray(a.at[u, 'est'], float).reshape(4, 4)
        B = np.asarray(b.at[u, 'est'], float).reshape(4, 4)
        dt.append(float(np.linalg.norm(A[:3, 3] - B[:3, 3])))
        dr.append(float(np.abs(A[:3, :3] - B[:3, :3]).max()))
        ds.append(abs(float(a.at[u, 'score']) - float(b.at[u, 'score'])))
    out.update(both_ok=len(both), ok_a=int((sa == 'ok').sum()), ok_b=int((sb == 'ok').sum()),
               errors_a=int((a.loc[common, 'status'] == 'error').sum()), errors_b=int((b.loc[common, 'status'] == 'error').sum()),
               max_t_diff_m=max(dt, default=0.0), max_R_diff=max(dr, default=0.0), max_score_diff=max(ds, default=0.0),
               t_diff_over_1e6=int(np.sum(np.asarray(dt) > 1e-6)))
    out['differing'] = list(diff)
    return out


def main():
    argv = sys.argv[1:]
    if '--' in argv:
        k = argv.index('--')
        ra, rb = [Path(p) for p in argv[:k]], [Path(p) for p in argv[k + 1:]]
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument('a', type=Path)
        ap.add_argument('b', type=Path)
        x = ap.parse_args(argv)
        ra, rb = [x.a], [x.b]
    a, b = load(ra), load(rb)
    out = compare(a, b)
    print(f"A: {a['method'].iloc[0]} ({', '.join(map(str, ra))}); B: {b['method'].iloc[0]} ({', '.join(map(str, rb))})")
    for k, v in out.items():
        if k != 'differing':
            print(f'{k}: {v}')
    for u in out['differing']:
        print(f"  differs: {u} set {a.at[u, 'set']} label {a.at[u, 'label']}: A {a.at[u, 'status']} "
              f"(score {a.at[u, 'score']}), B {b.at[u, 'status']} (score {b.at[u, 'score']})")


if __name__ == '__main__':
    main()
