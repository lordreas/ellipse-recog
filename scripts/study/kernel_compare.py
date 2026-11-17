"""Query-by-query comparison of two runs (status, pose before ICP) with a method filter per side; prints the
differing queries with the debug text of both sides (candidates, counts, votes). Wraps scripts/bench/compare_runs.py.

    env -u PYTHONPATH uv run python scripts/study/kernel_compare.py noline-val:ours_engine_tri_noline \
        scale-k-val-noline-tri  [more runs of side B ...]
A side is 'run[,run...][:method]'.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts' / 'bench'))
from compare_runs import compare  # noqa: E402
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.eval.runner import load_results  # noqa: E402


def side(spec: str) -> tuple[pd.DataFrame, list[Path]]:
    runs, _, method = spec.partition(':')
    dirs = [work_root() / 'runs' / r for r in runs.split(',')]
    df = pd.concat([load_results(d).assign(_run=str(d)) for d in dirs], ignore_index=True)
    if method:
        df = df[df['method'] == method]
    if df['method'].nunique() != 1:
        raise SystemExit(f'one method per side expected in {spec}, got {sorted(df.method.unique())}')
    return df.drop_duplicates('uid', keep='last').set_index('uid'), dirs


def text(df, u):
    p = Path(df.at[u, '_run']) / 'debug' / df.at[u, 'method'] / f'{u}.npz'
    try:
        return str(np.load(p)['text'])
    except Exception:
        return ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    a = ap.parse_args()
    A, _ = side(a.a)
    B, _ = side(a.b)
    out = compare(A, B)
    print(f"A: {A['method'].iloc[0]} ({a.a}); B: {B['method'].iloc[0]} ({a.b})")
    for k, v in out.items():
        if k != 'differing':
            print(f'{k}: {v}')
    for u in out['differing']:
        print(f"  differs: {u} set {A.at[u, 'set']} label {A.at[u, 'label']}: A {A.at[u, 'status']} "
              f"(score {A.at[u, 'score']}), B {B.at[u, 'status']} (score {B.at[u, 'score']})\n    A: {text(A, u)}\n"
              f"    B: {text(B, u)}")


if __name__ == '__main__':
    main()
