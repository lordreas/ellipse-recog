"""Query-by-query comparison of two methods on cached objects (no runner, no ground truth).

Default: ``ours_vote`` (configs/boreas/vote.toml) against ``ours_engine`` (configs/boreas/engine.toml) on the
queries of a run directory (default ``vote-val``, the validation split). Both read the same cached objects.
Prints, per query, answered or not and the pose difference; at the end the counts.

    env -u PYTHONPATH uv run python scripts/core/engine_compare.py
    env -u PYTHONPATH uv run python scripts/core/engine_compare.py --b-method ours_engine_full
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ellipse_recog.boreas.paths import work_root
from ellipse_recog.eval.runner import map_workdir
from ellipse_recog.methods import ours_engine, ours_vote  # noqa: F401  (registry)
from ellipse_recog.api import make_method


def load(config: Path, name: str):
    p = dict(tomllib.loads(config.read_text())['methods'][name])
    m = make_method(p.pop('method', name), p)
    m.name = name
    m.load_map(map_workdir(m, 'outbound', work_root()))
    return m


def pose_diff(A, B):
    dt = float(np.linalg.norm(A[:3, 3] - B[:3, 3]))
    c = (np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2
    return dt, float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a-config', type=Path, default=Path('configs/boreas/vote.toml'))
    ap.add_argument('--a-method', default='ours_vote')
    ap.add_argument('--b-config', type=Path, default=Path('configs/boreas/engine.toml'))
    ap.add_argument('--b-method', default='ours_engine')
    ap.add_argument('--run', default='vote-val', help='run directory whose queries.csv lists the queries')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', type=Path, default=None, help='CSV with one row per query')
    a = ap.parse_args()
    q = pd.read_csv(work_root() / 'runs' / a.run / 'queries.csv')
    if a.limit:
        q = q.iloc[:a.limit]
    A, B = load(a.a_config, a.a_method), load(a.b_config, a.b_method)
    rows = []
    for _, r in q.iterrows():
        f = SimpleNamespace(uid=r['uid'])
        t0 = time.perf_counter()
        ea = A.localize(f)
        t1 = time.perf_counter()
        eb = B.localize(f)
        t2 = time.perf_counter()
        row = dict(uid=r['uid'], set=r['set'], label=r['label'], a=ea.T_map_lidar is not None,
                   b=eb.T_map_lidar is not None, a_s=t1 - t0, b_s=t2 - t1,
                   a_score=ea.score, b_score=eb.score)
        if row['a'] and row['b']:
            row['dt'], row['dr'] = pose_diff(ea.T_map_lidar, eb.T_map_lidar)
        rows.append(row)
    df = pd.DataFrame(rows)
    both = df[df.a & df.b]
    print(f"{len(df)} queries; answered: {a.a_method} {int(df.a.sum())}, {a.b_method} {int(df.b.sum())}; "
          f"only {a.a_method} {int((df.a & ~df.b).sum())}, only {a.b_method} {int((~df.a & df.b).sum())}")
    if len(both):
        print(f"both answered {len(both)}: pose difference max {both.dt.max():.3g} m, {both.dr.max():.3g} deg; "
              f"score difference max {np.abs(both.a_score - both.b_score).max():.3g}")
    print(f"median time per query: {a.a_method} {1e3 * df.a_s.median():.1f} ms, {a.b_method} {1e3 * df.b_s.median():.1f} ms "
          '(under load)')
    print(df.groupby('set')[['a', 'b']].sum().to_string())
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(a.out, index=False)


if __name__ == '__main__':
    sys.exit(main())
