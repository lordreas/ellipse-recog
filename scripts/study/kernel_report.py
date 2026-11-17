"""Table of section 5 of docs/scale_plan.md for runs of the kernel methods (scale work, docs/scale_kernels.md).

Per run, method and set: found (answered and within 2 m, 5 deg before ICP; % of all queries of the set), near and
wrong-place answers, not-in-map answered, found after the common ICP (if the run has ICP columns), candidates
(median, share at the cap), engine time (back-end, median / p95 / max), GPU working memory (peak - resident, median
/ max), GPU memory resident after the query (the map structures). Uses ``table`` of
``scripts/boreas/freeway_report.py`` (same definitions as the freeway reports) and adds the ICP and cap columns.

    env -u PYTHONPATH uv run python scripts/study/kernel_report.py scale-k-val-ours_gpu_tri_s1 ... [--out name.csv]
Output: data/work/demos/scale/kernels/<out> (and printed)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts' / 'boreas'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.eval.runner import load_results  # noqa: E402
from freeway_report import ABSENT, candidates, table  # noqa: E402

OUT = work_root() / 'demos' / 'scale' / 'kernels'


def extra(run_id: str, cap: int, uids=None) -> pd.DataFrame:
    """Found after ICP (2 m, 5 deg), wrong after ICP, share of queries at the cap."""
    run_dir = work_root() / 'runs' / run_id
    df = load_results(run_dir)
    if uids is not None:
        df = df[df['uid'].isin(uids)]
    rows = []
    for (meth, st), d in df.groupby(['method', 'set']):
        ans = d['est'].notna()
        r = dict(run=run_id, method=meth, set=st)
        if 'te_icp' in d:
            te2, re2 = d['te_icp'].astype(float), d['re_icp'].astype(float)
            ok2 = ans & (te2 <= 2) & (re2 <= 5)
            if st in ABSENT:
                r.update(icp_not_in_map_right=int(ok2.sum()))
            else:
                r.update(found_icp=int(ok2.sum()), found_icp_pct=100 * ok2.mean(),
                         wrong_icp=int((ans & ~ok2 & (te2 > 15)).sum()), near_icp=int((ans & ~ok2 & (te2 <= 15)).sum()))
        cand = candidates(run_dir, meth, d['uid'])
        if len(cand):
            r.update(cand_at_cap_pct=100 * float((cand >= cap).mean()) if cap else 0.0)
        rows.append(r)
    return pd.DataFrame(rows)


def report(runs, cap=400_000, uids=None) -> pd.DataFrame:
    t = pd.concat([table(r, uids) for r in runs], ignore_index=True)
    e = pd.concat([extra(r, cap, uids) for r in runs], ignore_index=True)
    return t.merge(e, on=['run', 'method', 'set'], how='left')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--cap', type=int, default=400_000)
    ap.add_argument('--same-queries-as')
    ap.add_argument('--out', default='report.csv')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    uids = set(load_results(work_root() / 'runs' / a.same_queries_as)['uid']) if a.same_queries_as else None
    t = report(a.runs, a.cap, uids)
    t.to_csv(OUT / a.out, index=False)
    cols = [c for c in ('run', 'method', 'set', 'n', 'found', 'found_pct', 'near', 'wrong_place', 'not_in_map_answered',
                        'found_icp', 'wrong_icp', 'cand_med', 'cand_at_cap_pct', 'backend_ms_med', 'backend_ms_p95',
                        'backend_ms_max', 'gpu_work_mb_med', 'gpu_work_mb_max', 'gpu_resident_all_mb') if c in t]
    with pd.option_context('display.width', 300, 'display.max_columns', 40, 'display.float_format', '{:.1f}'.format):
        print(t[cols].to_string(index=False))


if __name__ == '__main__':
    main()
