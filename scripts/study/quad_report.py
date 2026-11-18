"""Table of the quad memory work (docs/scale_quads.md) for runs of kernel methods, by the definitions of the user's
decision of 2026-11-18: no in-map label by distance, an answer within 2 m and 5 deg of the truth is found in every
set (including FE, FN and Glen Shields E), near = other answers within 15 m, wrong place = answers beyond 15 m.

Per run, method and set: n, answered, found (and % of n), near, wrong place, candidates (all pairs within the radius,
median, from the debug text), share of queries at the frozen cap (400,000) and at 4 million, engine time of the runner
(``backend_s``: median / p95 / max; under the load of the run), GPU working memory (peak - resident: median / max).
A pooled row per run ("all") follows.

    env -u PYTHONPATH uv run python scripts/study/quad_report.py scale-q-gs-val-k2 ... [--out name.csv]
Output: data/work/demos/scale/quads/<out> (and printed)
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
from freeway_report import candidates  # noqa: E402

OUT = work_root() / 'demos' / 'scale' / 'quads'


def rows_of(run_id: str, method: str | None = None) -> list[dict]:
    run_dir = work_root() / 'runs' / run_id
    df = load_results(run_dir)
    if method:
        df = df[df['method'] == method]
    df = df.drop_duplicates('uid', keep='last')
    out = []
    for (meth, st), d in list(df.groupby(['method', 'set'])) + [((m, 'all'), g) for m, g in df.groupby('method')]:
        ok = d['status'].eq('ok')
        te, re = d['te'].astype(float), d['re'].astype(float)
        found = ok & (te <= 2) & (re <= 5)
        near = ok & ~found & (te <= 15)
        wrong = ok & ~found & ~near
        cand = candidates(run_dir, meth, d['uid'])
        work = d['t_gpu_peak_mb'].astype(float) - d['t_gpu_resident_mb'].astype(float)
        ms = 1e3 * d['backend_s'].astype(float)
        out.append(dict(run=run_id, method=meth, set=st, n=len(d), answered=int(ok.sum()), found=int(found.sum()),
                        found_pct=100 * found.mean(), near=int(near.sum()), wrong_place=int(wrong.sum()),
                        cand_med=float(cand.median()) if len(cand) else np.nan,
                        at_400k_pct=100 * float((cand >= 400_000).mean()) if len(cand) else np.nan,
                        at_4m_pct=100 * float((cand >= 4_000_000).mean()) if len(cand) else np.nan,
                        n_at_400k=int((cand >= 400_000).sum()), n_at_4m=int((cand >= 4_000_000).sum()),
                        ms_med=ms.median(), ms_p95=ms.quantile(0.95), ms_max=ms.max(),
                        work_mb_med=work.median(), work_mb_max=work.max(),
                        resident_mb=float(d['t_gpu_resident_mb'].astype(float).median())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+', help="run id or run:method")
    ap.add_argument('--out', default='report.csv')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in a.runs:
        run, _, meth = r.partition(':')
        rows += rows_of(run, meth or None)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / a.out, index=False)
    with pd.option_context('display.width', 300, 'display.max_columns', 40, 'display.float_format', '{:.1f}'.format):
        print(t.to_string(index=False))


if __name__ == '__main__':
    main()
