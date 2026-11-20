"""Counts and identity of the runs of docs/scale_cpu3d.md, from the per-query result files of the runs.

Per run:method: queries, found (within 2 m and 5 deg of the truth), near (other answers within 15 m), wrong place
(answers beyond 15 m), answers on the not-in-map sets (E, FE, FN), engine time (t_backend_s: median / p95 / max) and
working memory (CPU: the engine's own count, t_cpu_work_mb; GPU: peak - resident). ``--pairs A B``: query by query,
the number of queries with the same status, answered by both, the largest pose difference (translation, rotation entry)
and the differing queries.

    env -u PYTHONPATH uv run python scripts/study/cpu3d_report.py scale-c3-cpu-gs-val:ours_cpu_v3 \
        --pairs scale-v-gs-val-D2:v3_quat_nb_q scale-c3-cpu-gs-val:ours_cpu_v3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.eval.runner import load_results  # noqa: E402

NOT_IN_MAP = ('E', 'FE', 'FN')


def results(spec: str) -> pd.DataFrame:
    run, _, meth = spec.partition(':')
    df = pd.concat([load_results(work_root() / 'runs' / r) for r in run.split(',')], ignore_index=True)
    if meth:
        df = df[df['method'] == meth]
    return df.drop_duplicates(['method', 'uid'], keep='last').set_index('uid')


def counts(d: pd.DataFrame) -> dict:
    ok = d['status'].isin(['ok', 'late'])
    te, re = d['te'].astype(float), d['re'].astype(float)
    found = ok & (te <= 2) & (re <= 5)
    near = ok & ~found & (te <= 15)
    wrong = ok & ~found & ~near
    nim = d['set'].isin(NOT_IN_MAP)
    out = dict(queries=len(d), in_map=int((~nim).sum()), found=int((found & ~nim).sum()),
               near=int((near & ~nim).sum()), wrong=int((wrong & ~nim).sum()), nim=int(nim.sum()),
               nim_answered=int((ok & nim).sum()), nim_found=int((found & nim).sum()))
    for s in sorted(d['set'].unique()):
        out[f'found_{s}'] = int((found & (d['set'] == s)).sum())
    t = d['t_backend_s'].astype(float) * 1e3
    out.update(ms_med=round(t.median(), 2), ms_p95=round(t.quantile(0.95), 2), ms_max=round(t.max(), 2))
    if 't_cpu_work_mb' in d:
        w = d['t_cpu_work_mb'].astype(float)
    elif 't_gpu_peak_mb' in d:
        w = d['t_gpu_peak_mb'].astype(float) - d['t_gpu_resident_mb'].astype(float)
    else:
        w = pd.Series([np.nan])
    out.update(work_mb_med=round(w.median(), 1), work_mb_max=round(w.max(), 1))
    return out


def pair(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    common = a.index.intersection(b.index)
    sa, sb = a.loc[common, 'status'].to_numpy(), b.loc[common, 'status'].to_numpy()
    both = common[(sa == 'ok') & (sb == 'ok')]
    dt, dr = [0.0], [0.0]
    for u in both:
        A = np.asarray(a.at[u, 'est'], float).reshape(4, 4)
        B = np.asarray(b.at[u, 'est'], float).reshape(4, 4)
        dt.append(float(np.linalg.norm(A[:3, 3] - B[:3, 3])))
        dr.append(float(np.abs(A[:3, :3] - B[:3, :3]).max()))
    return dict(common=len(common), same_status=int((sa == sb).sum()), both_answered=len(both),
                max_t_diff_m=max(dt), max_R_diff=max(dr), differing=[str(u) for u in common[sa != sb]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='*', help='run[,run...]:method')
    ap.add_argument('--pairs', nargs='*', default=[], help='A B [A B ...]: run:method pairs to compare')
    a = ap.parse_args()
    for spec in a.runs:
        print(spec, counts(results(spec)))
    p = a.pairs
    for i in range(0, len(p) - 1, 2):
        print(f'{p[i]} vs {p[i + 1]}:', pair(results(p[i]), results(p[i + 1])))


if __name__ == '__main__':
    main()
