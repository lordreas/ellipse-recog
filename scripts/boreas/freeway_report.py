"""Freeway (Boreas Road Trip) against Glen Shields: recall, wrong answers, latency and memory of the frozen methods.

Reads runs of the standard runner (``data/work/runs/<id>/results/*.jsonl``) and writes one table per run and
method and set. Definitions (as in the Boreas reports):
- found: answered and within 2 m and 5 deg before ICP; after ICP also at (0.25 m, 2 deg);
- near: answered in map, not found, within 15 m; wrong place: answered in map, more than 15 m off;
- not-in-map answered: answered queries of the sets labelled ``absent`` (E, FE, FN).
Latency: the method's back-end time (engine, without the object front-end) and the front-end time, from the
runner's wall clock; GPU memory: peak allocated during the engine call and allocated after it (= the map's
GPU state of all methods of the run), from ``torch.cuda`` (columns ``t_gpu_peak_mb``, ``t_gpu_resident_mb``); the
query's working memory is peak - resident. The map's own GPU memory per method: ``freeway_memory.py``. Candidates per query
from the stored debug text (``candidates=``; the frozen cap is 400,000).

  env -u PYTHONPATH uv run python scripts/boreas/freeway_report.py freeway-tri freeway-quad gs-mem-ref
  env -u PYTHONPATH uv run python scripts/boreas/freeway_report.py freeway-tri freeway-cap4m \
      --same-queries-as freeway-cap4m --out cap_ablation.csv
Output: data/work/demos/freeway/summary.csv (and printed)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.eval.runner import load_results  # noqa: E402

ABSENT = {'E', 'FE', 'FN'}
OUT = work_root() / 'demos' / 'freeway'


def candidates(run_dir: Path, method: str, uids) -> pd.Series:
    out = {}
    for u in uids:
        p = run_dir / 'debug' / method / f'{u}.npz'
        if not p.exists():
            continue
        try:
            text = str(np.load(p)['text'])
        except Exception:
            continue
        m = re.search(r'candidates=(\d+)', text)
        if m:
            out[u] = int(m.group(1))
    return pd.Series(out, dtype=float)


def table(run_id: str, uids=None) -> pd.DataFrame:
    run_dir = work_root() / 'runs' / run_id
    df = load_results(run_dir)
    if uids is not None:
        df = df[df['uid'].isin(uids)]
    man = json.loads((run_dir / 'manifest.json').read_text())
    rows = []
    for (meth, st), d in df.groupby(['method', 'set']):
        ans = d['est'].notna()
        te, re_ = d['te'].astype(float), d['re'].astype(float)
        found = ans & (te <= 2) & (re_ <= 5)
        te2, re2 = d.get('te_icp', pd.Series(np.nan, d.index)).astype(float), d.get(
            're_icp', pd.Series(np.nan, d.index)).astype(float)
        cand = candidates(run_dir, meth, d['uid'])
        mp = man['maps'].get(meth, {})
        r = dict(run=run_id, map_split=man['run']['map_split'], method=meth, set=st, n=len(d),
                 answered=int(ans.sum()))
        if st in ABSENT:
            # the label says: no map keyframe within 50 m; the map objects reach further, so an answer can still
            # be at the right place
            r.update(not_in_map_answered=int(ans.sum()), of_which_right_place=int(found.sum()),
                     of_which_wrong_place=int((ans & (te > 15)).sum()))
        else:
            r.update(found=int(found.sum()), found_pct=100 * found.mean(),
                     near=int((ans & ~found & (te <= 15)).sum()), wrong_place=int((ans & (te > 15)).sum()),
                     found_icp_25cm=int((ans & (te2 <= 0.25) & (re2 <= 2)).sum()))
        # front-end: the stored extraction time of the objects (t_frontend_s; the wall time is a cache read)
        b, f = d['backend_s'].astype(float) * 1e3, d.get('t_frontend_s', pd.Series(np.nan)).astype(float) * 1e3
        r.update(backend_ms_med=b.median(), backend_ms_p95=b.quantile(0.95), backend_ms_max=b.max(),
                 frontend_ms_med=f.median(),
                 late=int((d['status'] == 'late').sum()), errors=int((d['status'] == 'error').sum()))
        if 't_gpu_peak_mb' in d:
            # process-wide counters: resident = the maps of every method loaded in the run; the query's own
            # working memory = peak - resident
            res_mb = d['t_gpu_resident_mb'].astype(float)
            g = d['t_gpu_peak_mb'].astype(float) - res_mb
            r.update(gpu_work_mb_med=g.median(), gpu_work_mb_p95=g.quantile(0.95), gpu_work_mb_max=g.max(),
                     gpu_resident_all_mb=res_mb.median())
        if len(cand):
            r.update(cand_med=cand.median(), cand_p90=cand.quantile(0.9), cand_capped=int((cand >= 400_000).sum()))
        r.update(map_bytes=mp.get('map_bytes'), map_build_s=mp.get('build_s'))
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--same-queries-as', help='keep only the queries of this run (ablations on a subset)')
    ap.add_argument('--out', default='summary.csv')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    uids = None
    if a.same_queries_as:
        uids = set(load_results(work_root() / 'runs' / a.same_queries_as)['uid'])
    t = pd.concat([table(r, uids) for r in a.runs], ignore_index=True)
    t.to_csv(OUT / a.out, index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 40, 'display.float_format', '{:.1f}'.format):
        print(t.drop(columns=['run']).to_string(index=False))


if __name__ == '__main__':
    main()
