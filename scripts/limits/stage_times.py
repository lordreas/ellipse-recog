"""Median stage times of runs of the common runner (docs/scale_limits.md: the cost of count_local per query, under
load): ``run:method`` ... -> median of t_group_s (pooled fits, count, final fits), t_backend_s and the GPU working memory.

    env -u PYTHONPATH uv run python scripts/limits/stage_times.py limits-c2-gs-val:v3_quat_nb_q8 limits-cl-gs-val:v3_quat_nb_q8_cl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402

for spec in sys.argv[1:]:
    run, _, meth = spec.partition(':')
    rows = [json.loads(x) for x in (work_root() / 'runs' / run / 'results' / f'{meth}.jsonl').read_text().splitlines()
            if x.strip()]
    out = {'run': spec, 'queries': len(rows)}
    for k in ('t_group_s', 't_backend_s', 't_engine_s'):
        v = np.array([r[k] for r in rows if r.get(k) is not None], float)
        if len(v):
            out[k + '_median_ms'] = round(1e3 * float(np.median(v)), 4)
            out[k + '_mean_ms'] = round(1e3 * float(np.mean(v)), 4)
    w = np.array([r['t_gpu_peak_mb'] - r['t_gpu_resident_mb'] for r in rows if r.get('t_gpu_peak_mb') is not None])
    if len(w):
        out['gpu_work_mb_median'] = round(float(np.median(w)), 1)
    print(json.dumps(out))
