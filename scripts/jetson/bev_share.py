"""Share of the query landmarks that keep their place within 0.05 m under a front-end option (docs/jetson_bevplace.md
part 3): all Spires tuning queries (1 s submaps), objects + top-view corners, GPU front-end with and without the option.

    SPIRES_ROOT=... WORK_ROOT=... env -u PYTHONPATH uv run python scripts/jetson/bev_share.py --opt gpu_corners|f32
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'spires'))
import runtime_cuda as RC  # noqa: E402
from ellipse_recog.landmarks.base import make_extractor  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--opt', required=True, choices=['gpu_corners', 'f32'])
a = ap.parse_args()
base = dict(objects=dict(RC.OBJ), topview=dict(RC.TOPVIEW))
var = dict(objects=dict(RC.OBJ), topview=dict(RC.TOPVIEW))
if a.opt == 'gpu_corners':
    var['topview']['gpu_corners'] = True
else:
    var['f32'] = True
fa, fb = make_extractor('frontend_cuda', **base), make_extractor('frontend_cuda', **var)
kept, tot = np.zeros(2), np.zeros(2)
count = np.zeros((2, 2))
for r in RC.E.queries('tune').to_dict('records'):
    s, T, R = RC.spires_input(r, 'sub')
    la, lb = fa.extract_scans(s, T, R), fb.extract_scans(s, T, R)
    for t in (0, 1):
        x, y = la.xyz[la.tag == t], lb.xyz[lb.tag == t]
        count[t] += (len(x), len(y))
        if len(x) and len(y):
            kept[t] += (cKDTree(y).query(x)[0] <= 0.05).sum()
        tot[t] += len(x)
for t, n in ((0, 'objects'), (1, 'corners')):
    print(f'{a.opt}: {n} kept within 0.05 m {100 * kept[t] / max(tot[t], 1):.2f}% of {int(tot[t])}; '
          f'count base {int(count[t, 0])}, option {int(count[t, 1])}')
