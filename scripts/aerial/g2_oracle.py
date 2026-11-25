"""ORACLE diagnosis of the second geometric check (agent geo2; tune part; the truth is used here, never in the check):
``check2`` started from the TRUE pose of every query (scale 1 = the rangefinder scale), to compare the statistics at
the true place with those of the list's hypotheses.

    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/aerial/g2_oracle.py --strip 0 \
        --name tk2460-t12-s0
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g2_check import RES, load_queries  # noqa: E402
from g2_eval import TRUTH  # noqa: E402
from g2_mapcache import path_for  # noqa: E402

from ellipse_recog.aerial import check2 as C2  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--strip', type=int, default=0)
    ap.add_argument('--name', required=True)
    ap.add_argument('--prm', default='')
    a = ap.parse_args()
    prm = {}
    for kv in filter(None, a.prm.split(',')):
        k, v = kv.split('=')
        prm[k] = tuple(float(x) for x in v.split(':')) if ':' in v else float(v)
    qz = np.load(TRUTH[a.strip])
    cmap = C2.CornerMap.load(path_for('harris05_d12k_ow4', 24800.0))
    Qs = load_queries(qz['frame'], a.strip)
    rows = []
    for i, (q, qd, qs) in enumerate(Qs):
        h = math.atan2(qz['R'][i, 1, 0], qz['R'][i, 0, 0])
        r = C2.check2(q, qd, qs, cmap, h, qz['t'][i], 1.0, prm)
        r0 = C2.check2(q, qd, qs, cmap, h, qz['t'][i], 1.0, prm, refit=False)
        r.update({f'{k}_norefit': v for k, v in r0.items() if k[0] in 'ct' and k[1:2].isdigit()})
        rows.append(r)
    keys = sorted(rows[0])
    out = {k: np.array([r[k] for r in rows], np.float64) for k in keys}
    path = f'{RES}/g2-oracle-{a.name}.npz'
    np.savez(path, frame=qz['frame'], **out)
    print('wrote', path, '| true pose: refit scale median', np.round(np.median(out['scale']), 4),
          'quartiles', np.round(np.percentile(out['scale'], [25, 75]), 4), '| c2 median', np.median(out['c2']),
          'without refit', np.median(out['c2_norefit']))


if __name__ == '__main__':
    main()
