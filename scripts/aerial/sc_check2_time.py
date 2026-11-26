"""Time of the second geometric check against the map size (agent "scaling", docs/sat_scaling.md; TUNE PART ONLY;
CPU, one thread). The same hypotheses (those of the stored tail-order list that lie inside the smallest map box) are
checked on the dense corner set cropped to maps of several sizes (``CornerMap.load(keep_half=...)``); also the load
time and the host bytes of each corner map. No truth is read.

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH OMP_NUM_THREADS=1 uv run python scripts/aerial/sc_check2_time.py
Output: results/sc-check2-time.csv (one row per map size and hypothesis).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g2_check import load_queries  # noqa: E402
from g2_mapcache import path_for  # noqa: E402

from ellipse_recog.aerial import check2 as C2  # noqa: E402
from ellipse_recog.aerial.data import OUT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', default='pc-hyp1000-pc-tk2460-t12-g512-s0-ordnfa')
    ap.add_argument('--every', type=int, default=8)
    ap.add_argument('--N', type=int, default=300)
    ap.add_argument('--halves', type=float, nargs='+', default=[2500.0, 5000.0, 12500.0, 24800.0])
    a = ap.parse_args()
    z = dict(np.load(f'{OUT}/results/{a.list}.npz'))
    qs = np.arange(0, len(z['frame']), a.every)
    Qs = load_queries(z['frame'][qs], 0)
    rows = []
    hmin = min(a.halves)
    sel = None
    for half in sorted(a.halves):
        t0 = time.perf_counter()
        cmap = C2.CornerMap.load(path_for('harris05_d12k_ow4', 24800.0), keep_half=None if half >= 24800 else half)
        load_s = time.perf_counter() - t0
        if sel is None:                                 # hypotheses inside the smallest box (100 m margin)
            lo, hi = cmap.x.min(0) + 100, cmap.x.max(0) - 100
            sel = {}
            for i, q in enumerate(qs):
                t = z['t'][q, :a.N, :2]
                ok = (z['count'][q, :a.N] >= 0) & np.all((t >= lo) & (t <= hi), 1)
                sel[i] = np.flatnonzero(ok)
        n = 0
        for i, q in enumerate(qs):
            p, pd_, ps = Qs[i]
            for k in sel[i]:
                t1 = time.perf_counter()
                C2.check2(p, pd_, ps, cmap, float(z['head'][q, k]), z['t'][q, k, :2], 1.0, {})
                rows.append(dict(half_m=half, area_km2=(2 * half / 1000) ** 2, corners=len(cmap.x),
                                 host_bytes=cmap.nbytes, load_s=load_s, q=int(q), k=int(k),
                                 ms=1e3 * (time.perf_counter() - t1), loadavg=os.getloadavg()[0]))
                n += 1
        r = [x['ms'] for x in rows if x['half_m'] == half]
        print(f'half {half:.0f} m: {len(cmap.x)} corners ({cmap.nbytes / 1e6:.0f} MB), load {load_s:.1f} s, {n} checks, '
              f'median {np.median(r):.2f} ms, mean {np.mean(r):.2f} ms', flush=True)
        del cmap
    pd.DataFrame(rows).to_csv(f'{OUT}/results/sc-check2-time.csv', index=False)


if __name__ == '__main__':
    main()
