"""Check of a big-map detector over a box: every chunk present and readable, points and directions per chunk,
points per km2 (night 2026-11-23).

    env -u PYTHONPATH uv run python scripts/aerial/ft_check_chunks.py 24.8 harris05_d12k_ow4
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bigmap_frontend as B  # noqa: E402

k, det = float(sys.argv[1]), sys.argv[2]
cl = B.chunk_list(k)
n_pts, n_nan, missing, bad, empty = 0, 0, 0, 0, 0
for i, j in cl:
    f = f'{B.BIG}/{det}/{i}_{j}.npz'
    if not os.path.exists(f):
        missing += 1
        continue
    try:
        z = np.load(f)
        x, d = z['x'], z['dir1']
    except Exception:                                   # noqa: BLE001
        bad += 1
        continue
    if len(x) != len(d):
        bad += 1
    n_pts += len(x)
    n_nan += int(np.isnan(d).sum())
    empty += int(len(x) == 0)
km2 = len(cl) * B.CORE * B.CORE / 1e6
tmp = sum(1 for f in os.listdir(f'{B.BIG}/{det}') if f.endswith('.tmp.npz'))
print(f'+-{k} km, {det}: {len(cl)} chunks, {missing} missing, {bad} unreadable or inconsistent, {tmp} temporary files, '
      f'{empty} empty; {n_pts:,} points ({n_pts / km2:,.0f} per km2 of chunk cores), {n_nan} without a direction')
