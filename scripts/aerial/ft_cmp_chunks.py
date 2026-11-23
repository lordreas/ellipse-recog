"""Check: the chunks of two big-map detectors give the same points (e.g. harris05_d5k and harris05_d5k_ow4).

    env -u PYTHONPATH uv run python scripts/aerial/ft_cmp_chunks.py 12.5 harris05_d5k harris05_d5k_ow4
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bigmap_frontend as B  # noqa: E402

k, d0, d1 = float(sys.argv[1]), sys.argv[2], sys.argv[3]
diff, same, missing, examples = 0, 0, 0, []
for i, j in B.chunk_list(k):
    f0, f1 = f'{B.BIG}/{d0}/{i}_{j}.npz', f'{B.BIG}/{d1}/{i}_{j}.npz'
    if not (os.path.exists(f0) and os.path.exists(f1)):
        missing += 1
        continue
    x0, x1 = np.load(f0)['x'], np.load(f1)['x']
    if x0.shape == x1.shape and np.array_equal(x0, x1):
        same += 1
    else:
        diff += 1
        if len(examples) < 8:
            ring = max(abs(B.E0 + (i + 0.5) * B.CORE - B.CENTRE[0]), abs(B.N0 + (j + 0.5) * B.CORE - B.CENTRE[1]))
            examples.append((i, j, len(x0), len(x1), round(ring / 1000, 2), int(os.path.getmtime(f0))))
print(f'+-{k} km: {same} chunks equal, {diff} differ, {missing} missing; examples (i, j, n0, n1, ring km, mtime):', examples)
