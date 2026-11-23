"""Check of the piece build: the union of the map triples of all pieces equals the triples of the single map (cached
block tuples of scripts/aerial/run.py), each triple in exactly one piece, same descriptors.

    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/aerial/pc_check_union.py --half 5000
"""
import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import load_config  # noqa: E402

from ellipse_recog.aerial import pieces as PC  # noqa: E402
from ellipse_recog.aerial.data import OUT  # noqa: E402
from ellipse_recog.core.engine import map_key  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--half', type=float, default=5000)
ap.add_argument('--size', type=float, default=5000)
ap.add_argument('--margin', type=float, default=400)
ap.add_argument('--map', default='big_d_harris05_d5k_z19')
ap.add_argument('--config', default='configs/aerial/p3_final/tri_harris5k_cap64m.toml')
a = ap.parse_args()
cfg, _ = load_config(a.config)
key = hashlib.sha1(json.dumps([a.map, a.half, False, map_key(cfg)], sort_keys=True, default=str).encode()).hexdigest()[:12]
z = np.load(f'{OUT}/maps/{a.map}_h{int(a.half)}_{key}_blocks.npz')
T1, H1 = z['tuples'], z['hashes']
d = PC.map_dir(a.map, a.half, a.size, a.margin, cfg)
T2, H2 = [], []
for f in sorted(glob.glob(f'{d}/[0-9]*.npz')):
    y = np.load(f)
    T2.append(y['tuples'])
    H2.append(y['hashes'])
T2, H2 = np.concatenate(T2), np.concatenate(H2)
o1, o2 = np.lexsort(T1.T[::-1]), np.lexsort(T2.T[::-1])
print(f'single map {len(T1):,} triples, pieces {len(T2):,} triples')
same = len(T1) == len(T2) and np.array_equal(T1[o1], T2[o2])
print('same triples (canonical order):', same)
if same:
    print('same descriptors:', np.array_equal(H1[o1].astype(np.float32), H2[o2]))
else:
    s1 = set(map(tuple, T1.tolist()))
    s2 = set(map(tuple, T2.tolist()))
    print('only single:', len(s1 - s2), 'only pieces:', len(s2 - s1), 'duplicates in pieces:', len(T2) - len(s2))
    # reason: every differing triple has a member whose 8th and 9th nearest neighbours are at the same distance
    # (a tie on the 0.5 m pixel grid: the k-d tree of another window picks another neighbour)
    from scipy.spatial import cKDTree
    x = PC.lift(PC.box_landmarks(a.map, a.half))
    diff = np.array(sorted((s1 - s2) | (s2 - s1)))
    tree = cKDTree(x)
    dd, _ = tree.query(x[np.unique(diff)], k=10)
    tie = np.abs(dd[:, 8] - dd[:, 9]) < 1e-9          # 8th and 9th neighbour (index 0 = itself)
    tied = dict(zip(np.unique(diff).tolist(), tie.tolist()))
    has = np.array([any(tied[v] for v in t) for t in diff.tolist()])
    print(f'differing triples with a tie at the 8th neighbour of a member: {has.sum()} of {len(diff)}')
