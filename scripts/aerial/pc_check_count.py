"""Check of the second pass (lead's request of 2026-11-23): every processed piece read a complete count set.

    env -u PYTHONPATH uv run python scripts/aerial/pc_check_count.py --tag h24800_p5o200_dircd12k_b512 --strip 0

A piece reads its count chunks (pieces.piece_count_set: the chunks of the box that cover the core plus the margin;
None, and the piece is skipped, if one file is missing) just before it is loaded, so after the result file of the
piece processed before it (or after meta.json for the first one). The check: the newest of its count chunk files is
older than that moment. Also the number of count points of the piece now.
"""
import argparse
import glob
import json
import os
import sys
import tomllib

import numpy as np

from ellipse_recog.aerial.data import OUT
from ellipse_recog.aerial.satmap import BIG, REPO, SHIFT

sys.path.insert(0, os.path.join(REPO, 'scripts', 'aerial'))
from bigmap_frontend import CORE, E0, N0, chunk_list  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--tag', required=True)
ap.add_argument('--strip', type=int, required=True)
a = ap.parse_args()
rdir = f'{OUT}/pieces_runs/{a.tag}'
meta = json.load(open(f'{rdir}/meta.json'))
var = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))[meta['count_variant']]
shift = np.asarray(json.load(open(SHIFT))['shift_en']) if os.path.exists(SHIFT) else np.zeros(2)
box = set(chunk_list(meta['half'] / 1000.0))
files = sorted((os.path.getmtime(f), f) for f in glob.glob(f'{rdir}/s{a.strip}/[0-9]*.npz') if '.tmp' not in f)
prev = os.path.getmtime(f'{rdir}/meta.json')
bad, newest_gap = [], []
for t, f in files:
    p = int(os.path.basename(f)[:4])
    z = np.load(f'{meta["map_dir_pieces"]}/{p:04d}.npz')
    w0, w1 = z['c0'] - meta['margin'], z['c1'] + meta['margin']
    lo, hi = w0 + shift, w1 + shift
    newest = 0.0
    for i in range(int(np.floor((lo[0] - E0) / CORE)) - 1, int(np.floor((hi[0] - E0) / CORE)) + 2):
        for j in range(int(np.floor((lo[1] - N0) / CORE)) - 1, int(np.floor((hi[1] - N0) / CORE)) + 2):
            if (i, j) in box:
                newest = max(newest, os.path.getmtime(f"{BIG}/{var['det']}/{i}_{j}.npz"))
    newest_gap.append(prev - newest)
    if newest >= prev:
        bad.append((p, newest - prev))
    prev = t
print(f'{a.tag} s{a.strip}: {len(files)} pieces processed; pieces whose newest count chunk is newer than the moment '
      f'the piece was read: {len(bad)} {bad[:10]}; smallest margin {min(newest_gap):.0f} s')
