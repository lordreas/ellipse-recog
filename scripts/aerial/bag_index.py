"""Index (or extend the index of) the MARS-LVIG AMtown bag; prints topics, types, counts and time span.

The bag is read only. While the browser still downloads it, the reader stops at the last complete chunk;
run this again later to extend the index.
    scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/bag_index.py
"""
from __future__ import annotations

import argparse
import glob
import os
import time

import numpy as np

from ellipse_recog.aerial import bag as B

DATASETS = '/home/leonard/git/ellipse-recog/data/datasets'
DOWNLOAD = '/home/leonard/Downloads/Unconfirmed 338258.crdownload'


def find_bag() -> str:
    """The complete bag under data/datasets (name with 'amtown' in any spelling), else the growing download."""
    for p in sorted(glob.glob(f'{DATASETS}/**/*', recursive=True)):
        if 'amtown' in os.path.basename(p).lower() and p.endswith('.bag'):
            return p
    return DOWNLOAD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--fresh', action='store_true')
    a = ap.parse_args()
    path = a.bag or find_bag()
    out = a.out or str(B.default_index_path(path))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    idx = None
    if os.path.exists(out) and not a.fresh:
        idx = B.BagIndex.load(out)
        if os.path.basename(idx.path) != os.path.basename(path) or idx.end > os.path.getsize(path):
            # the same bag under a new name (moved after the download): offsets stay valid if the size fits
            if idx.end <= os.path.getsize(path):
                idx.path = path
            else:
                idx = None
    t0 = time.time()
    idx = B.scan(path, idx)
    idx.path = path
    idx.save(out)
    c, s, o, n = idx.arrays()
    print(f'bag {path}: {os.path.getsize(path) / 1e9:.2f} GB on disk, indexed to {idx.end / 1e9:.2f} GB '
          f'(index at {idx.index_pos / 1e9:.2f} GB), complete={idx.complete}, {len(c)} messages, '
          f'{time.time() - t0:.1f} s')
    if len(s):
        print(f'time span {(s.max() - s.min()) / 1e9:.1f} s from {s.min() / 1e9:.3f}')
    for k, v in sorted(idx.conns.items()):
        sel = c == k
        rate = sel.sum() / max((s[sel].max() - s[sel].min()) / 1e9, 1e-9) if sel.sum() > 1 else 0
        print(f'{k:3d} {v.topic:45s} {v.type:40s} {sel.sum():7d} msgs {rate:7.1f} Hz {n[sel].mean() if sel.any() else 0:10.0f} B')


if __name__ == '__main__':
    main()
