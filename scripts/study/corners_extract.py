"""Fill the landmark cache of today's objects plus corners (``objects_corners``, docs/spires_e2e.md) for every map
keyframe of a map split and every query of a run split, in parallel processes, before the run.

The runner would extract the same landmarks one frame after the other (the same frames: ``Sequence.record``
without image, the same uid); the corner stage costs about 0.9 s per town scan on one core, so it runs here in
``--workers`` processes of one thread. The objects are read from their existing cache. No ground truth is read.

    OMP_NUM_THREADS=1 scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/study/corners_extract.py \
        --config configs/boreas/corners_gs.toml --method tri_corners_w1 --workers 8
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))

_STATE: dict = {}


def _init(params: dict):
    from ellipse_recog.landmarks.base import CachedExtractor, make_extractor
    _STATE['ex'] = CachedExtractor(make_extractor('objects_corners', **params))
    _STATE['seqs'] = {}


def _work(row):
    from ellipse_recog.boreas.sequence import Sequence
    name, stamp = row
    ex = _STATE['ex']
    seqs = _STATE['seqs']
    if name not in seqs:
        seqs[name] = Sequence(name, require_complete=False)
    s = seqs[name]
    try:
        rec = s.record(int(stamp), with_image=False)
        if ex.path(rec.frame.uid).exists():
            return rec.frame.uid, 'cached', -1
        lm = ex(rec.frame)
        return rec.frame.uid, 'ok', int((lm.tag == 1).sum()) if lm.tag is not None else 0
    except Exception as e:                       # report and continue
        return f'{name}/{stamp}', f'error {type(e).__name__}: {e}', -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--method', required=True, help='a method of the config whose landmarks are objects_corners')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    from ellipse_recog.boreas import splits
    from ellipse_recog.eval.runner import RunConfig, select_queries
    cfg = RunConfig.load(Path(a.config))
    m = cfg.methods[a.method]
    if m.get('landmarks') != 'objects_corners':
        raise SystemExit(f'{a.method} does not use objects_corners')
    params = m.get('landmark_params', {})
    mdf = splits.load_map(cfg.map_split)
    q = select_queries(cfg)
    rows = list(zip(mdf['sequence'], mdf['lidar_stamp'])) + list(zip(q['sequence'], q['lidar_stamp']))
    rows = list(dict.fromkeys((str(s), int(t)) for s, t in rows))
    if a.limit:
        rows = rows[:a.limit]
    print(f'{len(mdf)} map keyframes, {len(q)} queries, {len(rows)} frames; {a.workers} workers', flush=True)
    t0 = time.time()
    n_corner, n_ok = [], 0
    import multiprocessing as mp
    with mp.get_context('fork').Pool(a.workers, initializer=_init, initargs=(params,)) as pool:
        for i, (uid, st, nc) in enumerate(pool.imap_unordered(_work, rows, chunksize=4)):
            if st == 'ok':
                n_ok += 1
                n_corner.append(nc)
            if st.startswith('error') or i % 100 == 0:
                print(f'  {i}/{len(rows)} {uid} {st} ({time.time() - t0:.0f} s)', flush=True)
    nc = np.asarray(n_corner)
    print(f'done in {time.time() - t0:.0f} s: {n_ok} extracted; corners per frame (new ones): '
          f'median {np.median(nc) if len(nc) else 0}, frames with >= 1: {int((nc > 0).sum())}', flush=True)


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    main()
