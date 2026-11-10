"""Fill the landmark cache for map keyframes and queries in parallel (CPU extractors).

Example: extract_landmarks.py --kind lidar_corners --map-split both --queries outbound --workers 12
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from ellipse_recog.boreas import splits
from ellipse_recog.boreas.sequence import Sequence
from ellipse_recog.landmarks.base import CachedExtractor, make_extractor

_ex = None
_seqs = {}


def _init(kind, params):
    global _ex
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('LANDMARK_WORKERS', '1')
    _ex = CachedExtractor(make_extractor(kind, **params))


def _one(seq, stamp, with_image):
    if seq not in _seqs:
        _seqs[seq] = Sequence(seq, require_complete=False)
    s = _seqs[seq]
    i = s.lidar_index(stamp)
    if s.pairing[i] < 0 or not s.scan_path(stamp).exists():
        return 'missing'
    if with_image and not s.image_path(s.camera.stamps[s.pairing[i]]).exists():
        return 'missing'
    rec = s.record(stamp, with_image=with_image)
    if _ex.path(rec.frame.uid).exists():
        return 'cached'
    _ex(rec.frame)
    return 'done'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', required=True)
    ap.add_argument('--params', default='{}')
    ap.add_argument('--map-split', default='both')
    ap.add_argument('--queries', default='outbound')
    ap.add_argument('--sets', nargs='*', default=None)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--images', action='store_true')
    a = ap.parse_args()
    params = json.loads(a.params)
    m = splits.load_map(a.map_split)
    q = splits.load_queries(a.queries)
    if a.sets:
        q = q[q['set'].isin(a.sets)]
    else:
        q = q[q['set'] != '']
    jobs = list(zip(m['sequence'], m['lidar_stamp'])) + list(zip(q['sequence'], q['lidar_stamp']))
    jobs = list(dict.fromkeys((s, int(t)) for s, t in jobs))
    counts, t0 = {}, time.time()
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.kind, params)) as pool:
        futs = [pool.submit(_one, s, t, a.images) for s, t in jobs]
        for k, f in enumerate(as_completed(futs)):
            try:
                r = f.result()
            except Exception as e:  # report and continue
                r = 'error'
                print('error', e, flush=True)
            counts[r] = counts.get(r, 0) + 1
            if k % 500 == 0:
                print(f'{k}/{len(jobs)} {counts} {time.time() - t0:.0f} s', flush=True)
    print('final', counts, f'{time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
