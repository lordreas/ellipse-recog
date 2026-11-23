"""Run the classical detectors (aerial/detectors.py) on the drone images and the satellite chunks of the image cache.

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/aerial/det_run.py --detectors harris05 lsd025 \
        [--zooms 20 19] [--workers 4]
Output: data/work/demos/aerial/cache/det/drone/<det>/<frame>.npz (query frame, metres at the assumed 80 m: the
convention of the other drone caches), cache/det/sat_z<z>/<det>/<chunk>.npz (ENU, chunk core only, tiles as they
are: the georeference shift is applied when the map is built), and det/timing.json (seconds per image and per km2).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from ellipse_recog.aerial.data import OUT
from ellipse_recog.aerial.detectors import DETECTORS, ORIENT_FIELDS

IMG = f'{OUT}/cache/img025'
DET = f'{OUT}/cache/det'


def _drone(args):
    name, png = args
    cv2.setNumThreads(1)
    fr = int(os.path.basename(png)[:6])
    dst = f'{DET}/drone/{name}/{fr:06d}.npz'
    if os.path.exists(dst):
        return 0.0, 0.0
    img = cv2.imread(png)
    m = np.load(png[:-4] + '.npz')
    fn, kw = DETECTORS[name]
    t0 = time.perf_counter()
    r = fn(img, m['valid'], float(m['gsd']), **kw)
    dt = time.perf_counter() - t0
    g, nad, h = float(m['gsd']), m['nadir'], float(m['height'])
    q = np.c_[r['xy'][:, 0] - nad[0], -(r['xy'][:, 1] - nad[1])] * g * (80.0 / h)   # metres at the assumed 80 m
    extra = {k: r[k] for k in ORIENT_FIELDS if k in r}            # edge directions of the corners (if any)
    np.savez(dst, q=q, score=r['score'], kind=r['kind'], dir1=r['dir1'], dir2=r['dir2'], size=r['size'] * 80.0 / h,
             height=80.0, **extra)
    return dt, float(m['valid'].sum()) * g * g / 1e6


def _sat(args):
    name, z, png = args
    cv2.setNumThreads(1)
    cid = int(os.path.basename(png)[:6])
    dst = f'{DET}/sat_z{z}/{name}/{cid:06d}.npz'
    if os.path.exists(dst):
        return 0.0, 0.0
    img = cv2.imread(png)
    m = np.load(png[:-4] + '.npz')
    fn, kw = DETECTORS[name]
    t0 = time.perf_counter()
    r = fn(img, m['valid'], float(m['gsd']), **kw)
    dt = time.perf_counter() - t0
    g = float(m['gsd'])
    we0, wn0, we1, wn1 = m['window']
    en = np.c_[we0 + (r['xy'][:, 0] + 0.5) * g, wn1 - (r['xy'][:, 1] + 0.5) * g]
    e0, n0, e1, n1 = m['core']
    ok = (en[:, 0] >= e0) & (en[:, 0] < e1) & (en[:, 1] >= n0) & (en[:, 1] < n1)
    extra = {k: r[k][ok] for k in ORIENT_FIELDS if k in r}
    np.savez(dst, x=en[ok], score=r['score'][ok], kind=r['kind'][ok], dir1=r['dir1'][ok], dir2=r['dir2'][ok],
             size=r['size'][ok], **extra)
    return dt, (e1 - e0) * (n1 - n0) / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--detectors', nargs='+', default=list(DETECTORS))
    ap.add_argument('--zooms', nargs='*', type=int, default=[20, 19])
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    tp = f'{DET}/timing.json'
    timing = json.load(open(tp)) if os.path.exists(tp) else {}
    drone_png = sorted(glob.glob(f'{IMG}/drone/*.png'))
    with ProcessPoolExecutor(a.workers) as ex:
        for name in a.detectors:
            os.makedirs(f'{DET}/drone/{name}', exist_ok=True)
            res = list(ex.map(_drone, [(name, p) for p in drone_png], chunksize=8))
            t = [r[0] for r in res if r[0] > 0]
            if t:
                timing.setdefault(name, {})['drone_s_per_image'] = float(np.median(t))
            for z in a.zooms:
                os.makedirs(f'{DET}/sat_z{z}/{name}', exist_ok=True)
                res = list(ex.map(_sat, [(name, z, p) for p in sorted(glob.glob(f'{IMG}/sat_z{z}/*.png'))], chunksize=4))
                t = sum(r[0] for r in res)
                km2 = sum(r[1] for r in res)
                if km2 > 0:
                    timing.setdefault(name, {})[f'sat_z{z}_s_per_km2'] = t / km2
            print(name, timing.get(name), flush=True)
            json.dump(timing, open(tp, 'w'), indent=1)


if __name__ == '__main__':
    main()
