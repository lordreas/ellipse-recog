"""Time per query of the satellite demo, by stage, for repetition on an idle machine.

    env -u PYTHONPATH uv run python scripts/vigor/g4_timing.py [--n 30] [--variant k2] [--config configs/vigor/e2d_kind_area.toml]

Stages per query (report part of m1, first n panoramas): load + turn the panorama (JPEG decode), Mask2Former
segmentation (GPU, fp16, 2048 x 1024), top view + landmark detection (CPU), engine localize on the whole-area
map (GPU). Prints median and 90th percentile in ms; writes results/timing_<variant>.json with the date and
whether the GPU had other processes (nvidia-smi).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime

import numpy as np

import data as D
import frontend as FE
import pano

sys.path.insert(0, str(D.REPO / 'src'))
from ellipse_recog.core.engine import Engine, limit_gpu_memory  # noqa: E402
from ellipse_recog.core.types import LandmarkSet  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--area', default='m1')
    ap.add_argument('--variant', default='k2')
    ap.add_argument('--config', default=str(D.REPO / 'configs' / 'vigor' / 'e2d_kind_area.toml'))
    ap.add_argument('--n', type=int, default=30)
    a = ap.parse_args()
    import torch
    from g4_run import load_config
    import landmarks as LM
    import seg as SEG
    limit_gpu_memory(5.0)
    cfg, run = load_config(a.config)
    p = FE.params(a.variant)
    M = FE.map_set(a.area, a.variant)
    eng = Engine(LandmarkSet(M['x'], cov=M['cov'], kind=M['kind']), cfg)
    eng.warmup()
    S = SEG.Segmenter()
    Q = FE.queries(a.area, 'report').iloc[:a.n]
    T = {k: [] for k in ('load', 'segment', 'landmarks', 'engine', 'total')}
    for i, (_, r) in enumerate(Q.iterrows()):
        t0 = time.perf_counter()
        img, k, delta = pano.load(r.file)
        t1 = time.perf_counter()
        lab = S(img)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        xy, kk = LM.pano_kinded(img, lab, p['mk'])
        cov = pano.ground_cov(xy).reshape(-1, 2, 2)
        t3 = time.perf_counter()
        res = eng.localize(LandmarkSet(xy, cov=cov if len(xy) else None, kind=kk, scale_sigma=run.get('scale_sigma', 0.1)))
        torch.cuda.synchronize()
        t4 = time.perf_counter()
        if i == 0:
            continue                                         # first query: kernel loading
        for key, v in zip(T, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0)):
            T[key].append(v * 1e3)
    smi = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'],
                         capture_output=True, text=True).stdout.strip().splitlines()
    out = dict(date=datetime.now().isoformat(timespec='minutes'), queries=len(T['total']),
               gpu_processes=len(smi), variant=a.variant, config=a.config,
               **{k: dict(median_ms=round(float(np.median(v)), 1), p90_ms=round(float(np.percentile(v, 90)), 1))
                  for k, v in T.items()})
    print(json.dumps(out, indent=1))
    (D.OUT / 'results').mkdir(exist_ok=True)
    json.dump(out, open(D.OUT / 'results' / f'timing_{a.variant}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
