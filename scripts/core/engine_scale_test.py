"""Size test of the engine: synthetic 2D (or 3D) maps up to about one million landmarks.

Builds the map tuples (one neighbour rule over all landmarks, ``views = None``), the GPU structures, and
localizes queries cut from the map (rotated, noisy, 80% kept, clutter). Prints build time, peak GPU
memory, time per query and the found count. Timing on a loaded machine is marked "under load".

    env -u PYTHONPATH uv run python scripts/core/engine_scale_test.py --n 1000000 --size 5000 --dim 2
"""
from __future__ import annotations

import argparse
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=1_000_000)
    ap.add_argument('--size', type=float, default=5000.0, help='side of the square map in metres')
    ap.add_argument('--dim', type=int, default=2)
    ap.add_argument('--queries', type=int, default=20)
    ap.add_argument('--radius', type=float, default=50.0, help='query radius in metres')
    ap.add_argument('--gpu-gb', type=float, default=5.0)
    a = ap.parse_args()
    import torch
    from ellipse_recog.core.engine import Engine, limit_gpu_memory
    from ellipse_recog.core.types import EngineConfig, LandmarkSet
    limit_gpu_memory(a.gpu_gb)
    rng = np.random.default_rng(0)
    x = rng.uniform(0, a.size, (a.n, a.dim))
    if a.dim == 3:
        x[:, 2] = rng.uniform(0, 6, a.n)
    extra = dict(quad_unit=20.0, keep_votes=False, timed=True) if a.dim == 2 else dict(keep_votes=False, timed=True)
    cfg = EngineConfig(dim=a.dim, extra=extra)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    eng = Engine(LandmarkSet(x), cfg)
    build = time.perf_counter() - t0
    print(f'{a.n} landmarks, {len(eng.map_tuples)} map tuples; build {build:.1f} s (tuples {eng.build_s:.1f} s); '
          f'GPU peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB')
    eng.warmup()
    found, times, cands, stages = 0, [], [], []
    for k in range(a.queries):
        c = rng.uniform(a.radius, a.size - a.radius, a.dim)
        sel = np.flatnonzero(np.linalg.norm(x[:, :2] - c[:2], axis=1) < a.radius)
        sel = sel[rng.random(len(sel)) < 0.8]
        p = x[sel] + rng.normal(0, 0.05, (len(sel), a.dim))
        ang = rng.uniform(-np.pi, np.pi)
        R = np.eye(a.dim)
        R[:2, :2] = [[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]
        q = (p - c) @ R
        t1 = time.perf_counter()
        res = eng.localize(LandmarkSet(q))
        times.append(time.perf_counter() - t1)
        cands.append(res.stats['candidates'])
        stages.append(res.timing)
        found += bool(res.accepted and np.linalg.norm(res.t - c) < 1.0)
    print(f'{found}/{a.queries} found; median {1e3 * np.median(times):.1f} ms per query (under load), '
          f'median {int(np.median(cands))} candidates, N median {len(sel)}; '
          f'GPU peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB')
    keys = sorted({k for st in stages for k in st})
    print('median stage ms: ' + ', '.join(f"{k} {1e3 * np.median([st.get(k, 0) for st in stages]):.1f}" for k in keys))


if __name__ == '__main__':
    main()
