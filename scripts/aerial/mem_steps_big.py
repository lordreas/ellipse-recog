"""Host memory per step of the CUDA-triple map build on a large aerial map (diagnostic, no result): the cached
block tuples, the stop list (core.tuples.select_map_tuples), the selected copies, the chance table and the backend.
Prints the process peak (ru_maxrss) after each step.

    scripts/tools/mem_run.sh 36 env -u PYTHONPATH uv run python scripts/aerial/mem_steps_big.py 24800 [--steps 3]
"""
import argparse
import glob
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import load_config  # noqa: E402

from ellipse_recog.aerial import maps as MP  # noqa: E402
from ellipse_recog.aerial.data import OUT  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('half', type=int)
    ap.add_argument('--steps', type=int, default=5)
    a = ap.parse_args()
    cfg, _ = load_config(f'{REPO}/configs/aerial/p3_final/tri_harris5k.toml')
    t0 = time.time()
    log = lambda s: print(f'{time.time() - t0:6.0f} s  peak {peak():5.1f} GB  {s}', flush=True)  # noqa: E731
    mp = MP.build_map('big_d_harris05_d5k_z19', float(a.half))
    xm = np.c_[mp.x, np.zeros(len(mp))]
    log(f'map {len(xm):,} landmarks')
    z = np.load(glob.glob(f'{OUT}/maps/big_d_harris05_d5k_z19_h{a.half}_*_blocks.npz')[0])
    tu, hu = z['tuples'], z['hashes']
    log(f'block tuples loaded: {len(tu):,}')
    if a.steps < 2:
        return
    from ellipse_recog.core.tuples import select_map_tuples
    rows, info = select_map_tuples(tu, hu, dict(rule='cap_random', drop=0.2), cfg.hash_radius)
    log(f'stop list: {len(rows):,} kept, K {info.get("limit")}')
    if a.steps < 3:
        return
    tu, hu = tu[rows], hu[rows]
    del rows, z
    log('selected copies')
    if a.steps < 4:
        return
    from ellipse_recog.core.decision import chance_table
    chance_table(xm, float(cfg.count_radius))
    log('chance table')
    if a.steps < 5:
        return
    from ellipse_recog.gpu.backend_tri import TripleBackend
    from ellipse_recog.gpu.lookup_inplace import parse_spec
    TripleBackend(xm, tu, hu, cfg, lookup=parse_spec('inplace:fmt=none'))
    import torch
    log(f'backend built, GPU peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB')


if __name__ == '__main__':
    main()
