"""Parts of the load of one piece (agent "key"): stop list, backend (grid build), directions and key, chance table,
count grid, warm-up; for today's layout and the layout with stored descriptors, sub-cells and the bound key. Under
load if other jobs use the GPU.

    KY_GPU_GB=1 scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python \
        scripts/aerial/ky_load.py --half 12500 --piece 12
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pc_run import load_config  # noqa: E402

from ellipse_recog.aerial import pieces as PC  # noqa: E402
from ellipse_recog.core.decision import chance_table  # noqa: E402
from ellipse_recog.core.engine import limit_gpu_memory  # noqa: E402
from ellipse_recog.core.tuples import select_map_tuples  # noqa: E402
from ellipse_recog.gpu.backend_tri import TripleBackend  # noqa: E402
from ellipse_recog.gpu.lookup_inplace import parse_spec  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--half', type=float, default=12500.0)
ap.add_argument('--piece', type=int, default=12)
ap.add_argument('--overlap', type=float, default=0.0)
ap.add_argument('--configs', nargs='+', default=['configs/aerial/ft/c64_h25_f10n10.toml',
                                                  'configs/aerial/ky/c64_h25_f10n10_kbL.toml'])
ap.add_argument('--reps', type=int, default=2)
ap.add_argument('--json', default=None)
a = ap.parse_args()
limit_gpu_memory(float(os.environ.get('KY_GPU_GB', '1.0')))
m = 'big_d_harris05_d5k_z19'
pat = f'{PC.PIECES}/{m}_h{int(a.half)}_s5000_m400_*[0-9a-f]' + (f'_o{int(a.overlap)}' if a.overlap else '')
d = sorted(glob.glob(pat))[0]
z = np.load(f'{d}/{a.piece:04d}.npz')
md = PC.piece_dirs(z['x'], m, a.half, 'harris05_d5k_ow4')


def ts():
    torch.cuda.synchronize()
    return time.perf_counter()


out = {}
for rep in range(a.reps):
    for c in a.configs:
        cfg, _ = load_config(c)
        T = {}
        t = ts()
        rows, _ = select_map_tuples(z['tuples'], z['hashes'], dict(rule='cap_random', drop=0.2), cfg.hash_radius)
        tu, hs = z['tuples'][rows], z['hashes'][rows]
        tu = np.searchsorted(z['gid'], tu).astype(np.int32)
        t1 = ts(); T['stop_list'] = t1 - t
        be = TripleBackend(PC.lift(z['x']), tu, hs, cfg, lookup=parse_spec(str(cfg.extra.get('lookup', 'inplace:fmt=none'))))
        t2 = ts(); T['backend'] = t2 - t1
        be.set_directions(md, 10.0, 90.0)
        if cfg.extra.get('dir_key'):
            be.set_dir_key(str(cfg.extra['dir_key']))
        t3 = ts(); T['directions_key'] = t3 - t2
        chance_table(PC.lift(z['x']), float(cfg.count_radius))
        t4 = ts(); T['chance_table'] = t4 - t3
        be.warmup(compact=True)
        t5 = ts(); T['warmup'] = t5 - t4
        T['total'] = t5 - t
        out.setdefault(c, []).append(T)
        print(os.path.basename(c), ' '.join(f'{k} {v:.2f} s' for k, v in T.items()), flush=True)
        del be
        torch.cuda.empty_cache()
if a.json:
    json.dump(dict(piece=a.piece, half=a.half, runs=out), open(a.json, 'w'), indent=1)
