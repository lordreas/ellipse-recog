"""Time of the lookup alone (count and write pass) for several layouts of the in-place grid on the single 100 km2 map
(agent "key"; synchronised timers, under load). Tune queries, no ground truth.

    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python \
        scripts/aerial/ky_scan.py --limit 20 --specs inplace:fmt=none inplace:fmt=f32 inplace:sub=1,fmt=none
"""
import argparse
import os
import sys
import time
import tomllib

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pc_run import load_config, queries, single_key  # noqa: E402

from ellipse_recog.aerial import pieces as PC  # noqa: E402
from ellipse_recog.aerial.data import OUT  # noqa: E402
from ellipse_recog.core.tuples import select_map_tuples  # noqa: E402
from ellipse_recog.gpu.backend_tri import TripleBackend  # noqa: E402
from ellipse_recog.gpu.lookup_inplace import parse_spec  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--half', type=float, default=5000.0)
ap.add_argument('--limit', type=int, default=20)
ap.add_argument('--config', default='configs/aerial/ft/c64_h25_f10n10.toml')
ap.add_argument('--map', default='big_d_harris05_d5k_z19')
ap.add_argument('--specs', nargs='+', default=['inplace:fmt=none', 'inplace:fmt=f32', 'inplace:sub=1,fmt=none'])
ap.add_argument('--keys', nargs='*', default=[], help='extra modes with the direction key: bound fixed12 ...')
a = ap.parse_args()
cfg, run = load_config(a.config)
V = tomllib.load(open('configs/aerial/variants.toml', 'rb'))
Qs = queries('tune', [0], V['d_harris05_d5k_ow4_z19'], 80.0, 'rangefinder', limit=a.limit, with_dir=True)[0]
z = np.load(f'{OUT}/maps/{a.map}_h{int(a.half)}_{single_key(a, cfg)}_blocks.npz')
x = PC.lift(PC.box_landmarks(a.map, a.half))
rows, _ = select_map_tuples(z['tuples'], z['hashes'], dict(rule='cap_random', drop=0.2), cfg.hash_radius)
tu, hs = z['tuples'][rows], z['hashes'][rows]
mdir = PC.box_dirs(a.map, a.half, 'harris05_d5k_ow4')


def t_sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def lookup_of(be, mode, key):
    """(backend, key object) for a mode; the backends are shared between the modes of one spec."""
    if mode == 'none':
        return None
    if key.get(mode) is None:
        if mode in ('bound', 'diff'):
            be.set_dir_key(mode)
        else:
            be.set_dir_key('fixed', float(mode[5:]))
        key[mode] = be.akey
    return key[mode]


# one layout in GPU memory at a time (limit 6 GB); the modes of one layout interleaved per query
from ellipse_recog.core.engine import limit_gpu_memory  # noqa: E402
limit_gpu_memory(float(os.environ.get('KY_GPU_GB', '3.5')))
first = {}                      # (query, mode) -> fingerprint of the first layout
groups = []                     # (spec, modes of one backend): with sub-cells the key sorts the grid, one key each
for spec in a.specs:
    modes = ['none'] + list(a.keys)
    groups += [(spec, [m]) for m in modes] if 'sub=1' in spec else [(spec, modes)]
for spec, modes in groups:
    be = TripleBackend(x, tu, hs, cfg, lookup=parse_spec(spec))
    be.set_directions(mdir, 10.0, 90.0)
    keys = {}
    runs = [(spec, mode, be, lookup_of(be, mode, keys)) for mode in modes]
    ts = {(s_, m): [] for s_, m, _, _ in runs}
    ns = {(s_, m): [] for s_, m, _, _ in runs}
    same = {(s_, m): 0 for s_, m, _, _ in runs}
    for qi, r in enumerate(Qs):
        for spec, mode, be, k in runs:
            be.akey = k
            xq = be.upload(PC.lift(r['q']))
            pool, ntup = be.pool(xq)
            h, good = be.descriptors(xq, pool, ntup)
            be.qdir = torch.as_tensor(np.asarray(r['qdir'], np.float32), device='cuda').contiguous()
            for rep in range(2):
                t0 = t_sync()
                c, n = be.lookup(h, good, pool, xq, None)
                t1 = t_sync()
            ts[spec, mode].append((t1 - t0) * 1e3)
            ns[spec, mode].append(n)
            # the same pairs as the first layout of the same mode? (layout rows differ between layouts: an
            # order-independent fingerprint of (slot, sorted object indices, twin mask))
            fp = 0
            for b0 in range(0, len(c), 1 << 22):
                cb = c[b0:b0 + (1 << 22)]
                cc = cb & ((1 << 48) - 1)
                rows = torch.sort(be.mtup[(cc & 0xffffffff).long()].long(), 1).values
                v = (cc >> 32) * 0x9E3779B97F4A7C1 + rows[:, 0] * 0x3C6EF372FE94F82 + rows[:, 1] * 0x2545F4914F6CDD1 \
                    + rows[:, 2] * 0x1B873593 + (cb >> 48) * 0x5851F42D4C957F2
                v = v ^ (v >> 31)
                v = v * 0x7FB5D329728EA185
                v = v ^ (v >> 27)
                fp = (fp + int(v.sum().item())) % (1 << 64)
                del cb, cc, rows, v
            pk = (int(len(c)), fp)
            del c
            same[spec, mode] += int(first.setdefault((qi, mode), pk) == pk)
    for spec, mode, be, k in runs:
        print(f'{spec:28s} {mode:8s} lookup ms median {np.median(ts[spec, mode]):.1f}  enumerated median '
              f'{np.median(ns[spec, mode]):.3g}  same pairs as the first layout in {same[spec, mode]} of {len(Qs)}  '
              f'GPU map {sum(be.grid.nbytes().values()) / 2**20:.0f} MB + key {(k.nbytes() if k else 0) / 2**20:.0f} MB', flush=True)
    del runs, keys, be
    torch.cuda.empty_cache()
