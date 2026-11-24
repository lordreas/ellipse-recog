"""Stage times of the lookup with and without the direction key on one map (agent "key"; synchronised timers, under
load if other jobs use the GPU). Tune queries only; no ground truth.

    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python \
        scripts/aerial/ky_prof.py --half 5000 --single --limit 40 --config configs/aerial/ft/c64_h25_f10n10.toml
    ... --half 12500 --piece 12            # one piece of the 625 km2 map

Per query and mode: the pool and descriptors, the count pass and write pass of the lookup (one wait between them is
inside), the direction filter, the fit and votes of both grids. Modes: none (the lookup of today), bound, diff,
fixed12, fixed15. Prints medians (ms) and the enumerated / kept candidates.
"""
import argparse
import glob
import json
import math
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
from ellipse_recog.gpu import kernels_scale as KS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--half', type=float, default=5000.0)
ap.add_argument('--single', action='store_true')
ap.add_argument('--piece', type=int, default=0)
ap.add_argument('--overlap', type=float, default=0.0)
ap.add_argument('--limit', type=int, default=40)
ap.add_argument('--strip', type=int, default=0)
ap.add_argument('--config', default='configs/aerial/ft/c64_h25_f10n10.toml')
ap.add_argument('--map', default='big_d_harris05_d5k_z19')
ap.add_argument('--map-dir', default='harris05_d5k_ow4')
ap.add_argument('--qvariant', default='d_harris05_d5k_ow4_z19')
ap.add_argument('--modes', default='none,bound,diff,fixed12,fixed15')
ap.add_argument('--reps', type=int, default=2, help='repeats per query and mode (the median of the last is kept)')
ap.add_argument('--json', default=None)
a = ap.parse_args()
cfg, run = load_config(a.config)
from ellipse_recog.core.engine import limit_gpu_memory  # noqa: E402
limit_gpu_memory(float(os.environ.get('KY_GPU_GB', '3.5')))
V = tomllib.load(open('configs/aerial/variants.toml', 'rb'))
Qs = queries('tune', [a.strip], V[a.qvariant], 80.0, 'rangefinder', limit=a.limit, with_dir=True)[a.strip]
sel = dict(rule='cap_random', drop=0.2)
if a.single:
    z = np.load(f'{OUT}/maps/{a.map}_h{int(a.half)}_{single_key(a, cfg)}_blocks.npz')
    x = PC.box_landmarks(a.map, a.half)
    pe = PC.PieceEngine(x, z['tuples'], z['hashes'], cfg, sel, warmup=True, mdir=PC.box_dirs(a.map, a.half, a.map_dir))
    where = f'single {a.half / 1000:.1f} km'
else:
    pat = f'{PC.PIECES}/{a.map}_h{int(a.half)}_s5000_m400_*[0-9a-f]' + (f'_o{int(a.overlap)}' if a.overlap else '')
    d = sorted(glob.glob(pat))[0]
    md = PC.piece_dirs(np.load(f'{d}/{a.piece:04d}.npz')['x'], a.map, a.half, a.map_dir)
    pe = PC.PieceEngine.from_file(f'{d}/{a.piece:04d}.npz', cfg, sel, warmup=True, mdir_piece=md)
    where = f'{os.path.basename(d)} piece {a.piece}'
be = pe.backend
print(f'{where}: {len(pe.xm)} landmarks, {pe.n_tuples} map triples', flush=True)


def sync_t():
    torch.cuda.synchronize()
    return time.perf_counter()


def one(r, mode):
    """Stage times (ms) and counts of one query in one mode."""
    out = {}
    t = sync_t()
    x = be.upload(PC.lift(r['q']))
    pool, ntup = be.pool(x)
    h, good = be.descriptors(x, pool, ntup)
    t1 = sync_t()
    out['desc'] = (t1 - t) * 1e3
    be.qdir = torch.as_tensor(np.asarray(r['qdir'], np.float32), device='cuda').contiguous()
    if mode == 'none':
        cand, n_all = be.grid.candidates(h, good, None, nper=6)
    else:
        cand, n_all = be.lookup(h, good, pool, x, None)
    t2 = sync_t()
    out['lookup'] = (t2 - t1) * 1e3
    cand = KS.dir_filter(cand, pool, x, be.grid.tup, be.xm, be.qdir, be.mdir, be.dir_period, be.dir_tol)
    t3 = sync_t()
    out['filter'] = (t3 - t2) * 1e3
    n = len(cand)
    if n:
        ok = torch.empty(n, dtype=torch.int32, device=x.device)
        nfits = torch.zeros(1, dtype=torch.int64, device=x.device)
        inv_cell, inv_ang = 1.0 / float(cfg.vote_cell), 1.0 / be.ang_step
        for g in (0, 1):
            KS.grid_votes(cand, ok, nfits, g, g == 1, pool, x, be.grid.tup, be.xm, float(cfg.fit_radius), inv_cell,
                          inv_ang, be.n_ang)
    t4 = sync_t()
    out['votes'] = (t4 - t3) * 1e3
    out['enumerated'] = int(n_all)
    out['kept'] = int(n)
    out['total'] = (t4 - t) * 1e3
    return out


def set_mode(mode):
    """The key of a mode on the backend (with sub-cells the key sorts the grid: set again when the mode changes)."""
    if mode == 'none':
        be.akey = None
    elif getattr(be, '_mode', None) != mode or be.akey is None:
        if mode in ('bound', 'diff'):
            be.set_dir_key(mode)
        else:
            be.set_dir_key('fixed', float(mode[5:]))
    if mode != 'none':
        be._mode = mode


modes = a.modes.split(',')
keyed_sub = be.grid.sub
keys = {}
if not keyed_sub:                      # without sub-cells the keys do not change the grid: build each once
    for mode in modes:
        set_mode(mode)
        keys[mode] = be.akey
res = {m: [] for m in modes}
for r in Qs:
    for mode in modes:
        if keyed_sub:
            set_mode(mode)
        else:
            be.akey = keys[mode]
        for _ in range(a.reps):
            o = one(r, mode)
        res[mode].append(o)
gb = be.grid.nbytes()
mem = dict(map_objects=int(be.xm.numel() * 8), **{k: int(v) for k, v in gb.items()},
           key=int(be.akey.nbytes()) if be.akey is not None else 0, n_tuples=int(pe.n_tuples), n_landmarks=len(pe.xm),
           lookup=str(cfg.extra.get('lookup', 'inplace:fmt=none')))
print('GPU bytes of the map structures: ' + ', '.join(f'{k} {v}' for k, v in mem.items()), flush=True)
summary = {}
for mode, rows in res.items():
    s = {k: float(np.median([o[k] for o in rows])) for k in rows[0]}
    summary[mode] = s
    print(f'{mode:8s} ' + ' '.join(f'{k} {v:.4g}' for k, v in s.items()), flush=True)
kept = {m: [o['kept'] for o in rows] for m, rows in res.items()}
for m in kept:
    if m != 'none' and 'none' in kept:
        print(f'{m}: kept equal to none in {sum(int(u == v) for u, v in zip(kept[m], kept["none"]))} of {len(Qs)} queries')
if a.json:
    json.dump(dict(where=where, summary=summary, per_query=res, memory=mem), open(a.json, 'w'))
