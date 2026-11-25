"""Whole-query time through all pieces of a map, several configs on the same pieces (agent "key"; lead's request):
per piece one stop list and one chance table, then one engine per config (they share them), and every query run on
every engine of the piece, alternating, ``--reps`` times (the median is kept). The time of a query is the sum over the
pieces; the piece loads are reported apart. Tune queries; the truth enters only run_piece's oracle numbers (off here).

    KY_GPU_GB=4 scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python \
        scripts/aerial/ky_onequery.py --half 24800 --overlap 200 --frames 3 \
        --configs ref_old=configs/aerial/ft/c64_h25_f10n10.toml ref_new=configs/aerial/ky/c64_h25_f10n10_kbL.toml \
                  t12_old=configs/aerial/ky/c64_h25_f10n10_t12q4k_old.toml t12_new=configs/aerial/ky/c64_h25_f10n10_kbL_t12q4k.toml
"""
import argparse
import glob
import json
import os
import sys
import time
import tomllib

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pc_run import PREFIXES, load_config, queries  # noqa: E402

from ellipse_recog.aerial import pieces as PC  # noqa: E402
from ellipse_recog.core.decision import chance_table  # noqa: E402
from ellipse_recog.core.engine import limit_gpu_memory  # noqa: E402
from ellipse_recog.core.tuples import select_map_tuples  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--half', type=float, default=24800.0)
ap.add_argument('--overlap', type=float, default=200.0)
ap.add_argument('--frames', type=int, default=3, help='the first n tune queries')
ap.add_argument('--every', type=int, default=68, help='take every n-th tune query (spread over the flight)')
ap.add_argument('--reps', type=int, default=2)
ap.add_argument('--B', type=int, default=512)
ap.add_argument('--pieces', default='')
ap.add_argument('--configs', nargs='+', required=True, help='name=path ...')
ap.add_argument('--json', default=None)
a = ap.parse_args()
limit_gpu_memory(float(os.environ.get('KY_GPU_GB', '4.0')))
m = 'big_d_harris05_d5k_z19'
V = tomllib.load(open('configs/aerial/variants.toml', 'rb'))
pat = f'{PC.PIECES}/{m}_h{int(a.half)}_s5000_m400_*[0-9a-f]' + (f'_o{int(a.overlap)}' if a.overlap else '')
d = sorted(glob.glob(pat))[0]
npieces = len(glob.glob(f'{d}/[0-9][0-9][0-9][0-9].npz'))
pieces = [int(p) for p in a.pieces.split(',')] if a.pieces else list(range(npieces))
Qs = queries('tune', [0], V['d_harris05_d5k_ow4_z19'], 80.0, 'rangefinder', every=a.every, limit=a.frames,
             with_dir=True, cvar=V['d_harris05_d12k_ow4_z19'])[0]
cfgs = {}
for item in a.configs:
    name, path = item.split('=')
    cfgs[name] = load_config(path)[0]
print(f'{d}: {len(pieces)} pieces; queries {[r["frame"] for r in Qs]}; configs {list(cfgs)}', flush=True)
keys = ('ms', 'ms_vote', 'ms_choose', 'ms_verify')
T = {n: {k: np.zeros((len(Qs), len(pieces))) for k in keys} for n in cfgs}
load = {'stop_list_chance_s': 0.0, **{n: 0.0 for n in cfgs}}
t_all = time.time()
for j, p in enumerate(pieces):
    z = np.load(f'{d}/{p:04d}.npz')
    md = PC.piece_dirs(z['x'], m, a.half, 'harris05_d5k_ow4')
    count = PC.piece_count_set(z['c0'], z['c1'], 400.0, a.half, 'd_harris05_d12k_ow4_z19')
    t0 = time.perf_counter()
    c0 = next(iter(cfgs.values()))
    rows, _ = select_map_tuples(z['tuples'], z['hashes'], dict(rule='cap_random', drop=0.2), c0.hash_radius)
    tu, hs = z['tuples'][rows], z['hashes'][rows]
    chance = chance_table(PC.lift(count[0]), float(c0.count_radius))
    load['stop_list_chance_s'] += time.perf_counter() - t0
    eng = {}
    for n, cfg in cfgs.items():
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        pe = PC.PieceEngine(z['x'], tu, hs, cfg, None, gid=z['gid'], chance=False, warmup=(j == 0), mdir=md,
                            count_x=count[0], count_dir=count[1])
        pe.chance = chance
        torch.cuda.synchronize()
        load[n] += time.perf_counter() - t1
        eng[n] = pe
    for qi, r in enumerate(Qs):
        for rep in range(a.reps):
            for n, pe in eng.items():
                o = PC.run_piece(pe, PC.lift(r['q']), a.B, 'stable', tuple(b for b in PREFIXES if b <= a.B), truth=None,
                                 qdir=r['qdir'], count_q=(r['cq'], r['cqd']))
                for k in keys:
                    T[n][k][qi, j] = o[k] if rep == 0 else min(T[n][k][qi, j], o[k])
    for pe in eng.values():
        pe.free()
    del eng
    torch.cuda.empty_cache()
    if j % 10 == 9:
        print(f'[{time.time() - t_all:6.0f} s] {j + 1} pieces', flush=True)
out = {}
for n in cfgs:
    per_query = {k: T[n][k].sum(1) for k in keys}                  # sum over the pieces, per query
    out[n] = {k: [float(v) for v in per_query[k]] for k in keys}
    print(f'{n:8s} per query (sum over {len(pieces)} pieces, the faster of {a.reps} runs), ms: '
          + '  '.join(f'{k} ' + '/'.join(f'{v:.0f}' for v in per_query[k]) for k in keys), flush=True)
print('loads (s, sum over pieces): ' + ', '.join(f'{k} {v:.0f}' for k, v in load.items()))
if a.json:
    json.dump(dict(pieces=pieces, frames=[int(r['frame']) for r in Qs], per_query=out, load=load), open(a.json, 'w'),
              indent=1)
