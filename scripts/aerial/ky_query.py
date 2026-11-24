"""Whole-query time on one piece with two configs, the queries alternating (agent "key"; fair under a changing load):
the piece method of pc_run.py (all candidates, 512 bins verified, the count with directions on the dense count set)
for today's layout and for the layout with stored descriptors, sub-cells and the bound key. Tune queries; the truth
enters only the oracle numbers of run_piece (not used here). Checks that both give the same groups.

    KY_GPU_GB=1 scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python \
        scripts/aerial/ky_query.py --half 12500 --piece 12 --limit 30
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
from ellipse_recog.core.engine import limit_gpu_memory  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--half', type=float, default=12500.0)
ap.add_argument('--piece', type=int, default=12)
ap.add_argument('--overlap', type=float, default=0.0)
ap.add_argument('--limit', type=int, default=30)
ap.add_argument('--strip', type=int, default=0)
ap.add_argument('--B', type=int, default=512)
ap.add_argument('--configs', nargs='+', default=['configs/aerial/ft/c64_h25_f10n10.toml',
                                                  'configs/aerial/ky/c64_h25_f10n10_kbL.toml'])
ap.add_argument('--json', default=None)
a = ap.parse_args()
limit_gpu_memory(float(os.environ.get('KY_GPU_GB', '1.0')))
m = 'big_d_harris05_d5k_z19'
V = tomllib.load(open('configs/aerial/variants.toml', 'rb'))
pat = f'{PC.PIECES}/{m}_h{int(a.half)}_s5000_m400_*[0-9a-f]' + (f'_o{int(a.overlap)}' if a.overlap else '')
d = sorted(glob.glob(pat))[0]
path = f'{d}/{a.piece:04d}.npz'
z = np.load(path)
md = PC.piece_dirs(z['x'], m, a.half, 'harris05_d5k_ow4')
count = PC.piece_count_set(z['c0'], z['c1'], 400.0, a.half, 'd_harris05_d12k_ow4_z19')
Qs = queries('tune', [a.strip], V['d_harris05_d5k_ow4_z19'], 80.0, 'rangefinder', limit=a.limit, with_dir=True,
             cvar=V['d_harris05_d12k_ow4_z19'])[a.strip]
engines = []
for c in a.configs:
    cfg, _ = load_config(c)
    pe = PC.PieceEngine.from_file(path, cfg, dict(rule='cap_random', drop=0.2), warmup=True, mdir_piece=md, count=count)
    engines.append((os.path.basename(c), pe))
    print(f'{os.path.basename(c)}: load {pe.load_s:.1f} s', flush=True)
keys = ('ms', 'ms_vote', 'ms_choose', 'ms_verify', 'candidates', 'candidates_dir')
T = {n: {k: [] for k in keys} for n, _ in engines}
same = 0
for r in Qs:
    outs = []
    for n, pe in engines:
        o = PC.run_piece(pe, PC.lift(r['q']), a.B, 'stable', tuple(p for p in PREFIXES if p <= a.B), truth=None,
                         qdir=r['qdir'], count_q=(r['cq'], r['cqd']))
        for k in keys:
            T[n][k].append(float(o[k]))
        outs.append(o)
    same += int(all(np.array_equal(outs[0][k], outs[1][k]) for k in ('g_count', 'g_votes', 'g_key', 'g_t')))
summary = {n: {k: float(np.median(v)) for k, v in t.items()} for n, t in T.items()}
for n, s in summary.items():
    print(n, ' '.join(f'{k} {v:.4g}' for k, v in s.items()), flush=True)
print(f'same groups (count, votes, keys, poses) in {same} of {len(Qs)} queries')
if a.json:
    json.dump(dict(piece=a.piece, half=a.half, summary=summary, same=same, n=len(Qs), per_query=T), open(a.json, 'w'))
