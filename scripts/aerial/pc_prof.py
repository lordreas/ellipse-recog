"""Stage times of the piece method on one piece (synchronised timers; under load if other jobs use the GPU).

    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python \
        scripts/aerial/pc_prof.py --half 5000 --piece 3 --limit 6 --strip 0
"""
import argparse
import glob
import os
import sys
import time
import tomllib

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pc_run import load_config, queries  # noqa: E402

from ellipse_recog.aerial import pieces as PC  # noqa: E402
from ellipse_recog.gpu import kernels_scale as KS  # noqa: E402
from ellipse_recog.gpu import kernels_tri as KT  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--half', type=int, default=5000)
ap.add_argument('--piece', type=int, default=3)
ap.add_argument('--limit', type=int, default=6)
ap.add_argument('--strip', type=int, default=0)
ap.add_argument('--B', type=int, default=512)
ap.add_argument('--config', default='configs/aerial/p3_final/tri_harris5k_cap64m.toml')
ap.add_argument('--map-dir', default=None, help='harris05_d5k_ow4 with a direction config (c64_f10n10)')
ap.add_argument('--qvariant', default='d_harris05_d5k_z19')
a = ap.parse_args()
cfg, run = load_config(a.config)
V = tomllib.load(open('configs/aerial/variants.toml', 'rb'))
use_dir = a.map_dir is not None
Qs = queries('tune', [a.strip], V[a.qvariant], 80.0, 'rangefinder', limit=a.limit, with_dir=use_dir)
d = sorted(glob.glob(f'{PC.PIECES}/big_d_harris05_d5k_z19_h{a.half}_s5000_m400_*[0-9a-f]'))[0]
md = PC.piece_dirs(np.load(f'{d}/{a.piece:04d}.npz')['x'], 'big_d_harris05_d5k_z19', float(a.half), a.map_dir) \
    if use_dir else None
pe = PC.PieceEngine.from_file(f'{d}/{a.piece:04d}.npz', cfg, dict(rule='cap_random', drop=0.2), warmup=True,
                              mdir_piece=md)
print(f'piece load {pe.load_s:.1f} s, {pe.n_tuples} triples')
T = {}


def tick(name, t0):
    torch.cuda.synchronize()
    t = time.perf_counter()
    T[name] = T.get(name, 0) + (t - t0) * 1e3
    return t


be = pe.backend
inv_ang = 1 / be.ang_step
ncand = []
for r in Qs[a.strip]:
    x_np = PC.lift(r['q'])
    torch.cuda.synchronize()
    t = time.perf_counter()
    x = be.upload(x_np)
    pool, ntup = be.pool(x)
    h, good = be.descriptors(x, pool, ntup)
    cand, n_all = be.grid.candidates(h, good, None, nper=6)
    t = tick('lookup', t)
    if use_dir:
        qd = torch.as_tensor(r['qdir'], device='cuda')
        be.qdir = qd.float().contiguous()
        cand = KS.dir_filter(cand, pool, x, be.grid.tup, be.xm, be.qdir, be.mdir, be.dir_period, be.dir_tol)
        t = tick('direction_filter', t)
    n = len(cand)
    ncand.append(n)
    ok = torch.empty(n, dtype=torch.int32, device='cuda')
    nf = torch.zeros(1, dtype=torch.int64, device='cuda')
    (ub0, v0), (ub1, v1) = [KS.grid_votes(cand, ok, nf, g, g == 1, pool, x, be.grid.tup, be.xm, 3.0, 0.2, inv_ang,
                                          be.n_ang) for g in (0, 1)]
    t = tick('votes', t)
    gkey, gv = PC.choose_lattice(ub0, v0, ub1, v1, a.B, be.n_ang, 'stable')
    t = tick('choose_lattice', t)
    k0, k1, m0 = PC.cand_keys(be, cand, pool, x)
    t = tick('cand_keys', t)
    gs = torch.sort(gkey).values
    mem = torch.nonzero(PC._member(k0, gs) | PC._member(k1, gs))[:, 0]
    t = tick('isin', t)
    cid = pe.objcell[m0.long()]
    t = tick('cid', t)
    D = float(np.sqrt((x_np ** 2).sum(1)).max()) + 3.0
    N = len(x_np)
    for s in range(0, len(gkey), 64):
        gk = gkey[s:s + 64].contiguous()
        G = len(gk)
        ng = torch.tensor([G], dtype=torch.int32, device='cuda')
        cm, om = cand[mem], ok[mem]
        t = tick('b_gather_mem', t)
        pairs, cnt1 = KS.members(cm, om, pool, x, be.grid.tup, be.xm, 0.2, inv_ang, be.n_ang, gk, ng, 2048)
        t = tick('b_members', t)
        bq, bm = KT.best(pairs, G, N, len(be.xm))
        t = tick('b_best', t)
        gpose = KT.group_pool(pairs, bq, bm, ng, G, x, be.xm, be.radii)
        t = tick('b_pool', t)
        gp = gpose.cpu().numpy()
        t = tick('b_sync', t)
        msk = pe.cell_mask(gp[gp[:, 0] >= 3][:, 10:12], D)
        t = tick('b_cellmask_cpu', t)
        sel = msk[cid]
        cr, orr = cand[sel], ok[sel]
        t = tick('b_select', t)
        pairs, gvt, cnt2 = KS.regroup(cr, orr, pool, x, be.grid.tup, be.xm, gpose, ng, 3.0, be.T, G,
                                      max(1, min(len(cr), 2048)))
        t = tick('b_regroup', t)
        c2 = int(cnt2.item())
        t = tick('b_sync2', t)
        bq, bm = KT.best(pairs, G, N, len(be.xm))
        t = tick('b_best2', t)
        gout, mt = KT.group_solve(pairs, bq, bm, ng, G, x, be.xm, be.objects, be.radii, 2.0)
        t = tick('b_solve', t)
        _ = gout.cpu()
        t = tick('b_out', t)
        if use_dir:
            go = gout.cpu().numpy()
            pe.counter.count(go[:, 3:12].reshape(-1, 3, 3), go[:, 12:15], x, qd, np.radians(pe.dir_count))
            t = tick('b_direction_count', t)
    if use_dir:
        Rp = np.repeat(np.eye(3)[None], 32, 0)
        tp = np.c_[np.random.default_rng(0).uniform(-50, 50, (32, 2)), np.zeros(32)] + pe.xm[0]
        pe.counter.count(Rp, tp, x, qd, np.radians(pe.dir_count))
        t = tick('local_term_one_top', t)
print(f'candidates median {np.median(ncand):.3g}')
for k, v in T.items():
    print(f'{k:16s} {v / len(Qs[a.strip]):7.2f} ms per query')
