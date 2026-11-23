"""Weighted votes and finer vote cells, measured with the ORACLE rank of the true vote bin (lead's proposal of
2026-11-23; exploratory, the engine is unchanged; tune part only).

    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python \
        scripts/aerial/pc_votes.py --half 5000 --config configs/aerial/ft/c64_f10n10.toml \
        --map-dir harris05_d5k_ow4 --qvariant d_harris05_d5k_ow4_z19 --out pc-votes-B5km-dir

One piece = the whole map (cached block tuples). Per query the candidates of the engine (with the direction filter if
the config has it); per vote variant the bin keys of both grids (the twin rule of the engine), and the votes of a bin
= the sum of the weights of its distinct (query triple, map triple) pairs:
- ``n``, a: w = n(q)^-a, n(q) = candidates of the query triple q (all six orderings): a query triple has at most one
  true candidate, so a candidate of a common shape is less likely true;
- ``occ``, a: w = occ^-a, occ = map triples in the lookup cell of the candidate's map triple.
a = 0 is today's vote. Cells: 5 m and 10 deg (today), 2.5 m and 5.625 deg (64 headings; the key holds 6 bits).
Measures (ORACLE, truth for evaluation only): the true bin = the bin with the most (weighted) votes within one cell
and one heading step of the true pose; bins ranked above it (both grids); its position among the bins chosen as the
engine chooses (neighbours suppressed, 512 bins). The count step is not part of this study.
Output: results/<out>.csv (one row per query, strip and variant) and a printed table.
"""
import argparse
import math
import os
import sys
import time
import tomllib

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pc_run import load_config, queries, single_key  # noqa: E402

from ellipse_recog.aerial import pieces as PC  # noqa: E402
from ellipse_recog.aerial.data import OUT  # noqa: E402
from ellipse_recog.gpu import kernels_scale as KS  # noqa: E402
from ellipse_recog.gpu.kernels import _blocks, f64, i32  # noqa: E402

SENT = 0x7fffffffffffffff


def bin_keys(be, cand, pool, x, g, inv_cell, inv_ang, nang):
    n = len(cand)
    keys = torch.empty(n, dtype=torch.int64, device=cand.device)
    ok = torch.empty(n, dtype=torch.int32, device=cand.device)
    nf = torch.zeros(1, dtype=torch.int64, device=cand.device)
    KS.launch('s2_bins', _blocks(n, 128), 128, cand, i32(n), pool, x, *be.grid.tup, be.xm, f64(be.cfg.fit_radius),
              f64(inv_cell), f64(inv_ang), i32(nang), i32(g), i32(0), keys, ok, nf)
    return keys


def weighted_bins(keys, w):
    s, perm = torch.sort(keys)
    valid = s != SENT
    ub, inv = torch.unique_consecutive(s[valid], return_inverse=True)
    v = torch.zeros(len(ub), dtype=torch.float64, device=keys.device).index_add_(0, inv, w[perm[valid]])
    return ub, v


def choose_float(ub0, v0, ub1, v1, L, nang):
    """choose_lattice for float votes: votes descending, grid 0 first, then the bin key; neighbours suppressed."""
    vals, keys, grid, pos = [], [], [], []
    for g, (ub, v) in enumerate(((ub0, v0), (ub1, v1))):
        vs, ix = torch.sort(v, descending=True, stable=True)
        k = min(4 * L, len(v))
        vals.append(vs[:k])
        keys.append(ub[ix[:k]])
        grid.append(torch.full((k,), g, device=v.device))
        pos.append(torch.arange(k, device=v.device))
    vals, keys, grid, pos = (torch.cat(a) for a in (vals, keys, grid, pos))
    o = torch.argsort(pos, stable=True)
    o = o[torch.argsort(grid[o], stable=True)]
    o = o[torch.argsort(-vals[o], stable=True)]
    keys, vals = keys[o], vals[o]
    n = len(keys)
    P = PC._lattice(keys).to(torch.int32)
    near = torch.ones((n, n), dtype=torch.bool, device=keys.device)
    for d in range(3):
        near &= (P[:, None, d] - P[None, :, d]).abs() <= 1
    da = (P[:, None, 3] - P[None, :, 3]).abs()
    near &= torch.minimum(da, 2 * nang - da) <= 1
    near = torch.triu(near, diagonal=1)
    ij = torch.nonzero(near)
    keep = torch.ones(n, dtype=torch.bool, device=keys.device)
    if len(ij):
        i, j = ij[:, 0], ij[:, 1]
        for _ in range(n + 1):
            sup = torch.zeros(n, dtype=torch.bool, device=keys.device)
            sup[j[keep[i]]] = True
            if torch.equal(~sup, keep):
                break
            keep = ~sup
    idx = torch.nonzero(keep)[:L, 0]
    return keys[idx], vals[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--half', type=float, default=5000.0)
    ap.add_argument('--map', default='big_d_harris05_d5k_z19')
    ap.add_argument('--config', default='configs/aerial/ft/c64_f10n10.toml')
    ap.add_argument('--map-dir', default='harris05_d5k_ow4')
    ap.add_argument('--qvariant', default='d_harris05_d5k_ow4_z19')
    ap.add_argument('--strips', type=int, nargs='+', default=[0, 3])
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--L', type=int, default=512)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    cfg, run = load_config(a.config)
    use_dir = float(cfg.extra.get('dir_filter_deg', 0) or 0) > 0
    V = tomllib.load(open('configs/aerial/variants.toml', 'rb'))
    Qs = queries('tune', a.strips, V[a.qvariant], float(run.get('height', 80.0)), run.get('height_source', 'nominal'),
                 limit=a.limit, with_dir=use_dir)
    z = np.load(f'{OUT}/maps/{a.map}_h{int(a.half)}_{single_key(a, cfg)}_blocks.npz')
    x = PC.box_landmarks(a.map, a.half)
    mdir = PC.box_dirs(a.map, a.half, a.map_dir) if use_dir else None
    cfg.extra['dir_count_deg'] = 0.0                      # no count in this study
    pe = PC.PieceEngine(x, z['tuples'], z['hashes'], cfg, dict(rule='cap_random', drop=0.2), mdir=mdir, chance=False,
                        warmup=True)
    del z
    be = pe.backend
    cs = be.grid.cstart.long()
    occ = torch.repeat_interleave(cs[1:] - cs[:-1], cs[1:] - cs[:-1]).double()   # occupancy of every layout row
    variants = [('n', 0.0), ('n', 0.5), ('n', 1.0), ('occ', 0.5), ('occ', 1.0)]
    cells = [(5.0, 10.0), (2.5, 5.625)]
    rows = []
    t0 = time.time()
    for st in a.strips:
        for k, r in enumerate(Qs[st]):
            xq = PC.lift(r['q'])
            xg = be.upload(xq)
            pool, ntup = be.pool(xg)
            h, good = be.descriptors(xg, pool, ntup)
            cand, n_all = be.grid.candidates(h, good, None, nper=6)
            if use_dir:
                be.qdir = torch.as_tensor(r['qdir'], dtype=torch.float32, device='cuda').contiguous()
                cand = KS.dir_filter(cand, pool, xg, be.grid.tup, be.xm, be.qdir, be.mdir, be.dir_period, be.dir_tol)
            if not len(cand):
                continue
            slot = (cand >> 32) & 0xffff
            tq = slot // 6
            nq = torch.bincount(tq).double()[tq]
            occ_c = occ[(cand & 0xffffffff).long()]
            ht = math.atan2(r['R'][1, 0], r['R'][0, 0])
            for cell, angd in cells:
                nang = int(round(360.0 / angd))
                ang = 2 * math.pi / nang
                keys = [bin_keys(be, cand, pool, xg, g, 1.0 / cell, 1.0 / ang, nang) for g in (0, 1)]
                for kind, ex in variants:
                    w = (nq if kind == 'n' else occ_c) ** (-ex)
                    (ub0, v0), (ub1, v1) = [weighted_bins(kk, w) for kk in keys]
                    best = 0.0
                    for ub, v in ((ub0, v0), (ub1, v1)):
                        nr = PC.near_truth(PC.bin_centres(ub, cell, ang), r['t'], ht, cell, ang)
                        if bool(nr.any()):
                            best = max(best, float(v[nr].max()))
                    n_more = int((v0 > best).sum() + (v1 > best).sum()) if best > 0 else -1
                    rank = -1
                    if best > 0:
                        gk, _ = choose_float(ub0, v0, ub1, v1, a.L, nang)
                        nr = PC.near_truth(PC.bin_centres(gk, cell, ang), r['t'], ht, cell, ang)
                        if bool(nr.any()):
                            rank = int(torch.nonzero(nr)[0, 0])
                    rows.append(dict(strip=st, frame=r['frame'], cell=cell, ang=angd, weight=kind, a=ex,
                                     candidates=int(n_all), candidates_dir=len(cand), bins=len(ub0) + len(ub1),
                                     votes_true=best, bins_more=n_more, rank_chosen=rank))
            if k % 50 == 0:
                print(f's{st} {k}/{len(Qs[st])} {time.time() - t0:.0f} s', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f'{OUT}/results/{a.out}.csv', index=False)
    for (st, cell, kind, ex), d in df.groupby(['strip', 'cell', 'weight', 'a']):
        bm = d.bins_more[d.bins_more >= 0]
        rc = d.rank_chosen
        print(f's{st} cell {cell} {kind} a={ex}: bins above the true bin 25/50/75% '
              f'{np.percentile(bm, 25):.0f}/{np.median(bm):.0f}/{np.percentile(bm, 75):.0f}; true bin in the first '
              f'8/32/128/512 chosen: {[int(((rc >= 0) & (rc < kk)).sum()) for kk in (8, 32, 128, 512)]} of {len(d)}; '
              f'no bin near the truth {int((d.votes_true == 0).sum())}')


if __name__ == '__main__':
    main()
