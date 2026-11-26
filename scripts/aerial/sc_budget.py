"""The vote with a budget of candidates: query triples by rarity (S4b of the agent "scaling", docs/sat_scaling.md;
TUNE PART ONLY). The rarity of a query triple is the number of its voting candidates in the whole map (here: the sum
over the pieces of the map from the full run ``sc-time``; in a system it would come from a table of the occupancy of
the key cells, which does not grow with the map once the key space is filled). Per map size and budget, the query
keeps its rarest triples up to the budget of voting candidates; the vote runs with the probes of the other triples
switched off (so the lookup also skips them). No verification: per piece the choice of 2,048 bins (votes only).

    LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
    $LOCK exclusive scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/aerial/sc_budget.py \
        --tag sc-budget --sizes 4 25 100 --budgets 5e6 2e7 [--random]

``--random``: the same number of triples per query taken at random (seeded by the query) instead of the rarest.
Output per piece data/work/demos/aerial/scaling/<tag>/<piece>.npz: per (size, budget) and query the counts, the
stage times, the votes of the chosen bins (histogram) and the ORACLE votes and rank of the true bin.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import tomllib

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pc_run import load_config, queries  # noqa: E402
from sc_global import nested  # noqa: E402
from sc_run import HMAX, REF, load_piece, sync  # noqa: E402

from ellipse_recog.aerial import pieces as PC  # noqa: E402
from ellipse_recog.aerial.data import OUT  # noqa: E402
from ellipse_recog.core.engine import limit_gpu_memory  # noqa: E402
from ellipse_recog.gpu import kernels_scale as KS  # noqa: E402

STG = ('pool', 'ranges', 'lookup', 'dirfilter', 'votes', 'choose')


def masks(sizes, budgets, nq, random: bool):
    """Per (size, budget): a list of boolean triple masks per query (rarest first up to the budget)."""
    src = f'{OUT}/scaling/sc-time'
    tri = {}
    for p in sorted(set(sum((nested(P) for P in sizes), []))):
        tri[p] = np.load(f'{src}/{p:04d}.npz')['tri_voting']
    ntup = np.load(f'{src}/0044.npz')['c_ntup'].astype(int)
    out = {}
    for P in sizes:
        cv = sum(tri[p].astype(np.int64) for p in nested(P))
        for b in budgets:
            ms = []
            for q in range(nq):
                c = cv[q, :ntup[q]]
                o = np.argsort(c, kind='stable')
                m = int(np.searchsorted(np.cumsum(c[o]), b, side='right'))
                keep = np.zeros(ntup[q], bool)
                if random:
                    keep[np.random.default_rng(q).permutation(ntup[q])[:m]] = True
                else:
                    keep[o[:m]] = True
                ms.append(keep)
            out[(P, b)] = ms
    return out


def vote_piece(pe, r, keep, L: int = 2048):
    be = pe.backend
    cfg = be.cfg
    T = dict.fromkeys(STG, 0.0)
    sync()
    t = time.perf_counter()

    def tick(name, t0):
        sync()
        t1 = time.perf_counter()
        T[name] += t1 - t0
        return t1
    x = be.upload(PC.lift(r['q']))
    pool, ntup = be.pool(x)
    h, good = be.descriptors(x, pool, ntup)
    nt = int(ntup.item())
    km = torch.zeros(len(good), dtype=torch.bool, device=x.device)
    kt = torch.as_tensor(np.repeat(keep[:nt], 6), device=x.device)
    km[:len(kt)] = kt
    good = (good * km.to(good.dtype)).contiguous()          # uint8: probes of the dropped triples are not good
    t = tick('pool', t)
    be.qdir = torch.as_tensor(np.asarray(r['qdir'], np.float64), device=x.device).float().contiguous()
    rng = be.akey.key.probe_ranges(x, pool[:(len(good) + 5) // 6], be.qdir.reshape(-1, 1))[:len(good)]
    t = tick('ranges', t)
    cand, n_all = be.akey.candidates(h, good, rng, None, nper=6)
    t = tick('lookup', t)
    cand = KS.dir_filter(cand, pool, x, be.grid.tup, be.xm, be.qdir, be.mdir, be.dir_period, be.dir_tol)
    t = tick('dirfilter', t)
    C = dict(kept=int(n_all), voting=len(cand), triples=int(keep[:nt].sum()))
    o = dict(hist=np.zeros(HMAX, np.int32), vt=0, rank=-1, nchosen=0)
    if not len(cand):
        return T, C, o
    ok = torch.empty(len(cand), dtype=torch.int32, device=x.device)
    nfits = torch.zeros(1, dtype=torch.int64, device=x.device)
    inv_cell, inv_ang = 1.0 / float(cfg.vote_cell), 1.0 / be.ang_step
    ub0, v0 = KS.grid_votes(cand, ok, nfits, 0, False, pool, x, be.grid.tup, be.xm, float(cfg.fit_radius), inv_cell,
                            inv_ang, be.n_ang)
    ub1, v1 = KS.grid_votes(cand, ok, nfits, 1, True, pool, x, be.grid.tup, be.xm, float(cfg.fit_radius), inv_cell,
                            inv_ang, be.n_ang)
    t = tick('votes', t)
    if not len(ub0):
        return T, C, o
    gkey, gv = PC.choose_lattice(ub0, v0, ub1, v1, L, be.n_ang, 'stable')
    t = tick('choose', t)
    g = gv.cpu().numpy()
    o['hist'] = np.bincount(np.minimum(g, HMAX - 1), minlength=HMAX).astype(np.int32)
    o['nchosen'] = len(g)
    # ORACLE (evaluation only): votes of the true bin and its rank among the chosen bins
    Rt, tt = r['R'], r['t']
    ht = float(math.atan2(Rt[1, 0], Rt[0, 0]))
    cell, ang = float(cfg.vote_cell), be.ang_step
    for ub, v in ((ub0, v0), (ub1, v1)):
        nr = PC.near_truth(PC.bin_centres(ub, cell, ang), tt, ht, cell, ang)
        if bool(nr.any()):
            o['vt'] = max(o['vt'], int(v[nr].max().item()))
    if o['vt'] > 0:
        nr = PC.near_truth(PC.bin_centres(gkey, cell, ang), tt, ht, cell, ang)
        if bool(nr.any()):
            o['rank'] = int(torch.nonzero(nr)[0, 0].item())
    return T, C, o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--config', default='configs/aerial/standard/single.toml')
    ap.add_argument('--sizes', type=int, nargs='+', default=[4, 25, 100])
    ap.add_argument('--budgets', type=float, nargs='+', default=[5e6, 2e7])
    ap.add_argument('--random', action='store_true')
    ap.add_argument('--pieces', default='')
    ap.add_argument('--gpu-gb', type=float, default=6.0)
    a = ap.parse_args()
    cfg, run = load_config(a.config)
    meta_ref = json.load(open(f'{OUT}/pieces_runs/{REF}/meta.json'))
    d, half = meta_ref['map_dir_pieces'], float(meta_ref['half'])
    limit_gpu_memory(a.gpu_gb)
    V = tomllib.load(open('configs/aerial/variants.toml', 'rb'))
    t_start = time.time()
    log = lambda s: print(f'[{time.time() - t_start:7.1f} s] {s}', flush=True)  # noqa: E731
    Qs = queries('tune', [0], V['d_harris05_d5k_ow4_z19'], float(run.get('height', 80.0)), run['height_source'],
                 with_dir=True, cvar=V['d_harris05_d12k_ow4_z19'])[0]
    nq = len(Qs)
    M = masks(a.sizes, a.budgets, nq, a.random)
    odir = f'{OUT}/scaling/{a.tag}'
    os.makedirs(odir, exist_ok=True)
    json.dump(dict(vars(a)), open(f'{odir}/meta.json', 'w'))
    combos = list(M)
    allp = sorted(set(sum((nested(P) for P in a.sizes), [])), key=lambda p: (-sum(p in nested(P) for P in a.sizes), p))
    if a.pieces:
        allp = [int(p) for p in a.pieces.split(',')]
    first = True
    for p in allp:
        if os.path.exists(f'{odir}/{p:04d}.npz'):
            continue
        pe, L = load_piece(d, p, cfg, dict(rule='cap_random', drop=0.2), half, warm=first, chance=False)
        if first:
            vote_piece(pe, Qs[0], M[combos[0]][0])
            first = False
        out = {}
        for (P, b) in combos:
            if p not in nested(P):
                continue
            key = f'P{P}_b{b:.0e}'
            T = np.zeros((nq, len(STG)))
            C = np.zeros((nq, 3), np.int64)
            H = np.zeros((nq, HMAX), np.int32)
            O = np.zeros((nq, 3), np.int64)
            for qi, r in enumerate(Qs):
                t_, c_, o_ = vote_piece(pe, r, M[(P, b)][qi])
                T[qi] = [t_[s] for s in STG]
                C[qi] = (c_['kept'], c_['voting'], c_['triples'])
                H[qi] = o_['hist']
                O[qi] = (o_['vt'], o_['rank'], o_['nchosen'])
            out[key + '_T'], out[key + '_C'], out[key + '_H'], out[key + '_O'] = T, C, H, O
            log(f'piece {p} {key}: voting median {np.median(C[:, 1]):.3g}, triples median {np.median(C[:, 2]):.0f}, '
                f'vote ms median {1e3 * np.median(T.sum(1)):.2f}')
        np.savez_compressed(f'{odir}/{p:04d}.tmp.npz', stages=np.array(STG), load=json.dumps(L, default=float), **out)
        os.replace(f'{odir}/{p:04d}.tmp.npz', f'{odir}/{p:04d}.npz')
        pe.free()
        del pe
        torch.cuda.empty_cache()
    log('done')


if __name__ == '__main__':
    main()
