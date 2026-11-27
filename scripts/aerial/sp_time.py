"""Exact speed options of the satellite piece pipeline, before against after (agent "speed", docs/sat_scaling.md
section 9; TUNE PART ONLY).

One process loads the pieces of the 2,460 km2 map one at a time (the stored piece files, 200 m overlap; the load is
timed by part as in ``sc_run.load_piece``) and runs the tune queries on each with ``pieces.run_piece`` in two modes:
- before: the defaults (the query side made for every piece, the decision terms of today's rule);
- after: ``terms=False`` and ``query=QuerySide`` (the query side made once per query, at the first piece).
  (The first pass, tag ``sp-time`` at commit bcda5c8, also had ``local_mask=True``, a local cell mask of the regroup
  filter; it was slower and was removed.)
The piece load "after" is the load without the chance table (``PieceEngine(chance=False)`` leaves out that step only).

    LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
    $LOCK exclusive scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/aerial/sp_time.py \
        --tag sp-time --pieces 44,45,54,55 [--every 4 --reps 3]

Per piece (data/work/demos/aerial/speed/<tag>/<piece>.npz):
- pass A (all 204 tune queries, one run per mode, no stage timers): the total time of the method per mode, the
  working GPU memory, and the identity check: every group array of both modes (packed as ``pc_run.pack``) equals the
  stored tune run ``ky_h24800_p5o200_dircd12k_h25_kbL_t12q4k_b512``. The after-mode groups are written as a piece run
  (``pieces_runs/<tag>/s0``) for ``pc_order.py`` (the merged lists of the identity check);
- pass B (every ``--every``-th query, ``--reps`` runs per mode, the order of the modes alternates per run): the time
  of every stage (``run_piece(stage_ms=...)``, a synchronisation after each stage);
- pass C (the same queries, ``--reps`` - 1 more runs per mode without stage timers): with pass A, ``--reps`` totals.
The query side of every query is made once at the first piece (``--reps`` times; the times are stored).
No truth enters a step: run_piece is called without truth.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import sys
import time
import tomllib

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pc_run import PREFIXES, load_config, pack, queries  # noqa: E402
from sc_run import REF, gpu_util, load_piece, sync  # noqa: E402

from ellipse_recog.aerial import pieces as PC  # noqa: E402
from ellipse_recog.aerial.data import OUT  # noqa: E402
from ellipse_recog.core.engine import limit_gpu_memory  # noqa: E402

STAGES = ('query', 'lookup', 'dirtest', 'vote', 'choose', 'memlist', 'verify', 'count', 'terms')
MODES = ('before', 'after')
GKEYS = ('g_count', 'g_votes', 'g_pairs', 'g_t', 'g_head', 'g_bvotes', 'g_key', 'g_count_geo')


def run(pe, r, B, kind, qs, stage_ms=None):
    """One query on one piece in one mode (kind 'before' or 'after'). Returns (out, working GPU memory in MB)."""
    sync()
    a0 = torch.cuda.memory_allocated()
    pre = tuple(b for b in PREFIXES if b <= B)
    if kind == 'before':
        o = PC.run_piece(pe, PC.lift(r['q']), B, 'stable', pre, qdir=r['qdir'], count_q=(r['cq'], r['cqd']),
                         stage_ms=stage_ms)
    else:
        o = PC.run_piece(pe, PC.lift(r['q']), B, 'stable', pre, qdir=r['qdir'], count_q=(r['cq'], r['cqd']),
                         terms=False, query=qs, stage_ms=stage_ms)
    return o, o['gpu_peak'] - a0 / 2 ** 20


def same_groups(packed: dict, ref, qi: int, k_: int | None = None) -> bool:
    """Group arrays of query qi (row k_ of ``packed``, default qi) equal to those of the stored run."""
    for k in GKEYS:
        a = packed[k][qi if k_ is None else k_]
        b = ref[k][qi][:len(a)]                        # fewer bins: the first B groups of the stored run
        if a.dtype != b.dtype or not np.array_equal(a, b, equal_nan=a.dtype.kind == 'f'):
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--config', default='configs/aerial/standard/single.toml')
    ap.add_argument('--pieces', default='', help='comma list (default: all 100)')
    ap.add_argument('--every', type=int, default=4, help='timing subset: every n-th tune query (51 of 204)')
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--B', type=int, default=512)
    ap.add_argument('--limit', type=int, default=0, help='first queries only (smoke test)')
    ap.add_argument('--gpu-gb', type=float, default=10.0)
    ap.add_argument('--timing-only', action='store_true',
                    help='pass A on the timing subset only (identity of those), no piece run written')
    ap.add_argument('--bins', type=int, nargs='+', default=None,
                    help='after mode only, one mode per number of bins (b128, b256, ...), run one after the other for '
                         'every query; the load without the chance table; implies --timing-only')
    a = ap.parse_args()
    if a.bins:
        a.timing_only = True
        modes = [f'b{B}' for B in a.bins]
        mB, kind = dict(zip(modes, a.bins)), dict.fromkeys(modes, 'after')
    else:
        modes = list(MODES)
        mB, kind = dict.fromkeys(modes, a.B), dict(before='before', after='after')
    cfg, run_ = load_config(a.config)
    meta_ref = json.load(open(f'{OUT}/pieces_runs/{REF}/meta.json'))
    d, half = meta_ref['map_dir_pieces'], float(meta_ref['half'])
    sel = dict(rule='cap_random', drop=0.2)
    limit_gpu_memory(a.gpu_gb)
    V = tomllib.load(open('configs/aerial/variants.toml', 'rb'))
    t_start = time.time()
    log = lambda s: print(f'[{time.time() - t_start:7.1f} s] {s}', flush=True)  # noqa: E731
    Qs = queries('tune', [0], V['d_harris05_d5k_ow4_z19'], float(run_.get('height', 80.0)), run_['height_source'],
                 with_dir=True, cvar=V['d_harris05_d12k_ow4_z19'], limit=a.limit)[0]
    nq = len(Qs)
    sub = list(range(0, nq, a.every))
    pieces = [int(p) for p in a.pieces.split(',')] if a.pieces else list(range(100))
    odir = f'{OUT}/speed/{a.tag}'
    rdir = f'{OUT}/pieces_runs/{a.tag}'                # the after-mode groups as a piece run (for pc_order)
    os.makedirs(odir, exist_ok=True)
    if not a.timing_only:
        os.makedirs(f'{rdir}/s0', exist_ok=True)
        json.dump(dict(meta_ref, tag=a.tag, no_terms=True, shared_query=True, written_by='sp_time.py'),
                  open(f'{rdir}/meta.json', 'w'), indent=1)
    qref = np.load(f'{OUT}/pieces_runs/{REF}/s0/queries.npz')
    if not a.limit and not a.timing_only:
        assert np.array_equal(qref['frame'], [r['frame'] for r in Qs])
        shutil.copyfile(f'{OUT}/pieces_runs/{REF}/s0/queries.npz', f'{rdir}/s0/queries.npz')
    json.dump(dict(vars(a), map_dir_pieces=d, half=half, frames=[int(r['frame']) for r in Qs], subset=sub,
                   stages=STAGES, config_text=open(a.config).read()), open(f'{odir}/meta.json', 'w'), indent=1)
    log(f'{nq} tune queries ({len(sub)} in the timing subset), {len(pieces)} pieces, B {a.B}, config {a.config}')
    shared = None
    qs_ms = np.full((nq, a.reps), np.nan)
    for p in pieces:
        if os.path.exists(f'{odir}/{p:04d}.npz'):
            continue
        la0 = os.getloadavg()
        gu0 = gpu_util()
        first = shared is None
        pe, L = load_piece(d, p, cfg, sel, half, warm=first, chance=not a.bins)
        L['loadavg'], L['gpu_util_before'] = la0, gu0
        if first:                                      # the query side of every query, once (timed --reps times)
            sync()
            m0 = torch.cuda.memory_allocated()
            for rep in range(a.reps):
                shared = None                          # the previous copies are freed
                made = []
                for qi, r in enumerate(Qs):
                    qs = PC.QuerySide(pe.backend, PC.lift(r['q']), r['qdir'], (r['cq'], r['cqd']))
                    qs_ms[qi, rep] = qs.ms
                    made.append(qs)
                shared = made
            qs_bytes = np.array([q.nbytes() for q in shared])
            sync()
            np.savez(f'{odir}/query_side_{p:04d}.npz', ms=qs_ms, bytes=qs_bytes,
                     alloc_mb=(torch.cuda.memory_allocated() - m0) / 2 ** 20, sub=np.array(sub),
                     loadavg=np.array(os.getloadavg()))
            log(f'query side of {nq} queries: median {np.nanmedian(qs_ms.min(1)):.2f} ms (min of {a.reps}), '
                f'{qs_bytes.sum() / 2 ** 20:.0f} MB on the GPU')
            for mode in modes:                         # compile the kernels of both paths
                run(pe, Qs[0], mB[mode], kind[mode], shared[0], {})
        ref = np.load(f'{OUT}/pieces_runs/{REF}/s0/{p:04d}.npz')
        tot = {m: np.full((nq, a.reps), np.nan) for m in modes}      # totals without stage timers (ms)
        work = {m: np.full(nq, np.nan) for m in modes}               # working GPU memory of pass A (MB)
        stage = {m: np.full((nq, a.reps, len(STAGES)), np.nan) for m in modes}
        same = {m: np.zeros(nq, np.int8) for m in modes}
        res = {m: [] for m in modes}
        tA = time.perf_counter()
        qA = sub if a.timing_only else list(range(nq))
        for qi in qA:                                  # pass A: all queries, both modes, identity with the stored run
            for mode in modes:
                o, w = run(pe, Qs[qi], mB[mode], kind[mode], shared[qi])
                tot[mode][qi, 0], work[mode][qi] = o['ms'], w
                res[mode].append(o)
        tA = time.perf_counter() - tA
        packed = {m: pack(res[m], mB[m]) for m in modes}
        for m in modes:
            for k_, qi in enumerate(qA):
                same[m][qi] = int(same_groups(packed[m], ref, qi, k_))
        if not a.timing_only:                          # the after-mode groups as a piece run (pc_order.py)
            arr = packed['after']
            arr['frame'] = np.array([r['frame'] for r in Qs])
            info = dict(p=p, load_s=sum(v for k, v in L.items() if k.endswith('_s') and k != 'chance_s'),
                        n_tuples=L['n_tuples'], no_terms=True, shared_query=True)
            np.savez(f'{rdir}/s0/{p:04d}.tmp.npz', info=json.dumps(info, default=float), **arr)
            os.replace(f'{rdir}/s0/{p:04d}.tmp.npz', f'{rdir}/s0/{p:04d}.npz')
            del arr
        del res, packed
        for rep in range(a.reps):                      # pass B: stage timers; pass C: totals (rep >= 1)
            order = modes if rep % 2 == 0 else modes[::-1]
            for qi in sub:
                for mode in order:
                    T = {}
                    run(pe, Qs[qi], mB[mode], kind[mode], shared[qi], T)
                    stage[mode][qi, rep] = [T.get(s, 0.0) for s in STAGES]
            if rep:
                for qi in sub:
                    for mode in order:
                        o, _ = run(pe, Qs[qi], mB[mode], kind[mode], shared[qi])
                        tot[mode][qi, rep] = o['ms']
        out = dict(stages=np.array(STAGES), load=json.dumps(L, default=float), loadavg_after=np.array(os.getloadavg()),
                   gpu_util_after=gpu_util(), passA_s=tA, sub=np.array(sub), modes=np.array(modes),
                   bins=np.array([mB[m] for m in modes]))
        for m in modes:
            out[f'tot_{m}'], out[f'work_{m}'], out[f'stage_{m}'], out[f'same_{m}'] = tot[m], work[m], stage[m], same[m]
        np.savez(f'{odir}/{p:04d}.tmp.npz', **out)
        os.replace(f'{odir}/{p:04d}.tmp.npz', f'{odir}/{p:04d}.npz')
        txt = '; '.join(f'{m}: same as stored {int(same[m].sum())}/{len(qA)}, ms median (stage sum, min of {a.reps}) '
                        f'{np.median(np.nanmin(stage[m][sub], 1).sum(1)):.1f}, total median '
                        f'{np.median(np.nanmin(tot[m][sub], 1)):.1f}' for m in modes)
        log(f'piece {p}: load {sum(v for k, v in L.items() if k.endswith("_s")):.1f} s (chance table '
            f'{L["chance_s"]:.1f} s), GPU {L["gpu_alloc_bytes"] / 2 ** 20:.0f} MB; pass A {tA:.1f} s; {txt}; '
            f'load avg {la0[0]:.2f}, gpu [{gu0}], host peak '
            f'{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} GB')
        pe.free()
        del pe
        torch.cuda.empty_cache()
    log('done')


if __name__ == '__main__':
    main()
