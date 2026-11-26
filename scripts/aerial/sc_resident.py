"""Pieces resident on the GPU, queries one after the other through all of them (agent "scaling", docs/sat_scaling.md;
TUNE PART ONLY). The counterpart of ``sc_run.py`` (pieces loaded in turn, all queries on one piece): the same stage
timers (``sc_run.timed_piece``), the same queries, query-major order. Records the GPU memory of the resident map, the
time per query (sum over the pieces) and the allocator state (PyTorch reserved memory, CuPy's memory pool).

    LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
    $LOCK exclusive scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/aerial/sc_resident.py \
        --tag sc-res25 --pieces 22,23,...  [--every 4 --reps 3] [--shared-query]

``--shared-query``: the query side (host pool of the query triples, descriptors, direction ranges, count-set upload)
is computed once per query and reused by every piece (an option of this script; the per-piece steps after it are
unchanged). Output: data/work/demos/aerial/scaling/<tag>/resident.npz.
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
from sc_run import REF, STAGES, load_piece, sync, timed_piece  # noqa: E402

from ellipse_recog.aerial.data import OUT  # noqa: E402
from ellipse_recog.core.engine import limit_gpu_memory  # noqa: E402


class SharedQuery:
    """The query side of one query computed once (pool, descriptors, probe ranges, count-set tensors). The pool and the
    descriptors do not depend on the map; the probe ranges depend only on the key spec (the same for every piece)."""

    def __init__(self, be, r):
        from ellipse_recog.aerial import pieces as PC
        self.x = be.upload(PC.lift(r['q']))
        self.pool, self.ntup = be.pool(self.x)
        self.h, self.good = be.descriptors(self.x, self.pool, self.ntup)
        self.qdir = torch.as_tensor(np.asarray(r['qdir'], np.float64), device=self.x.device).float().contiguous()
        self.rng = be.akey.key.probe_ranges(self.x, self.pool[:(len(self.good) + 5) // 6],
                                            self.qdir.reshape(-1, 1))[:len(self.good)]
        self.xcnt = torch.as_tensor(PC.lift(r['cq']), device=self.x.device)
        self.qcnt = torch.as_tensor(np.asarray(r['cqd'], np.float64), device=self.x.device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--config', default='configs/aerial/standard/single.toml')
    ap.add_argument('--pieces', required=True)
    ap.add_argument('--every', type=int, default=4)
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--B', type=int, default=512)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--shared-query', action='store_true')
    ap.add_argument('--gpu-gb', type=float, default=12.0)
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
    sub = list(range(0, len(Qs), a.every))
    pieces = [int(p) for p in a.pieces.split(',')]
    odir = f'{OUT}/scaling/{a.tag}'
    os.makedirs(odir, exist_ok=True)
    sync()
    m0 = torch.cuda.memory_allocated()
    eng, loads = [], []
    for j, p in enumerate(pieces):
        pe, L = load_piece(d, p, cfg, dict(rule='cap_random', drop=0.2), half, warm=(j == 0))
        eng.append(pe)
        loads.append(L)
        if j % 5 == 4:
            log(f'{j + 1} pieces resident, GPU allocated {(torch.cuda.memory_allocated() - m0) / 2 ** 30:.2f} GB')
    sync()
    torch.cuda.empty_cache()
    resident = torch.cuda.memory_allocated() - m0
    log(f'{len(pieces)} pieces resident: {resident / 2 ** 30:.2f} GB allocated, reserved '
        f'{torch.cuda.memory_reserved() / 2 ** 30:.2f} GB')
    timed_piece(eng[0], Qs[0], a.B, a.batch, oracle=True)       # compile the kernels of the measurement
    T = np.full((len(sub), a.reps, len(pieces), len(STAGES)), np.nan)
    shared_s = np.full((len(sub), a.reps), np.nan)
    tot = np.full((len(sub), a.reps), np.nan)
    reserved = np.zeros((len(sub), a.reps))
    for rep in range(a.reps):
        for i, qi in enumerate(sub):
            r = Qs[qi]
            sync()
            t0 = time.perf_counter()
            sq = None
            if a.shared_query:
                sq = SharedQuery(eng[0].backend, r)
                sync()
                shared_s[i, rep] = time.perf_counter() - t0
            for j, pe in enumerate(eng):
                Tq, _, _, _ = timed_piece(pe, r, a.B, a.batch, shared=sq) if sq is not None else \
                    timed_piece(pe, r, a.B, a.batch)
                T[i, rep, j] = [Tq[s] for s in STAGES]
            sync()
            tot[i, rep] = time.perf_counter() - t0
            reserved[i, rep] = torch.cuda.memory_reserved() / 2 ** 20
        log(f'rep {rep}: per query (wall, sum over {len(pieces)} pieces) median {np.median(tot[:, rep]):.3f} s, '
            f'load avg {os.getloadavg()[0]:.2f}')
    try:
        import cupy as cp
        pool = cp.get_default_memory_pool()
        cupy_pool = (int(pool.used_bytes()), int(pool.total_bytes()))
    except Exception:                                   # noqa: BLE001
        cupy_pool = (-1, -1)
    np.savez(f'{odir}/resident.npz', T=T, tot=tot, shared_s=shared_s, reserved_mb=reserved, sub=np.array(sub),
             pieces=np.array(pieces), stages=np.array(STAGES), resident_bytes=resident,
             loads=json.dumps(loads, default=float), cupy_pool=np.array(cupy_pool), loadavg=np.array(os.getloadavg()),
             shared_query=a.shared_query)
    log(f'done; cupy pool used/total {cupy_pool}; reserved {torch.cuda.memory_reserved() / 2 ** 30:.2f} GB')


if __name__ == '__main__':
    main()
