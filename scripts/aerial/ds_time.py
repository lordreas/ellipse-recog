"""R4 timing (agent "desc", docs/sat_desc.md 8.5): the reference vote, the f8 variant (code test on today's corners)
and the dense variant (d12f8) on the same pieces, same machine state, with the stage timers of
``sc_run.timed_piece`` (synchronised after every stage). Run under the EXCLUSIVE GPU lock.

Per variant: the 25 pieces of the 625 km2 square around the AMtown flight area (``sc_global.nested(25)``), 20 tune
queries of AMtown01 (every 10th), 3 runs each after one warm-up query per piece. The code test is timed inside the
direction-test stage and apart (``ds_run.CTX['ms']``). No truth is read.

    LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
    $LOCK exclusive scripts/tools/mem_run.sh 10 env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_time.py
Output: results/ds-time.csv (one row per variant, piece, query and run: stage seconds, candidates of the lookup,
voting candidates, code-test ms) and a summary on stdout.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import tomllib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_lib as D  # noqa: E402
import ds_run as DR  # noqa: E402
import sc_run  # noqa: E402
from pc_run import queries  # noqa: E402
from run import load_config  # noqa: E402
from sc_global import nested  # noqa: E402

from ellipse_recog.aerial import pieces as PC  # noqa: E402
from ellipse_recog.core.engine import limit_gpu_memory  # noqa: E402
from ellipse_recog.gpu import kernels_scale as KS  # noqa: E402

PIECES5 = f'{D.OUT}/pieces/big_d_harris05_d5k_z19_h24800_s5000_m400_af3cef3977e6_o200'
PIECES12 = f'{D.OUT}/pieces/big_d_harris05_d12k_ow4_z19_h24800_s5000_m400_2379da567524_o200'
VARIANTS = {   # name: (pieces dir, map name, map direction detector, query variant, code test, store, query codes, thr)
    'reference': (PIECES5, 'big_d_harris05_d5k_z19', 'harris05_d5k_ow4', 'd_harris05_d5k_ow4_z19', False, None, None, 0.0),
    'f8': (PIECES5, 'big_d_harris05_d5k_z19', 'harris05_d5k_ow4', 'd_harris05_d5k_ow4_z19', True, 'h5k', 'h5k',
           0.19938160951615141),
    'd12f8': (PIECES12, 'big_d_harris05_d12k_ow4_z19', 'harris05_d12k_ow4', 'd_harris05_d12k_ow4_z19', True,
              'h12kbox', 'h12k', 0.20449131887372435)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', nargs='+', default=list(VARIANTS))
    ap.add_argument('--P', type=int, default=25)
    ap.add_argument('--every', type=int, default=10)
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--reps', type=int, default=3)
    a = ap.parse_args()
    import torch
    cfg, run = load_config('configs/aerial/standard/single.toml')
    sel = dict(rule='cap_random', drop=0.2)
    limit_gpu_memory(6.0)
    V = tomllib.load(open('configs/aerial/variants.toml', 'rb'))
    orig_filter = KS.dir_filter
    rows = []
    for name in a.variants:
        pdir, mapname, mdet, qvar, test, store, qset, thr = VARIANTS[name]
        Qs = queries('tune', [0], V[qvar], 80.0, run['height_source'], with_dir=True,
                     cvar=V['d_harris05_d12k_ow4_z19'])[0][::a.every][:a.n]
        KS.dir_filter = DR.dir_filter_desc if test else orig_filter
        mst = np.load(f'{D.DESC}/map/sp50_m32_{store}.npy', mmap_mode='r') if test else None
        qcodes = dict(np.load(f'{D.DESC}/query/sp50_m32_R12_{qset}.npz')) if test else None
        DR.CTX['thr'], DR.CTX['rule'] = thr, 0
        first = True
        for p in nested(a.P):
            t0 = time.perf_counter()
            z = np.load(f'{pdir}/{p:04d}.npz')
            md = PC.piece_dirs(z['x'], mapname, 24800.0, mdet)
            count = PC.piece_count_set(z['c0'], z['c1'], 400.0, 24800.0, 'd_harris05_d12k_ow4_z19')
            pe = PC.PieceEngine.from_file(f'{pdir}/{p:04d}.npz', cfg, sel, warmup=first, mdir_piece=md, count=count)
            if test:
                DR.CTX['md'] = torch.as_tensor(DR._normed(np.asarray(mst[pe.gid])), device='cuda').contiguous()
            else:
                DR.CTX['md'] = None
            load_s = time.perf_counter() - t0
            first = False

            def setq(r):
                if test:
                    c = qcodes[f"f{r['frame']}"]
                    DR.CTX['qd'] = torch.as_tensor(np.nan_to_num(DR._normed(c)), device='cuda').contiguous()
                    DR.CTX['nq'], DR.CTX['nbank'] = c.shape[1], c.shape[0]
                DR.CTX['ms'] = 0.0
            setq(Qs[0])
            sc_run.timed_piece(pe, Qs[0], 512, 64)                  # warm-up of this piece
            for rep in range(a.reps):
                for qi, r in enumerate(Qs):
                    setq(r)
                    T, C, _, _ = sc_run.timed_piece(pe, r, 512, 64)
                    rows.append(dict(variant=name, piece=p, query=int(r['frame']), rep=rep, load_s=load_s,
                                     kept=C['kept'], voting=C['voting'], desc_ms=DR.CTX['ms'],
                                     **{f't_{k}': v for k, v in T.items()}))
            pe.free()
            del pe
            torch.cuda.empty_cache()
            print(f'{name} piece {p}: load {load_s:.1f} s', flush=True)
    KS.dir_filter = orig_filter
    df = pd.DataFrame(rows)
    df.to_csv(f'{D.RES}/ds-time.csv', index=False)
    st = [c for c in df.columns if c.startswith('t_')]
    # per variant: per query the sum over the pieces of the per-piece minimum over the runs, then the median query
    g = df.groupby(['variant', 'query', 'piece'])[st + ['desc_ms', 'kept', 'voting']].min().groupby(['variant', 'query']).sum()
    summ = g.groupby('variant').median()
    pd.set_option('display.width', 250)
    print((summ[st] * 1e3).round(1).to_string())
    print(summ[['desc_ms', 'kept', 'voting']].round(1).to_string())


if __name__ == '__main__':
    main()
