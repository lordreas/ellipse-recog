"""Learned-retrieval baseline, B5: time per query of the descriptor and of the retrieval with the database resident
on the GPU, per nested map size. Short run under the EXCLUSIVE GPU lock (the reported times and memory need it).

    /home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh exclusive scripts/tools/mem_run.sh 10 \
        env -u PYTHONPATH uv run python scripts/aerial/lr_timing.py --model megaloc

The pieces are loaded to the GPU in nesting order (piece 44 first, then the pieces that the next nested map adds), so
the database of every nested map is a prefix of one tensor. Per query (every 10th tune query): the 24 rotated crops
(CPU), the descriptors of the 24 crops (GPU, one batch), and per map size the similarity of the 24 descriptors to
every tile, the best rotation per tile and the best 300 tiles (GPU). Times are medians over the queries after one
warm-up query, with CUDA synchronisation. Output: results/lr-timing-<model>.json. No truth is read.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lr_common as L  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='megaloc', choices=['megaloc', 'dino_gem'])
    ap.add_argument('--nrot', type=int, default=24)
    ap.add_argument('--every', type=int, default=10)
    ap.add_argument('--sizes', default='1,4,9,16,25,49,100')
    a = ap.parse_args()
    import torch
    sizes = [int(s) for s in a.sizes.split(',')]
    order, ends = [], {}
    for P in sorted(sizes):
        for p in L.nested(P):
            if p not in order:
                order.append(p)
        ends[P] = None
    M = L.Models(('megaloc',) if a.model == 'megaloc' else ('dino',))
    w_mb = torch.cuda.memory_allocated() / 2 ** 20
    n_tiles = []
    for p in order:
        n_tiles.append(len(np.load(f'{L.LR}/db/{p:03d}.npz')['centres']))
    cum = np.cumsum(n_tiles)
    for P in sizes:
        assert set(order[:len(L.nested(P))]) == set(L.nested(P))       # nested maps are prefixes of the order
        ends[P] = int(cum[len(L.nested(P)) - 1])
    D = 8448 if a.model == 'megaloc' else 768
    t0 = time.time()
    db = torch.empty((int(cum[-1]), D), dtype=torch.float16, device='cuda')
    s = 0
    for p, n in zip(order, n_tiles):
        db[s:s + n] = torch.from_numpy(np.load(f'{L.LR}/db/{a.model}/{p:03d}.npy')).cuda()
        s += n
    torch.cuda.synchronize()
    t_load = time.time() - t0
    db_mb = db.numel() * 2 / 2 ** 20
    frames = L.tune_frames()[::a.every]
    th = np.arange(a.nrot) * 2 * math.pi / a.nrot
    T = {k: [] for k in ['crop', 'desc'] + [f'ret_{P}' for P in sizes]}
    torch.cuda.reset_peak_memory_stats()
    for qi, f in enumerate(frames):
        img, valid, nad = L.load_drone(int(f))
        c0 = time.perf_counter()
        crops = np.stack([L.query_crop(img, valid, nad, t)[0] for t in th])
        c1 = time.perf_counter()
        torch.cuda.synchronize()
        g0 = time.perf_counter()
        d = M(crops)[a.model]
        torch.cuda.synchronize()
        g1 = time.perf_counter()
        if qi:
            T['crop'].append((c1 - c0) * 1e3)
            T['desc'].append((g1 - g0) * 1e3)
        for P in sizes:
            torch.cuda.synchronize()
            r0 = time.perf_counter()
            S = d @ db[:ends[P]].T                               # (nrot, n)
            best, rot = S.max(0)
            sc, ix = best.float().topk(300)
            ix = ix.cpu()
            r1 = time.perf_counter()
            if qi:
                T[f'ret_{P}'].append((r1 - r0) * 1e3)
    out = dict(model=a.model, nrot=a.nrot, queries=len(frames) - 1, db_tiles={L.KM2[P]: ends[P] for P in sizes},
               db_gpu_mb=db_mb, model_gpu_mb=w_mb, peak_gpu_mb=torch.cuda.max_memory_allocated() / 2 ** 20,
               load_s=t_load, ms_median={k: float(np.median(v)) for k, v in T.items()},
               ms_p90={k: float(np.percentile(v, 90)) for k, v in T.items()}, loadavg=list(os.getloadavg()),
               gpu=torch.cuda.get_device_name(0))
    json.dump(out, open(f'{L.RES}/lr-timing-{a.model}.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
