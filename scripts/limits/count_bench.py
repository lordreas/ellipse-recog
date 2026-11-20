"""Time and memory of the match count with and without ``count_local`` (docs/scale_limits.md, item 3).

The count alone, isolated from the rest of the query: for the first ``--queries`` queries of a pack that have groups,
the kernel ``shift_counts`` (the count of the local term: one block per pose, the code of the group kernels' count)
at the top group's pooled pose and ``--poses`` shifted poses, repeated ``--repeat`` times, timed with CUDA events;
and the CPU engine's ``shift_counts`` (wall time). Both grids of the same map; GPU memory of the grid arrays.
Times are under load when other jobs run.

    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python \
        scripts/limits/count_bench.py --map own:gs
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', default='own:gs')
    ap.add_argument('--pack', default='gs-val')
    ap.add_argument('--queries', type=int, default=100)
    ap.add_argument('--poses', type=int, default=256)
    ap.add_argument('--repeat', type=int, default=20)
    a = ap.parse_args()
    import torch
    from ellipse_recog.core.decision import NFA_SHIFTS
    from ellipse_recog.core.types import EngineConfig
    from ellipse_recog.cpu.engine import CpuMap
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.cross import data as D
    from ellipse_recog.cross import joint as J
    from ellipse_recog.gpu import kernels as K
    from ellipse_recog.gpu.kernels_tri import shift_counts
    from ellipse_recog.methods.ours_engine import engine_cache_path
    from ellipse_recog.gpu.mapload import npz_mmap
    kind, name = a.map.split(':', 1)
    wd = D.MAPS[name] if kind == 'own' else D.JOINT_MAPS / name
    cache = engine_cache_path(wd, EngineConfig(), {'rule': 'cap_random', 'drop': 0.1})
    z = np.load(cache)
    xm = np.asarray(z['x'], np.float64)
    m = npz_mmap(cache, ('tuples', 'hashes'))
    P = D.Pack.load(a.pack)
    r = 0.8
    xt = torch.as_tensor(xm, device='cuda').contiguous()
    grids = {'reference': K.count_grid(xm, r, xt), 'count_local': K.count_grid(xm, r, xt, local=True)}
    mem = {k: sum(t.nbytes for t in (g.ox, g.ids, g.start, g.count, g.okeys) if t is not None)
           for k, g in grids.items()}
    # poses: the truth of each query (an answered pose: the place has map objects), plus shifts in x, y
    rng = np.random.default_rng(0)
    sh = np.r_[np.asarray(NFA_SHIFTS, np.float64), rng.uniform(-3, 3, (a.poses - len(NFA_SHIFTS), 2))][:a.poses]
    qs = list(range(0, len(P), max(1, len(P) // a.queries)))[:a.queries]
    out = {}
    for k, g in grids.items():
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        tot, nobj, counts = 0.0, 0, []
        for i in qs:
            x = np.asarray(P.landmarks(i), np.float64)
            L = np.eye(4)
            L[:3, :3] = P.R_in[i]
            T = P.T_gt[i] @ np.linalg.inv(L)                    # input frame -> map
            xq = torch.as_tensor(x, device='cuda').contiguous()
            shift_counts(T[:3, :3], T[:3, 3], sh, xq, g)          # warm
            torch.cuda.synchronize()
            ev0.record()
            for _ in range(a.repeat):
                c = shift_counts(T[:3, :3], T[:3, 3], sh, xq, g)
            ev1.record()
            ev1.synchronize()
            tot += ev0.elapsed_time(ev1) / 1e3
            nobj += len(x)
            counts.append(c)
        n = len(qs) * a.repeat * len(sh)
        out[k] = dict(gpu_us_per_pose=1e6 * tot / n, gpu_ns_per_query_object=1e9 * tot / (a.repeat * len(sh) * nobj),
                      grid_mb=mem[k] / 2 ** 20, grid_bytes_per_object=mem[k] / len(xm), counts=np.concatenate(counts))
    same = int((out['reference']['counts'] == out['count_local']['counts']).sum())
    # CPU engine
    for k, loc in (('reference', False), ('count_local', True)):
        cm = CpuMap(xm, m['tuples'][:1], m['hashes'][:1], r, r, count_local=loc)
        from ellipse_recog.cpu.engine import CpuEngine, values_quads
        from ellipse_recog.methods.ours_vote import VOTE_DEFAULTS
        from ellipse_recog.tuplehash.index import SpatialConfig
        e = CpuEngine(cm, 4, values_quads(SpatialConfig(), VOTE_DEFAULTS, 1024), {'threads': 1})
        tot, nobj = 0.0, 0
        for i in qs:
            x = np.asarray(P.landmarks(i), np.float64)
            L = np.eye(4)
            L[:3, :3] = P.R_in[i]
            T = P.T_gt[i] @ np.linalg.inv(L)
            t0 = time.perf_counter()
            for _ in range(max(1, a.repeat // 4)):
                e.shift_counts(T[:3, :3], T[:3, 3], sh, x)
            tot += time.perf_counter() - t0
            nobj += len(x)
        nrep = max(1, a.repeat // 4)
        out[k].update(cpu_us_per_pose=1e6 * tot / (len(qs) * nrep * len(sh)),
                      cpu_ns_per_query_object=1e9 * tot / (nrep * len(sh) * nobj),
                      cpu_grid_bytes_per_object=cm.nbytes()['count_grid'] / len(xm))
    row = dict(map=a.map, objects=len(xm), queries=len(qs), poses=len(sh), repeat=a.repeat, same_counts=same,
               counts=int(len(out['reference']['counts'])),
               **{f'{k}_{f}': (round(float(v), 4)) for k, d in out.items() for f, v in d.items() if f != 'counts'})
    print(json.dumps(row, indent=1))
    t = work_root() / 'demos' / 'limits' / 'tables' / 'count_bench.jsonl'
    with open(t, 'a') as f:
        f.write(json.dumps(row) + '\n')


if __name__ == '__main__':
    main()
