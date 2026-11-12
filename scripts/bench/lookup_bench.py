"""Benchmark: fixed-radius lookup in the 6-number descriptor space on the GPU (CUDA kernels via CuPy).

Structures (``ellipse_recog.gpu.lookup_*``): grid with sorted cell keys and binary search
(``GridSorted``), grid with a hash table (``GridHash``), left-balanced k-d tree with stack-free
traversal (``KDTree``), and the PyTorch reference ``HashGrid`` of ``gpu/torch_ops.py``. Processor
reference: ``scipy.spatial.cKDTree.query_ball_point`` with one thread.

Parts (``--parts``):
- ``real``: map of ``ours`` and the descriptors of the validation queries (as in
  ``exhaustive_gpu.py``, one call per query); build time, memory, time per query, pairs per second,
  agreement with cKDTree; probe / count / pairs stages (where the time goes).
- ``interleaved``: every 10th query, all structures in turn for each query (fairest under load).
- ``radius``: the same as ``real`` at radius 0.4, 0.8, 1.6, full lookup only (agreement at 1.6 on every 10th query).
- ``scale``: replicated map (real descriptors + random offsets of up to ``--offset`` m per number) of
  2, 10, 50, 200 million descriptors, query batches of 4,000, 64,000, 1,000,000 descriptors. A case
  runs only when its estimated memory plus ``--spare-gb`` is free on the GPU (waits up to
  ``--wait-minutes``); the queries go to the kernel in chunks of 65,536 (display watchdog).

Timing: all structures of one part are measured back to back in one process, in rounds (each round
runs every structure once over all queries), ``--reps`` rounds; per call the minimum over the rounds,
then median / 90th percentile / maximum over the calls. Two clocks per call: the wall clock around
``query()`` with device synchronisation (includes launch, the one read of the pair count, conversion
to int64; inflated by other jobs on a shared GPU), and CUDA events around the kernel launches only.

Usage (repeat on the idle machine with the same command):
  env -u PYTHONPATH uv run python scripts/bench/lookup_bench.py --parts real radius scale
Results: ``data/work/bench/lookup/<part>.json`` and ``.md``; machine load (nvidia-smi, uptime) is in
the JSON at the start, after every round and at the end.
"""
from __future__ import annotations

import argparse
import gc
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ellipse_recog.boreas.paths import work_root
from ellipse_recog.gpu.lookup_base import sync
from ellipse_recog.gpu.lookup_grid import GridHash, GridSorted
from ellipse_recog.gpu.lookup_kdtree import KDTree

REPO = Path(__file__).resolve().parents[2]
OUT = work_root() / 'bench' / 'lookup'


# ---- data ----------------------------------------------------------------------------------------
def load_method(config: Path, name: str = 'ours'):
    from ellipse_recog.api import make_method
    from ellipse_recog.eval.runner import RunConfig, map_workdir
    cfg = RunConfig.load(config)
    params = dict(cfg.methods[name])
    method = make_method(params.pop('method', name), params)
    method.load_map(map_workdir(method, cfg.map_split, work_root()))
    return method, cfg


def query_descriptors(method, cfg, split: str, sets: list[str], cache: Path):
    """Descriptors of every query tuple of the chosen queries, made as in ``exhaustive_gpu.py``.

    Returns (list of (Q_i, 6) float64 arrays, frame table). Cached in ``cache``.
    """
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        h, off = z['h'], z['offsets']
        frames = pd.DataFrame({'uid': z['uid'], 'set': z['set']})
        return [h[a:b] for a, b in zip(off[:-1], off[1:])], frames
    from ellipse_recog.boreas.sequence import frame_uid
    from ellipse_recog.boreas.splits import load_queries
    from ellipse_recog.gpu.torch_ops import variants
    from ellipse_recog.landmarks.base import Landmarks
    from ellipse_recog.methods.ours import _map_rule_pool
    q = load_queries(cfg.map_split)
    q = q[q['set'].isin(sets) & (q['split'] == split)].copy()
    q['uid'] = [frame_uid(s, t) for s, t in zip(q['sequence'], q['lidar_stamp'])]
    P, sc = method.params, method.cfg
    pool_factory = _map_rule_pool(P['query_cap'], P['tuple_take'])
    out, uids, sets_ = [], [], []
    for r in q.itertuples():
        path = method.extract.path(r.uid)
        if not path.exists():
            continue
        lm = Landmarks.load(path)
        x = lm.xyz.astype(np.float64)
        if len(x) < 4 + sc.min_extra:
            continue
        pool = pool_factory(x, method._features(lm.features, len(lm)), method.desc, sc, 'geometry')
        if not len(pool):
            continue
        xq = torch.as_tensor(x, device='cuda')
        h, _, _ = variants(xq[torch.as_tensor(pool, device='cuda')], sc.noise)
        out.append(h.cpu().numpy())
        uids.append(r.uid)
        sets_.append(r.set)
    off = np.concatenate([[0], np.cumsum([len(h) for h in out])])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, h=np.concatenate(out), offsets=off, uid=np.array(uids), set=np.array(sets_))
    return out, pd.DataFrame({'uid': uids, 'set': sets_})


def machine_state() -> str:
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total',
                          '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
    load = subprocess.run(['uptime'], capture_output=True, text=True).stdout.strip()
    return f'{time.strftime("%Y-%m-%d %H:%M:%S")} GPU (util, mem used, total): {gpu}; uptime: {load}'


# ---- structures ----------------------------------------------------------------------------------
class TorchHashGrid:
    """The PyTorch reference of ``gpu/torch_ops.py`` behind the same interface."""
    name = 'torch_hashgrid'

    def __init__(self, hashes, radius):
        from ellipse_recog.gpu.torch_ops import HashGrid
        t0 = sync()
        self.g = HashGrid(np.asarray(hashes, dtype=np.float32) if not torch.is_tensor(hashes) else hashes.float(), radius)
        self.build_s = sync() - t0
        self.compile_s = 0.0

    @property
    def nbytes(self):
        g = self.g
        return sum(t.nbytes for t in (g.h, g.rows, g.ukeys, g.start, g.count))

    timing = False
    chunked = 0                     # calls split into parts because the shared GPU had no memory left

    def query(self, q, int64=True):
        q = torch.as_tensor(q, device='cuda').float()
        if self.timing:
            self.events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            self.events[0].record()
        try:
            out = self.g.query(q)
        except torch.OutOfMemoryError:
            fresh()
            self.chunked += 1
            parts = [self.g.query(q[a:a + 256]) for a in range(0, len(q), 256)]
            out = (torch.cat([p[0] + a for p, a in zip(parts, range(0, len(q), 256))]), torch.cat([p[1] for p in parts]))
        if self.timing:
            self.events[1].record()
        return out

    def kernel_ms(self):
        """Events around the whole call (several kernels and host synchronisations)."""
        return self.events[0].elapsed_time(self.events[1])

    def release(self):
        pass


def make(spec: str, hashes, radius: float):
    """'grid_sorted:2' (cell = 2 x radius), 'grid_hash:1:s4' (cell 1 x radius, 4 axes split over threads),
    'kdtree:12' (start level), 'kdtree:12:sort:smajor:pad', 'grid_hash:1:nobuf', 'torch'."""
    kind, *opt = spec.split(':')
    if kind in ('grid_sorted', 'grid_hash'):
        split = [int(o[1:]) for o in opt[1:] if o.startswith('s')]
        block = [int(o[1:]) for o in opt[1:] if o.startswith('b')]
        cls = GridSorted if kind == 'grid_sorted' else GridHash
        return cls(hashes, radius, cell=float(opt[0]) if opt else 2.0, split=split[0] if split else None,
                   block=block[0] if block else 256, blockbuf='nobuf' not in opt)
    if kind == 'kdtree':
        block = [int(o[1:]) for o in opt[1:] if o.startswith('b')]
        return KDTree(hashes, radius, start_level=int(opt[0]) if opt else 6, sort_queries='sort' in opt,
                      qmajor='smajor' not in opt, stride=8 if 'pad' in opt else 6, blockbuf='nobuf' not in opt,
                      block=block[0] if block else 128)
    if kind == 'torch':
        return TorchHashGrid(hashes, radius)
    raise ValueError(spec)


# ---- agreement with cKDTree ----------------------------------------------------------------------
def reference_pairs(tree, qs, radius):
    """cKDTree pairs per query (float64 descriptors) and the processor time (one thread) per query."""
    pairs, times = [], []
    for h in qs:
        t0 = time.perf_counter()
        res = tree.query_ball_point(h, radius, workers=1)
        times.append(time.perf_counter() - t0)
        n = np.fromiter((len(r) for r in res), dtype=np.int64, count=len(res))
        qrow = np.repeat(np.arange(len(h)), n)
        mrow = np.concatenate([np.asarray(r, dtype=np.int64) for r in res]) if n.sum() else np.zeros(0, np.int64)
        pairs.append((qrow, mrow))
    return pairs, np.array(times)


def agreement(lk, qs, ref, hashes, radius, tol=1e-5):
    """Pairs missing or extra against cKDTree; how many of them lie within ``tol`` of the radius."""
    M = len(hashes)
    miss = extra = miss_edge = extra_edge = 0
    for h, (rq, rm) in zip(qs, ref):
        a, b = lk.query(torch.as_tensor(h, device='cuda').float())
        got = np.sort(a.cpu().numpy() * M + b.cpu().numpy())
        want = np.sort(rq * M + rm)
        if np.array_equal(got, want):
            continue
        for kind, diff in (('miss', np.setdiff1d(want, got)), ('extra', np.setdiff1d(got, want))):
            d = np.linalg.norm(h[diff // M] - hashes[diff % M], axis=1)
            edge = int((np.abs(d - radius) <= tol).sum())
            if kind == 'miss':
                miss, miss_edge = miss + len(diff), miss_edge + edge
            else:
                extra, extra_edge = extra + len(diff), extra_edge + edge
    return dict(missing=miss, missing_within_tol=miss_edge, extra=extra, extra_within_tol=extra_edge)


# ---- timing helpers ------------------------------------------------------------------------------
def call(lk, mode, h):
    """One call; returns (wall seconds, GPU milliseconds between events around the kernel).

    NaN when the GPU (shared with other jobs) has no memory left for this call.
    """
    try:
        t0 = sync()
        if mode == 'pairs':
            lk.query(h, int64=lk.int64)
        else:
            lk.measure(h, mode)
        return sync() - t0, lk.kernel_ms()
    except torch.OutOfMemoryError:
        fresh()
        return float('nan'), float('nan')


def summarize(wall, kern):
    """wall (reps, n) seconds, kern (reps, n) ms -> per-call statistics over the per-call minimum."""
    with np.errstate(all='ignore'), __import__('warnings').catch_warnings():
        __import__('warnings').simplefilter('ignore')
        w, k = 1e3 * np.nanmin(wall, 0), np.nanmin(kern, 0)
        ok = np.isfinite(w)
        return dict(kernel_ms_median=float(np.median(k[ok])), kernel_ms_p90=float(np.quantile(k[ok], .9)),
                    kernel_ms_max=float(k[ok].max()), wall_ms_median=float(np.median(w[ok])),
                    wall_ms_p90=float(np.quantile(w[ok], .9)), wall_ms_max=float(w[ok].max()),
                    wall_total_s_min=float(wall.sum(1).min()), wall_total_s_median=float(np.median(wall.sum(1))),
                    kernel_total_ms_min=float(kern.sum(1).min()), kernel_total_ms_median=float(np.median(kern.sum(1))),
                    failed_calls=int((~np.isfinite(wall)).sum()), queries_without_time=int((~ok).sum()))


def warm_up(hashes, radius):
    """Load the library kernels used by the builds (sort, unique, cumsum) once, outside the timed builds."""
    h = np.asarray(hashes[:100000], dtype=np.float32)
    for s in ('grid_sorted:2', 'grid_hash:1', 'kdtree:6'):
        make(s, h, radius)


def fresh():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


# ---- part 1 and 2: real map and query descriptors ------------------------------------------------
REAL_SPECS = ['torch', 'grid_sorted:2', 'grid_sorted:1', 'grid_hash:2', 'grid_hash:1', 'grid_hash:1.5', 'grid_hash:0.5',
              'grid_hash:2:nobuf', 'grid_hash:1:nobuf', 'kdtree:0', 'kdtree:6', 'kdtree:10', 'kdtree:12', 'kdtree:12:pad',
              'kdtree:12:sort:smajor']
RADIUS_SPECS = ['torch', 'grid_sorted:2', 'grid_sorted:1', 'grid_hash:2', 'grid_hash:1', 'grid_hash:0.5', 'kdtree:12']


def part_real(a, method, cfg, radius=None, specs=None, tag='real', check_every=1, stages=True):
    index = method.index
    radius = radius or method.cfg.hash_radius
    specs = specs or a.specs or REAL_SPECS
    qs, frames = query_descriptors(method, cfg, a.split, a.sets, OUT / f'queries_{a.split}.npz')
    qs32 = [torch.as_tensor(h, device='cuda').float() for h in qs]
    nq = np.array([len(h) for h in qs])
    print(f'[{tag}] radius {radius}: {len(qs)} queries ({a.split}, sets {" ".join(a.sets)}), descriptors per query '
          f'median {np.median(nq):.0f}, max {nq.max()}; map {len(index.hashes)} descriptors', flush=True)
    res = {'radius': radius, 'queries': len(qs), 'descriptors_median': float(np.median(nq)),
           'descriptors_max': int(nq.max()), 'descriptors_total': int(nq.sum()), 'map': len(index.hashes),
           'reps': a.reps, 'machine_start': machine_state(), 'rows': {}}
    sub = list(range(0, len(qs), check_every))
    ref, cpu_t = reference_pairs(index.tree, [qs[i] for i in sub], radius)
    npairs = np.array([len(r[0]) for r in ref])
    res['ckdtree'] = dict(checked_queries=len(sub), pairs_median=float(np.median(npairs)), pairs_max=int(npairs.max()),
                          pairs_total=int(npairs.sum()), ms_median=1e3 * float(np.median(cpu_t)),
                          ms_p90=1e3 * float(np.quantile(cpu_t, .9)), ms_max=1e3 * float(cpu_t.max()),
                          ms_total=1e3 * float(cpu_t.sum()))
    print(f'  cKDTree (1 thread, {len(sub)} queries): pairs per query median {np.median(npairs):.0f}, max {npairs.max()}; '
          f'time per query median {1e3 * np.median(cpu_t):.2f} ms', flush=True)
    structs = {}
    warm_up(index.hashes, radius)
    for s in specs:
        fresh()
        m0 = torch.cuda.memory_allocated()
        try:
            lk = make(s, index.hashes, radius)
            lk.timing, lk.int64 = True, True
            row = dict(build_s=lk.build_s, compile_s=getattr(lk, 'compile_s', 0.0), struct_mb=lk.nbytes / 2**20)
            for h in qs32[:3]:                                         # warm-up
                lk.query(h)
            row.update(agreement(lk, [qs[i] for i in sub], ref, index.hashes, radius))
            fresh()
            if hasattr(lk, 'measure'):
                st = [lk.measure(h, 'count') for h in qs32]
                row.update(probes_per_descriptor=sum(x['probes'] for x in st) / nq.sum(),
                           tested_per_descriptor=sum(x['tested'] for x in st) / nq.sum(),
                           pairs_per_descriptor=sum(x['pairs'] for x in st) / nq.sum())
                simt = [lk.simt(qs32[i]) for i in range(0, len(qs32), 10)]
                row.update({k: float(np.median([x[k] for x in simt])) for k in simt[0]})
            row['peak_alloc_mb'] = (torch.cuda.max_memory_allocated() - m0) / 2**20
            lk.chunked = 0
        except torch.OutOfMemoryError as e:
            print(f'  {s}: out of memory ({str(e)[:80]})', flush=True)
            res['rows'][s] = dict(error='out of memory')
            continue
        structs[s] = lk
        res['rows'][s] = row
        print(f'  {s}: built in {lk.build_s * 1e3:.1f} ms, {row["struct_mb"]:.0f} MB; missing {row["missing"]} '
              f'({row["missing_within_tol"]} within 1e-5 of the radius), extra {row["extra"]} ({row["extra_within_tol"]})',
              flush=True)
    # timing in rounds: every structure once per round, all queries; full lookup, then the stages
    modes = ['pairs'] + (['probe', 'count'] if stages else [])
    wall = {(s, m): np.zeros((a.reps, len(qs))) for s in structs for m in modes}
    kern = {(s, m): np.zeros((a.reps, len(qs))) for s in structs for m in modes}
    for rep in range(a.reps):
        for s, lk in structs.items():
            for m in modes:
                if m != 'pairs' and not hasattr(lk, 'measure'):
                    continue
                for i, h in enumerate(qs32):
                    wall[(s, m)][rep, i], kern[(s, m)][rep, i] = call(lk, m, h)
        res[f'machine_round{rep + 1}'] = machine_state()
        print(f'  round {rep + 1}/{a.reps}: {res[f"machine_round{rep + 1}"]}', flush=True)
    for s in structs:
        row = res['rows'][s]
        for m in modes:
            if wall[(s, m)].any():
                row[m] = summarize(wall[(s, m)], kern[(s, m)])
        with np.errstate(all='ignore'):
            row['mpairs_per_s_kernel'] = float(npairs.sum() / np.nanmin(kern[(s, 'pairs')][:, sub], 0).sum() / 1e3)
            row['mpairs_per_s_wall'] = float(npairs.sum() / np.nanmin(wall[(s, 'pairs')][:, sub], 0).sum() / 1e6)
    for s, lk in structs.items():
        if getattr(lk, 'chunked', 0):
            res['rows'][s]['chunked_calls'] = lk.chunked
    res['machine_end'] = machine_state()
    for lk in structs.values():
        lk.release()
    del structs
    fresh()
    return res


def table_real(res) -> str:
    c = res['ckdtree']
    lines = [f"radius {res['radius']}; {res['queries']} queries, descriptors per query median {res['descriptors_median']:.0f} "
             f"(max {res['descriptors_max']}); map {res['map']} descriptors; cKDTree pairs per query median "
             f"{c['pairs_median']:.0f} (max {c['pairs_max']}, {c['checked_queries']} queries checked); {res['reps']} rounds",
             '', '| structure | build ms | GPU MB | kernel ms per query: median / p90 / max | wall ms per query: median / p90 / max | '
             'wall s, all queries: min / median of rounds | Mpairs/s kernel / wall | probes per descr. | tested per descr. | '
             'missing (within 1e-5) | extra (within 1e-5) |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s, r in res['rows'].items():
        if 'error' in r:
            lines.append(f"| {s} | {r['error']} |")
            continue
        p = r['pairs']
        lines.append(f"| {s} | {1e3 * r['build_s']:.1f} | {r['struct_mb']:.0f} | "
                     f"{p['kernel_ms_median']:.3f} / {p['kernel_ms_p90']:.3f} / {p['kernel_ms_max']:.3f} | "
                     f"{p['wall_ms_median']:.3f} / {p['wall_ms_p90']:.3f} / {p['wall_ms_max']:.3f} | "
                     f"{p['wall_total_s_min']:.2f} / {p['wall_total_s_median']:.2f} | "
                     f"{r['mpairs_per_s_kernel']:.0f} / {r['mpairs_per_s_wall']:.0f} | "
                     f"{r.get('probes_per_descriptor', float('nan')):.0f} | {r.get('tested_per_descriptor', float('nan')):.0f} | "
                     f"{r['missing']} ({r['missing_within_tol']}) | {r['extra']} ({r['extra_within_tol']}) |"
                     + (f" {p['failed_calls']} calls out of memory" if p.get('failed_calls') else '')
                     + (f" {r['chunked_calls']} timed calls split into 256 descriptors (GPU memory)" if r.get('chunked_calls') else ''))
    lines.append(f"| cKDTree, processor, 1 thread | - | - | - | {c['ms_median']:.2f} / {c['ms_p90']:.2f} / {c['ms_max']:.2f} | "
                 f"{c['ms_total'] / 1e3:.2f} (one run, {c['checked_queries']} queries) | - / {c['pairs_total'] / c['ms_total'] / 1e3:.1f} | - | - | reference | reference |")
    if any('probe' in r for r in res['rows'].values()):
        lines += ['', 'kernel ms per query (median over queries of the per-query minimum): probe only / probe + distance test, '
                  'pairs counted / full lookup with output', '',
                  '| structure | probe | count | pairs | probe share | distance-test share | output share | '
                  'SIMT efficiency: probe loop / point loop | most work of one thread: probes / points |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for s, r in res['rows'].items():
            if 'probe' not in r:
                continue
            x, y, z = r['probe']['kernel_ms_median'], r['count']['kernel_ms_median'], r['pairs']['kernel_ms_median']
            lines.append(f"| {s} | {x:.3f} | {y:.3f} | {z:.3f} | {x / z:.0%} | {(y - x) / z:.0%} | {(z - y) / z:.0%} | "
                         f"{r['probe_simt']:.2f} / {r['test_simt']:.2f} | {r['probe_per_item_max']:.0f} / {r['test_per_item_max']:.0f} |")
    return '\n'.join(lines)


# ---- part 1b: structures alternating call by call -------------------------------------------------
INTERLEAVED_SPECS = ['torch', 'grid_hash:1:nobuf', 'grid_hash:1', 'grid_sorted:1:nobuf', 'grid_hash:0.5:nobuf',
                     'grid_hash:2:nobuf', 'kdtree:12:nobuf']


def part_interleaved(a, method, cfg, every=10, rounds=9):
    """Every ``every``-th query; for each query all structures in turn, ``rounds`` times. The load of other
    jobs then falls on all structures alike (the plain rounds of ``real`` run one structure at a time)."""
    index, radius = method.index, method.cfg.hash_radius
    qs, _ = query_descriptors(method, cfg, a.split, a.sets, OUT / f'queries_{a.split}.npz')
    qs32 = [torch.as_tensor(h, device='cuda').float() for h in qs][::every]
    specs = a.specs or INTERLEAVED_SPECS
    warm_up(index.hashes, radius)
    lks = {s: make(s, index.hashes, radius) for s in specs}
    for lk in lks.values():
        lk.timing, lk.int64 = True, True
        for h in qs32[:3]:
            lk.query(h)
    res = {'radius': radius, 'queries': len(qs32), 'every': every, 'rounds': rounds, 'machine_start': machine_state(), 'rows': {}}
    wall = {s: np.full((rounds, len(qs32)), np.nan) for s in specs}
    kern = {s: np.full((rounds, len(qs32)), np.nan) for s in specs}
    for rep in range(rounds):
        for i, h in enumerate(qs32):
            for s, lk in lks.items():
                wall[s][rep, i], kern[s][rep, i] = call(lk, 'pairs', h)
    res['machine_end'] = machine_state()
    for s in specs:
        res['rows'][s] = summarize(wall[s], kern[s])
    return res


def table_interleaved(res) -> str:
    lines = [f"radius {res['radius']}; {res['queries']} queries (every {res['every']}th validation query); structures alternate "
             f"call by call, {res['rounds']} rounds; per query the minimum over the rounds", '',
             '| structure | kernel ms: median / p90 / max | wall ms: median / p90 / max |', '|---|---:|---:|']
    for s, r in res['rows'].items():
        lines.append(f"| {s} | {r['kernel_ms_median']:.3f} / {r['kernel_ms_p90']:.3f} / {r['kernel_ms_max']:.3f} | "
                     f"{r['wall_ms_median']:.3f} / {r['wall_ms_p90']:.3f} / {r['wall_ms_max']:.3f} |")
    return '\n'.join(lines + ['', res['machine_start'], res['machine_end']])


# ---- part 3: scaling -----------------------------------------------------------------------------
SCALE_SPECS = ['grid_hash:2', 'grid_hash:1', 'grid_hash:1:nobuf', 'grid_hash:0.5', 'grid_sorted:1', 'kdtree:12']


def gpu_free_gb() -> float:
    """Free memory of the GPU as nvidia-smi reports it (all processes; this one after emptying its cache)."""
    fresh()
    out = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True).stdout
    return float(out.split()[0]) / 1024


def wait_for_memory(need_gb, a, what) -> tuple[bool, float]:
    """Wait (check every 3 minutes, at most ``a.wait_minutes``) until need + spare GB are free."""
    t0 = time.time()
    while True:
        free = gpu_free_gb()
        if need_gb + a.spare_gb <= free:
            return True, free
        if time.time() - t0 > 60 * a.wait_minutes:
            return False, free
        print(f'  {time.strftime("%H:%M:%S")} {what}: needs {need_gb:.1f} + {a.spare_gb} GB, free {free:.1f} GB; waiting',
              flush=True)
        time.sleep(180)


def part_scale(a, method, cfg):
    """Replicated map, query batches; every case only when it fits in the free GPU memory (shared GPU).

    Memory need of a build = bytes per point x map size; bytes per point start at a conservative guess
    and are then taken from the measured build peak of the same structure at the previous size.
    """
    base = torch.as_tensor(method.index.hashes, device='cuda').float()
    # random order: a copy cut short at the end of the map is a random subsample, not a few places
    base = base[torch.randperm(len(base), device='cuda', generator=torch.Generator(device='cuda').manual_seed(1))]
    radius = method.cfg.hash_radius
    qs, _ = query_descriptors(method, cfg, a.split, a.sets, OUT / f'queries_{a.split}.npz')
    qall = torch.as_tensor(np.concatenate(qs), device='cuda').float()
    specs = a.specs or SCALE_SPECS
    res = {'radius': radius, 'offset_m': a.offset, 'limit_gb': a.mem_limit, 'spare_gb': a.spare_gb,
           'reps': a.reps, 'rows': []}
    warm_up(method.index.hashes, radius)
    bpp = {s: 100.0 for s in specs}                                    # bytes per map point, build peak
    gave_up = False
    for size in a.sizes:
        n = int(size * 1e6)
        reps_n = -(-n // len(base))
        g = torch.Generator(device='cuda').manual_seed(0)
        offsets = (torch.rand((reps_n, 6), device='cuda', generator=g) * 2 - 1) * a.offset
        offsets[0] = 0

        def make_map():
            return (base[None] + offsets[:, None]).reshape(-1, 6)[:n].contiguous()

        qsets = {}
        for nb in a.batches:
            gq = torch.Generator(device='cuda').manual_seed(nb)
            pick = torch.randint(0, len(qall), (nb,), device='cuda', generator=gq)
            rep = torch.randint(0, n, (nb,), device='cuda', generator=gq) // len(base)   # copy, by its size
            qsets[nb] = (qall[pick] + offsets[rep]).contiguous()
        for s in specs:
            need = bpp[s] * n / 2**30
            row = dict(size=n, spec=s, need_gb_estimate=need)
            if need > a.mem_limit or gave_up:
                row['error'] = (f'not run: build needs about {need:.1f} GB (estimate), limit {a.mem_limit} GB' if not gave_up
                                else f'not run: build needs about {need:.1f} GB (estimate); a smaller case waited in vain')
                print(f'  {n / 1e6:.0f}M {s}: {row["error"]}', flush=True)
                res['rows'].append(row)
                continue
            ok, free = wait_for_memory(need, a, f'{n / 1e6:.0f}M {s}')
            row['free_gb_before'] = free
            if not ok:
                gave_up = True
                row['error'] = f'not run: build needs about {need:.1f} + {a.spare_gb} GB, free {free:.1f} GB after waiting'
                print(f'  {n / 1e6:.0f}M {s}: {row["error"]}', flush=True)
                res['rows'].append(row)
                continue
            try:
                fresh()
                m0 = torch.cuda.memory_allocated()
                lk = make(s, make_map(), radius)
                lk.timing, lk.int64, lk.chunk = True, False, 1 << 16
                peak = torch.cuda.max_memory_allocated() - m0
                bpp[s] = max(1.1 * peak / n, 30.0)
                row.update(build_s=lk.build_s, struct_gb=lk.nbytes / 2**30, build_peak_gb=peak / 2**30,
                           build_peak_bytes_per_point=peak / n)
                print(f'  {n / 1e6:.0f}M {s}: built in {lk.build_s:.2f} s, {row["struct_gb"]:.2f} GB '
                      f'(build peak {row["build_peak_gb"]:.2f} GB)', flush=True)
                for nb, q in qsets.items():
                    r = dict(row, batch=nb)
                    if hasattr(lk, 'measure'):
                        st = lk.measure(q, 'count')
                    else:                                              # PyTorch reference: pairs only
                        st = dict(probes=float('nan'), tested=float('nan'), pairs=len(lk.query(q)[0]))
                    r.update(probes_per_query=st['probes'] / nb, tested_per_query=st['tested'] / nb,
                             pairs=st['pairs'], pairs_per_query=st['pairs'] / nb)
                    for mode in ('count', 'pairs') if hasattr(lk, 'measure') else ('pairs',):
                        if mode == 'pairs':
                            out_gb = 1.25 * st['pairs'] * 8 / 2**30 + 0.1
                            if torch.cuda.memory_allocated() / 2**30 + out_gb > a.mem_limit or \
                                    out_gb + a.spare_gb > gpu_free_gb():
                                r['pairs_error'] = f'output {out_gb:.1f} GB does not fit'
                                continue
                            lk.query(q, int64=False)                   # grow the output buffer
                        torch.cuda.reset_peak_memory_stats()
                        wall = np.zeros((a.reps, 1))
                        kern = np.zeros((a.reps, 1))
                        for k in range(a.reps):
                            wall[k, 0], kern[k, 0] = call(lk, mode, q)
                        r[mode] = dict(wall_s_min=float(np.nanmin(wall)), wall_s_median=float(np.nanmedian(wall)),
                                       kernel_ms_min=float(np.nanmin(kern)), kernel_ms_median=float(np.nanmedian(kern)),
                                       peak_gb=torch.cuda.max_memory_allocated() / 2**30)
                    lk.release()
                    r['machine'] = machine_state()
                    res['rows'].append(r)
                    print(f'    batch {nb}: pairs per query {r["pairs_per_query"]:.1f}, count '
                          f'{r["count"]["kernel_ms_min"] if "count" in r else "-"} ms, '
                          f'pairs {r["pairs"]["kernel_ms_min"] if "pairs" in r else r.get("pairs_error")} ms', flush=True)
                del lk
            except torch.OutOfMemoryError as e:
                row['error'] = f'out of memory: {str(e)[:120]}'
                print(f'  {n / 1e6:.0f}M {s}: {row["error"]}', flush=True)
                res['rows'].append(row)
            fresh()
        del qsets, offsets
        fresh()
    res['bytes_per_point_build_peak'] = bpp
    return res


def table_scale(res) -> str:
    lines = [f"radius {res['radius']}; map = copies of the real descriptors, each with a random offset of up to "
             f"{res['offset_m']} m per number; query descriptors = real query descriptors + the offset of a random copy; "
             f"{res['reps']} repetitions, minimum (median); build peak = most GPU memory during the build, map included",
             '', '| map size | structure | build s | structure GB | query descriptors | pairs per descriptor | probes per descriptor | tested per descriptor | '
             'kernel ms, count stage | kernel ms, full lookup | wall ms, full lookup | build peak GB | process peak GB, lookups |',
             '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in res['rows']:
        head = f"| {r['size'] / 1e6:.0f}M | {r['spec']} |"
        if 'error' in r:
            lines.append(f"{head} {r['error']} |")
            continue
        p = r.get('pairs')
        full = (f"{p['kernel_ms_min']:.2f} ({p['kernel_ms_median']:.2f}) | {1e3 * p['wall_s_min']:.2f} ({1e3 * p['wall_s_median']:.2f}) | "
                f"{r['build_peak_gb']:.2f} | {p['peak_gb']:.2f}" if p else f"{r.get('pairs_error')} | - | {r['build_peak_gb']:.2f} | -")
        cnt = f"{r['count']['kernel_ms_min']:.2f} ({r['count']['kernel_ms_median']:.2f})" if 'count' in r else '-'
        lines.append(f"{head} {r['build_s']:.3f} | {r['struct_gb']:.2f} | {r['batch']} | {r['pairs_per_query']:.1f} | "
                     f"{r['probes_per_query']:.0f} | {r['tested_per_query']:.0f} | {cnt} | {full} |")
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=Path, default=REPO / 'configs/boreas/main.toml')
    ap.add_argument('--parts', nargs='*', default=['real', 'radius', 'scale'])
    ap.add_argument('--split', default='validation')
    ap.add_argument('--sets', nargs='*', default=['A', 'B', 'B2', 'C', 'D', 'E'])
    ap.add_argument('--specs', nargs='*', help='structures (default: per part, see REAL_SPECS, RADIUS_SPECS, SCALE_SPECS)')
    ap.add_argument('--reps', type=int, default=5)
    ap.add_argument('--radii', type=float, nargs='*', default=[0.4, 0.8, 1.6])
    ap.add_argument('--sizes', type=float, nargs='*', default=[2, 10, 50, 200], help='map sizes, millions')
    ap.add_argument('--batches', type=int, nargs='*', default=[4000, 64000, 1000000])
    ap.add_argument('--offset', type=float, default=3.0, help='copies of the map: offsets up to this, metres per number')
    ap.add_argument('--mem-limit', type=float, default=16.0, help='GB of GPU memory for the scaling part')
    ap.add_argument('--spare-gb', type=float, default=2.0, help='scaling: GPU memory left free for other jobs')
    ap.add_argument('--wait-minutes', type=float, default=90, help='scaling: wait at most this long for free memory')
    ap.add_argument('--out', type=Path, default=OUT)
    ap.add_argument('--tag', default='', help='suffix of the result files')
    ap.add_argument('--render', type=Path, nargs='*', help='only rewrite the .md tables of these result .json files')
    a = ap.parse_args()
    if a.render:
        for f in a.render:
            res = json.loads(f.read_text())
            md = (table_scale(res) if 'offset_m' in res else table_interleaved(res) if 'every' in res else
                  '\n\n'.join(table_real(v) for v in res['radii'].values()) if 'radii' in res else table_real(res))
            f.with_suffix('.md').write_text(md + '\n')
        return
    a.out.mkdir(parents=True, exist_ok=True)
    method, cfg = load_method(a.config)
    for part in a.parts:
        if part == 'real':
            res = part_real(a, method, cfg)
            md = table_real(res)
        elif part == 'radius':
            res = {'radii': {}}
            for r in a.radii:
                specs = a.specs or RADIUS_SPECS
                if r > 1.0:
                    specs = [s for s in specs if s != 'torch']         # its candidate expansion needs > 30 GB here
                res['radii'][r] = part_real(a, method, cfg, radius=r, specs=specs, tag=f'radius {r}',
                                            check_every=10 if r > 1.0 else 1, stages=False)
            md = '\n\n'.join(table_real(v) for v in res['radii'].values())
        elif part == 'scale':
            res = part_scale(a, method, cfg)
            md = table_scale(res)
        elif part == 'interleaved':
            res = part_interleaved(a, method, cfg)
            md = table_interleaved(res)
        else:
            raise SystemExit(f'unknown part {part}')
        name = part + (f'_{a.tag}' if a.tag else '')
        (a.out / f'{name}.json').write_text(json.dumps(res, indent=1))
        (a.out / f'{name}.md').write_text(md + '\n')
        print(md, flush=True)


if __name__ == '__main__':
    main()
