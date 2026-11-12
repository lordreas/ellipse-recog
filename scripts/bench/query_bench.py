"""Time of the complete query on the GPU, per stage and per outcome, for several methods in one process.

For every query of the split, every method runs the same chain, timed on the wall clock:

1. extraction of the query objects on the GPU from the points on the host (``landmarks/objects_gpu.py``,
   the same objects as the cached processor extractor);
2. back-end: for ``ours_gpu`` the kernels of ``gpu/backend.py`` (stage times are GPU times between CUDA
   events, so the stages are not slowed by extra synchronisations); with ``gpu.tuple = 'triple_gravity'``
   (``ours_gpu_tri_live``) the triple kernels of ``gpu/backend_tri.py``; for the torch reference ``ours_vote``
   its query tuples on the processor and ``VoteFirst.run`` (stage times from a second, synchronised run); for
   the PyTorch engine (``ours_engine_tri``, configs/boreas/engine.toml) ``Engine.localize`` (stage times from a
   second run with ``extra.timed``);
3. decision: ``ours_vote.decide`` (vote) or the acceptance test of ``ours`` on the processor (top_count);
4. total = from the points on the host to the pose (1 + 2 + 3).

Methods run one after another on each query (same conditions for all). Outcomes use ground truth
(scoring only): found (answer within 15 m), in map without answer, wrong answer, not in map. GPU
memory: tensors of the method after building, and the largest memory a query of the method allocates
beyond what is resident (torch allocator; the kernels allocate through torch).

Usage (the lead session runs it on the idle machine):
  env -u PYTHONPATH uv run python scripts/bench/query_bench.py --split validation --sets A B B2 C D E \\
      --out data/work/bench/query_validation.jsonl
Quads and triples in custom kernels, same conditions (the timing of 2026-11-12, agent kernels):
  scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/bench/query_bench.py \\
      --methods ours_gpu_vote_live ours_gpu_tri_live --out data/work/bench/query_tri_validation.jsonl
"""
from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ellipse_recog.api import make_method
from ellipse_recog.boreas.paths import work_root
from ellipse_recog.eval import metrics as M
from ellipse_recog.eval.runner import RunConfig, SequenceCache, map_workdir, select_queries
from ellipse_recog.landmarks.base import make_extractor

REPO = Path(__file__).resolve().parents[2]
CONFIGS = [REPO / 'configs/boreas/gpu.toml', REPO / 'configs/boreas/vote.toml', REPO / 'configs/boreas/engine.toml']
DEFAULT_METHODS = ['ours_gpu_vote', 'ours_gpu', 'ours_gpu_vote_dense', 'ours_vote', 'ours_vote_dense']


def load_info() -> str:
    try:
        gpu = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader'],
                             capture_output=True, text=True).stdout.strip()
    except OSError:
        gpu = '?'
    return f'GPU utilisation, memory: {gpu}; load average: {Path("/proc/loadavg").read_text().split()[:3]}'


def build(name: str):
    for path in CONFIGS:
        cfg = RunConfig.load(path)
        if name in cfg.methods:
            params = dict(cfg.methods[name])
            m = make_method(params.pop('method'), params)
            m.name = name
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            m.load_map(map_workdir(m, cfg.map_split, work_root()))
            torch.cuda.synchronize()
            m.static_bytes = torch.cuda.memory_allocated() - before
            return m
    raise KeyError(f'{name} is in none of {[str(c) for c in CONFIGS]}')


def backend(m, x: np.ndarray):
    """Back-end and decision of one method. Returns (R, t or None, stage times, back-end s, decision s, counters)."""
    t0 = time.perf_counter()
    if type(m).__name__ == 'OursEngine':
        from ellipse_recog.core.types import LandmarkSet
        res = m.engine.localize(LandmarkSet(x))
        t1 = time.perf_counter()
        m.engine.opt['timed'] = True                                              # synchronised stage times
        stages = dict(m.engine.localize(LandmarkSet(x)).timing)
        m.engine.opt['timed'] = False
        pose = (res.R, res.t) if res.accepted else None
        return pose, stages, t1 - t0, 0.0, res.stats.get('candidates', 0)
    if getattr(m, 'triple', False):
        from ellipse_recog.methods.ours_vote import decide
        res = m.backend.run(x)
        t1 = time.perf_counter()
        best, _ = decide(res, m.params['vote'])
        t2 = time.perf_counter()
        pose = None if best is None else (res['R'][best], res['t'][best])
        return pose, res.get('timing', {}), t1 - t0, t2 - t1, res['candidates']
    if type(m).__name__ == 'OursVote':
        from ellipse_recog.methods.ours_vote import decide
        pool = m.pool(x, None, m.desc, m.cfg, 'geometry')
        tp = time.perf_counter()
        res = m.engine.run(x, pool)
        t1 = time.perf_counter()
        best, _ = decide(res, m.params['vote'])
        t2 = time.perf_counter()
        stages = {'pool_s': tp - t0}                                              # query tuples on the processor
        stages.update(m.engine.run(x, pool, timed=True).get('timing', {}))       # synchronised stage times
        pose = None if best is None else (res['R'][best], res['t'][best])
        return pose, stages, t1 - t0, t2 - t1, res['candidates']
    if m.params['gpu']['decision'] == 'vote':
        from ellipse_recog.methods.ours_vote import decide
        res = m.backend.run_vote(x, m.params['vote'])
        t1 = time.perf_counter()
        best, _ = decide(res, m.params['vote'])
        t2 = time.perf_counter()
        pose = None if best is None else (res['R'][best], res['t'][best])
        return pose, res.get('timing', {}), t1 - t0, t2 - t1, res['candidates']
    from ellipse_recog.methods.ours import _RecordingVerifier
    g = m.params['gpu']
    batch = m.backend.run(x, top=g['top'])
    t1 = time.perf_counter()
    verifier = _RecordingVerifier(m.index, x, m.cfg, density=m.params['density'], p_hit=m.params['p_hit'],
                                  refit=m.params['refit'], polish=m.params['polish'])
    pred, _ = m.decide(batch, verifier, m.cfg, g['top'])
    t2 = time.perf_counter()
    pose = None if pred is None else (pred['rotation'], pred['translation'])
    return pose, batch.times, t1 - t0, t2 - t1, batch.n_pairs


def summarize(df: pd.DataFrame, methods: list[str], mem: dict):
    q = lambda v: f'{v.median():.2f} / {v.quantile(.99):.2f} / {v.max():.2f}'  # noqa: E731
    for name in methods:
        g = df[df.method == name]
        if g.empty:
            continue
        stage_cols = [c for c in g.columns if c.startswith('st_') and g[c].notna().any()]
        print(f'\n{name}: {len(g)} queries; GPU memory: structures {mem[name][0] / 2**20:.0f} MiB, '
              f'largest working memory of a query (extraction included) {mem[name][1] / 2**20:.0f} MiB')
        print('ms, median / 99th percentile / maximum')
        cols = ['extract_s', *stage_cols, 'backend_s', 'decision_s', 'total_s']
        print('| outcome | n | ' + ' | '.join(c.removeprefix('st_').removesuffix('_s') for c in cols) + ' |')
        print('|---|---:|' + '---:|' * len(cols))
        for label, sel in (('found', g.outcome == 'found'), ('in map, no answer', g.outcome == 'none'),
                           ('in map, wrong answer', g.outcome == 'wrong'), ('not in map', g.outcome == 'not in map'),
                           ('all', g.outcome.notna())):
            h = g[sel]
            if h.empty:
                continue
            print(f'| {label} | {len(h)} | ' + ' | '.join(q(1000 * h[c].astype(float)) if h[c].notna().any() else '–'
                                                         for c in cols) + ' |')
        cps = (g.candidates / g.backend_s).median()
        print(f'candidates per query: median {g.candidates.median():.0f}, maximum {g.candidates.max():.0f}; '
              f'candidates per second of back-end (median over queries): {cps:,.0f}')
        a = g[g.label.isin(M.IN_MAP)]
        e = g[~g.label.isin(M.IN_MAP)]
        print(f'found {int((a.outcome == "found").sum())} of {len(a)} in-map queries, wrong {int((g.outcome == "wrong").sum())}, '
              f'not-in-map answered {int(e.answered.sum())} of {len(e)}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='validation')
    ap.add_argument('--sets', nargs='*', default=['A', 'B', 'B2', 'C', 'D', 'E'])
    ap.add_argument('--methods', nargs='*', default=DEFAULT_METHODS)
    ap.add_argument('--limit', type=int, default=0, help='queries per set, evenly spaced (0 = all)')
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    if a.split != 'validation':
        print('note: outcomes use ground truth; diagnosis belongs to the validation split')
    run = RunConfig.load(CONFIGS[0])
    run.sets, run.split, run.limit = a.sets, a.split, a.limit
    queries = select_queries(run)
    seqs = SequenceCache(None)
    methods = [build(n) for n in a.methods]
    first = methods[0]
    extractor = make_extractor('objects_gpu', **first.params['landmark_params'])
    mem = {m.name: [m.static_bytes, 0] for m in methods}
    print(f'{len(queries)} queries; methods {a.methods}')
    print('start:', load_info(), flush=True)
    rows = []
    todo = list(queries.itertuples())
    for k, r in enumerate([todo[0]] + todo):                        # first query twice: warm-up
        rec = seqs(r.sequence).record(int(r.lidar_stamp), with_image=False)
        for m in methods:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            resident = torch.cuda.memory_allocated()
            t0 = time.perf_counter()
            lm = extractor.extract(rec.frame)
            t1 = time.perf_counter()
            row = {'uid': rec.frame.uid, 'set': r.set, 'label': r.label, 'method': m.name, 'objects': len(lm),
                   'extract_s': t1 - t0}
            skip = type(m).__name__ == 'OursEngine' or getattr(m, 'triple', False)     # own minimum inside
            if not skip and len(lm) < m.desc.points + m.cfg.min_extra:
                pose, stages, be, dec, cand = None, {}, 0.0, 0.0, 0
            else:
                pose, stages, be, dec, cand = backend(m, lm.xyz.astype(np.float64))
            row.update({f'st_{s}': v for s, v in stages.items()})
            # total: extraction, back-end and decision, measured back to back (the reference's synchronised
            # second run for its stage times is not included)
            row.update(backend_s=be, decision_s=dec, total_s=row['extract_s'] + be + dec, candidates=cand,
                       answered=pose is not None)
            mem[m.name][1] = max(mem[m.name][1], torch.cuda.max_memory_allocated() - resident)
            if r.label not in M.IN_MAP:
                row['outcome'] = 'not in map'
            elif pose is None:
                row['outcome'] = 'none'
            else:
                te = float(np.linalg.norm(pose[1] - rec.T_map_lidar[:3, 3]))
                row.update(te=te, outcome='found' if te <= 15.0 else 'wrong')
            if k:
                rows.append(row)
        if k % 50 == 0:
            print(f'{time.strftime("%H:%M:%S")} query {k}/{len(todo)}', flush=True)
    df = pd.DataFrame(rows)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_json(a.out, orient='records', lines=True)
    print('end:', load_info())
    summarize(df, a.methods, mem)


if __name__ == '__main__':
    main()
