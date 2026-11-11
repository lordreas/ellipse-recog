"""Benchmark: evaluate every candidate of a query in one batch on the GPU.

The sequential search of ``ours`` verifies candidates one small batch at a time until one is accepted
or the time budget ends. Here every query tuple is looked up, every candidate gets its 4-point pose
and its match count against the map objects, and the unchanged acceptance test of ``ours`` then runs
on the few candidates with the highest counts. All batch stages run on the GPU with PyTorch
operations (no custom kernels yet), so the times are an upper bound for hand-written kernels.

Stages measured: tuple orderings and descriptors, descriptor lookup (hash grid over the six
descriptor numbers; cells of twice the search radius, 64 cells per lookup), 4-point fits, match
counts (grid over the map objects), acceptance test (processor, unchanged code).
Object extraction is not part of this benchmark; landmarks come from the cache.

Reference: recorded rows of the sequential method (``--ref-method`` in ``--ref-runs``). Ground truth
is used only to score the output.

Usage:
  env -u PYTHONPATH uv run python scripts/bench/exhaustive_gpu.py --split validation --sets A B B2 C D E
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ellipse_recog.api import make_method
from ellipse_recog.boreas.paths import work_root
from ellipse_recog.eval import metrics as M
from ellipse_recog.eval.runner import RunConfig, load_results, map_workdir
from ellipse_recog.landmarks.base import Landmarks
from ellipse_recog.methods.ours import _map_rule_pool, _RecordingVerifier
from ellipse_recog.tuplehash.budget import ComputeBudget

from ellipse_recog.gpu.torch_ops import DEV, ORD, HashGrid, ObjectGrid, kabsch, sync, variants, vote_bins

REPO = Path(__file__).resolve().parents[2]


# ---- pose votes (diagnosis) ----------------------------------------------------------------------
def vote_diagnosis(R, t, gt, cell=3.0, yaw_step=math.radians(10), top=20):
    """Ground truth is used here: rank of the first pose bin that lies at the true pose, and bin sizes."""
    yaw = torch.atan2(R[:, 1, 0], R[:, 0, 0])
    gt_t = torch.as_tensor(gt[:3, 3], device=DEV)
    gt_yaw = math.atan2(gt[1, 0], gt[0, 0])
    te = (t - gt_t).norm(dim=1)
    dyaw = torch.remainder(yaw - gt_yaw + math.pi, 2 * math.pi) - math.pi
    correct = (te <= 2.0) & (dyaw.abs() <= math.radians(5))
    out = {'n_correct': int(correct.sum())}
    best = None
    for shift in (0.0, 0.5):                                           # two grids offset by half a cell
        inv, cnt = vote_bins(t, yaw, cell, yaw_step, shift)
        share = torch.zeros(len(cnt), dtype=torch.float64, device=DEV).index_add_(0, inv, correct.double()) / cnt
        good = share > 0.5                                             # bin made mostly of correct hypotheses
        order = torch.argsort(cnt, descending=True)[:top]
        hit = torch.nonzero(good[order])
        res = dict(vote_rank=int(hit[0]) + 1 if len(hit) else 0,
                   vote_correct=int(cnt[good].max()) if good.any() else 0,
                   vote_wrong=int(cnt[~good].max()) if (~good).any() else 0)
        if best is None or res['vote_correct'] - res['vote_wrong'] > best['vote_correct'] - best['vote_wrong']:
            best = res
    out.update(best)
    return out


# ---- benchmark -----------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=Path, default=REPO / 'configs/boreas/main.toml')
    ap.add_argument('--method', default='ours')
    ap.add_argument('--ref-runs', type=Path, nargs='*')
    ap.add_argument('--ref-method', default='ours_refit_p06_polish')
    ap.add_argument('--sets', nargs='*', default=['A', 'B', 'B2', 'C', 'D', 'E'])
    ap.add_argument('--split', default='validation')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--cap', type=int, help='query tuples kept (default: the method value)')
    ap.add_argument('--top', type=int, default=8, help='candidates given to the acceptance test')
    ap.add_argument('--solver', default='horn', choices=['horn', 'svd'])
    ap.add_argument('--diagnose', action='store_true',
                    help='with ground truth: correct candidates and pose-vote statistics (validation split only)')
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    if a.diagnose and a.split != 'validation':
        raise SystemExit('--diagnose reads ground truth; it is allowed on the validation split only')
    runs = a.ref_runs or [work_root() / 'runs' / f'imp17-ours_refit_p06_polish-{s}' for s in ('ab', 'c', 'de')]
    ref = pd.concat([load_results(r) for r in runs]).drop_duplicates(['method', 'uid'], keep='last')
    ref = ref[(ref.method == a.ref_method) & ref.set.isin(a.sets)]
    if a.split != 'all':
        ref = ref[ref.split == a.split]
    if a.limit:
        ref = pd.concat([g.iloc[np.linspace(0, len(g) - 1, min(a.limit, len(g))).astype(int)] for _, g in ref.groupby('set')])

    cfg = RunConfig.load(a.config)
    params = dict(cfg.methods[a.method])
    method = make_method(params.pop('method', a.method), params)
    method.load_map(map_workdir(method, cfg.map_split, work_root()))
    P, sc, index = method.params, method.cfg, method.index
    t0 = sync()
    grid = HashGrid(index.hashes, sc.hash_radius)
    objects = ObjectGrid(index.xy, sc.verification_radius)
    tuples = torch.as_tensor(index.tuples, device=DEV)
    xy = torch.as_tensor(index.xy, device=DEV)
    print(f'map: {len(index.xy)} objects, {len(index.tuples)} tuples, {len(grid.ukeys)} occupied descriptor cells, '
          f'object grid {objects.nx} x {objects.ny}; GPU structures built in {sync() - t0:.2f} s', flush=True)
    pool_factory = _map_rule_pool(a.cap or P['query_cap'], P['tuple_take'])

    rows = []
    todo = list(ref.itertuples())
    for k, r in enumerate([todo[0]] + todo):                              # first query twice: warm-up
        path = method.extract.path(r.uid)
        if not path.exists():
            continue
        lm = Landmarks.load(path)
        x = lm.xyz.astype(np.float64)
        row = {'uid': r.uid, 'set': r.set, 'label': r.label, 'objects': len(x), 'ref_ok': r.status == 'ok',
               'ref_te': r.te, 'ref_backend_s': r.backend_s}
        if len(x) < 4 + sc.min_extra:
            rows.append(row)
            continue
        f = method._features(lm.features, len(lm))
        t = [time.perf_counter()]
        pool = pool_factory(x, f, method.desc, sc, 'geometry')
        t.append(time.perf_counter())
        xq = torch.as_tensor(x, device=DEV)
        pl = torch.as_tensor(pool, device=DEV)
        h, ti, oi = variants(xq[pl], sc.noise)
        t.append(sync())
        qrow, mrow = grid.query(h.float())
        t.append(sync())
        qv = pl[ti[qrow]].gather(1, ORD[oi[qrow]])
        mv = tuples[mrow]
        R, shift, rms = kabsch(xq[qv], xy[mv], a.solver)
        keep = rms <= sc.fit_radius
        R, shift, qv, mv = R[keep], shift[keep], qv[keep], mv[keep]
        t.append(sync())
        counts = objects.counts(R, shift, xq, qv, mv)
        t.append(sync())
        trials = len(x) - 4
        gate = max(sc.min_extra, math.ceil(sc.min_fraction * trials))
        order = torch.argsort(counts, descending=True, stable=True)[:a.top]
        order = order[counts[order] >= gate].cpu().numpy()
        Rn, tn, qn, mn = (v.cpu().numpy() for v in (R, shift, qv, mv))
        verifier = _RecordingVerifier(index, x, sc, density=P['density'], p_hit=P['p_hit'], refit=P['refit'],
                                      polish=P['polish'])
        pred, tried = None, 0
        for i in order:
            tried += 1
            pred = verifier.check(Rn[i:i + 1], tn[i:i + 1], qn[i:i + 1], mn[i:i + 1], ComputeBudget(None))
            if pred is not None:
                break
        t.append(time.perf_counter())
        d = np.diff(t)
        row.update(tuples=len(pool), probes=len(h), candidates=int(len(qrow)), fits=int(len(R)),
                   max_count=int(counts.max()) if len(counts) else 0, gate=gate, tried=tried,
                   pool_s=d[0], hash_s=d[1], lookup_s=d[2], fit_s=d[3], count_s=d[4], accept_s=d[5],
                   total_s=t[-1] - t[0], ok=pred is not None)
        if len(R):
            tv = sync()
            yaw = torch.atan2(R[:, 1, 0], R[:, 0, 0])
            inv, cnt = vote_bins(shift, yaw, 3.0, math.radians(10), 0.0)
            top2 = torch.topk(cnt, min(2, len(cnt))).values
            row.update(vote_top=int(top2[0]), vote_second=int(top2[-1]), vote_s=sync() - tv)
        if a.diagnose and r.label in M.IN_MAP and len(R):
            row.update(vote_diagnosis(R, shift, np.asarray(r.gt).reshape(4, 4)))
        if pred is not None:
            gt = np.asarray(r.gt).reshape(4, 4)
            row['te'] = float(np.linalg.norm(pred['translation'] - gt[:3, 3]))
            row['inliers'] = pred['inliers']
        if k:
            rows.append(row)
        if k % 100 == 0:
            print(f'{time.strftime("%H:%M:%S")} query {k}/{len(todo)}', flush=True)

    df = pd.DataFrame(rows)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_json(a.out, orient='records', lines=True)
    df['place'] = df.ok.fillna(False) & (df.te <= 15)
    df['ref_place'] = df.ref_ok & (df.ref_te <= 15)
    df['wrong'] = df.ok.fillna(False) & ~(df.te <= 15)
    print('\nplace level (%), exhaustive on the GPU against the recorded sequential search; wrong = answers farther than 15 m')
    print('| set | n | sequential | exhaustive | found by both | only sequential | only exhaustive | wrong (exhaustive) |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for s, g in df.groupby('set', sort=True):
        print(f'| {s} | {len(g)} | {100 * g.ref_place.mean():.0f} | {100 * g.place.mean():.0f} | {(g.place & g.ref_place).sum()} | '
              f'{(~g.place & g.ref_place).sum()} | {(g.place & ~g.ref_place).sum()} | {g.wrong.sum()} |')
    stages = ['pool_s', 'hash_s', 'lookup_s', 'fit_s', 'count_s', 'accept_s', 'total_s', 'ref_backend_s']
    print('\ntime per query in ms (median / 90th / 99th percentile / maximum) and counts')
    for name, g in (('answer found', df[df.ok == True]), ('no answer, in map', df[(df.ok == False) & df.label.isin(M.IN_MAP)]),
                    ('no answer, not in map', df[(df.ok == False) & ~df.label.isin(M.IN_MAP)])):
        if g.empty:
            continue
        print(f'\n{name} (n = {len(g)})')
        for c in stages:
            v = 1000 * g[c].astype(float)
            print(f'  {c:14s} {v.median():8.2f} {v.quantile(.9):8.2f} {v.quantile(.99):8.2f} {v.max():8.2f}')
        for c in ('tuples', 'probes', 'candidates', 'fits', 'max_count', 'tried'):
            v = g[c].astype(float)
            print(f'  {c:14s} {v.median():8.0f} {v.quantile(.9):8.0f} {v.quantile(.99):8.0f} {v.max():8.0f}')
    if a.diagnose:
        g = df[df.label.isin(M.IN_MAP) & df.n_correct.notna()]
        print('\npose votes, in-map validation queries (ground truth used): bins of 3 m and 10 deg')
        print('| set | n | has a correct candidate | first vote bin correct | correct bin in first 5 | found (exhaustive) | '
              'correct candidates, median | largest correct bin, median | largest wrong bin, median |')
        print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
        for s, q in g.groupby('set', sort=True):
            print(f'| {s} | {len(q)} | {100 * (q.n_correct > 0).mean():.0f} | {100 * (q.vote_rank == 1).mean():.0f} | '
                  f'{100 * ((q.vote_rank >= 1) & (q.vote_rank <= 5)).mean():.0f} | {100 * q.place.mean():.0f} | '
                  f'{q.n_correct.median():.0f} | {q.vote_correct.median():.0f} | {q.vote_wrong.median():.0f} |')
        e = df[~df.label.isin(M.IN_MAP) & df.vote_top.notna()]
        print(f'\nlargest vote bin (one grid): in-map queries whose first bin is correct, median {g[g.vote_rank == 1].vote_top.median():.0f}; '
              f'not-in-map queries (n = {len(e)}), median {e.vote_top.median():.0f}, 90th percentile {e.vote_top.quantile(.9):.0f}, '
              f'maximum {e.vote_top.max():.0f}; vote time median {1000 * df.vote_s.median():.2f} ms')
        print('| accept if the largest bin has at least | in-map: accepted and correct | in-map: accepted and wrong | not-in-map accepted |')
        print('|---:|---:|---:|---:|')
        for thr in (8, 10, 12, 15, 20, 25, 30):
            acc = g.vote_top >= thr
            print(f'| {thr} | {100 * (acc & (g.vote_rank == 1)).mean():.0f}% | {int((acc & (g.vote_rank != 1)).sum())} of {len(g)} | '
                  f'{int((e.vote_top >= thr).sum())} of {len(e)} |')
        miss = g[~g.place]
        print(f'\nqueries without an answer: {len(miss)}; with a correct candidate {int((miss.n_correct > 0).sum())}; '
              f'first vote bin correct {int((miss.vote_rank == 1).sum())}; correct bin in first 5 '
              f'{int(((miss.vote_rank >= 1) & (miss.vote_rank <= 5)).sum())}; '
              f'median correct candidates {miss.n_correct.median():.0f}')


if __name__ == '__main__':
    main()
