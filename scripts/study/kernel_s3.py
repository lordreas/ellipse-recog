"""S3 analysis of docs/scale_plan.md (hierarchical vote table; offline, on the vote keys of the S2 pipeline, no build).

Per query (freeway sets FA, FB, FC, evenly spaced; the S2 kernels without cap by default): the candidate poses
(4-DoF fits of the 8-byte candidates, those that pass the residual gate), their fine bins (3 m, 3 m, 3 m,
10 deg, two grids shifted by half a bin, as the frozen votes) and coarse cells of C m in x, y and 20 deg in
heading. The coarse grid of each fine grid is shifted with it, so every fine bin lies in exactly one coarse
cell of its grid and a fine bin cannot have more distinct-pair votes than its coarse cell.

- Exact refinement rule (per grid): refine coarse cells from the largest count down; stop when the K-th largest
  fine count found is at least the count of the next coarse cell. K = 32 (the 4 x 8 bins per grid that the
  group choice reads; then the chosen groups are those of the flat table) and K = 8. Reported: the share of the
  candidates (passing the gate) inside the refined coarse cells.
- Fixed "top K cells" rule: the rank of the coarse cell that holds the correct group (a chosen group within 2 m
  and 5 deg of the true pose; the evaluator reads the truth here, the method never does). The group is lost under
  the rule if its cell's rank is above K.

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/tools/gpu_lock.sh exclusive env -u PYTHONPATH uv run \
        python scripts/study/kernel_s3.py --per-set 200
Output: data/work/demos/scale/kernels/s3_queries.csv, s3_summary.csv
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

torch = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

OX, OZ = 1 << 21, 1 << 11
NANG = 36


def decode(key: int):
    g = key >> 62
    k = key & ~(1 << 62)
    return g, ((k >> 40) & ((1 << 22) - 1)) - OX, ((k >> 18) & ((1 << 22) - 1)) - OX, k & 63


def distinct_counts(key, pair):
    """Distinct pairs per key (torch, GPU): (unique keys, counts)."""
    import torch
    u = torch.unique(torch.stack([key, pair], 1), dim=0)
    return torch.unique_consecutive(u[:, 0], return_counts=True)


def coarse_of(fine, f: int):
    """Coarse key of fine keys (cells of f fine bins in x, y; 2 headings; z ignored)."""
    kx = ((fine >> 40) & ((1 << 22) - 1)) - OX
    ky = ((fine >> 18) & ((1 << 22) - 1)) - OX
    ka = fine & 63
    return ((torch_floordiv(kx, f) + OX) << 40) | ((torch_floordiv(ky, f) + OX) << 18) | (ka // 2)


def torch_floordiv(a, f: int):
    import torch
    return torch.div(a, f, rounding_mode='floor')


def exact_share(fine, pair, f: int, K: int):
    """Exact rule on one grid (torch tensors per candidate). Returns (share of candidates in the refined coarse
    cells, refined cells, all coarse cells, coarse keys and counts)."""
    import torch
    n = len(pair)
    coarse = coarse_of(fine, f)
    ufk, fcount = distinct_counts(fine, pair)
    uck, ccount = distinct_counts(coarse, pair)
    order = torch.argsort(ccount, descending=True, stable=True)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(len(order), device=order.device)
    # coarse rank of every fine bin
    fr = rank[torch.searchsorted(uck, coarse_of(ufk, f))]
    cs = ccount[order]
    C = len(cs)

    def ok(j):                       # after refining the first j + 1 coarse cells, may we stop?
        sel = fcount[fr <= j]
        if len(sel) < K:
            return j + 1 >= C
        kth = torch.topk(sel, K).values[-1]
        nxt = cs[j + 1] if j + 1 < C else torch.zeros((), dtype=cs.dtype, device=cs.device)
        return bool(kth >= nxt)

    lo, hi = 0, C - 1                # smallest j with ok(j) (monotone)
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid + 1
    refined = order[:lo + 1]
    inside = torch.isin(coarse, uck[refined]).sum().item()
    return inside / max(n, 1), lo + 1, C, uck, ccount


def main():
    global torch
    import torch
    from ellipse_recog.api import make_method
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.eval.runner import RunConfig, SequenceCache, map_workdir, select_queries
    from ellipse_recog.gpu.kernels_scale import tri_fit_c
    from ellipse_recog.landmarks.base import Landmarks
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/boreas/freeway_gpu.toml')
    ap.add_argument('--split', default='all')
    ap.add_argument('--out-tag', default='')
    ap.add_argument('--method', default='ours_gpu_tri_s2_nocap')
    ap.add_argument('--sets', nargs='*', default=['FA', 'FB', 'FC'])
    ap.add_argument('--per-set', type=int, default=200)
    ap.add_argument('--cells', type=float, nargs='*', default=[6.0, 12.0, 24.0])
    ap.add_argument('--tops', type=int, nargs='*', default=[1, 2, 4, 8, 16, 32, 64])
    a = ap.parse_args()
    run = RunConfig.load(ROOT / a.config)
    params = dict(run.methods[a.method])
    m = make_method(params.pop('method'), params)
    m.name = a.method
    m.load_map(map_workdir(m, run.map_split, work_root()))
    be = m.backend
    run.sets, run.split, run.limit = a.sets, a.split, a.per_set
    queries = select_queries(run)
    seqs = SequenceCache(None)
    out = work_root() / 'demos' / 'scale' / 'kernels'
    rows = []
    t0 = time.time()
    for qi, r in enumerate(queries.itertuples()):
        x = Landmarks.load(m.extract.path(r.uid)).xyz.astype(np.float64)       # the object cache of the runs
        res = be.run_compact(x, keep=True)
        row = dict(uid=r.uid, set=r.set, near_map_m=r.near_map_m, objects=len(x),
                   candidates=int(res.get('candidates', 0)), fits=int(res.get('fits', 0)))
        T = seqs(r.sequence).gt_T_map_lidar(int(r.lidar_stamp))                 # truth: evaluator only
        if '_t' in res and res.get('groups'):
            tt = res['_t']
            cand = tt['cand']
            tq, ok = tri_fit_c(cand, tt['pool'], tt['x'], be.grid.tup, be.xm, float(be.cfg.fit_radius))
            keep = ok >= 0
            tq, cand = tq[keep], cand[keep]
            pair = ((cand >> 32) // 6) * be.T + (cand & 0xffffffff)
            # correct group: a chosen group within 2 m and 5 deg of the truth (decision order of the groups)
            order = np.lexsort((-res['votes'], -res['count']))
            yaw_t = math.atan2(T[1, 0], T[0, 0])
            gkey = tt['gkey'].cpu().numpy()[:res['groups']]
            correct = None
            for gi in order:
                dy = abs((math.atan2(res['R'][gi][1, 0], res['R'][gi][0, 0]) - yaw_t + math.pi) % (2 * math.pi) - math.pi)
                if np.linalg.norm(res['t'][gi] - T[:3, 3]) <= 2.0 and math.degrees(dy) <= 5.0:
                    correct = int(gi)
                    break
            row.update(correct_group=-1 if correct is None else int(np.flatnonzero(order == correct)[0]))
            for g in (0, 1):
                sh = 0.5 * g
                kx = torch.floor(tq[:, 0] / 3.0 + sh).long()
                ky = torch.floor(tq[:, 1] / 3.0 + sh).long()
                kz = torch.floor(tq[:, 2] / 3.0 + sh).long()
                ka = torch.remainder(torch.floor(tq[:, 3] / math.radians(10.0) + sh).long(), NANG)
                fine = ((kx + OX) << 40) | ((ky + OX) << 18) | ((kz + OZ) << 6) | ka
                for C in a.cells:
                    f = int(round(C / 3.0))
                    for K in (32, 8):
                        share, nref, ncell, uck, ccount = exact_share(fine, pair, f, K)
                        row[f'g{g}_C{int(C)}_K{K}_share'] = share
                        row[f'g{g}_C{int(C)}_K{K}_cells'] = nref
                    row[f'g{g}_C{int(C)}_cells'] = ncell
                    if correct is not None:
                        gg, gx, gy, ga = decode(int(gkey[correct]))
                        if gg == g:
                            mine = ((gx // f + OX) << 40) | ((gy // f + OX) << 18) | (ga // 2)
                            j = int(torch.searchsorted(uck, torch.tensor(mine, device=uck.device)))
                            own = int(ccount[j]) if j < len(uck) and int(uck[j]) == mine else 0
                            row[f'C{int(C)}_rank'] = int((ccount > own).sum()) + 1
                            row[f'C{int(C)}_rank_ties'] = int((ccount >= own).sum())
        rows.append(row)
        if qi % 50 == 0:
            print(f'{qi}/{len(queries)} {time.time() - t0:.0f} s', flush=True)
            pd.DataFrame(rows).to_csv(out / f's3{a.out_tag}_queries.csv', index=False)
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv(out / f's3{a.out_tag}_queries.csv', index=False)
    summ = []
    for st, d in df.groupby('set'):
        for C in a.cells:
            c = int(C)
            r = dict(set=st, queries=len(d), cell_m=c, cand_med=d['fits'].median())
            for K in (32, 8):
                sh = d[[f'g0_C{c}_K{K}_share', f'g1_C{c}_K{K}_share']].max(1)
                r.update({f'K{K}_share_med': sh.median(), f'K{K}_share_p90': sh.quantile(0.9),
                          f'K{K}_reduction_med': (1 / sh.clip(lower=1e-9)).median()})
            if f'C{c}_rank' in d:
                rk = d[f'C{c}_rank'].dropna()
                r['with_correct_group'] = int(len(rk))
                for K in a.tops:
                    r[f'lost_top{K}'] = int((rk > K).sum())
            summ.append(r)
    s = pd.DataFrame(summ)
    s.to_csv(out / f's3{a.out_tag}_summary.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 40, 'display.float_format', '{:.3f}'.format):
        print(s.to_string(index=False))


if __name__ == '__main__':
    main()
