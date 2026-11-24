"""Hash levels on LiDAR (brief "levels"): lookup time and candidates of level 2 for variants of the level-2 rule and of
the lookup (Glen Shields validation pack, the map of the reference; every n-th query; times under load).

    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python \
        scripts/limits/lv_lookup_bench.py --every 10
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

VARIANTS = {
    'c3-base': dict(rule='compact3'),
    'c3-f32': dict(rule='compact3', lookup='inplace:fmt=f32'),
    'c3-sub': dict(rule='compact3', lookup='inplace:sub=1,fmt=f32'),
    'c3-d3': dict(rule='compact3', min_dist=3.0),
    'c3-d3-sub': dict(rule='compact3', min_dist=3.0, lookup='inplace:sub=1,fmt=f32'),
    'c3-s10': dict(rule='compact3', min_span=10.0),
    'c1-base': dict(rule='compact1'),
    'c2-base': dict(rule='compact2'),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--every', type=int, default=10)
    ap.add_argument('--variants', nargs='+', default=list(VARIANTS))
    ap.add_argument('--out', default='lv-lookup-bench')
    a = ap.parse_args()
    import torch
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.core import levels as LV
    from ellipse_recog.core.engine import limit_gpu_memory
    from ellipse_recog.core.types import EngineConfig
    from ellipse_recog.cross import data as D
    from ellipse_recog.gpu import kernels as K
    from ellipse_recog.landmarks.map import LandmarkMap
    from ellipse_recog.methods.ours_engine import boreas_views
    limit_gpu_memory(5)
    lm = LandmarkMap.load(D.MAPS['gs'] / 'landmarks.npz')
    xm = np.asarray(lm.xyz, np.float64)
    views = boreas_views(lm)
    cfg = EngineConfig(take=8, vote_dof='gravity', decision='nfa',
                       extra=dict(tuple='triple_gravity', regroup=1.5, max_candidates=4000000, nfa_local=True))
    objects = K.count_grid(xm, cfg.count_radius, torch.as_tensor(xm, device='cuda'), True, None)
    P = D.Pack.load('gs-val')
    idx = list(range(0, len(P), a.every))
    rows = []
    for name in a.variants:
        t0 = time.perf_counter()
        lb = LV.LevelBackend(xm, cfg, VARIANTS[name], views=views)
        build = time.perf_counter() - t0
        lb.run(np.asarray(P.landmarks(idx[0]), np.float64), objects)        # warm-up
        lk, tot, cand, filt = [], [], [], []
        for i in idx:
            x = np.asarray(P.landmarks(i), np.float64)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            r = lb.run(x, objects)
            torch.cuda.synchronize()
            tot.append(time.perf_counter() - t1)
            lk.append(r['timing'].get('level2_lookup_s', np.nan))
            cand.append(r.get('candidates', 0))
            filt.append(r.get('level2_filtered', 0))
        row = dict(variant=name, **VARIANTS[name], objects=lb.n_objects, level2=lb.n_level2, build_s=round(build, 1),
                   queries=len(idx), lookup_ms=round(1e3 * float(np.median(lk)), 1),
                   total_ms=round(1e3 * float(np.median(tot)), 1), candidates=float(np.median(cand)),
                   after_tests=float(np.median(filt)), gpu_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20))
        print(json.dumps(row), flush=True)
        rows.append(row)
        del lb
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    out = work_root() / 'demos' / 'limits' / 'tables' / f'{a.out}.jsonl'
    out.write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    print(out)


if __name__ == '__main__':
    main()
