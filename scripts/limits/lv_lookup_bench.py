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
    'c3-k05': dict(rule='compact3', key_tol=0.5),
    'c3-k05-sub': dict(rule='compact3', key_tol=0.5, lookup='inplace:sub=1,fmt=f32'),
    'c3-d3': dict(rule='compact3', min_dist=3.0),
    'c3-d3-sub': dict(rule='compact3', min_dist=3.0, lookup='inplace:sub=1,fmt=f32'),
    'c3-s10': dict(rule='compact3', min_span=10.0),
    'c1-base': dict(rule='compact1'),
    'c3-c4096': dict(rule='compact3', cap=4096),
    'c3-asc': dict(rule='compact3', order='span_asc'),
    'c3-rand': dict(rule='compact3', order='random'),
    'c3-c4096-f32': dict(rule='compact3', cap=4096, lookup='inplace:fmt=f32'),
    'c3-c4096-k05-f32': dict(rule='compact3', cap=4096, key_tol=0.5, lookup='inplace:fmt=f32'),
    'p3-t16': dict(rule='compact3', form='pairs', take=16, min_dist=3.0),
    'p3-t16-k05': dict(rule='compact3', form='pairs', take=16, min_dist=3.0, key_tol=0.5),
    'pall-t16': dict(rule='all', form='pairs', take=16, min_dist=3.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--every', type=int, default=10)
    ap.add_argument('--variants', nargs='+', default=list(VARIANTS))
    ap.add_argument('--out', default='lv-lookup-bench')
    ap.add_argument('--level1', action='store_true', help='also the level-1 reference (ours_gpu_tri_comb map)')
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
    limit_gpu_memory(3.0)
    lm = LandmarkMap.load(D.MAPS['gs'] / 'landmarks.npz')
    xm = np.asarray(lm.xyz, np.float64)
    views = boreas_views(lm)
    cfg = EngineConfig(take=8, vote_dof='gravity', decision='nfa',
                       extra=dict(tuple='triple_gravity', regroup=1.5, max_candidates=4000000, nfa_local=True))
    objects = K.count_grid(xm, cfg.count_radius, torch.as_tensor(xm, device='cuda'), True, None)
    P = D.Pack.load('gs-val')
    idx = list(range(0, len(P), a.every))
    rows = []
    if a.level1:                                       # the level-1 reference: the same structural numbers
        from ellipse_recog.gpu.backend_tri import TripleBackend
        from ellipse_recog.gpu.lookup_inplace import parse_spec
        from ellipse_recog.methods.ours_gpu import engine_map
        xm1, tu, hs = engine_map(D.MAPS['gs'], cfg, dict(rule='cap_random', drop=0.2))
        be = TripleBackend(xm1, tu, hs, cfg, lookup=parse_spec('inplace:fmt=none'))
        be.run_compact(np.asarray(P.landmarks(idx[0]), np.float64))
        lk, tot, cand, scan, probes = [], [], [], [], []
        for i in idx:
            x = np.asarray(P.landmarks(i), np.float64)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            r = be.run_compact(x, timed=True)
            torch.cuda.synchronize()
            tot.append(time.perf_counter() - t1)
            lk.append(r['timing'].get('lookup_s', np.nan))
            cand.append(r['candidates'])
            probes.append(r['probes'])
            xg = be.upload(x)
            pool, ntup = be.pool(xg)
            h, good = be.descriptors(xg, pool, ntup)
            scan.append(LV.scanned(be.grid, h, good))
        row = dict(variant='level1', map_triples=len(tu), queries=len(idx), lookup_ms=round(1e3 * float(np.median(lk)), 1),
                   total_ms=round(1e3 * float(np.median(tot)), 1), candidates=float(np.median(cand)),
                   probes=float(np.median(probes)), scanned=float(np.median(scan)))
        print(json.dumps(row), flush=True)
        rows.append(row)
        del be
        torch.cuda.empty_cache()
    for name in a.variants:
        t0 = time.perf_counter()
        lb = LV.LevelBackend(xm, cfg, VARIANTS[name], views=views)
        build = time.perf_counter() - t0
        lb.run(np.asarray(P.landmarks(idx[0]), np.float64), objects)        # warm-up
        lk, tot, cand, filt, scan, probes, lkk, tst = [], [], [], [], [], [], [], []
        t_any = t_top = 0
        for i in idx:
            x = np.asarray(P.landmarks(i), np.float64)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            r = lb.run(x, objects)
            torch.cuda.synchronize()
            tot.append(time.perf_counter() - t1)
            lk.append(r['timing'].get('level2_lookup_s', np.nan))
            lkk.append(r['timing'].get('level2_lookup_kernel_s', np.nan))
            tst.append(r['timing'].get('level2_tests_s', np.nan))
            cand.append(r.get('candidates', 0))
            filt.append(r.get('level2_filtered', 0))
            probes.append(int(r.get('probes', 0)))
            if r.get('groups'):                        # ORACLE: a group within 2 m and 5 deg of the truth
                T = P.T_gt[i]
                te = np.linalg.norm(r['t'][:, :2] - T[:2, 3], axis=1)
                dyaw = np.arctan2(r['R'][:, 1, 0], r['R'][:, 0, 0]) - np.arctan2(T[1, 0], T[0, 0])
                re = np.degrees(np.abs((dyaw + np.pi) % (2 * np.pi) - np.pi))
                ok = (te <= 2.0) & (re <= 5.0)
                t_any += bool(ok.any())
                t_top += bool(ok[int(np.lexsort((-np.asarray(r['votes']), -r['count']))[0])])
            if not lb.grid._g.sub and getattr(lb.grid, 'last', None) is not None:     # after the timed run
                scan.append(LV.scanned(lb.grid._g, *lb.grid.last))
        row = dict(variant=name, **VARIANTS[name], objects=lb.n_objects, level2=lb.n_level2, build_s=round(build, 1),
                   queries=len(idx), lookup_ms=round(1e3 * float(np.median(lk)), 1),
                   lookup_kernel_ms=round(1e3 * float(np.median(lkk)), 2), tests_ms=round(1e3 * float(np.median(tst)), 2),
                   total_ms=round(1e3 * float(np.median(tot)), 1), candidates=float(np.median(cand)),
                   after_tests=float(np.median(filt)), probes=float(np.median(probes)),
                   scanned=float(np.median(scan)) if scan else None, oracle_true_group=t_any, oracle_true_top=t_top,
                   gpu_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20))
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
