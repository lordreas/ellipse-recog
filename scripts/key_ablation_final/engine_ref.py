"""Reference rows of the engine of `devel` (CUDA kernels of the final design) on the queries of the key ablation
(docs/key_ablation_final.md section 3). The key-3 rows of the ablation path must equal these rows.

  engine_ref.py run  --qset Q --steps own,100,x100     queries; one row per query (pose, counts, s, g, o, top groups)
  engine_ref.py null --qset Q                          map-only step of the own map (map_null.run_views, with obj)

Engine: the final design (docs/map_null.md section 13): method U with the finer index (lookup inplace:fmt=f32,sub=1,
256 entries read per sub-cell, member room 65,536); the variant "member=65536+ccap=256" of scale_lookup/bench.py
(the stored "_subf" rows). r03: method ours_uf of lc.py (the same options in its config).
Outputs: <KA_BIG>/engine/<qset>_<step>.jsonl, <KA_BIG>/engine/null_<qset>.npz. Ground truth is not read here.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'key_ablation'))
sys.path.insert(0, str(HERE.parent / 'lidar_benchmarks'))
import common as C  # noqa: E402

OUT = C.BIG / 'engine'


def load(qs, step, top=5):
    """The engine of the final design on the map of a step (loaded once per step)."""
    import bench as B
    m = C.lc_method(qs)
    m.m.lmrule['top'] = int(top)
    wd = C.map_dir(qs, step)
    if step != 'own':                              # joint maps: room of the caching allocator (exclusive lock)
        m.m.params['gpu']['gpu_memory_gb'] = 16.0
    if qs != 'r03':
        m.m.params['gpu']['lookup'] = 'inplace:fmt=f32,sub=1'
        if B.MS in wd.parents:
            wd = B.link_dir(wd, m.m.ecfg, m.m._map_select())
    t0 = time.perf_counter()
    m.load(wd)
    be = m.m.backend
    be.member_cap = 65536
    be.opt.update(dict(scale_stats=True, cell_cap=256))
    print(json.dumps(dict(qset=qs, step=step, wd=str(wd), load_s=time.perf_counter() - t0, triples=int(be.T),
                          lookup=m.m.params['gpu'].get('lookup'), opt={k: str(v) for k, v in be.opt.items()})),
          flush=True)
    return m, wd


def cmd_run(a):
    import torch
    frames, lms = C.queries(a.qset)
    for step in a.steps.split(','):
        out = OUT / f'{a.qset}_{step}.jsonl'
        if out.exists():
            print(f'{out} exists')
            continue
        m, wd = load(a.qset, step)
        captured = {}
        rb0 = m.m.run_backend

        def rb(x, rb0=rb0):
            r = rb0(x)
            captured['res'] = r
            return r
        m.m.run_backend = rb
        rows = []
        t0 = time.perf_counter()
        for i, lm in zip(frames, lms):
            x = np.asarray(lm.xyz, np.float64)
            m.m._frame_uid = str(int(i))
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            est = m.m._localize_vote(x, lm, {})
            torch.cuda.synchronize()
            wall = time.perf_counter() - t1
            d = est.debug
            res = captured.get('res', {})
            rows.append(dict(
                frame=int(i), wall_s=wall,
                est=None if est.T_map_lidar is None else [float(z) for z in np.asarray(est.T_map_lidar).ravel()],
                lm_score=np.asarray(d['lm_score']).tolist() if 'lm_score' in d else None,
                lm_pick=int(d['lm_pick']) if 'lm_pick' in d else None,
                lm_margin=float(d['lm_margin']) if 'lm_margin' in d else None,
                lm_obj=np.asarray(d['lm_obj']).tolist() if 'lm_obj' in d else None,
                lm_t=np.asarray(d['lm_t']).tolist() if 'lm_t' in d else None,
                g_count=np.asarray(d['group_count'])[:10].astype(int).tolist() if 'group_count' in d else None,
                g_votes=np.asarray(d['group_votes'])[:10].astype(int).tolist() if 'group_votes' in d else None,
                counts={k: int(res[k]) for k in ('tuples', 'probes', 'candidates', 'fits', 'groups') if k in res}))
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix('.tmp')
        tmp.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        tmp.replace(out)
        print(f'engine {a.qset} {step}: {len(rows)} queries, median {1e3 * np.median([r["wall_s"] for r in rows]):.1f}'
              f' ms, {sum(r["est"] is not None for r in rows)} with a pose, {time.perf_counter() - t0:.0f} s',
              flush=True)
        del m
        import gc
        gc.collect()
        torch.cuda.empty_cache()


def cmd_null(a):
    import map_null as MN
    out = OUT / f'null_{a.qset}.npz'
    if out.exists():
        print(f'{out} exists')
        return
    m, wd = load(a.qset, 'own', top=50)
    n, dt = MN.run_views(m.m, wd, out, tag=f'kaf_{a.qset}')
    print(f'engine null {a.qset}: {n} views in {dt:.0f} s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'null'])
    ap.add_argument('--qset', default='k13')
    ap.add_argument('--steps', default='own')
    a = ap.parse_args()
    {'run': cmd_run, 'null': cmd_null}[a.cmd](a)


if __name__ == '__main__':
    main()
