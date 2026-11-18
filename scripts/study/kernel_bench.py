"""Engine time and GPU memory of kernel method variants on the same queries (scale work, docs/scale_kernels.md).

Run under the exclusive GPU lock on the idle machine. Step 1 (once per split and query set): the query objects
of evenly spaced queries, read through the method's own ``extract`` (the object cache), saved to
``data/work/demos/scale/kernels/bench_<split>_<n>.npz``. Step 2, per variant (``config:method`` of a TOML config;
all variants must use the same map split): the method's map is loaded in this process (build time, GPU memory
of the map = allocated after the load), a warm-up, then every query through the back-end only (the engine time of
the runner's ``backend_s``: query objects in, groups and decision out), with the peak of the GPU memory per query
(working memory = peak - map). The answer (accepted group, pose) of every query is compared with the first variant.

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/tools/gpu_lock.sh exclusive env -u PYTHONPATH uv run \
        python scripts/study/kernel_bench.py --split freeway --sets FA FB FC --per-set 300 \
        --variants configs/boreas/freeway_gpu.toml:ours_gpu_tri_s1sub configs/boreas/freeway_gpu.toml:ours_gpu_tri_s2
Output: data/work/demos/scale/kernels/bench_<split>.csv (appended), per-query times in bench_<split>_queries.csv
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))


def query_objects(split: str, sets, per_set: int, cfg_path: Path, method: str) -> dict:
    from ellipse_recog.api import make_method
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.eval.runner import RunConfig, select_queries
    out = work_root() / 'demos' / 'scale' / 'kernels' / f'bench_{split}_{"-".join(sets)}_{per_set}.npz'
    if out.exists():
        z = np.load(out, allow_pickle=False)
        return dict(uid=z['uid'], set=z['set'], x=np.split(z['x'], np.cumsum(z['n'])[:-1]))
    run = RunConfig.load(cfg_path)
    run.sets, run.split, run.limit = list(sets), 'all' if split == 'freeway' else 'validation', per_set
    q = select_queries(run)
    params = dict(run.methods[method])
    m = make_method(params.pop('method'), params)
    from ellipse_recog.landmarks.base import Landmarks
    xs = []
    for r in q.itertuples():                             # the object cache of the runs (by frame uid)
        xs.append(Landmarks.load(m.extract.path(r.uid)).xyz.astype(np.float64))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, uid=q['uid'].to_numpy().astype(str), set=q['set'].to_numpy().astype(str), x=np.concatenate(xs),
             n=np.array([len(x) for x in xs]))
    return dict(uid=q['uid'].to_numpy().astype(str), set=q['set'].to_numpy().astype(str), x=xs)


def bench(spec: str, Q: dict, repeat: int = 1) -> tuple[dict, pd.DataFrame]:
    import torch
    from ellipse_recog.api import make_method
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.eval.runner import RunConfig, map_workdir
    cfg_path, _, name = spec.partition(':')
    load0 = Path('/proc/loadavg').read_text().split()[0]    # the machine may be under load (other sessions)
    run = RunConfig.load(ROOT / cfg_path)
    params = dict(run.methods[name])
    m = make_method(params.pop('method'), params)
    m.name = name
    torch.cuda.synchronize()
    m0 = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    m.load_map(map_workdir(m, run.map_split, work_root()))
    torch.cuda.synchronize()
    build = time.perf_counter() - t0
    build_peak = torch.cuda.max_memory_allocated() - m0
    map_bytes = torch.cuda.memory_allocated() - m0
    be = m.backend
    g = m.params['gpu']

    def once(x):
        res = m.run_backend(x)
        best, score, _ = m._decide(res, x)
        return res, best, score

    for x in Q['x'][:5]:                                   # warm-up on real queries (allocator, kernels)
        once(x)
    rows = []
    for k, x in enumerate(Q['x']):
        for _ in range(repeat):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            t1 = time.perf_counter()
            res, best, score = once(x)
            dt = time.perf_counter() - t1
            peak = torch.cuda.max_memory_allocated() - base
        r = dict(uid=Q['uid'][k], set=Q['set'][k], variant=name, ms=dt * 1e3, work_mb=peak / 2 ** 20,
                 candidates=int(res.get('candidates', 0)), fits=int(res.get('fits', 0)), groups=int(res.get('groups', 0)),
                 accepted=best is not None, score=score)
        if best is not None:
            r.update(tx=float(res['t'][best][0]), ty=float(res['t'][best][1]), tz=float(res['t'][best][2]),
                     yaw=float(np.arctan2(res['R'][best][1, 0], res['R'][best][0, 0])))
        for key, v in res.get('timing', {}).items():
            r[f't_{key}'] = v * 1e3
        rows.append(r)
    df = pd.DataFrame(rows)
    info = dict(variant=name, config=cfg_path, map_split=run.map_split, lookup=g.get('lookup'), loadavg_start=load0,
                loadavg_end=Path('/proc/loadavg').read_text().split()[0],
                compact=bool(g.get('compact')), queries=len(df), build_s=build, build_peak_mb=build_peak / 2 ** 20,
                map_mb=map_bytes / 2 ** 20, ms_med=df['ms'].median(), ms_p95=df['ms'].quantile(0.95), ms_max=df['ms'].max(),
                work_mb_med=df['work_mb'].median(), work_mb_max=df['work_mb'].max(),
                cand_med=df['candidates'].median(), cand_max=df['candidates'].max(), answered=int(df['accepted'].sum()))
    del m, be
    gc.collect()
    torch.cuda.empty_cache()
    return info, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True)
    ap.add_argument('--sets', nargs='+', required=True)
    ap.add_argument('--per-set', type=int, default=300)
    ap.add_argument('--variants', nargs='+', required=True)
    ap.add_argument('--tag', default='')
    ap.add_argument('--out', default='', help='output folder of the tables (default demos/scale/kernels)')
    a = ap.parse_args()
    from ellipse_recog.boreas.paths import work_root
    out = Path(a.out) if a.out else work_root() / 'demos' / 'scale' / 'kernels'
    out.mkdir(parents=True, exist_ok=True)
    c0, _, m0 = a.variants[0].partition(':')
    Q = query_objects(a.split, a.sets, a.per_set, ROOT / c0, m0)
    infos, dfs = [], []
    for spec in a.variants:
        info, df = bench(spec, Q)
        if dfs:                                            # answers against the first variant
            ref = dfs[0].set_index('uid')
            d = df.set_index('uid')
            same = (ref['accepted'] == d['accepted'])
            both = ref['accepted'] & d['accepted']
            dpos = np.hypot(ref.loc[both, 'tx'] - d.loc[both, 'tx'], ref.loc[both, 'ty'] - d.loc[both, 'ty'])
            info.update(status_differ=int((~same).sum()), max_pos_diff_m=float(dpos.max()) if len(dpos) else 0.0,
                        candidates_differ=int((ref['candidates'] != d['candidates']).sum()))
        info['tag'] = a.tag
        print(json.dumps(info, default=float), flush=True)
        infos.append(info)
        dfs.append(df)
    t = pd.DataFrame(infos)
    p = out / f'bench_{a.split}.csv'
    t = pd.concat([pd.read_csv(p), t], ignore_index=True) if p.exists() else t
    t.to_csv(p, index=False)
    q = pd.concat(dfs, ignore_index=True)
    pq = out / f'bench_{a.split}_queries.csv'
    q = pd.concat([pd.read_csv(pq), q], ignore_index=True) if pq.exists() else q
    q.to_csv(pq, index=False)


if __name__ == '__main__':
    main()
