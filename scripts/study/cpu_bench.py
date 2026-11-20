"""Engine time, stage times and working memory of the CPU methods on the bench queries (docs/scale_cpu.md), the CPU twin
of scripts/study/kernel_bench.py.

The same query objects as the GPU bench (``data/work/demos/scale/kernels/bench_<split>_*.npz``), the same measured
call (``run_backend`` + ``_decide``: query objects in, groups and decision out, the local term included). Per variant
the map is loaded once; then for every thread count 5 warm-up queries and all bench queries. The answers (accepted,
pose) are compared query by query with a stored GPU bench (``--ref variant:tag`` in ``bench_<split>_queries.csv`` of
the kernel or quad folder) and between the thread counts. Run on the idle machine only: ``--wait-idle c`` waits before
every block until other processes use fewer than c cores; the load average and the cores other processes used during
the block (``other_cores``, from /proc/stat minus this process) are stored with every row.
Must run without a GPU: ``CUDA_VISIBLE_DEVICES=""``; the script checks that CuPy is not imported and that torch has not
initialised CUDA.

    CUDA_VISIBLE_DEVICES="" scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/study/cpu_bench.py \
        --split freeway --threads 1 4 8 16 --variants configs/boreas/freeway_gpu.toml:ours_cpu_tri_comb \
        --ref ours_gpu_tri_comb:idle-fw-tri --tag idle-a
Output: data/work/demos/scale/cpu/bench_<split>.csv (appended), per query bench_<split>_queries.csv.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

BENCH = {'freeway': 'bench_freeway_FA-FB-FC-FE-FN_200.npz', 'outbound': 'bench_outbound_A-B-B2-C-D-E_1000.npz'}
STAGES = ('pool_s', 'lookup_s', 'fit_s', 'vote_s', 'members_s', 'pooled_s', 'regroup_s', 'group_s', 'engine_s',
          'vgroup_s', 'vtop_s', 'vnb_s', 'decide_s')     # vgroup, vtop, vnb: parts of vote_s (vote3d); decide: _decide


def loadavg() -> float:
    return float(Path('/proc/loadavg').read_text().split()[0])


def cpu_sample() -> tuple[float, float, float]:
    """(busy seconds of all CPUs, CPU seconds of this process, wall time) for the CPU use of other processes."""
    f = Path('/proc/stat').read_text().split('\n')[0].split()[1:]
    v = [int(x) for x in f]
    hz = 100.0
    busy = (v[0] + v[1] + v[2] + v[5] + v[6] + (v[7] if len(v) > 7 else 0)) / hz
    st = Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()
    own = (int(st[11]) + int(st[12])) / hz
    return busy, own, time.time()


def other_cores(a, b) -> float:
    """Cores used by other processes between two samples."""
    return max(0.0, ((b[0] - a[0]) - (b[1] - a[1])) / max(b[2] - a[2], 1e-9))


def rss_mb() -> float:
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):
            return int(line.split()[1]) / 1024
    return float('nan')


def no_gpu_check() -> dict:
    torch_cuda = False
    if 'torch' in sys.modules:
        import torch
        torch_cuda = bool(torch.cuda.is_initialized())
    out = dict(cupy_imported='cupy' in sys.modules, torch_imported='torch' in sys.modules, torch_cuda=torch_cuda,
               cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'))
    if out['cupy_imported'] or out['torch_cuda']:
        raise SystemExit(f'the CPU path touched the GPU stack: {out}')
    return out


def reference(split: str, spec: str | None) -> pd.DataFrame | None:
    if not spec:
        return None
    from ellipse_recog.boreas.paths import work_root
    variant, _, tag = spec.partition(':')
    frames = []
    for folder in ('kernels', 'quads', 'vote3d', 'cpu3d'):
        p = work_root() / 'demos' / 'scale' / folder / f'bench_{split}_queries.csv'
        q = work_root() / 'demos' / 'scale' / folder / f'bench_{split}.csv'
        if not p.exists():
            continue
        d = pd.read_csv(p)
        t = pd.read_csv(q)
        # the per-query rows of a run follow the order of the summary rows: take the block of this variant and tag
        rows = t.index[(t['variant'] == variant) & (t['tag'] == tag)]
        if not len(rows):
            continue
        k = int(rows[-1])
        n = t['queries'].astype(int).to_numpy()
        start = int(n[:k].sum())
        block = d.iloc[start:start + n[k]]
        assert (block['variant'] == variant).all(), 'bench rows out of order'
        frames.append(block)
    if not frames:
        raise SystemExit(f'no stored bench {spec} for {split}')
    return frames[-1].set_index('uid')


def compare(ref: pd.DataFrame, df: pd.DataFrame) -> dict:
    d = df.set_index('uid')
    common = ref.index.intersection(d.index)
    a, b = ref.loc[common], d.loc[common]
    same = a['accepted'].to_numpy() == b['accepted'].to_numpy()
    both = (a['accepted'] & b['accepted']).to_numpy()
    dp = np.sqrt((a['tx'] - b['tx']) ** 2 + (a['ty'] - b['ty']) ** 2 + (a['tz'] - b['tz']) ** 2).to_numpy()[both]
    dyaw = np.abs(np.angle(np.exp(1j * (a['yaw'] - b['yaw']).to_numpy())))[both]
    return dict(compared=int(len(common)), status_differ=int((~same).sum()), answered_ref=int(a['accepted'].sum()),
                answered=int(b['accepted'].sum()), max_pos_diff_m=float(dp.max()) if len(dp) else 0.0,
                over_1e9=int((dp > 1e-9).sum()), max_yaw_diff=float(dyaw.max()) if len(dyaw) else 0.0,
                differing=[str(u) for u in common[~same]][:20],
                candidates_differ=int((a['candidates'].to_numpy() != b['candidates'].to_numpy()).sum()))


def parse_cpu(items: list[str]) -> dict:
    """``key=value`` overrides of the method's ``cpu`` table (cpu.engine.CPU_DEFAULTS)."""
    out = {}
    for it in items:
        k, _, v = it.partition('=')
        out[k] = {'true': True, 'false': False, '1': True, '0': False}.get(v.lower(), v) if k == 'store' else \
            (int(v) if k in ('threads', 'chunk', 'prefetch') else v)
    return out


def bench(spec: str, Q: dict, threads: list[int], ref: pd.DataFrame | None, limit: int, cpu: dict | None = None,
          wait_idle: float = 0.0) -> tuple[list, list]:
    from ellipse_recog.api import make_method
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.eval.runner import RunConfig, map_workdir
    cfg_path, _, name = spec.partition(':')
    run = RunConfig.load(ROOT / cfg_path)
    params = dict(run.methods[name])
    if cpu:
        params['cpu'] = {**params.get('cpu', {}), **cpu}
        name = name + '@' + ','.join(f'{k}={v}' for k, v in sorted(cpu.items()))
    m = make_method(params.pop('method'), params)
    m.name = name
    r0 = rss_mb()
    t0 = time.perf_counter()
    m.load_map(map_workdir(m, run.map_split, work_root()))
    build = time.perf_counter() - t0
    map_mb = sum(m.map_bytes.values()) / 2 ** 20
    be = m.backend

    def once(x):
        res = m.run_backend(x)
        t = time.perf_counter()
        best, score, _ = m._decide(res, x)
        res.setdefault('timing', {})['decide_s'] = time.perf_counter() - t
        return res, best, score

    xs = Q['x'][:limit] if limit else Q['x']
    infos, dfs = [], []
    for th in threads:
        be.set_threads(th)
        if wait_idle:                    # the machine must be idle: other processes below `wait_idle` cores for 3 s
            t_w = time.time()
            while time.time() - t_w < 1800:
                a0 = cpu_sample()
                time.sleep(3)
                if other_cores(a0, cpu_sample()) < wait_idle:
                    break
        load0 = loadavg()
        s0 = cpu_sample()
        for x in xs[:5]:
            once(x)
        rows = []
        for k, x in enumerate(xs):
            t1 = time.perf_counter()
            res, best, score = once(x)
            dt = time.perf_counter() - t1
            r = dict(uid=Q['uid'][k], set=Q['set'][k], variant=name, threads=th, ms=dt * 1e3,
                     work_mb=float(res.get('work_mb', 0.0)), candidates=int(res.get('candidates', 0)),
                     tested=int(res.get('tested', 0)), fits=int(res.get('fits', 0)), groups=int(res.get('groups', 0)),
                     accepted=best is not None, score=score)
            if best is not None:
                r.update(tx=float(res['t'][best][0]), ty=float(res['t'][best][1]), tz=float(res['t'][best][2]),
                         yaw=float(np.arctan2(res['R'][best][1, 0], res['R'][best][0, 0])))
            for key in STAGES:
                r[f't_{key}'] = res.get('timing', {}).get(key, 0.0) * 1e3
            rows.append(r)
        df = pd.DataFrame(rows)
        info = dict(variant=name, config=cfg_path, map_split=run.map_split, threads=th, cpu=m.params['cpu'],
                    loadavg_start=load0, loadavg_end=loadavg(), other_cores=other_cores(s0, cpu_sample()),
                    queries=len(df), build_s=build, map_mb=map_mb,
                    map_parts_mb={k: v / 2 ** 20 for k, v in m.map_bytes.items()}, rss_before_mb=r0,
                    rss_after_mb=rss_mb(), maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                    ms_med=df['ms'].median(), ms_p95=df['ms'].quantile(0.95), ms_max=df['ms'].max(),
                    work_mb_med=df['work_mb'].median(), work_mb_max=df['work_mb'].max(),
                    tested_med=df['tested'].median(), tested_p95=df['tested'].quantile(0.95), tested_max=df['tested'].max(),
                    cand_med=df['candidates'].median(), cand_max=df['candidates'].max(), answered=int(df['accepted'].sum()))
        for key in STAGES:
            info[f'{key}_med'] = df[f't_{key}'].median()
            info[f'{key}_p95'] = df[f't_{key}'].quantile(0.95)
        if ref is not None:
            info.update({f'ref_{k}': v for k, v in compare(ref, df).items()})
        if dfs:
            first = compare(dfs[0].assign(accepted=dfs[0]['accepted']).set_index('uid'), df)
            info.update(threads_status_differ=first['status_differ'], threads_max_pos_diff_m=first['max_pos_diff_m'])
        info.update(no_gpu_check())
        print(json.dumps(info, default=float), flush=True)
        infos.append(info)
        dfs.append(df)
    del m, be
    gc.collect()
    return infos, dfs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True, choices=sorted(BENCH))
    ap.add_argument('--variants', nargs='+', required=True)
    ap.add_argument('--threads', nargs='+', type=int, default=[8])
    ap.add_argument('--ref', default='', help='stored GPU bench to compare with: variant:tag')
    ap.add_argument('--limit', type=int, default=0, help='first N queries only (smoke test)')
    ap.add_argument('--tag', default='')
    ap.add_argument('--cpu', nargs='*', default=[], help='overrides of the cpu table, e.g. simd=ispc arch=avx2 store=1')
    ap.add_argument('--wait-idle', type=float, default=0.0,
                    help='wait until other processes use fewer cores than this (measured over 3 s)')
    ap.add_argument('--no-save', action='store_true')
    ap.add_argument('--out', default='cpu', help='output folder under demos/scale (default cpu)')
    a = ap.parse_args()
    from ellipse_recog.boreas.paths import work_root
    z = np.load(work_root() / 'demos' / 'scale' / 'kernels' / BENCH[a.split], allow_pickle=False)
    Q = dict(uid=z['uid'], set=z['set'], x=np.split(z['x'], np.cumsum(z['n'])[:-1]))
    ref = reference(a.split, a.ref)
    infos, dfs = [], []
    for spec in a.variants:
        i, d = bench(spec, Q, a.threads, ref, a.limit, parse_cpu(a.cpu), a.wait_idle)
        infos += i
        dfs += d
    if a.no_save:
        return
    out = work_root() / 'demos' / 'scale' / a.out
    out.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame(infos).assign(tag=a.tag)
    for col in ('cpu', 'map_parts_mb', 'ref_differing'):
        if col in t:
            t[col] = t[col].map(json.dumps)
    p = out / f'bench_{a.split}.csv'
    t = pd.concat([pd.read_csv(p), t], ignore_index=True) if p.exists() else t
    t.to_csv(p, index=False)
    q = pd.concat(dfs, ignore_index=True).assign(tag=a.tag)
    pq = out / f'bench_{a.split}_queries.csv'
    q = pd.concat([pd.read_csv(pq), q], ignore_index=True) if pq.exists() else q
    q.to_csv(pq, index=False)


if __name__ == '__main__':
    main()
