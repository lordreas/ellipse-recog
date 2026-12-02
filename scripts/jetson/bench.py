"""Engine time per query of one row on this machine (docs/jetson_runtime.md); the same script on the Jetson and on
the workstation.

    WORK_ROOT=... python scripts/jetson/bench.py --row gs_tri [--threads 8] [--runs 3] [--warmup 10] [--tag jetson]

Per run: the map(s) of the row are loaded (timed), the first ``warmup`` queries of each map are run once untimed,
then every query is timed: GPU synchronised, back-end (``run_backend``: lookup, vote, count verification, groups) and
the decision (``_decide``), GPU synchronised again; stage times from the back-end's own CUDA-event clock (GPU rows)
or its C++ timers (CPU rows). The engine call is the one of kernel_bench.py and tls_e2e._record. The answer (accepted,
pose of the accepted or first group) of every query is written for the check against the workstation. No ground
truth is read. Output: WORK_ROOT/demos/jetson/out/<tag>/<row>[_t<threads>].jsonl (one line per query and run) and
.json (per run: load times, map size on disk, memory).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np

from common import BENCH, ROWS, WORK, FileLog, boreas_map_dir, make, proc_mem_mb


def dir_bytes(paths) -> int:
    return int(sum(os.path.getsize(WORK / p) for p in paths))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--row', required=True, choices=sorted(ROWS))
    ap.add_argument('--threads', type=int, default=None)
    ap.add_argument('--runs', type=int, default=3)
    ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--every', type=int, default=1, help='every k-th query only')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--tag', required=True)
    a = ap.parse_args()
    log = FileLog()
    cpu = a.row.endswith('_cpu')
    if not cpu:
        import torch
    sync = (lambda: None) if cpu else torch.cuda.synchronize
    qz = np.load(BENCH / f'{ROWS[a.row][3]}.npz')
    xs = np.split(qz['x'], np.cumsum(qz['n'])[:-1])
    ends = np.split(qz['views'], np.cumsum(qz['nv'])[:-1])
    idx = np.arange(len(xs))[::a.every]
    if a.limit:
        idx = idx[:a.limit]
    grow = a.row.endswith('_grow')
    groups = {}
    for i in idx:
        groups.setdefault(str(qz['map'][i]), []).append(int(i))
    out = BENCH / 'out' / a.tag
    out.mkdir(parents=True, exist_ok=True)
    stem = a.row + (f'_t{a.threads}' if a.threads else '')
    rows, runs = [], []
    for run in range(a.runs):
        info = dict(run=run, loads=[], loadavg=open('/proc/loadavg').read().split()[:3])
        for mp, qi in groups.items():
            m = make(a.row, a.threads)
            sync()
            if not cpu:
                torch.cuda.reset_peak_memory_stats()
                g0 = torch.cuda.memory_allocated()
            t0 = time.perf_counter()
            wd = WORK / mp if mp else boreas_map_dir(m, ROWS[a.row][2])
            m.load_map(wd)
            sync()
            load_s = time.perf_counter() - t0
            ld = dict(map=str(wd.relative_to(WORK)), load_s=load_s, **proc_mem_mb())
            if not cpu:
                ld.update(gpu_map_mb=(torch.cuda.memory_allocated() - g0) / 2 ** 20,
                          gpu_load_peak_mb=(torch.cuda.max_memory_allocated() - g0) / 2 ** 20)
            else:
                ld.update(cpu_map_bytes=getattr(m, 'map_bytes', None))

            def once(i):
                x = xs[i]
                if grow:
                    st = np.r_[0, ends[i][:-1]]
                    m.query_views = [(int(s), int(e)) for s, e in zip(st, ends[i])]
                sync()
                t1 = time.perf_counter()
                res = m.run_backend(x)
                sync()
                t2 = time.perf_counter()
                best, score, _ = m._decide(res, x)
                sync()
                t3 = time.perf_counter()
                m.query_views = None
                return res, best, score, t2 - t1, t3 - t2

            for i in qi[:a.warmup]:
                once(i)
            if not cpu:
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
            for i in qi:
                res, best, score, tb, td = once(i)
                r = dict(run=run, uid=str(qz['uid'][i]), group=str(qz['group'][i]), n=int(len(xs[i])),
                         ms=1e3 * (tb + td), backend_ms=1e3 * tb, decide_ms=1e3 * td, accepted=best is not None,
                         score=float(score) if np.isfinite(score) else None,
                         candidates=int(res.get('candidates', 0)), fits=int(res.get('fits', 0)),
                         groups=int(res.get('groups', 0) or 0))
                if res.get('groups'):
                    order = np.lexsort((-res['votes'], -res['count']))
                    k = best if best is not None else int(order[0])
                    r.update(R=np.asarray(res['R'][k]).ravel().tolist(), t=np.asarray(res['t'][k]).tolist(),
                             count=int(res['count'][k]))
                for key, v in res.get('timing', {}).items():
                    r['s_' + key] = 1e3 * float(v)
                rows.append(r)
            if not cpu:
                ld.update(gpu_work_peak_mb=(torch.cuda.max_memory_allocated() - base) / 2 ** 20,
                          gpu_resident_mb=torch.cuda.memory_allocated() / 2 ** 20,
                          gpu_reserved_mb=torch.cuda.memory_reserved() / 2 ** 20)
            ld.update(queries=len(qi), **{f'end_{k}': v for k, v in proc_mem_mb().items()})
            info['loads'].append(ld)
            del m
            gc.collect()
            if not cpu:
                torch.cuda.empty_cache()
        info['loadavg_end'] = open('/proc/loadavg').read().split()[:3]
        runs.append(info)
        print(json.dumps(dict(row=a.row, run=run, ms_med=float(np.median([r['ms'] for r in rows if r['run'] == run])),
                              load_s=[round(l['load_s'], 2) for l in info['loads']])), flush=True)
    files = sorted(log.files)
    with open(out / f'{stem}.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    meta = dict(row=a.row, threads=a.threads, warmup=a.warmup, every=a.every, runs=runs, files=files,
                files_bytes=dir_bytes([p for p in files if not p.startswith('demos/jetson/')]),
                host=os.uname().nodename, hwm=proc_mem_mb())
    if not cpu:
        meta.update(torch=torch.__version__, device=torch.cuda.get_device_name(0))
    (out / f'{stem}.json').write_text(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()
