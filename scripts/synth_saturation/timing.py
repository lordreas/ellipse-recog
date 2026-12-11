"""Run time of the method's call per map and quota of the lookup table (docs/synth_saturation.md, "Quota of the lookup
table"). Run under the exclusive GPU lock (big.sh or gpu_lock.sh exclusive): the times are reported.

  timing.py plan --R R                                    table form and limits for all quotas of the map
  timing.py run --R R --quotas 128,256,512 --form f32     per quota: load, one warm-up pass, one timed pass

Per quota the method of run.py (the quota table and cell_cap = quota) is loaded; the 500 map queries at sigma 0.3 m run
once (warm-up), then once more timed. Per query: the wall time of the call (``backend_s``: from the back-end call to the
decision, the time of part 1's "engine" column) and the stage times the engine gives (``est.timing``; GPU time between
CUDA events of the back-end's clock, ``gpu/backend._Clock`` without synchronisation): pool_s, desc_s, lookup_s,
fit_vote_s, vote_s, pool_pairs_s, pooled_fit_s, regroup_s, group_s, transfer_s; and the host wall time of the count check
(``lmrule_s``). Also the candidates, probes, query triples and fits per query. ``vmstat 1 5`` is recorded after the lock is
taken (processor idle check). Output: WOUT/timing/R<R>_q<Q>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import run as RN  # noqa: E402
import world as W  # noqa: E402

SIGMA = 0.3
STAGES = ('pool_s', 'desc_s', 'lookup_s', 'fit_vote_s', 'vote_s', 'pool_pairs_s', 'pooled_fit_s', 'regroup_s', 'group_s',
          'transfer_s', 'lmrule_s', 'backend_s', 'batch_s')
GROUPS = dict(lookup=('pool_s', 'desc_s', 'lookup_s'), fits_votes=('fit_vote_s', 'vote_s'),
              groups=('pool_pairs_s', 'pooled_fit_s', 'regroup_s', 'group_s', 'transfer_s'), count_check=('lmrule_s',))
GB = 1e9


def table_of(R: int, q: int) -> dict:
    d = C.map_dir(R).parent
    b = json.loads((d / 'build.json').read_text())
    if q != C.DESIGN_QUOTA:
        b.update(json.loads((d / f'table_q{q}.json').read_text()))
    return b


def plan_all(R: int, quotas) -> dict:
    """One table form for all quotas: f32 when the largest table fits the exclusive allowance (run.BIG_GPU), else x8."""
    p = RN.plan(R)
    quotas = [q for q in quotas if q == C.DESIGN_QUOTA or (C.map_dir(R).parent / f'table_q{q}.json').exists()]
    base = p['need_gb']['f32'] * GB - table_of(R, C.DESIGN_QUOTA)['table_entries'] * 36 - \
        table_of(R, C.DESIGN_QUOTA)['table_cells'] * 140 - 0.5 * GB
    need = {}
    for f, per in (('f32', 36), ('x8', 21)):
        need[f] = max((base + table_of(R, q)['table_entries'] * per + table_of(R, q)['table_cells'] * 140 + 0.5 * GB) / GB
                      for q in quotas)
    form = 'f32' if need['f32'] <= RN.BIG_GPU else 'x8'
    return dict(R=R, form=form, host_gb=max(10, p['host_gb']), gpu_gb=min(30, int(np.ceil(need[form])) + 3), need_gb=need)


def cmd_plan(a):
    p = plan_all(a.R, [int(q) for q in a.quotas.split(',')])
    print(f"{p['form']} {p['host_gb']} {p['gpu_gb']}")
    print(json.dumps(p), file=sys.stderr)


def vmstat() -> dict:
    out = subprocess.run(['vmstat', '1', '5'], capture_output=True, text=True).stdout
    lines = out.strip().splitlines()
    head = lines[1].split()
    rows = [dict(zip(head, map(int, ln.split()))) for ln in lines[2:]]
    return dict(text=out, idle_percent=[r['id'] for r in rows], running=[r['r'] for r in rows],
                user_percent=[r['us'] for r in rows])


def gpu_others() -> str:
    return subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'],
                          capture_output=True, text=True).stdout


def cmd_run(a):
    import torch
    from ellipse_recog.api import make_method
    os.environ.setdefault('WORK_ROOT', str(C.MAIN / 'data' / 'work'))
    od = C.WOUT / 'timing'
    od.mkdir(parents=True, exist_ok=True)
    quotas = [int(q) for q in a.quotas.split(',')]
    todo = [q for q in quotas if not (od / f'R{a.R}_q{q}.json').exists()
            and C.layout_file(C.map_dir(a.R), q).exists()]                 # a quota without its table: not timed
    if not todo:
        print(f'R {a.R}: all quotas timed')
        return
    vm = vmstat()
    others = gpu_others()
    print(f'vmstat idle % {vm["idle_percent"]}, running {vm["running"]}', flush=True)
    Q = RN.load_queries('map')
    xs = [W.query_landmarks(Q, k, SIGMA) for k in range(len(Q['yaw']))]
    wd = C.map_dir(a.R)
    for q in todo:
        p = C.params(gpu_gb=a.gpu_gb, form=a.form, quota=q)
        m = make_method(p.pop('method'), p)
        torch.zeros(1, device='cuda')
        t0 = time.perf_counter()
        m.load_map(wd)
        torch.cuda.synchronize()
        load_s = time.perf_counter() - t0
        gpu = RN.gpu_mem()
        warm = []
        for x in xs:
            est = m._localize_vote(np.ascontiguousarray(x, np.float64), SimpleNamespace(xyz=x, tag=None), {})
            warm.append(None if est.T_map_lidar is None else np.asarray(est.T_map_lidar).ravel().tolist())
        rows = []
        for k, x in enumerate(xs):
            est = m._localize_vote(np.ascontiguousarray(x, np.float64), SimpleNamespace(xyz=x, tag=None), {})
            st = dict(kv.split('=', 1) for kv in str(est.debug.get('text', '')).split() if '=' in kv)
            e = None if est.T_map_lidar is None else np.asarray(est.T_map_lidar).ravel().tolist()
            rows.append(dict(q=k, same_as_warmup=e == warm[k], **{s: float(est.timing[s]) for s in STAGES
                                                                   if s in est.timing},
                             **{s: int(st[s]) for s in ('tuples', 'probes', 'candidates', 'fits', 'groups') if s in st}))
        res = dict(world=C.WORLD, R=a.R, quota=q, form=a.form, sigma=SIGMA, queries=len(rows), load_s=load_s,
                   rss_peak_gib=RN.rss_gb().get('VmHWM'),
                   gpu_after_load=gpu, vmstat=vm, gpu_processes=others, time=time.strftime('%F %T'),
                   same_as_warmup=int(sum(r['same_as_warmup'] for r in rows)), rows=rows)
        for name in ('backend_s',) + STAGES:
            v = np.array([r.get(name, np.nan) for r in rows], float)
            if np.isfinite(v).any():
                res[f'{name}_median'], res[f'{name}_p90'] = float(np.nanmedian(v)), float(np.nanquantile(v, 0.9))
        for g, names in GROUPS.items():
            v = np.array([sum(r.get(n, 0.0) for n in names) for r in rows])
            res[f'{g}_median'], res[f'{g}_p90'] = float(np.median(v)), float(np.quantile(v, 0.9))
        for s in ('candidates', 'probes', 'tuples', 'fits'):
            res[f'{s}_median'] = float(np.median([r.get(s, 0) for r in rows]))
        C.write_json(od / f'R{a.R}_q{q}.json', res)
        print(f"R {a.R} quota {q} ({a.form}): call median {1e3 * res['backend_s_median']:.2f} ms, 90% "
              f"{1e3 * res['backend_s_p90']:.2f} ms; lookup {1e3 * res['lookup_median']:.2f}, fits and votes "
              f"{1e3 * res['fits_votes_median']:.2f}, groups {1e3 * res['groups_median']:.2f}, count check "
              f"{1e3 * res['count_check_median']:.2f} ms; candidates {res['candidates_median']:.0f}; load {load_s:.1f} s; "
              f"GPU {gpu['total_gb']:.2f} GB", flush=True)
        del m
        torch.cuda.empty_cache()
        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:                                              # noqa: BLE001
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['plan', 'run'])
    ap.add_argument('--R', type=int, required=True)
    ap.add_argument('--quotas', default='128,256,512')
    ap.add_argument('--form', default='f32', choices=C.FORMS)
    ap.add_argument('--gpu-gb', type=float, default=10.0)
    a = ap.parse_args()
    globals()[f'cmd_{a.cmd}'](a)


if __name__ == '__main__':
    main()
