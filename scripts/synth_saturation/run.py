"""Query runs of the saturation study (docs/synth_saturation.md): the frozen method on the synthetic maps.

  run.py queries                                   the query sets (500 map queries, 500 control queries), once
  run.py map --R R [--kind s|stock] [--sigmas a,b,...] [--control] [--tag T] [--no-opts] [--stop-min 55]

The method is ``ours_gpu`` with the values of ``[methods.ours_uf_car]`` (configs/lidar_benchmarks/unified.toml), the
quota table of 256 per sub-cell and the runtime options of common.OPTS; it is built by ``make_method`` and loads the map
folder with its own ``load_map``. Per query the landmarks go to ``_localize_vote`` (the call after the front-end of
``localize``; there is no point cloud). The ground truth is read after the call, for the evaluation fields and the
oracle fields only. Output: OUT/runs/<tag>/<kind><R>/s<sigma mm>.jsonl per noise level, control.jsonl, load.json.
A level whose file exists is skipped; the job stops after --stop-min minutes (resumable).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import world as W  # noqa: E402

QFILES = dict(map=C.WOUT / 'world' / 'queries_map.npz', control=C.WOUT / 'world' / 'queries_control.npz')
CONTROL_SIGMA = 0.1
STATS = ('tuples', 'probes', 'candidates', 'fits', 'groups', 'members', 'repeated')


def cmd_queries(a):
    for kind, args in (('map', (W.SEED_WORLD, W.SEED_POSE, W.SEED_NOISE)),
                       ('control', (W.SEED_CONTROL, W.SEED_POSE_CONTROL, W.SEED_NOISE_CONTROL))):
        f = QFILES[kind]
        if f.exists():
            print(f'{f} exists')
            continue
        Q = W.make_queries(*args, height=W.HEIGHT)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, **{k: np.asarray(v) for k, v in Q.items()})
        n = np.diff(Q['off'])
        print(f'{kind}: {len(n)} queries, landmarks per query min {n.min()} median {np.median(n):.0f} max {n.max()}')


def load_queries(kind: str) -> dict:
    with np.load(QFILES[kind]) as z:
        return {k: z[k] for k in z.files}


def rot_err_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1.0, 1.0))))


def wrap_deg(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def row_of(k: int, sigma: float, x: np.ndarray, est, T: np.ndarray) -> dict:
    """Answer, score, lead, best group, counters, oracle fields (ground truth T read here, after the call)."""
    d = est.debug
    st = dict(kv.split('=', 1) for kv in str(d.get('text', '')).split() if '=' in kv)
    r = dict(q=int(k), sigma=float(sigma), n=int(len(x)), t_engine=float(est.timing.get('backend_s', np.nan)),
             **{s: int(st[s]) for s in STATS if s in st})
    c, yaw = T[:3, 3], math.atan2(T[1, 0], T[0, 0])
    if est.T_map_lidar is not None:
        E = np.asarray(est.T_map_lidar)
        r.update(est=[float(v) for v in E.ravel()], te=float(np.linalg.norm(E[:3, 3] - c)),
                 re=rot_err_deg(E[:3, :3], T[:3, :3]), nan=bool(not np.isfinite(E).all()))
    else:
        r.update(est=None, te=None, re=None, nan=False)
    if 'lm_score' in d and d.get('lm_pick') is not None:
        sc = np.asarray(d['lm_score'], float)
        r.update(score=float(sc[int(d['lm_pick'])]), lead=float(d['lm_margin']), pick=int(d['lm_pick']),
                 scores=[round(float(v), 3) for v in sc])
    else:
        r.update(score=None, lead=None, pick=None, scores=None)
    if 'group_t' in d and len(d['group_t']):
        gt, gy = np.asarray(d['group_t'], float), np.asarray(d['group_yaw'], float)
        gv, gc = np.asarray(d['group_votes'], float), np.asarray(d['group_count'], float)
        rank = np.empty(len(gv), np.int64)
        rank[np.lexsort((-gv, -gc))] = np.arange(len(gv))                 # decision order (count, then votes)
        dist = np.linalg.norm(gt[:, :2] - c[:2], axis=1)
        dyaw = np.abs(wrap_deg(np.degrees(gy - yaw)))
        at = np.flatnonzero((np.linalg.norm(gt - c, axis=1) <= 2.0) & (dyaw <= 5.0))
        far = dist > 15.0
        o = at[np.argmin(rank[at])] if len(at) else None
        chk = np.zeros(len(gv), bool)
        if 'lm_t' in d:
            lt = np.asarray(d['lm_t'], float)
            chk = (np.abs(gt[:, None, :] - lt[None]) == 0).all(-1).any(1)
        r.update(best_votes=int(gv[0]), best_count=int(gc[0]), n_groups=int(len(gv)),
                 vote_z_max=float(np.abs(gt[:, 2]).max()),
                 oracle_votes=int(gv[o]) if o is not None else 0, oracle_count=int(gc[o]) if o is not None else 0,
                 oracle_rank=int(rank[o]) if o is not None else -1,
                 oracle_far_votes=int(gv[far].max()) if far.any() else 0,
                 oracle_far_count=int(gc[far].max()) if far.any() else 0,
                 oracle_checked=bool(chk[at].any()) if len(at) else False,
                 g_t=np.round(gt[:10], 2).tolist(), g_votes=gv[:10].astype(int).tolist(),
                 g_count=gc[:10].astype(int).tolist())
    else:
        r.update(best_votes=None, best_count=None, n_groups=0, vote_z_max=None, oracle_votes=0, oracle_count=0,
                 oracle_rank=-1, oracle_far_votes=0, oracle_far_count=0, oracle_checked=False)
    return r


def gpu_mem() -> dict:
    import torch
    out = dict(torch_alloc_gb=torch.cuda.memory_allocated() / 1e9, torch_peak_gb=torch.cuda.max_memory_allocated() / 1e9,
               torch_reserved_gb=torch.cuda.memory_reserved() / 1e9)
    try:
        import cupy as cp
        pool = cp.get_default_memory_pool()
        out.update(cupy_used_gb=pool.used_bytes() / 1e9, cupy_total_gb=pool.total_bytes() / 1e9)
    except Exception:                                                  # noqa: BLE001
        pass
    out['total_gb'] = out['torch_reserved_gb'] + out.get('cupy_total_gb', 0.0)
    return out


def rss_gb() -> dict:
    out = {}
    for ln in Path('/proc/self/status').read_text().splitlines():
        if ln.startswith(('VmRSS', 'VmHWM')):
            out[ln.split(':')[0]] = int(ln.split()[1]) / 2 ** 20
    return out


def run_level(m, Q, sigma, out: Path, t_stop: float) -> bool:
    if out.exists():
        return True
    rows = []
    for k in range(len(Q['yaw'])):
        x = W.query_landmarks(Q, k, sigma)
        lm = SimpleNamespace(xyz=x, tag=None)
        est = m._localize_vote(np.ascontiguousarray(x, np.float64), lm, {})
        rows.append(row_of(k, sigma, x, est, W.truth(Q, k)))
        if time.time() > t_stop:
            print(f'stop time reached in {out.name}: level not written', flush=True)
            return False
    tmp = out.with_suffix('.tmp')
    with open(tmp, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    tmp.replace(out)
    ok = [r for r in rows if r['te'] is not None]
    found = sum(r['te'] <= 2.0 and r['re'] <= 5.0 for r in ok)
    wrong = sum(r['te'] > 15.0 for r in ok)
    print(f'{out.parent.name} {out.stem}: found {found}, wrong {wrong}, answers {len(ok)}, '
          f'engine ms median {1e3 * np.median([r["t_engine"] for r in rows]):.1f}', flush=True)
    return True


def cmd_map(a):
    import torch
    from ellipse_recog.api import make_method
    t_stop = time.time() + 60 * a.stop_min
    wd = C.map_dir(a.R, a.kind)
    od = C.OUT / 'runs' / a.tag / f'{a.kind}{a.R:03d}'
    od.mkdir(parents=True, exist_ok=True)
    sigmas = [float(s) for s in a.sigmas.split(',') if s] if a.sigmas else []
    todo = [s for s in sigmas if not (od / f's{round(1000 * s):04d}.jsonl').exists()]
    if not todo and (not a.control or (od / 'control.jsonl').exists()):
        print(f'{od}: all levels exist')
        return
    p = C.params(opts=not a.no_opts, gpu_gb=a.gpu_gb, form=a.form)
    m = make_method(p.pop('method'), p)
    torch.zeros(1, device='cuda')
    r0 = rss_gb()
    t0 = time.perf_counter()
    m.load_map(wd)
    torch.cuda.synchronize()
    load = dict(load_s=time.perf_counter() - t0, gpu_after_load=gpu_mem(), rss_after_load=rss_gb(), rss_before=r0,
                params=C.params(opts=not a.no_opts, gpu_gb=a.gpu_gb, form=a.form), form=a.form, world=C.WORLD, wd=str(wd), engine=json.loads(json.dumps(m.params['engine'])),
                time=time.strftime('%F %T'))
    lf = od / 'load.json'
    old = json.loads(lf.read_text()) if lf.exists() else []
    C.write_json(lf, (old if isinstance(old, list) else [old]) + [load])
    print(f'{wd}: loaded in {load["load_s"]:.1f} s, GPU {load["gpu_after_load"]["total_gb"]:.2f} GB', flush=True)
    torch.cuda.reset_peak_memory_stats()
    Q = load_queries('map')
    for s in todo:
        if not run_level(m, Q, s, od / f's{round(1000 * s):04d}.jsonl', t_stop):
            return
    if a.control:
        run_level(m, load_queries('control'), CONTROL_SIGMA, od / 'control.jsonl', t_stop)
    load['gpu_after_run'] = gpu_mem()
    load['rss_after_run'] = rss_gb()
    C.write_json(lf, (old if isinstance(old, list) else [old]) + [load])


GB = 1e9
SHARED_GPU, BIG_GPU = 9.0, 29.0          # GPU GB a run may need under the shared lock (limit 10) and the exclusive lock


def plan(R: int, kind: str = 's') -> dict:
    """Table form and lock of a map run: the GPU memory of the map part (the plane world's measured load of the same
    map less its table, else 102 bytes per landmark), plus the table (bytes per entry: f32 36, x8 21; 140 per lookup cell)
    and 0.5 GB of load scratch. f32 when it fits (shared lock up to SHARED_GPU, else the exclusive lock up to BIG_GPU),
    else x8. Host need: the plane world's measured load peak of the same map plus 0.5 GB, else 190 bytes per landmark
    plus 4 GB; above 10 GB the exclusive lock (at most 28 GB)."""
    b = C.build_info(R, kind)
    pf = C.BASE / 'runs' / 'main' / f's{R:03d}' / 'load.json'
    pb = C.BASE / 'maps' / f'synth_s{R:03d}' / 'build.json'
    if pf.exists() and pb.exists():
        ld = json.loads(pf.read_text())
        ld = ld if isinstance(ld, list) else [ld]
        bb = json.loads(pb.read_text())
        base = max(x['gpu_after_load']['total_gb'] for x in ld) * GB - bb['table_entries'] * 36 - bb['table_cells'] * 140
        host_need = max(x['rss_after_load'].get('VmHWM', 0.0) for x in ld) + 0.5          # GiB (mem_run.sh limits)
    else:
        base = 102.0 * b['landmarks']
        host_need = 190 * b['landmarks'] / 2 ** 30 + 4
    need = {f: (base + b['table_entries'] * per + b['table_cells'] * 140 + 0.5 * GB) / GB
            for f, per in (('f32', 36), ('x8', 21))}
    host = min(28, max(10, int(math.ceil(host_need))))
    for f in ('f32', 'x8'):
        if need[f] <= SHARED_GPU and host <= 10:
            return dict(R=R, form=f, lock='shared', host_gb=10, gpu_gb=10, need_gb=need)
        if need[f] <= BIG_GPU:
            return dict(R=R, form=f, lock='exclusive', host_gb=host, gpu_gb=min(30, int(math.ceil(need[f])) + 3),
                        need_gb=need)
    return dict(R=R, form='none', lock='none', host_gb=host, gpu_gb=30, need_gb=need)


def cmd_plan(a):
    p = plan(a.R, a.kind)
    print(f"{p['lock']} {p['form']} {p['host_gb']} {p['gpu_gb']}")
    print(json.dumps(p), file=sys.stderr)


def cmd_loadprobe(a):
    """Memory of the method's map load on the probe folder of build.py probe (no query): host peak and GPU after load."""
    import torch
    from ellipse_recog.api import make_method
    p = C.params()
    m = make_method(p.pop('method'), p)
    torch.zeros(1, device='cuda')
    t0 = time.perf_counter()
    m.load_map(C.map_dir(a.R, 'probe'))
    torch.cuda.synchronize()
    out = dict(R=a.R, landmarks=int(len(m.lmap.xyz)), load_s=time.perf_counter() - t0, gpu_after_load=gpu_mem(),
               rss=rss_gb())
    C.write_json(C.OUT / 'checks' / f'load_probe_R{a.R}.json', out)
    print(json.dumps(out), flush=True)


def cmd_loadtrace(a):
    """Host memory (resident and peak, GB) after each step of the method's map load (as scale_lookup/bench.py
    trace_load): where the load of a larger map meets the 10 GB limit."""
    import torch
    import ellipse_recog.methods.ours_gpu as og
    from ellipse_recog.api import make_method
    from ellipse_recog.gpu import backend_tri, kernels, lmrule_kernels
    from ellipse_recog.landmarks import map as lmap
    steps = []

    def wrap(obj, name, label):
        f = getattr(obj, name)

        def g(*args, **kw):
            r0 = rss_gb()
            t0 = time.perf_counter()
            out = f(*args, **kw)
            r1 = rss_gb()
            steps.append(dict(step=label, rss_before=r0.get('VmRSS'), rss_after=r1.get('VmRSS'), peak=r1.get('VmHWM'),
                              s=time.perf_counter() - t0))
            return out
        setattr(obj, name, g)
    wrap(lmap.LandmarkMap, 'load', 'landmark map (LandmarkMap.load)')
    wrap(og, 'engine_map', 'engine cache objects (ours_gpu.engine_map)')
    wrap(kernels, 'count_grid', 'count grid (kernels.count_grid)')
    wrap(backend_tri.TripleBackend, '__init__', 'back-end with table and count grid (TripleBackend.__init__)')
    wrap(backend_tri.TripleBackend, 'warmup', 'warm-up')
    wrap(og.OursGpu, '_prepare_accept', 'chance table, map views (_prepare_accept)')
    wrap(lmrule_kernels.LmGrid, '__init__', 'count-check grid (LmGrid.__init__)')
    p = C.params()
    m = make_method(p.pop('method'), p)
    torch.zeros(1, device='cuda')
    m.load_map(C.map_dir(a.R))
    out = dict(R=a.R, landmarks=int(len(m.lmap.xyz)), steps=steps, gpu_after_load=gpu_mem(), rss=rss_gb())
    C.write_json(C.OUT / 'checks' / f'load_trace_R{a.R}.json', out)
    print(json.dumps(out), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['queries', 'map', 'loadprobe', 'loadtrace', 'plan'])
    ap.add_argument('--R', type=int, default=9)
    ap.add_argument('--kind', default='s', choices=['s', 'stock'])
    ap.add_argument('--sigmas', default='')
    ap.add_argument('--control', action='store_true')
    ap.add_argument('--tag', default='main')
    ap.add_argument('--no-opts', action='store_true')
    ap.add_argument('--stop-min', type=float, default=55.0)
    ap.add_argument('--form', default=C.FORM, choices=C.FORMS)
    ap.add_argument('--gpu-gb', type=float, default=10.0)
    a = ap.parse_args()
    os.environ.setdefault('WORK_ROOT', str(C.MAIN / 'data' / 'work'))
    globals()[f'cmd_{a.cmd}'](a)


if __name__ == '__main__':
    main()
