"""Full chain per query on the exported inputs of chain_export.py (docs/jetson_chain.md). Runs the same way on the
workstation (reference answers) and on the Jetson (times): no data set, no ground truth, only files under WORK_ROOT.

    chain_bench.py ours --set S [--fe gpuh|gpu] [--form x8|f32|x16|none] [--step own|100|j100|jm300|tj1000] [--acc]
                        [--off opt1,opt2] [--sched 4] [--reps 3] [--limit N] [--tag jetson] [--deadline EPOCH]
    chain_bench.py bev  --set S [--reps 3] [--tag T]        BEVPlace++ (released weights, first candidate checked)
    chain_bench.py sc   --set S [--reps 3] [--tag T]        Scan Context (processor)
    chain_bench.py probe [--sets ...]                       versions, memory, map files and quota tables present

Ours = the final design of docs/runtime_cuda.md section 11: U of the set, front-end (A) (``--fe gpuh``: GPU objects,
OpenCV corner step on the host) or (B) (``--fe gpu``: corner step on the GPU), options fast_nms and overlap; finer
index (edge 0.8 m, 32 sub-cells), quota table of 256 per sub-cell, member room 65,536, table form ``--form``; options
lmrule_only, lm_counts, regroup_f32, fit_once, views_one_wait (``--off`` turns options off: block 3); count check
(test 2) and rule A (tail models of the own map's map-only runs, level 1e-3 on count and lead; none for MulRan).
``--acc``: accumulation (one view every 10 m back to 60 m, moved into the query frame by the stored odometry; the
earlier views' landmarks are the exported ones: they are not extracted again, as in scripts/runtime/chain.py).

Clock (per run): from the levelled float32 scan in host memory to the decision: upload, front-end, (accumulation:
assembly of the earlier views), triples, lookup, fits and vote, groups, result copy, count check, rule A. Not in it:
reading the inputs, the map load (reported apart). Per query one warm-up run and ``--reps`` timed runs; the median per
query. Outside the clock: one more front-end call per query for the landmark check (live against stored).

Memory: a watchdog thread reads MemAvailable every 0.1 s and ends this process (SIGKILL to itself) when it falls below
``--mem-floor`` GB (1.5); the lowest value is in the meta file. Output: WORK_ROOT/demos/jetson/chain/<tag>/<row>.jsonl,
<row>.meta.json, <row>.lm.npz (live landmarks of every query). A row whose .jsonl exists is skipped.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import signal
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    """A module of this folder by its file (names such as ``bench`` or ``common`` exist in other script folders)."""
    import importlib.util
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


JC = _load('jetson_common', HERE / 'common.py')      # Python 3.10 shim (tomli as tomllib), src on the path
REPO, WORK = JC.REPO, JC.WORK

CH = WORK / 'demos' / 'jetson' / 'chain'
IN = CH / 'in'
OPTS = ('fast_nms', 'lmrule_only', 'lm_counts', 'regroup_f32', 'fit_once', 'overlap', 'views_one_wait')
FE_OPTS = ('fast_nms', 'overlap')                     # options of the front-end (live_frontend)
FIELDS = ('est', 'lm_score', 'lm_pick', 'lm_margin', 'top_t', 'g_t', 'g_votes', 'g_count')


# ---- memory ---------------------------------------------------------------------------------------------------------
def meminfo() -> dict:
    out = {}
    for ln in Path('/proc/meminfo').read_text().splitlines():
        k, v = ln.split(':', 1)
        if k in ('MemTotal', 'MemAvailable', 'MemFree', 'SwapTotal', 'SwapFree'):
            out[k] = int(v.split()[0]) / 2 ** 20                     # GB (GiB)
    return out


def proc_status() -> dict:
    out = {}
    for ln in Path('/proc/self/status').read_text().splitlines():
        k = ln.split(':')[0]
        if k in ('VmRSS', 'VmHWM'):
            out[k] = int(ln.split()[1]) / 2 ** 20
    return out


class Watchdog(threading.Thread):
    """Ends this process when MemAvailable falls below the floor (rule J4); keeps the lowest value seen."""

    def __init__(self, floor_gb: float, marker: Path):
        super().__init__(daemon=True)
        self.floor, self.marker, self.low = floor_gb, marker, float('inf')

    def run(self):
        while True:
            a = meminfo()['MemAvailable']
            self.low = min(self.low, a)
            if a < self.floor:
                self.marker.write_text(json.dumps(dict(mem_available_gb=a, floor_gb=self.floor, time=time.time())))
                os.kill(os.getpid(), signal.SIGKILL)
            time.sleep(0.1)


# ---- rule A (copy of map_null.tail_model / tail_p; chain_export.py checks that they give the same values) -----------
Q_TAIL, SIG_MIN = 0.9, 0.25


def tail_model(smp, q=Q_TAIL):
    smp = np.sort(smp[np.isfinite(smp)])
    u = float(np.quantile(smp, q))
    ex = smp[smp > u] - u
    return dict(u=u, sigma=max(float(ex.mean()) if len(ex) else 1.0, SIG_MIN), m=max(len(ex), 1), q=q, smp=smp)


def tail_p(x, t, kind='lomax'):
    smp, q, u, sg, m = t['smp'], t['q'], t['u'], t['sigma'], t['m']
    x = np.asarray(x, float)
    V = len(smp)
    emp = (V - np.searchsorted(smp, x, 'left') + 1) / (V + 1)
    with np.errstate(all='ignore'):
        tail = (1 - q) * (np.exp(-(x - u) / sg) if kind == 'exp' else (1 + (x - u) / (m * sg)) ** (-m))
    p = np.where(x > u, tail, emp)
    return np.where(np.isfinite(x), p, 1.0)


def accept(est, tb, tl):
    """Rule A on the answer of the count check (as scripts/runtime/scale_chain.py)."""
    d = est.debug
    if est.T_map_lidar is None or 'lm_score' not in d or d.get('lm_pick') is None or d.get('lm_margin') is None:
        return False
    s = float(np.asarray(d['lm_score'])[int(d['lm_pick'])])
    g = float(d['lm_margin'])
    with np.errstate(all='ignore'):
        return bool(-np.log10(tail_p(s, tb)) >= 3 and -np.log10(tail_p(g, tl)) >= 3)


# ---- inputs ---------------------------------------------------------------------------------------------------------
def load_set(name):
    meta = json.loads((IN / f'{name}.json').read_text())
    with np.load(IN / f'{name}.npz', allow_pickle=False) as f:     # every array read once (an NpzFile reads the
        z = {k: f[k] for k in f.files}                               # whole array again at each access)
    return meta, z


def frame(uid, p):
    from ellipse_recog.api import Frame
    n = len(p)
    return Frame(uid, np.asarray(p, np.float32), np.zeros(n, np.float32), np.zeros(n, np.uint8),
                 np.zeros((1, 1, 3), np.uint8), np.eye(3), np.eye(4))


def query_scan(z, k):
    o = z['off']
    return z['pts'][o[k]:o[k + 1]]


def stored_lm(z, k):
    if not bool(z['st_has'][k]):
        return None
    o = z['st_off']
    return z['st_xyz'][o[k]:o[k + 1]], z['st_tag'][o[k]:o[k + 1]]


def ours_params(meta, fe, form, off=(), quota=256):
    """The method values of the export with the table form and the options of the row (``off``: options turned off);
    ``quota``: entries kept per sub-cell of the lookup table and the read cap per sub-cell (the same value)."""
    p = copy.deepcopy(meta['params'][fe])
    p['gpu']['lookup'] = f'inplace:fmt={form},sub=1,quota={int(quota)}'
    p['engine']['extra']['cell_cap'] = int(quota)
    for o in off:
        if o not in OPTS:
            raise ValueError(f'unknown option {o}')
        if o in FE_OPTS:
            p['live_frontend'].pop(o, None)
        else:
            p.pop(o, None)
    return p


def map_dir(meta, fe, step):
    return WORK / (meta['maps'][fe] if meta['block'] == 1 else meta['maps'][step])


class Acc:
    """Accumulation of scripts/runtime/chain.py (lc.Accum: views, caps) on the exported odometry and view landmarks."""

    def __init__(self, m, z, fe):
        from ellipse_recog.landmarks.base import Landmarks
        self.m, self.P, self.path = m, z['acc_P'], z['acc_path']
        self.STEP, self.LMAX = float(z['acc_step']), float(z['acc_lmax'])
        self.CAP, self.MAXQ = int(z['acc_cap']), int(z['acc_maxq'])
        o, kind = z[f'v_{fe}_off'], str(z[f'v_{fe}_kind'])
        x, s, sz, tg = z[f'v_{fe}_xyz'], z[f'v_{fe}_sal'], z[f'v_{fe}_size'], z[f'v_{fe}_tag']
        self.lms = {int(j): Landmarks(x[o[k]:o[k + 1]], s[o[k]:o[k + 1]], sz[o[k]:o[k + 1]], {}, kind, 0.0,
                                      tg[o[k]:o[k + 1]]) for k, j in enumerate(z['acc_views'])}

    def views(self, i):
        out, mark = [], self.STEP
        for j in range(i - 1, -1, -1):
            d = self.path[i] - self.path[j]
            if d > self.LMAX + 1e-9:
                break
            if d >= mark:
                out.append(j)
                mark += self.STEP
        return out

    def query(self, i, f):
        from ellipse_recog.landmarks.base import Landmarks
        m = self.m
        t0 = time.perf_counter()
        m._frame_uid = f.uid
        parts = [m.live.extract(f)]
        fe = time.perf_counter() - t0
        for j in self.views(i):
            lj = self.lms[j]
            T = np.linalg.inv(self.P[i]) @ self.P[j]
            k = np.arange(len(lj))
            if lj.tag is not None:
                c = k[lj.tag == 1]
                c = c[np.argsort(-np.asarray(lj.saliency)[c], kind='stable')[:self.CAP]]
                k = np.sort(np.r_[k[lj.tag != 1], c])
            if sum(len(x) for x in parts) + len(k) > self.MAXQ:
                break
            parts.append(Landmarks((np.asarray(lj.xyz, float)[k] @ T[:3, :3].T + T[:3, 3]).astype(np.float32),
                                   np.asarray(lj.saliency)[k], np.asarray(lj.size)[k], {}, lj.kind, 0.0,
                                   None if lj.tag is None else np.asarray(lj.tag)[k]))
        parts = [x for x in parts if len(x)]
        tag = None if not parts or parts[0].tag is None else np.concatenate([x.tag for x in parts])
        lm = Landmarks(np.concatenate([x.xyz for x in parts]), np.concatenate([x.saliency for x in parts]),
                       np.concatenate([x.size for x in parts]), {}, parts[0].kind, 0.0, tag) if parts else parts
        ends = np.cumsum([len(x) for x in parts])
        views = [(int(e - len(x)), int(e)) for x, e in zip(parts, ends)]
        m.query_views = views if len(views) > 1 else None
        try:
            est = m._localize_vote(lm.xyz.astype(np.float64), lm, {'frontend_s': fe, 'assemble_s':
                                                                    time.perf_counter() - t0 - fe})
        finally:
            m.query_views = None
        est.debug['views'] = len(views)
        return est


STAGES = dict(triples=('pool_s', 'desc_s', 'select_s'), lookup=('lookup_s', 'attr_s'), vote=('fit_vote_s', 'vote_s'),
              fit=('pool_pairs_s', 'pooled_fit_s', 'regroup_s', 'group_s'), transfer=('transfer_s',))


def split(tm: dict, wall: float, rule_s: float) -> dict:
    """Stages of one run (s), as scripts/runtime/chain.py ``split`` plus the assembly and rule A: extraction (front-end
    wall), the engine stages (CUDA events), host after the engine, count check (test 2), rule A, total (wall)."""
    out = dict(extraction=float(tm.get('frontend_s', 0.0)), assemble=float(tm.get('assemble_s', 0.0)))
    for k, keys in STAGES.items():
        out[k] = sum(float(tm.get(x, 0.0)) for x in keys)
    lm = float(tm.get('lmrule_s', 0.0))
    eng = float(tm.get('backend_s', 0.0)) - lm
    out['vote_decision'] = float(tm.get('vote_decide_s', 0.0))
    out['engine_host'] = max(eng - sum(out[k] for k in STAGES) - out['vote_decision'], 0.0)
    out['engine'] = eng
    out['count_decision'] = lm
    out['rule_a'] = rule_s
    for keys in STAGES.values():
        for x in keys:
            if x in tm:
                out['k_' + x] = float(tm[x])
    out['total'] = wall
    out['frontend'] = out['extraction']
    out['engine_total'] = wall - out['extraction']                  # scale_chain.py: engine = total - front-end
    return out


def row_of(i, est, ok):
    d = est.debug
    return dict(frame=int(i), est=None if est.T_map_lidar is None else
                [float(v) for v in np.asarray(est.T_map_lidar).ravel()],
                lm_score=np.asarray(d['lm_score']).tolist() if 'lm_score' in d else None,
                lm_pick=int(d['lm_pick']) if 'lm_pick' in d else None,
                lm_margin=float(d['lm_margin']) if 'lm_margin' in d else None,
                top_t=[float(v) for v in np.asarray(d['group_t'])[0]] if 'group_t' in d and len(d['group_t']) else None,
                g_t=np.round(np.asarray(d['group_t'])[:10], 2).tolist() if 'group_t' in d else None,
                g_votes=np.asarray(d['group_votes'])[:10].astype(int).tolist() if 'group_votes' in d else None,
                g_count=np.asarray(d['group_count'])[:10].astype(int).tolist() if 'group_count' in d else None,
                views=int(d.get('views', 1)), rule_a=ok)


# ---- environment ----------------------------------------------------------------------------------------------------
def set_sched(flags: int):
    """CUDA wait mode of the primary context (0 auto, 1 spin, 2 yield, 4 blocking sync), before its creation."""
    import ctypes
    cu = ctypes.CDLL('libcuda.so.1')
    assert cu.cuInit(0) == 0 and cu.cuDevicePrimaryCtxSetFlags_v2(0, int(flags)) == 0


def versions() -> dict:
    out = dict(python=platform.python_version(), host=socket.gethostname(), machine=platform.machine())
    for mod in ('numpy', 'scipy', 'torch', 'cupy', 'cv2'):
        try:
            out[mod] = __import__(mod).__version__
        except Exception as e:                                         # noqa: BLE001
            out[mod] = f'not loaded ({type(e).__name__})'
    try:
        import torch
        out.update(cuda=torch.version.cuda, device=torch.cuda.get_device_name(0),
                   cudnn_tf32=bool(torch.backends.cudnn.allow_tf32),
                   matmul_tf32=bool(torch.backends.cuda.matmul.allow_tf32))
    except Exception:                                                  # noqa: BLE001
        pass
    out['env'] = {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'NVIDIA_TF32_OVERRIDE', 'CUPY_CACHE_DIR',
                                                 'ELLIPSE_EIGH_CPU')}
    return out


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
    return out


def out_dir(tag):
    d = CH / tag
    d.mkdir(parents=True, exist_ok=True)
    return d


def check_deadline(a):
    if a.deadline and time.time() > a.deadline:
        print(f'deadline {time.strftime("%F %T", time.localtime(a.deadline))} passed: row stopped', flush=True)
        sys.exit(3)


def save(path: Path, rows, meta, lms=None):
    with open(path.with_suffix('.tmp'), 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    path.with_suffix('.meta.json').write_text(json.dumps(meta, default=str))
    if lms is not None:
        xs, tg = [x for x, _ in lms], [t for _, t in lms]
        off = np.r_[0, np.cumsum([len(x) for x in xs])]
        np.savez(path.with_suffix('.lm.npz'), xyz=np.concatenate(xs) if xs else np.zeros((0, 3)),
                 tag=np.concatenate(tg) if tg else np.zeros(0, np.int8), off=off)
    path.with_suffix('.tmp').replace(path)                             # the result file last (resumable rows)
    st = meta.get('ms', {})
    print(json.dumps({k: [round(v[0], 2), round(v[1], 2)] for k, v in st.items()}), flush=True)


def summary(rows, keys):
    return {k: (1e3 * float(np.median([r['t'][k] for r in rows])), 1e3 * float(np.quantile([r['t'][k] for r in rows], .9)))
            for k in keys if rows and k in rows[0]['t']}


# ---- rows -----------------------------------------------------------------------------------------------------------
def row_name(a):
    if a.cmd != 'ours':
        return f'{a.set}_{a.cmd}'
    off = sorted(o for o in a.off.split(',') if o)
    return (f'{a.set}_{a.step + "_" if a.step else ""}{a.fe}_{a.form}{"_acc" if a.acc else ""}'
            f'{"_off-" + "+".join(off) if off else ""}{"_s" + str(a.sched) if a.sched is not None else ""}'
            f'{"_q" + str(a.quota) if getattr(a, "quota", 256) != 256 else ""}')


def cmd_ours(a):
    meta, z = load_set(a.set)
    off = tuple(o for o in a.off.split(',') if o)
    name = row_name(a)
    out = out_dir(a.tag) / f'{name}.jsonl'
    if out.exists():
        print(f'{out} exists', flush=True)
        return
    wd = map_dir(meta, a.fe, a.step)
    dog = Watchdog(a.mem_floor, out.with_suffix('.killed'))
    m0 = meminfo()
    dog.start()
    import torch
    import cupy as cp
    from ellipse_recog.api import make_method
    torch.zeros(1, device='cuda')
    cp.zeros(1)
    torch.cuda.synchronize()
    m1 = meminfo()
    p = ours_params(meta, a.fe, a.form, off, a.quota)
    m = make_method(p.pop('method'), p)
    # rule A: the statistics of accumulated map views for the accumulation, of single views for the single scan; none
    # where the map has no such map-only runs (the count check then ends the chain; rule A costs about 0.05 ms)
    tb = tl = None
    pre = 'ra_acc' if a.acc else ('ra' if a.quota == 256 else f'ra_q{a.quota}')
    if f'{pre}_best' in z:
        tb, tl = tail_model(z[f'{pre}_best']), tail_model(z[f'{pre}_lead'])
    a0 = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    m.load_map(wd)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    m2, ps2, g2 = meminfo(), proc_status(), gpu_mem()
    map_gb = (torch.cuda.memory_allocated() - a0) / 1e9
    torch.cuda.reset_peak_memory_stats()
    acc = Acc(m, z, a.fe) if a.acc else None
    nq = len(z['frames']) if not a.limit else min(a.limit, len(z['frames']))
    load0 = os.getloadavg()
    rows, lms, n_lm_eq, n_lm_st = [], [], 0, 0
    t_run = time.perf_counter()
    for k in range(nq):
        if k % 25 == 0:
            check_deadline(a)
        i = int(z['frames'][k])
        f = frame(str(z['uids'][k]), query_scan(z, k))
        live = m.live.extract(f)                                     # landmark check, outside the clock
        lx = np.asarray(live.xyz)
        lt = np.zeros(len(lx), np.int8) if live.tag is None else np.asarray(live.tag, np.int8)
        st = stored_lm(z, k)
        eq = None
        if st is not None:
            n_lm_st += 1
            eq = bool(np.array_equal(lx, st[0]) and np.array_equal(lt, st[1]))
            n_lm_eq += eq
        lms.append((lx, lt))
        ts = []
        for rep in range(a.reps + 1):
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            est = acc.query(i, f) if acc else m.localize(f)
            t2 = time.perf_counter()
            ok = accept(est, tb, tl) if tb is not None else None
            t3 = time.perf_counter()
            if rep or not a.reps:
                ts.append(split(est.timing, t3 - t1, t3 - t2))
        r = row_of(i, est, ok)
        r.update(n_lm=int(len(lx)), lm_stored_equal=eq,
                 t={x: float(np.median([t[x] for t in ts])) for x in ts[0]})
        rows.append(r)
        if (k + 1) % 100 == 0:
            print(f'{k + 1} queries, {time.perf_counter() - t_run:.0f} s', flush=True)
    keys = ('extraction', 'assemble', 'triples', 'lookup', 'vote', 'fit', 'transfer', 'engine_host', 'vote_decision',
            'count_decision', 'rule_a', 'engine', 'engine_total', 'total')
    meta_out = dict(row=name, set=a.set, block=meta['block'], fe=a.fe, form=a.form, step=a.step, acc=a.acc, off=off,
                    sched=a.sched, queries=len(rows), reps=a.reps, wd=str(wd.relative_to(WORK)), load_s=load_s,
                    map_gpu_gb=map_gb, gpu_after_load=g2, gpu_after_run=gpu_mem(), proc_after_load=ps2,
                    proc_after_run=proc_status(), mem_start=m0, mem_cuda_init=m1, mem_after_load=m2,
                    mem_after_run=meminfo(), mem_low_run=dog.low,
                    map_load_mem_drop_gb=m1['MemAvailable'] - m2['MemAvailable'],
                    process_mem_drop_gb=m0['MemAvailable'] - m2['MemAvailable'],
                    landmarks_equal_stored=n_lm_eq, landmarks_stored=n_lm_st,
                    rule_a=meta.get('rule_a_acc' if a.acc else 'rule_a') if tb is not None else None, rule_a_answers=sum(bool(r['rule_a']) for r in rows),
                    repeats=int(getattr(m.backend, 'repeats', 0)), ms=summary(rows, keys),
                    run_s=time.perf_counter() - t_run, load_before=load0, load_after=os.getloadavg(),
                    versions=versions(), params=ours_params(meta, a.fe, a.form, off, a.quota), quota=a.quota, start=t_run)
    save(out, rows, meta_out, lms)


def cmd_bev(a):
    meta, z = load_set(a.set)
    out = out_dir(a.tag) / f'{row_name(a)}.jsonl'
    if out.exists():
        print(f'{out} exists', flush=True)
        return
    dog = Watchdog(a.mem_floor, out.with_suffix('.killed'))
    m0 = meminfo()
    dog.start()
    import torch
    from ellipse_recog.methods import bevplace as bp
    from ellipse_recog.methods.bevplace import describe, rigid_ransac
    if os.environ.get('BEVPLACE_UPSTREAM'):
        bp.UPSTREAM = Path(os.environ['BEVPLACE_UPSTREAM'])
    torch.zeros(1, device='cuda')
    torch.cuda.synchronize()
    m1 = meminfo()
    wd = WORK / meta['bev']['wd']
    n = int(meta['bev']['n'])
    m = bp.BEVPlace(top_k=1, log_top=25)                     # run.BEV of scripts/spires_baselines (N_CAND = 25)
    t0 = time.perf_counter()
    m.load_map(wd)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    m2, g2 = meminfo(), gpu_mem()
    P = m.params
    nq = len(z['frames']) if not a.limit else min(a.limit, len(z['frames']))
    load0 = os.getloadavg()
    rows, t_run = [], time.perf_counter()
    for k in range(nq):
        if k % 25 == 0:
            check_deadline(a)
        p = query_scan(z, k)
        ts = []
        for rep in range(a.reps + 1):
            torch.cuda.synchronize()
            t0 = time.perf_counter()                  # chain.py bev_query: image, network, retrieval, check
            img, kp = m._front(frame('q', p))
            t1 = time.perf_counter()
            g, local = describe([img], P['weights'])
            kk = torch.from_numpy(kp).cuda()
            dq = local[0][:, kk[:, 0], kk[:, 1]].T.contiguous()
            xq = torch.from_numpy(m._metric(kp)).cuda()
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            sims = m.G[:n] @ g[0]
            order = torch.argsort(sims, descending=True)[:max(P['log_top'], P['top_k'])].cpu().numpy()
            t3 = time.perf_counter()
            gen = torch.Generator(device='cuda').manual_seed(P['seed'])
            best = (0, None, -1)
            for c in order[:P['top_k']]:
                a_, b_ = m.off[c], m.off[c + 1]
                if len(kp) < 2 or b_ - a_ < 1:
                    continue
                nn = torch.argmax(dq @ m.desc[a_:b_].float().T, dim=1)
                R, t, cnt = rigid_ransac(xq, m.xy[a_:b_][nn], P['ransac_iters'], P['ransac_thr'], gen)
                if cnt > best[0] and cnt >= 2:
                    best = (cnt, (R.cpu().numpy().astype(np.float64), t.cpu().numpy().astype(np.float64)), int(c))
            torch.cuda.synchronize()
            t4 = time.perf_counter()
            if rep or not a.reps:
                ts.append(dict(image=t1 - t0, network=t2 - t1, retrieval=t3 - t2, check=t4 - t3, total=t4 - t0))
        cnt, Rt, c = best
        T = None
        if Rt is not None:
            T_kq = np.eye(4)
            T_kq[:2, :2], T_kq[:2, 3] = Rt
            T = m.poses[c] @ T_kq
        rows.append(dict(frame=int(z['frames'][k]), est=None if T is None else [float(v) for v in T.ravel()],
                         score=int(cnt), cand=int(c), t={x: float(np.median([t_[x] for t_ in ts])) for x in ts[0]}))
    meta_out = dict(row=row_name(a), set=a.set, queries=len(rows), reps=a.reps, entries=n, wd=meta['bev']['wd'],
                    load_s=load_s, gpu_after_load=g2, mem_start=m0, mem_cuda_init=m1, mem_after_load=m2,
                    mem_low_run=dog.low, map_load_mem_drop_gb=m1['MemAvailable'] - m2['MemAvailable'],
                    ms=summary(rows, ('image', 'network', 'retrieval', 'check', 'total')),
                    run_s=time.perf_counter() - t_run, load_before=load0, load_after=os.getloadavg(),
                    versions=versions(), upstream=str(bp.UPSTREAM), start=t_run)
    save(out, rows, meta_out)


def cmd_sc(a):
    meta, z = load_set(a.set)
    out = out_dir(a.tag) / f'{row_name(a)}.jsonl'
    if out.exists():
        print(f'{out} exists', flush=True)
        return
    from ellipse_recog.geometry import rot_z
    from ellipse_recog.methods.scan_context import ring_key, sc_distance, scan_context
    m0 = meminfo()
    t0 = time.perf_counter()
    sc = np.load(WORK / meta['sc']['wd'] / 'sc.npy').astype(np.float64)    # run.SC.load, lc.Table ring keys
    rk = np.stack([ring_key(s) for s in sc])
    poses = z['sc_poses']
    load_s = time.perf_counter() - t0
    n, top_k = int(meta['sc']['n']), 10
    nq = len(z['frames']) if not a.limit else min(a.limit, len(z['frames']))
    load0 = os.getloadavg()
    rows, t_run = [], time.perf_counter()
    for k in range(nq):
        if k % 25 == 0:
            check_deadline(a)
        p = query_scan(z, k)
        ts = []
        for rep in range(a.reps + 1):
            t0 = time.perf_counter()                  # lc.Table._sc: descriptor, ring-key retrieval, alignment
            q = scan_context(np.asarray(p, np.float64))
            t1 = time.perf_counter()
            d = np.linalg.norm(rk[:n] - ring_key(q), axis=1)
            kk = min(top_k, n)
            cand = np.argpartition(d, kk - 1)[:kk] if n > kk else np.arange(n)
            cand = cand[np.argsort(d[cand], kind='stable')]
            t2 = time.perf_counter()
            res = sorted((sc_distance(q, sc[c]) + (int(c),)) for c in cand)
            t3 = time.perf_counter()
            dist, s, c = res[0]
            T = poses[c].copy()
            T[:3, :3] = T[:3, :3] @ rot_z(s * 2 * np.pi / sc.shape[2])
            t4 = time.perf_counter()
            if rep or not a.reps:
                ts.append(dict(descriptor=t1 - t0, retrieval=t2 - t1, check=t3 - t2, total=t4 - t0))
        rows.append(dict(frame=int(z['frames'][k]), est=[float(v) for v in T.ravel()], score=float(1.0 - dist),
                         cand=int(c), t={x: float(np.median([t_[x] for t_ in ts])) for x in ts[0]}))
    meta_out = dict(row=row_name(a), set=a.set, queries=len(rows), reps=a.reps, entries=n, wd=meta['sc']['wd'],
                    load_s=load_s, mem_start=m0, ms=summary(rows, ('descriptor', 'retrieval', 'check', 'total')),
                    run_s=time.perf_counter() - t_run, load_before=load0, load_after=os.getloadavg(),
                    versions=versions(), start=t_run)
    save(out, rows, meta_out)


def cmd_probe(a):
    """Versions, memory, and for every map of the sets: files present, the quota table valid for its engine cache."""
    print(json.dumps(dict(versions=versions(), mem=meminfo()), default=str), flush=True)
    from ellipse_recog.gpu.layout_cache import layout_path, valid
    from ellipse_recog.methods.ours_engine import engine_cache_path
    from ellipse_recog.core.engine import config_from_dict  # noqa: F401
    from ellipse_recog.api import make_method
    for name in a.sets.split(','):
        meta, z = load_set(name)
        for key, rel in meta['maps'].items():
            fe = key if meta['block'] == 1 else 'gpuh'
            p = ours_params(meta, fe, 'x8')
            m = make_method(p.pop('method'), p)
            wd = WORK / rel
            cache = engine_cache_path(wd, m.ecfg, m._map_select())
            lay = layout_path(cache, m.ecfg.hash_radius, 'subq256e')
            ok = valid(lay, cache, m.ecfg.hash_radius) if lay.exists() and cache.exists() else False
            if not ok and a.fix and lay.exists() and cache.exists():
                # the copy kept name and size but not the modification time of the engine cache (the quota table
                # records all three): set it from the table's record (board copy only, never the workstation data)
                if str(WORK.resolve()).startswith('/home/leonard/git/'):
                    raise SystemExit('--fix is for the board copy only')
                src, st = json.loads(str(np.load(lay)['source'])), cache.stat()
                if src['name'] == cache.name and int(src['size']) == st.st_size:
                    os.utime(cache, ns=(st.st_atime_ns, int(src['mtime_ns'])))
                    ok = valid(lay, cache, m.ecfg.hash_radius)
            print(f'{name} {key}: landmarks {(wd / "landmarks.npz").exists()}, engine cache {cache.exists()}, '
                  f'quota table {lay.exists()} valid {ok}', flush=True)
        for k in ('bev', 'sc'):
            if k in meta:
                print(f'{name} {k}: {(WORK / meta[k]["wd"]).exists()}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['ours', 'bev', 'sc', 'probe'])
    ap.add_argument('--set', default='b1_nclt')
    ap.add_argument('--sets', default='b1_kitti,b1_nclt,b1_mulran,b2_k13,b2_n0526')
    ap.add_argument('--fe', default='gpuh', choices=['gpuh', 'gpu'])
    ap.add_argument('--form', default='x8', choices=['x8', 'f32', 'x16', 'none'])
    ap.add_argument('--quota', type=int, default=256, help='entries per sub-cell of the table and read cap (design 256)')
    ap.add_argument('--step', default='', help='block 2: map step (own, 100, j100, jm300, tj1000)')
    ap.add_argument('--acc', action='store_true')
    ap.add_argument('--off', default='', help=f'options turned off ({", ".join(OPTS)})')
    ap.add_argument('--sched', type=int, default=None)
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--tag', default='ws')
    ap.add_argument('--deadline', type=float, default=0.0, help='epoch seconds; a row stops after it')
    ap.add_argument('--mem-floor', type=float, default=1.5, help='GB of MemAvailable below which the row ends itself')
    ap.add_argument('--fix', action='store_true', help='probe: set the engine caches\' times from the quota tables')
    a = ap.parse_args()
    if a.sched is not None:
        set_sched(a.sched)
    if a.cmd == 'ours' and not a.step and json.loads((IN / f'{a.set}.json').read_text())['block'] == 2:
        raise SystemExit('block 2 needs --step')
    log = None
    if os.environ.get('CHAIN_FILELOG'):                 # workstation: every file under WORK_ROOT that the row opens
        log = JC.FileLog()
    globals()[f'cmd_{a.cmd}'](a)
    if log is not None and a.cmd != 'probe':
        (out_dir(a.tag) / f'{row_name(a)}.files.json').write_text(json.dumps(sorted(log.files)))


if __name__ == '__main__':
    main()
