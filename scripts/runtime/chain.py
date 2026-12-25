"""The full chain per query, scan in memory to answer: ours (single scan, with accumulation), BEVPlace++ and Scan
Context on the development sets (docs/runtime_cuda.md section 10).

  chain.py build --set S [--fe gpu|ref]                         map of the set with the front-end (map builder)
  chain.py ours  --set S [--fe gpu] [--engine U|subf] [--n N] [--reps R] [--acc] [--tag T]
  chain.py bev   --set S [--n N] [--reps R]
  chain.py sc    --set S [--n N] [--reps R]
  chain.py copies --set S [--engine subf] [--n 20]                host-device copies and waits per query (profiler)
  chain.py answers [--set S]                                     answers (ground truth here only)
  chain.py table                                                 the full-chain table

Sets (development only): kitti = KITTI 13 in the stage-1 form (map frames 0-1416, 2 m keyframes; queries over frames
1617-3280); nclt = NCLT 2012-05-26 against the map of 2012-01-15; mulran = MulRan Riverside03 against the map of
Riverside01. Queries: N evenly spread over the query frames (1 m rule for NCLT and MulRan). Each method reads the
scan as the data loader gives it (levelled, z up, float32, in memory; the loader time is not part of any number).

Ours = U (configs/lidar_benchmarks/unified.toml; NCLT: the scanner values). ``--fe gpu``: extractor frontend_cuda
with the object sensor values and the corner step on the GPU (gpu_corners), as query front-end (live, no cache) and
as map extractor; ``--fe ref``: the stored extractor (KITTI, MulRan: frontend_cuda with the OpenCV corner step on the
host; NCLT: objects_topview, processor objects); ``--fe gpuh``: frontend_cuda with the object sensor values and the
OpenCV corner step on the host (the landmarks of ``ref``, bit for bit). ``--engine subf``: the finer index (lookup inplace:fmt=f32,sub=1,
256 entries per sub-cell, member room 65,536; docs/scale_lookup.md section 11); ``U``: the stored engine. Decision:
the test2 count check of U; theta and delta of unified_frozen.json are applied in ``eval`` (the run stores score and
lead). ``--acc``: ours with accumulation (lc.Accum: one view every 10 m back to 60 m, odometry of the stored GICP
runs, no ground truth); the earlier views' landmarks come from the same front-end, computed when they were the newest
scan (not timed again); the odometry is an input (not timed).

Timing: per query one warm-up run, then R timed runs; the median per query; the table gives median and 90% value over
the queries. Exclusive GPU lock for every timing run (scripts/runtime/run.sh exclusive).
Output: <work>/demos/runtime/{maps,runs}/.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for sub in ('lidar_benchmarks', 'kitti_baselines', 'spires_baselines'):
    sys.path.insert(0, str(REPO / 'scripts' / sub))
import data as Dm  # noqa: E402

OUT = Dm.MAIN / 'data' / 'work' / 'demos' / 'runtime'
UNIFIED = REPO / 'configs' / 'lidar_benchmarks' / 'unified.toml'
SETS = {
    'kitti': dict(data='kitti', qseq='13', mseq='13', cfg='ours_u_car', pair='kitti', bev='kitti_lc', odo='lc'),
    'nclt': dict(data='nclt', qseq='2012-05-26', mseq='2012-01-15', cfg='ours_u_nclt', pair='nclt', bev='nclt_xs',
                 odo='xs'),
    'mulran': dict(data='mulran', qseq='Riverside03', mseq='Riverside01', cfg='ours_u_car', pair='mulran_xs',
                   bev='mulran_xs', odo='xs'),
}
# stored development runs of U with the stored front-end (the references of the answer check)
REF = {
    'kitti': Dm.MAIN / 'data/work/demos/scale_lookup/runs/k13/own/member=65536.jsonl',
    'nclt': Dm.OUT / 'nclt_diag/lm_test2/2012-05-26_2012-08-20_own.jsonl',
    'mulran': Dm.OUT / 'mulran_xs/runs/ours_u/Riverside03_own.jsonl',
}


# ---- frames ---------------------------------------------------------------------------------------------------------
def dset(s):
    return Dm.dataset(SETS[s]['data'])


def map_frames(s):
    q, D = SETS[s], dset(s)
    if q['data'] == 'kitti':
        import kitti as K
        return K.map_frames(q['mseq'])
    return np.arange(D.n(q['mseq']))


def query_frames(s, n=0):
    q, D = SETS[s], dset(s)
    if q['data'] == 'kitti':
        import kitti as K
        f = K.query_frames(q['qseq'])
    else:
        f = D.sampled(q['qseq'])
    return f[np.linspace(0, len(f) - 1, n).astype(int)] if n and n < len(f) else f


# ---- ours -----------------------------------------------------------------------------------------------------------
OPTS = ('fast_nms', 'lmrule_only', 'lm_counts', 'mcap4', 'regroup_f32', 'fit_once', 'overlap', 'views_one_wait')       # options of the chain (docs/runtime_cuda.md section 10; off by default)


def ours_params(s, fe='gpu', engine='U', opts=()):
    p = copy.deepcopy(tomllib.loads(UNIFIED.read_text())['methods'][SETS[s]['cfg']])
    lp = p['landmark_params']
    if fe in ('gpu', 'gpuh'):                 # gpuh: the OpenCV corner step on the host (the stored corners)
        p['landmarks'] = 'frontend_cuda'
        tv = {**lp.get('topview', {}), **({'gpu_corners': True} if fe == 'gpu' else {})}
        p['landmark_params'] = dict(objects=dict(lp['objects']), topview=tv)
    elif fe != 'ref':
        raise ValueError(fe)
    p['live_frontend'] = dict(kind=p['landmarks'], **copy.deepcopy(p['landmark_params']))
    if engine == 'subf':
        p['gpu']['lookup'] = 'inplace:fmt=f32,sub=1'
        p['member_cap'] = 65536
        p['engine']['extra']['cell_cap'] = 256
    elif engine != 'U':
        raise ValueError(engine)
    for o in opts:
        if o not in OPTS:
            raise ValueError(f'unknown option {o}')
    if 'fast_nms' in opts:                   # radius suppression of the corners with one pair search (same corners)
        p['live_frontend']['fast_nms'] = True
    if 'lmrule_only' in opts:                # no decision of the vote before the count check (same answers)
        p['lmrule_only'] = True
    if 'lm_counts' in opts:                  # test-2 counts on the GPU (same answers)
        p['lm_counts'] = True
    if 'regroup_f32' in opts:                # regroup with a float32 test first (same members)
        p['regroup_f32'] = True
    if 'fit_once' in opts:                   # one fit per candidate for both vote grids (same keys)
        p['fit_once'] = True
    if 'overlap' in opts:                    # OpenCV corner step in a host thread beside the object stages (same landmarks)
        p['live_frontend']['overlap'] = True
    if 'views_one_wait' in opts:             # accumulation: one wait for the triple counts of all views (same pools)
        p['views_one_wait'] = True
    if 'mcap4' in opts:                      # member room 262,144 (no repeated back-end run; exact)
        p['member_cap'] = 262144
    return p


def map_dir(s, fe):
    return OUT / 'maps' / f'rt_{s}_{fe}' / 'map'


def make_ours(s, fe, engine, opts=()):
    from ellipse_recog.api import make_method
    p = ours_params(s, fe, engine, opts)
    return make_method(p.pop('method'), p)


def frame(uid, p):
    from ellipse_recog.api import Frame
    n = len(p)
    return Frame(uid, np.asarray(p, np.float32), np.zeros(n, np.float32), np.zeros(n, np.uint8),
                 np.zeros((1, 1, 3), np.uint8), np.eye(3), np.eye(4))


def cmd_build(a):
    from ellipse_recog.api import MapFrame
    q, D = SETS[a.set], dset(a.set)
    wd = map_dir(a.set, a.fe)
    if (wd / '.built').exists():
        print(f'{wd} built')
        return
    m = make_ours(a.set, a.fe, 'U')
    P = D.poses(q['mseq'])                                     # map builder: ground truth
    kf = Dm.keyframes(P, map_frames(a.set), 2.0)
    ex = m.extract

    def frames():
        for i in kf:
            uid = D.uid(q['mseq'], i)
            pts = np.zeros((0, 3), np.float32) if ex.path(uid).exists() else D.scan(q['mseq'], int(i))
            yield MapFrame(frame(uid, pts), P[i])
    wd.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    m.build_map(frames(), wd)
    t = time.perf_counter() - t0
    (wd / 'cost.json').write_text(json.dumps(dict(keyframes=len(kf), build_s=t, fe=a.fe)))
    (wd / '.built').write_text('ok')
    print(f'{a.set} {a.fe}: {len(kf)} keyframes, {t:.0f} s', flush=True)


def odometry(s):
    q, D = SETS[s], dset(s)
    import lc as L
    # one odometry for the whole chain, chosen explicitly (--odo stored|A; review finding 3)
    if q['odo'] == 'lc':
        return L.odometry(D, L.out_root(q['data']), q['qseq'], repair=L.selected_odo() == 'A')
    import xs
    z = np.load(L.odo_path(xs.out_root(q['data']), q['qseq'], 'npz'))    # GICP odometry (no ground truth)
    return z['rel']


STAGES = dict(triples=('pool_s', 'desc_s', 'select_s'), lookup=('lookup_s', 'attr_s'), vote=('fit_vote_s', 'vote_s'),
              fit=('pool_pairs_s', 'pooled_fit_s', 'regroup_s', 'group_s'), transfer=('transfer_s',))


def split(tm: dict, wall: float) -> dict:
    """Stages of one query (s): extraction (front-end wall), engine stages (CUDA events between the stage marks: the
    GPU timeline including idle gaps), host after the engine (result unpacking), count check and decision (the test2
    kernel and rule), total (wall of the whole call)."""
    out = dict(extraction=tm.get('frontend_s', 0.0))
    for k, keys in STAGES.items():
        out[k] = sum(float(tm.get(x, 0.0)) for x in keys)
    lm = float(tm.get('lmrule_s', 0.0))
    eng = float(tm.get('backend_s', 0.0)) - lm
    out['vote_decision'] = float(tm.get('vote_decide_s', 0.0))
    out['engine_host'] = max(eng - sum(out[k] for k in STAGES) - out['vote_decision'], 0.0)
    out['engine'] = eng
    out['count_decision'] = lm
    for keys in STAGES.values():                 # the engine stages one by one (CUDA events)
        for x in keys:
            if x in tm:
                out['k_' + x] = float(tm[x])
    out['total'] = wall
    return out


class Acc:
    """Ours with accumulation (lc.Accum, the same views and caps) with the live front-end; the earlier views'
    landmarks are kept from when they were the newest scan."""

    def __init__(self, m, s):
        import lc as L
        self.L, self.m, self.s = L, m, s
        self.acc = L.Accum(None, dset(s), SETS[s]['qseq'], odometry(s))
        self.lms = {}

    def prepare(self, i):
        D, q = dset(self.s), SETS[self.s]['qseq']
        for j in self.acc.views(i):
            if j not in self.lms:
                self.lms[j] = self.m.live.extract(frame(D.uid(q, j), D.scan(q, int(j))))

    def query(self, i, f):
        from ellipse_recog.landmarks.base import Landmarks
        m, A = self.m, self.acc
        t0 = time.perf_counter()
        m._frame_uid = f.uid
        parts = [m.live.extract(f)]
        fe = time.perf_counter() - t0
        for j in A.views(i):
            lj = self.lms[j]
            T = np.linalg.inv(A.P[i]) @ A.P[j]
            k = np.arange(len(lj))
            if lj.tag is not None:
                c = k[lj.tag == 1]
                c = c[np.argsort(-np.asarray(lj.saliency)[c], kind='stable')[:A.CAP]]
                k = np.sort(np.r_[k[lj.tag != 1], c])
            if sum(len(x) for x in parts) + len(k) > A.MAXQ:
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


def row_of(i, est, ts):
    d = est.debug
    r = dict(frame=int(i), est=None if est.T_map_lidar is None else [float(v) for v in np.asarray(est.T_map_lidar).ravel()],
             n_lm=int(d['n']) if 'n' in d else None, views=int(d.get('views', 1)),
             lm_score=np.asarray(d['lm_score']).tolist() if 'lm_score' in d else None,
             lm_pick=int(d['lm_pick']) if 'lm_pick' in d else None,
             lm_margin=float(d['lm_margin']) if 'lm_margin' in d else None,
             top_t=[float(v) for v in np.asarray(d['group_t'])[0]] if 'group_t' in d and len(d['group_t']) else None,
             top_yaw=float(d['group_yaw'][0]) if 'group_yaw' in d and len(d['group_yaw']) else None)
    if ts:
        r['t'] = {k: float(np.median([t[k] for t in ts])) for k in ts[0]}
    return r


def save(path: Path, rows, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    path.with_suffix('.meta.json').write_text(json.dumps(meta))
    if rows and 't' in rows[0]:
        st = {k: (1e3 * float(np.median([r['t'][k] for r in rows])), 1e3 * float(np.quantile([r['t'][k] for r in rows],
                                                                                              .9)))
              for k in rows[0]['t']}
        print(json.dumps({k: [round(v[0], 2), round(v[1], 2)] for k, v in st.items()}), flush=True)


def gpu_note():
    """Other GPU processes at this moment (a foreign job makes the times invalid)."""
    import subprocess
    try:
        out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        util = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:                                                  # noqa: BLE001
        return dict(error=str(e))
    me = str(os.getpid())
    return dict(util=util, others=[x for x in out if not x.startswith(me + ',')])


def cmd_ours(a):
    import torch
    q, D = SETS[a.set], dset(a.set)
    opts = tuple(o for o in a.opts.split(',') if o)
    m = make_ours(a.set, a.fe, a.engine, opts)
    wd = map_dir(a.set, a.fe)
    if not (wd / '.built').exists():
        raise SystemExit(f'{wd}: build the map first')
    m.load_map(wd)
    frames = query_frames(a.set, a.n)
    acc = Acc(m, a.set) if a.acc else None
    name = f'ours_{a.fe}_{a.engine}{"_acc" if a.acc else ""}{"_o" + "+".join(opts) if opts else ""}{a.tag}'
    out = OUT / 'runs' / a.set / f'{name}.jsonl'
    g0, load0 = gpu_note(), os.getloadavg()
    rows, t_run = [], time.perf_counter()
    for k, i in enumerate(frames):
        p = D.scan(q['qseq'], int(i))
        f = frame(D.uid(q['qseq'], i), p)
        if acc:
            acc.prepare(int(i))
        ts = []
        for rep in range(a.reps + 1):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            est = acc.query(int(i), f) if acc else m.localize(f)
            t1 = time.perf_counter()
            if rep or not a.reps:
                ts.append(split(est.timing, t1 - t0))
        rows.append(row_of(i, est, ts))
        if (k + 1) % 250 == 0:
            print(f'{k + 1} queries, {time.perf_counter() - t_run:.0f} s', flush=True)
    meta = dict(set=a.set, fe=a.fe, engine=a.engine, acc=a.acc, queries=len(rows), reps=a.reps,
                run_s=time.perf_counter() - t_run, load_before=load0, load_after=os.getloadavg(), gpu_before=g0,
                gpu_after=gpu_note(), repeats=int(getattr(m.backend, 'repeats', 0)),
                params=ours_params(a.set, a.fe, a.engine, opts))
    save(out, rows, meta)
    print(f'{name} {a.set}: {len(rows)} queries, {sum(r["est"] is not None for r in rows)} with a pick', flush=True)


# ---- baselines ------------------------------------------------------------------------------------------------------
def table(s, name):
    """The stored table of the baseline (lc.Table) for the map of the set; n = entries the query may see."""
    import lc as L
    q, D = SETS[s], dset(s)
    root = Dm.OUT / q['bev']
    t = L.Table(name)
    if q['data'] == 'kitti':
        t.ensure_entries(D, root / 'desc' / name / q['mseq'], q['mseq'], np.arange(D.n(q['mseq'])))
        return t, len(map_frames(s))
    ent = D.sampled(q['mseq'])
    t.ensure_entries(D, root / 'desc' / name / q['mseq'], q['mseq'], ent)
    return t, len(ent)


def bev_query(m, p, n):
    """BEVPlace.localize (methods/bevplace.py, top_k 1) on the first n entries, stage by stage: top-view image and
    FAST key points (processor), network (GPU), retrieval, check of the first candidate with its local features."""
    import torch
    from ellipse_recog.methods.bevplace import describe, rigid_ransac
    P = m.params
    t0 = time.perf_counter()
    img, kp = m._front(frame('q', p))
    t1 = time.perf_counter()
    g, local = describe([img], P['weights'])
    k = torch.from_numpy(kp).cuda()
    dq = local[0][:, k[:, 0], k[:, 1]].T.contiguous()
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
    cnt, Rt, c = best
    T = None
    if Rt is not None:
        T_kq = np.eye(4)
        T_kq[:2, :2], T_kq[:2, 3] = Rt
        T = m.poses[c] @ T_kq
    return T, cnt, dict(image=t1 - t0, network=t2 - t1, retrieval=t3 - t2, check=t4 - t3, total=t4 - t0)


def cmd_bev(a):
    import torch
    q, D = SETS[a.set], dset(a.set)
    t, n = table(a.set, 'bevplace')
    m = t.a.m
    frames = query_frames(a.set, a.n)
    g0, load0 = gpu_note(), os.getloadavg()
    rows, t_run = [], time.perf_counter()
    for i in frames:
        p = D.scan(q['qseq'], int(i))
        ts = []
        for rep in range(a.reps + 1):
            torch.cuda.synchronize()
            T, cnt, tm = bev_query(m, p, n)
            if rep or not a.reps:
                ts.append(tm)
        rows.append(dict(frame=int(i), est=None if T is None else [float(v) for v in T.ravel()], score=int(cnt),
                         t={k: float(np.median([x[k] for x in ts])) for k in ts[0]}))
    save(OUT / 'runs' / a.set / f'bev{a.tag}.jsonl', rows, dict(set=a.set, queries=len(rows), reps=a.reps,
                                                                 entries=n, run_s=time.perf_counter() - t_run,
                                                                 load_before=load0, load_after=os.getloadavg(),
                                                                 gpu_before=g0, gpu_after=gpu_note()))


def cmd_sc(a):
    q, D = SETS[a.set], dset(a.set)
    t, n = table(a.set, 'sc')
    frames = query_frames(a.set, a.n)
    load0 = os.getloadavg()
    rows, t_run = [], time.perf_counter()
    for i in frames:
        p = D.scan(q['qseq'], int(i))
        ts = []
        for rep in range(a.reps + 1):
            t0 = time.perf_counter()
            r = t.query(p, n)
            t1 = time.perf_counter()
            if rep or not a.reps:
                ts.append(dict(descriptor=r['t_desc'], retrieval=r['t_retr'], check=r['t_pose'], total=t1 - t0))
        rows.append(dict(frame=int(i), est=None if r['T'] is None else [float(v) for v in np.asarray(r['T']).ravel()],
                         score=r['score'], t={k: float(np.median([x[k] for x in ts])) for k in ts[0]}))
    save(OUT / 'runs' / a.set / f'sc{a.tag}.jsonl', rows, dict(set=a.set, queries=len(rows), reps=a.reps, entries=n,
                                                                run_s=time.perf_counter() - t_run, load_before=load0,
                                                                load_after=os.getloadavg()))


# ---- copies and waits -----------------------------------------------------------------------------------------------
def cmd_copies(a):
    """Host-device copies, fills and waits per query of ours (torch profiler with CUDA activity: the CuPy and PyTorch
    work of the process), single scan; the mean per query over --n queries after one warm-up query."""
    import torch
    from torch.profiler import ProfilerActivity, profile
    q, D = SETS[a.set], dset(a.set)
    opts = tuple(o for o in a.opts.split(',') if o)
    m = make_ours(a.set, a.fe, a.engine, opts)
    m.load_map(map_dir(a.set, a.fe))
    frames = query_frames(a.set, a.n)
    fs = [frame(D.uid(q['qseq'], i), D.scan(q['qseq'], int(i))) for i in frames]
    m.localize(fs[0])
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for f in fs:
            m.localize(f)
        torch.cuda.synchronize()
    cnt, dur = {}, {}
    for e in prof.events():
        nm = e.name
        key = None
        if 'Memcpy HtoD' in nm or nm.startswith('Memcpy HtoD'):
            key = 'copy_h2d'
        elif 'Memcpy DtoH' in nm:
            key = 'copy_d2h'
        elif 'Memcpy DtoD' in nm:
            key = 'copy_d2d'
        elif nm.startswith('Memset'):
            key = 'fill'
        elif nm in ('cudaStreamSynchronize', 'cudaDeviceSynchronize', 'cudaEventSynchronize'):
            key = 'wait_' + nm[4:]
        elif nm in ('cudaMemcpyAsync', 'cudaMemcpy'):
            key = 'api_' + nm
        elif nm in ('cudaLaunchKernel', 'cuLaunchKernel', 'cudaLaunchKernelExC', 'cuLaunchKernelEx'):
            key = 'launch'
        if key:
            cnt[key] = cnt.get(key, 0) + 1
            dur[key] = dur.get(key, 0.0) + e.device_time_total / 1e3 if key.startswith(('copy', 'fill')) else \
                dur.get(key, 0.0) + e.cpu_time_total / 1e3
    n = len(fs)
    res = dict(set=a.set, fe=a.fe, engine=a.engine, queries=n,
               per_query={k: dict(count=cnt[k] / n, ms=dur.get(k, 0.0) / n) for k in sorted(cnt)})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'copies_{a.set}_{a.fe}_{a.engine}{"_o" + "+".join(opts) if opts else ""}{a.tag}.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)


# ---- evaluation (ground truth) --------------------------------------------------------------------------------------
def classify(s, frame_, est, accept=True):
    """found (2 m, 5 deg) / near (within 15 m) / wrong (beyond 15 m) / none."""
    if est is None or not accept:
        return 'none'
    T = dset(s).poses(SETS[s]['qseq'])[frame_]
    E = np.asarray(est).reshape(4, 4)
    dt = np.linalg.norm(E[:3, 3] - T[:3, 3])
    dy = abs((np.arctan2(E[1, 0], E[0, 0]) - np.arctan2(T[1, 0], T[0, 0]) + np.pi) % (2 * np.pi) - np.pi)
    return 'found' if dt <= 2 and np.degrees(dy) <= 5 else ('near' if dt <= 15 else 'wrong')


def decide(r, pair):
    """The frozen pair on a stored row: the pick's score >= theta and lead >= delta."""
    sc = r.get('lm_score', r.get('score'))
    if sc is None or r.get('est') is None:
        return False
    pick = r.get('lm_pick', r.get('pick'))
    lead = r.get('lm_margin', r.get('margin'))
    return bool(sc[pick] >= pair['theta'] and lead >= pair['delta'])


def counts(s, rows, pair):
    c = dict(found=0, near=0, wrong=0, none=0)
    for r in rows:
        c[classify(s, r['frame'], r['est'], decide(r, pair))] += 1
    return c


def load_rows(path, seq=None):
    rows = [json.loads(x) for x in open(path)]
    if seq is not None:
        rows = [r for r in rows if r.get('seq', seq) == seq]
    return rows


def cmd_answers(a):
    pairs = json.loads((Dm.OUT / 'unified_frozen.json').read_text())
    res = {}
    for s in ([a.set] if a.set else SETS):
        q = SETS[s]
        ref = load_rows(REF[s], q['qseq']) if REF[s].exists() else []
        refd = {r['frame']: r for r in ref}
        for f in sorted((OUT / 'runs' / s).glob('*.jsonl')):
            rows = load_rows(f)
            acc = '_acc' in f.stem
            pair = pairs[f'ours_{"ua" if acc else "u"}/{q["pair"]}'] if f.stem.startswith('ours') else None
            if pair is None:
                thr = dict(bev=dict(kitti=0, nclt=28, mulran=0)).get(f.stem.split('_')[0], {}).get(s)
                c = dict(found=0, near=0, wrong=0, none=0)
                for r in rows:
                    c[classify(s, r['frame'], r['est'], True)] += 1
                res[f'{s}/{f.stem}'] = dict(queries=len(rows), no_threshold=c, note=f'threshold not applied ({thr})')
                continue
            c = counts(s, rows, pair)
            e = dict(queries=len(rows), **c)
            if ref and not acc:                                   # the stored run on the same queries
                same = [refd[r['frame']] for r in rows if r['frame'] in refd]
                if len(same) == len(rows):
                    e['stored'] = counts(s, same, pair)
                    a_ = [classify(s, r['frame'], r['est'], decide(r, pair)) for r in rows]
                    b_ = [classify(s, x['frame'], x['est'], decide(x, pair)) for x in same]
                    e['changed'] = int(sum(x != y for x, y in zip(a_, b_)))
                    tr = {}
                    for x, y in zip(b_, a_):
                        if x != y:
                            tr[f'{x}->{y}'] = tr.get(f'{x}->{y}', 0) + 1
                    e['changes'] = tr
                    e['new_wrong'] = int(sum(x == 'wrong' and y != 'wrong' for x, y in zip(a_, b_)))
            res[f'{s}/{f.stem}'] = e
    for k, v in res.items():
        print(k, json.dumps(v))
    (OUT / f'answers{a.tag}.json').write_text(json.dumps(res, indent=1))


def cmd_same(a):
    """Row by row: the answers (pose within 1e-9, test2 scores, pick and lead) of two runs of a set (``--runs A,B``)."""
    x, y = (load_rows(OUT / 'runs' / a.set / f'{r}.jsonl') for r in a.runs.split(','))
    yd = {r['frame']: r for r in y}
    same = 0
    for r in x:
        o = yd.get(r['frame'])
        if o is None:
            continue
        e = (r['est'] is None) == (o['est'] is None) and (r['est'] is None or np.allclose(r['est'], o['est'], rtol=0,
                                                                                            atol=1e-9))
        e = e and r.get('lm_score') == o.get('lm_score') and r.get('lm_pick') == o.get('lm_pick') and \
            r.get('lm_margin') == o.get('lm_margin')
        same += bool(e)
    print(f'{a.set} {a.runs}: {same} of {len(x)} rows equal ({len(yd)} in the second run)', flush=True)


# ---- table ----------------------------------------------------------------------------------------------------------
def stat(rows, k):
    v = [r['t'][k] for r in rows if k in r.get('t', {})]
    return (1e3 * float(np.median(v)), 1e3 * float(np.quantile(v, .9))) if v else None


def cmd_table(a):
    lines = []
    cols = ('extraction', 'triples', 'lookup', 'vote', 'fit', 'transfer', 'engine_host', 'vote_decision',
            'count_decision', 'total')
    for s in SETS:
        for f in sorted((OUT / 'runs' / s).glob(f'*{a.tag}.jsonl')):
            rows = load_rows(f)
            if not rows or 't' not in rows[0]:
                continue
            meta = json.loads(f.with_suffix('.meta.json').read_text())
            ks = cols if f.stem.startswith('ours') else tuple(rows[0]['t'])
            cell = '; '.join(f'{k} {stat(rows, k)[0]:.2f} / {stat(rows, k)[1]:.2f}' for k in ks if stat(rows, k))
            lines.append(f'| {s} | {f.stem} | {len(rows)} | {cell} | load {meta["load_before"][0]:.1f} -> '
                         f'{meta["load_after"][0]:.1f}; GPU others {len(meta.get("gpu_before", {}).get("others", []))} |')
    txt = '| set | row | queries | stages, median / p90 ms | notes |\n|---|---|---|---|---|\n' + '\n'.join(lines)
    (OUT / f'table{a.tag}.md').write_text(txt + '\n')
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['build', 'ours', 'bev', 'sc', 'copies', 'answers', 'same',
                                        'table'])
    ap.add_argument('--set', default='')
    ap.add_argument('--fe', default='gpu', choices=['gpu', 'gpuh', 'ref'])
    ap.add_argument('--engine', default='subf', choices=['U', 'subf'])
    ap.add_argument('--n', type=int, default=0)
    ap.add_argument('--reps', type=int, default=0)
    ap.add_argument('--acc', action='store_true')
    ap.add_argument('--odo', choices=['stored', 'A'], default=None, help='odometry of the accumulated query (explicit)')
    ap.add_argument('--tag', default='')
    ap.add_argument('--runs', default='', help='same: two run names of the set, comma separated')
    ap.add_argument('--opts', default='', help=f'ours: options of the chain, comma separated ({", ".join(OPTS)})')
    a = ap.parse_args()
    if a.odo:
        import lc as L
        L.select_odo(a.odo)
    globals()[f'cmd_{a.cmd}'](a)


if __name__ == '__main__':
    main()
