"""Profile and timing of the engine and the decision of the final design (docs/runtime_engine.md).

  profile.py time --set S [--n 300] [--reps 3] [--acc] [--opts a,b] [--tag T]
  profile.py prof --set S [--n 30] [--acc] [--opts a,b] [--tag T]      torch profiler: kernels, copies, waits

Sets (development only): k13 = KITTI 13 queries (the 300 of data/work/cleanup/regress.py) against the own map of the
scale-lookup bench; k13j100 = the same queries against the joint map of 100 km (own map + 21 parts, docs/key_ablation.md
section 2). Method = final design ``ours_uf`` (configs/lidar_benchmarks/unified.toml, ``ours_uf_car``).
--acc: the accumulated query (lc.Accum: query scan plus one earlier scan per 10 m back to 60 m, stored GICP odometry of
KITTI 13, as the regression).

Landmarks are computed once before the clock and kept in memory (the front-end is not part of this study); the
earlier scans of the accumulated query come from that memory, as on the robot. Per query: one warm-up run, then
``reps`` timed runs; the median per query. Times: wall time of the call (host clock around the method's query), the
engine stages from the CUDA events of ``backend_tri._Clock`` and the decision stages of ``ours_gpu``.
--opts: speed options of ours_gpu (lm_counts, regroup_f32, fit_once, views_one_wait, lmrule_only) and of this branch.
Output: rows (answers and times) in OUT/<set>/<tag>.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

OUT = Path(os.environ.get('RTE_OUT', '/media/leonard/T9/ellipse-recog/runtime_engine/profile'))
# landmark cache of the main checkout, read only (MemEx never writes; a frame without a cache file is extracted live)
os.environ['WORK_ROOT'] = os.environ.get('RTE_WORK', '/home/leonard/git/ellipse-recog/data/work')
W = Path(__file__).resolve().parents[2]
for p in ('scripts/kitti_baselines', 'scripts/spires_baselines', 'scripts/lidar_benchmarks', 'src'):
    sys.path.insert(0, str(W / p))

import numpy as np  # noqa: E402

MAIN = Path('/home/leonard/git/ellipse-recog')
DEMOS = MAIN / 'data' / 'work' / 'demos'
SETS = {
    'k13': DEMOS / 'scale_lookup' / 'parts' / 'ours_u_kitti' / 'ours_u_kitti_own_k13' / 'map',
    'k13j100': DEMOS / 'scale_lookup' / 'maps' / 'ours_u' / 'ours_u_k13_all_100' / 'map',
    'n0526': DEMOS / 'mapsize' / 'parts' / 'ours_u_nclt' / 'ours_u_nclt_own_nclt0204' / 'map',
}
STAGES = ('pool_s', 'desc_s', 'lookup_s', 'fit_vote_s', 'vote_s', 'pool_pairs_s', 'pooled_fit_s', 'regroup_s',
          'group_s', 'transfer_s', 'batch_s', 'vote_decide_s', 'lmrule_s', 'backend_s')


class MemEx:
    """The method's extractor with the landmarks of every frame kept in memory after the first call: read from the
    landmark cache when its file exists, else extracted live from the scan (``scan_of(uid)``) without writing."""

    def __init__(self, inner, scan_of):
        self.inner, self.mem, self.scan_of = inner, {}, scan_of

    def __call__(self, frame):
        lm = self.mem.get(frame.uid)
        if lm is None:
            if self.inner.path(frame.uid).exists():
                lm = self.inner(frame)
            else:
                raise SystemExit(f'{frame.uid}: no landmark cache')
            self.mem[frame.uid] = lm
        return lm

    def __getattr__(self, k):
        return getattr(self.inner, k)


def num(v):
    if v is None:
        return None
    a = np.asarray(v)
    return a.astype(float).tolist() if a.dtype.kind in 'fiub' else str(v)


def rec(r):
    keep = ('T', 'score', 'count', 'count_far', 'log10_nfa', 'top_t', 'top_yaw', 'n_lm', 'lm_score', 'lm_pick',
            'lm_margin', 'views')
    return {k: num(r.get(k)) for k in keep if k in r}


def apply_opts(m, opts):
    """Speed options (each gives the same answers; docs/runtime_cuda.md section 10 and this branch)."""
    mm, be = m.m, m.m.backend
    for o in opts:
        if o.startswith('no_'):                         # switch an option of the config off (gain of the code alone)
            o = o[3:]
            assert o in ('lm_counts', 'regroup_f32', 'fit_once', 'views_one_wait'), o
            setattr(mm if o == 'lm_counts' else be, o, False)
        elif o == 'lm_counts':
            mm.lm_counts = True
        elif o == 'lmrule_only':
            mm.lmrule_only = True
        elif o in ('regroup_f32', 'fit_once', 'views_one_wait'):
            setattr(be, o, True)
        elif o:
            raise ValueError(f'unknown option {o!r}')


def setup(a):
    import data as Dm
    import kitti as K
    import lc as L
    data = 'nclt' if a.set == 'n0526' else 'kitti'
    seq = '2012-05-26' if data == 'nclt' else '13'
    m = L.unified('ours_uf', data)
    t0 = time.perf_counter()
    m.load(SETS[a.set])
    load_s = time.perf_counter() - t0
    apply_opts(m, [o for o in a.opts.split(',') if o])
    D = Dm.dataset(data)
    m.m.extract = MemEx(m.m.extract, lambda uid: None)      # every frame of these sets is in the landmark cache
    q = K.query_frames(seq) if data == 'kitti' else D.sampled(seq)      # the queries of data/work/cleanup/regress.py
    q = q[np.linspace(0, len(q) - 1, 300).astype(int)]
    if a.n < 300:
        q = q[np.linspace(0, len(q) - 1, a.n).astype(int)]
    acc = None
    if a.acc:
        if data == 'kitti':
            rel = np.load(DEMOS / 'lidar_benchmarks' / 'kitti_lc' / 'kf' / '13' / 'rel.npy')
        else:
            rel = np.load(DEMOS / 'lidar_benchmarks' / 'nclt_xs' / 'kf' / seq / 'rel.npz')['rel']
        ex = m.m.extract

        class ViewD:                               # earlier scans: no read when their landmarks are in memory
            def uid(self, s, j):
                return D.uid(s, j)

            def scan(self, s, j):
                return np.zeros((0, 3), np.float32)
        acc = L.Accum(m, ViewD(), seq, rel)
    def call(i):
        p = np.zeros((0, 3), np.float32)
        return acc.query(int(i), p, D.uid(seq, i)) if acc else m.query(p, D.uid(seq, i))
    return m, q, call, load_s


def cmd_time(a):
    import torch
    m, q, call, load_s = setup(a)
    for i in q:                                    # landmarks into memory, kernels warm
        call(i)
    rows = []
    for i in q:
        call(i)
        walls, tms = [], []
        for _ in range(a.reps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            r = call(i)
            walls.append(time.perf_counter() - t0)
            tms.append(r.get('timing', {}))
        k = int(np.argsort(walls)[len(walls) // 2])
        st = {s: float(np.median([t.get(s, np.nan) for t in tms])) for s in STAGES}
        rows.append(dict(frame=int(i), wall_s=float(np.median(walls)), stages=st, **rec(r)))
        del k
    OUT.joinpath(a.set).mkdir(parents=True, exist_ok=True)
    f = OUT / a.set / f'{a.tag or "time"}{"_acc" if a.acc else ""}.jsonl'
    with open(f, 'w') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')
    w = np.array([r['wall_s'] for r in rows]) * 1e3
    print(f'{a.set} acc={a.acc} opts={a.opts}: load {load_s:.1f} s; wall median {np.median(w):.2f} ms, '
          f'90% {np.quantile(w, 0.9):.2f} ms; {len(rows)} queries -> {f}', flush=True)
    for s in STAGES:
        v = np.array([r['stages'][s] for r in rows]) * 1e3
        if np.isfinite(v).any():
            print(f'  {s:14s} median {np.nanmedian(v):7.3f}  90% {np.nanquantile(v, 0.9):7.3f}  mean {np.nanmean(v):7.3f}')


def cmd_prof(a):
    import torch
    from torch.profiler import ProfilerActivity, profile
    m, q, call, _ = setup(a)
    for i in q:
        call(i)
    for i in q:
        call(i)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for i in q:
            call(i)
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    ev = prof.key_averages()
    n = len(q)
    kern = [e for e in ev if e.device_type is not None and str(e.device_type).endswith('CUDA')]
    rows = []
    for e in ev:
        rows.append(dict(name=e.key, count=e.count, cpu_total_us=e.cpu_time_total, self_cpu_us=e.self_cpu_time_total,
                         dev_total_us=getattr(e, 'device_time_total', getattr(e, 'cuda_time_total', 0)),
                         self_dev_us=getattr(e, 'self_device_time_total', getattr(e, 'self_cuda_time_total', 0))))
    del kern
    OUT.joinpath(a.set).mkdir(parents=True, exist_ok=True)
    f = OUT / a.set / f'{a.tag or "prof"}{"_acc" if a.acc else ""}_prof.json'
    f.write_text(json.dumps(dict(n=n, wall_s=wall, rows=rows)))
    txt = ev.table(sort_by='self_cuda_time_total', row_limit=40)
    txt2 = ev.table(sort_by='self_cpu_time_total', row_limit=40)
    f.with_suffix('.txt').write_text(f'{n} queries, wall {wall:.3f} s\n\n' + txt + '\n\n' + txt2)
    print(f'{n} queries, wall {1e3 * wall / n:.2f} ms per query (with the profiler) -> {f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['time', 'prof', 'cprof'])
    ap.add_argument('--set', default='k13', choices=sorted(SETS))
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--acc', action='store_true')
    ap.add_argument('--opts', default='')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    {'time': cmd_time, 'prof': cmd_prof, 'cprof': cmd_cprof}[a.cmd](a)


def cmd_cprof(a):
    """Host profile (cProfile) of the timed calls."""
    import cProfile
    import pstats
    m, q, call, _ = setup(a)
    for i in q:
        call(i)
    pr = cProfile.Profile()
    pr.enable()
    for _ in range(3):
        for i in q:
            call(i)
    pr.disable()
    OUT.joinpath(a.set).mkdir(parents=True, exist_ok=True)
    f = OUT / a.set / f'{a.tag or "cprof"}{"_acc" if a.acc else ""}_cprof.txt'
    with open(f, 'w') as fh:
        st = pstats.Stats(pr, stream=fh)
        st.sort_stats('tottime').print_stats(45)
        st.sort_stats('cumulative').print_stats(60)
    print(f)


if __name__ == '__main__':
    main()
