"""Our frozen LiDAR method on the protocol of Outram (Yin et al., ICRA 2024; docs/outram_protocol.md).

Map sequences MulRan DCC03 and KAIST02 (2 m keyframes, the map builder of the final design); queries every scan of
DCC01 / DCC02 (map DCC03) and KAIST01 / KAIST03 (map KAIST02); one scan per query (ours_uf) or the accumulated query
(ours_ufa, earlier scans of the same drive by scan-to-scan odometry). Nothing of the method changes: the runners of
scripts/lidar_benchmarks (lc.unified, lc.Accum, map_null.run_views) are called as they are.

  run.py build   --map DCC03                          build the map (on the T9)
  run.py query   --pair DCC01:DCC03 --method ours_uf [--chunk i/n] [--sample N --tag _time --nocache]
  run.py mapstat --map DCC03 --mode final|final_accr  map-only statistics of the decision (map_null.py accstep)

Ground truth: map builder (keyframe poses) and the map-only step (map poses) only; the queries read none.
Outputs: OP/maps, OP/runs/<method>/<qseq>_<mseq><tag>.jsonl, OP/map_null/<mode>/<key>.npz, OP/kf (odometry).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts' / 'lidar_benchmarks'))
import data as Dm  # noqa: E402
import lc as L  # noqa: E402

OP = Path(os.environ.get('OUTRAM_ROOT', '/media/leonard/T9/ellipse-recog/outram_protocol'))
PAIRS = {'DCC01': 'DCC03', 'DCC02': 'DCC03', 'KAIST01': 'KAIST02', 'KAIST03': 'KAIST02'}
OLD_REL = (Dm.OUT / 'mulran_xs' / 'kf', Dm.OUT / 'mulran_kf' / 'kf')      # odometry of earlier runs (same function)


MIRROR = OP / 'mulran'          # copies of the scans this study reads (the NAS gives about 0.4-2.5 s per serial read)


def _scan(self, s, i):
    """Mulran.scan, reading the copy on the T9 when it exists (same bytes, same filter)."""
    st = int(self.frames(s)['stamp'][i])
    f = MIRROR / s / 'Ouster' / f'{st}.bin'
    p = np.fromfile(f if f.exists() else self.ROOT / s / 'Ouster' / f'{st}.bin', np.float32).reshape(-1, 4)[:, :3]
    return p[np.linalg.norm(p, axis=1) > 1.0]


Dm.Mulran.scan = _scan


def prefetch(D, pairs, workers=8):
    """Copy the scans needed by the runs (frames without a landmark cache entry) in parallel to the T9."""
    ex = L.unified('ours_uf', 'mulran').m.extract
    todo = []
    for s in pairs:
        for i in range(D.n(s)):
            if ex.path(D.uid(s, i)).exists():
                continue
            st = int(D.frames(s)['stamp'][i])
            f = MIRROR / s / 'Ouster' / f'{st}.bin'
            if not f.exists():
                todo.append((D.ROOT / s / 'Ouster' / f'{st}.bin', f))
    copy_list(todo, workers)


def copy_list(todo, workers=8):
    import shutil
    from concurrent.futures import ThreadPoolExecutor

    def cp(x):
        x[1].parent.mkdir(parents=True, exist_ok=True)
        tmp = x[1].with_suffix('.part')
        shutil.copyfile(x[0], tmp)
        tmp.rename(x[1])
    t0 = time.perf_counter()
    with ThreadPoolExecutor(workers) as p:
        list(p.map(cp, todo))
    print(f'copied {len(todo)} scans in {time.perf_counter() - t0:.0f} s', flush=True)


def map_dir(mseq: str) -> Path:
    return OP / 'maps' / 'ours_u' / f'ours_u_{mseq}' / 'map'


def build(D, mseq, m=None):
    wd = map_dir(mseq)
    if (wd / '.built').exists():
        return wd
    m = m or L.unified('ours_uf', 'mulran')
    kf = Dm.keyframes(D.poses(mseq), np.arange(D.n(mseq)), 2.0)
    t = m.build(D, mseq, kf, wd)
    print(f'map {mseq}: {len(kf)} keyframes, built in {t:.0f} s', flush=True)
    return wd


class CachedScans:
    """The data set with empty scans where the landmark cache of the frame exists (the extractor then reads the
    cache, which also returns the stored extraction time); avoids reading 1 MB per scan from the NAS."""

    def __init__(self, D, ex):
        self.D, self.ex = D, ex

    def __getattr__(self, k):
        return getattr(self.D, k)

    def scan(self, seq, i):
        if self.ex.path(self.D.uid(seq, i)).exists():
            return np.zeros((0, 3), np.float32)
        return self.D.scan(seq, i)


def odometry(D, seq):
    """rel[j] = T_{j <- j-1} for every frame (xs.odometry_at: scan-to-scan GICP, no ground truth); steps computed by
    the earlier runs are taken from their files, the missing ones computed here (same settings)."""
    f = OP / 'kf' / seq / 'rel.npz'
    n = D.n(seq)
    need = np.arange(1, n)
    if f.exists():
        z = np.load(f)
        if np.isin(need, z['done']).all():
            return z['rel']
    rel, done = np.tile(np.eye(4), (n, 1, 1)), np.zeros(0, int)
    for r in OLD_REL:
        g = r / seq / 'rel.npz'
        if g.exists():
            z = np.load(g)
            new = np.setdiff1d(z['done'], done)
            rel[new] = z['rel'][new]
            done = np.union1d(done, new)
    miss = np.setdiff1d(need, done)
    import small_gicp
    t0 = time.perf_counter()
    prev_j, prev, init = -2, None, np.eye(4)
    for j in miss:
        if prev_j != j - 1:
            prev = D.scan(seq, j - 1).astype(np.float64)
            init = np.eye(4)
        cur = D.scan(seq, j).astype(np.float64)
        r = small_gicp.align(cur, prev, init, registration_type='GICP', downsampling_resolution=0.25,
                             max_correspondence_distance=1.0, num_threads=3, max_iterations=30)
        rel[j] = np.asarray(r.T_target_source)
        init, prev, prev_j = rel[j], cur, j
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, rel=rel, done=np.union1d(done, miss))
    (f.parent / 'odometry.json').write_text(json.dumps(dict(reused=int(len(done)), computed=int(len(miss)),
                                                            s=time.perf_counter() - t0)))
    print(f'odometry {seq}: {len(done)} steps reused, {len(miss)} computed', flush=True)
    return rel


def cmd_prefetch(a):
    D = Dm.dataset('mulran')
    prefetch(D, list(RN_PAIRS_ALL))
    todo = []                          # the frames of the timing passes (extraction runs there; read before timing)
    for s in PAIRS:
        q = np.arange(D.n(s))
        for i in q[np.linspace(0, len(q) - 1, min(400, len(q))).astype(int)]:
            st = int(D.frames(s)['stamp'][i])
            f = MIRROR / s / 'Ouster' / f'{st}.bin'
            if not f.exists():
                todo.append((D.ROOT / s / 'Ouster' / f'{st}.bin', f))
    copy_list(todo)


RN_PAIRS_ALL = ('DCC01', 'DCC02', 'KAIST01', 'KAIST03', 'DCC03', 'KAIST02')


def cmd_build(a):
    build(Dm.dataset('mulran'), a.map)


def cmd_query(a):
    import xs as X
    D = Dm.dataset('mulran')
    qseq, mseq = a.pair.split(':')
    assert PAIRS[qseq] == mseq
    out = OP / 'runs' / a.method / f'{qseq}_{mseq}{a.tag}{"_c" + a.chunk.replace("/", "of") if a.chunk else ""}.jsonl'
    if out.exists():
        print('exists', out, flush=True)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    m = L.unified(a.method, 'mulran')
    wd = build(D, mseq, m)
    t_load = m.load(wd)
    ex = m.m.extract
    src_dir = ex.dir
    if a.nocache:                      # timing pass: the extractor runs on the query scan (empty cache folder); the
        ex.dir = Path(tempfile.mkdtemp(prefix='lm-', dir=OP))   # earlier scans of the accumulation stay cached (robot)
    DQ = CachedScans(D, ex)
    q = np.arange(D.n(qseq))           # every scan of the query drive
    if a.chunk:
        ci, cn = (int(v) for v in a.chunk.split('/'))
        q = np.array_split(q, cn)[ci]
    if a.sample:
        q = q[np.linspace(0, len(q) - 1, min(a.sample, len(q))).astype(int)]
    acc = L.Accum(m, DQ, qseq, odometry(D, qseq)) if a.method == 'ours_ufa' else None
    nkf = len(np.load(wd / 'landmarks.npz')['keyframes'])
    row = X.Row(argparse.Namespace(method=a.method, data='mulran'), qseq, 'mulran', mseq, 'own')
    rows, t0 = [], time.perf_counter()
    for k, i in enumerate(q):
        if a.nocache and acc is not None:          # earlier scans: copied into the cache before the timed call
            import shutil
            for j in acc.views(int(i)):
                u = D.uid(qseq, j)
                if (src_dir / u[:2] / f'{u}.npz').exists() and not ex.path(u).exists():
                    ex.path(u).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(src_dir / u[:2] / f'{u}.npz', ex.path(u))
        p = DQ.scan(qseq, int(i))
        t1 = time.perf_counter()
        res = acc.query(int(i), p, D.uid(qseq, i)) if acc is not None else m.query(p, D.uid(qseq, i))
        rows.append(row(i, res, time.perf_counter() - t1, map_load_s=t_load, map_entries=nkf))
        if k % 1000 == 0:
            print(f'{qseq} {k}/{len(q)} {time.perf_counter() - t0:.0f} s', flush=True)
    with open(out, 'w') as f:
        for x in rows:
            f.write(json.dumps(x, default=L._js) + '\n')
    out.with_suffix('.meta.json').write_text(json.dumps(dict(load=os.getloadavg(), queries=len(rows),
                                                             s=time.perf_counter() - t0)))
    print(f'{a.method} {qseq} -> {mseq}: {len(rows)} queries, median {1e3 * np.median([x["wall_s"] for x in rows]):.1f} ms',
          flush=True)
    if a.nocache:
        import shutil
        shutil.rmtree(ex.dir, ignore_errors=True)


def cmd_mapstat(a):
    """map_null.py accstep on these maps: every view of the map as a query against the same map ('final': single
    views; 'final_accr': accumulated views built like a real query)."""
    import map_null as MN
    D = Dm.dataset('mulran')
    meth, accum = MN.MODE_METHOD[a.mode]
    wd = map_dir(a.map)
    out = OP / 'map_null' / a.mode / f'ours_u_{a.map}.npz'
    if out.exists():
        return
    lcm = L.unified(meth, 'mulran')
    lcm.m.lmrule['top'] = 50
    t0 = time.perf_counter()
    lcm.load(wd)
    raw = None
    if accum == 'raw':
        raw = MN.raw_fn(lcm, D, a.map, Dm.keyframes(D.poses(a.map), np.arange(D.n(a.map)), 2.0), wd)
    nrun, dt = MN.run_views(lcm.m, wd, out, tag=a.mode, accum=accum, raw=raw)
    print(f'{a.mode} {a.map}: {nrun} views in {dt:.1f} s (load {time.perf_counter() - t0 - dt:.1f} s)', flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('prefetch')
    b = sp.add_parser('build')
    b.add_argument('--map', required=True)
    b = sp.add_parser('query')
    b.add_argument('--pair', required=True)
    b.add_argument('--method', required=True, choices=('ours_uf', 'ours_ufa'))
    b.add_argument('--chunk', default='')
    b.add_argument('--sample', type=int, default=0)
    b.add_argument('--tag', default='')
    b.add_argument('--nocache', action='store_true')
    b = sp.add_parser('mapstat')
    b.add_argument('--map', required=True)
    b.add_argument('--mode', required=True, choices=('final', 'final_accr'))
    a = ap.parse_args()
    dict(prefetch=cmd_prefetch, build=cmd_build, query=cmd_query, mapstat=cmd_mapstat)[a.cmd](a)


if __name__ == '__main__':
    main()
