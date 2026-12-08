"""Training and validation data of the query-triple selector (docs/selector.md). Development data only.

  seldata.py maps   --sets k07,k09,...      own maps of the training sets (2 m keyframes, U of the data set)
  seldata.py labels --sets k07,...,k13,n0526  per query: the whole ranked pool of query triples, their features, the map
                                          entries read, the lookup candidates and the label (ORACLE)

Training sets (each a single drive: map = 2 m keyframes of the frames more than ``gap`` s before frame ``split``;
queries = frames from ``split`` on, one per metre, within 5 m of a map keyframe, at most 400 evenly spread): KITTI 07,
09, 15, 16, 18; NCLT 2012-08-20; MulRan Riverside01, Riverside03. Validation sets (never trained on): k13 and n0526 of
the size bench (scripts/scale_lookup/bench.py), their own maps. No test sequence is read.

Label (ORACLE, ground truth of development queries; never reaches a method): a query triple is "found again" when
the lookup (variant of the size bench: sub-cell order, stored descriptors, 256 entries per sub-cell, radius 0.8 m)
returns at least one map triple whose three landmarks lie within 1.0 m of the triple's three landmarks moved by the
true pose (the same rule as docs/tuple_selectivity.md 2.1). Cost: the map entries the lookup reads for the triple
(``reads``) and the candidates it returns (``ncand``, chance candidates but for the few true ones).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# the shared caches of the main checkout (a job started from a worktree would write into the worktree)
os.environ.setdefault('WORK_ROOT', os.environ.get('MAIN_CHECKOUT', '/home/leonard/git/ellipse-recog') + '/data/work')
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for sub in ('scale_lookup', 'mapsize', 'lidar_benchmarks'):
    sys.path.insert(0, str(REPO / 'scripts' / sub))
import data as Dm  # noqa: E402

SEL = Dm.MAIN / 'data' / 'work' / 'demos' / 'selector'
SL = Dm.MAIN / 'data' / 'work' / 'demos' / 'scale_lookup'
LOOKUP = 'inplace:fmt=f32,sub=1'
CCAP = 256
MATCH = 1.0                   # landmark distance of a true candidate under the true pose (ORACLE label)
NQ = 400

TRAIN = {
    'k07': dict(data='kitti', seq='07', split=990, gap=60.0),
    'k09': dict(data='kitti', seq='09', split=1431, gap=60.0),
    'k15': dict(data='kitti', seq='15', split=1710, gap=60.0),
    'k16': dict(data='kitti', seq='16', split=778, gap=60.0),
    'k18': dict(data='kitti', seq='18', split=1260, gap=60.0),
    'n0820': dict(data='nclt', seq='2012-08-20', split=15015, gap=60.0),
    'r01': dict(data='mulran', seq='Riverside01', split=2998, gap=60.0),
    'r03': dict(data='mulran', seq='Riverside03', split=5000, gap=90.0),
}
VAL = ('k13', 'n0526')
FAMILY = {'k': 'kitti', 'n': 'nclt', 'r': 'mulran'}


def method(data):
    import lc as L
    return L.unified('ours_u', data)


def map_frames(s):
    D = Dm.dataset(s['data'])
    P, t = D.poses(s['seq']), D.times(s['seq'])
    end = int(np.searchsorted(t, t[s['split']] - s['gap'], 'left'))
    return Dm.keyframes(P, np.arange(end), 2.0)


def query_frames(s):
    from scipy.spatial import cKDTree
    D = Dm.dataset(s['data'])
    P = D.poses(s['seq'])
    q = Dm.keyframes(P, np.arange(s['split'], D.n(s['seq'])), 1.0)
    kf = map_frames(s)
    d = cKDTree(P[kf, :2, 3]).query(P[q, :2, 3])[0]
    q = q[d < 5.0]
    if len(q) > NQ:
        q = q[np.linspace(0, len(q) - 1, NQ).round().astype(int)]
    return q


def map_dir(name):
    return SEL / 'maps' / name / 'map'


def link_dir(wd: Path, ecfg, sel) -> Path:
    """A folder under SEL/maps/link with links to the landmark map, the engine cache and (if it exists) the sub-cell
    layout file of a map of another study (read only there; a missing layout file is written here)."""
    from ellipse_recog.gpu.layout_cache import layout_path
    from ellipse_recog.methods.ours_engine import engine_cache_path
    lw = SEL / 'maps' / 'link' / wd.parent.name / 'map'
    lw.mkdir(parents=True, exist_ok=True)
    if not (lw / 'landmarks.npz').exists():
        (lw / 'landmarks.npz').symlink_to(wd / 'landmarks.npz')
    src, dst = engine_cache_path(wd, ecfg, sel), engine_cache_path(lw, ecfg, sel)
    src = src.resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        dst.symlink_to(src)
    for cand in (layout_path(src, 0.8, 'sub'), layout_path(SL / 'maps' / 'demos' / 'boreas' / 'engine' / dst.name, 0.8,
                                                                'sub')):
        lay = layout_path(dst, 0.8, 'sub')
        if cand.exists() and not lay.exists():
            lay.symlink_to(cand.resolve())
    return lw


def cmd_maps(a):
    from ellipse_recog.methods.ours_engine import build_engine, engine_cache_path
    for name in a.sets.split(','):
        s = TRAIN[name]
        D = Dm.dataset(s['data'])
        m = method(s['data'])
        wd = map_dir(name)
        kf = map_frames(s)
        if not (wd / '.built').exists():
            t0 = time.perf_counter()
            m.build(D, s['seq'], kf, wd)
            print(f'{name}: map of {len(kf)} keyframes, {time.perf_counter() - t0:.0f} s', flush=True)
        ecfg, sel = m.m.ecfg, m.m._map_select()
        if not engine_cache_path(wd, ecfg, sel).exists():
            t0 = time.perf_counter()
            build_engine(wd, ecfg, sel, gpu=False)
            print(f'{name}: engine cache {time.perf_counter() - t0:.0f} s', flush=True)
        # query landmarks into the shared landmark cache (front-end only)
        from lc import _frame
        q = query_frames(s)
        miss = 0
        for i in q:
            uid = D.uid(s['seq'], int(i))
            if not m.m.extract.path(uid).exists():
                miss += 1
                m.m.extract(_frame(uid, D.scan(s['seq'], int(i))))
        print(f'{name}: {len(q)} queries ({miss} landmark sets computed)', flush=True)


def queries(name):
    """(data, frames, uids, true poses, map folder) of a set. The poses are read for the labels only."""
    if name in VAL:
        import bench as B
        q = B.QSETS[name]
        D = B.source(name)
        f = np.load(SL / 'queries' / f'{name}_frames.npy')
        z = np.load(SL / 'queries' / f'{name}_eval.npz')
        return q['data'], f, [D.uid(q['qseq'], int(i)) for i in f], z['T'], B.step_dir(name, 'own')
    s = TRAIN[name]
    D = Dm.dataset(s['data'])
    f = query_frames(s)
    return s['data'], f, [D.uid(s['seq'], int(i)) for i in f], D.poses(s['seq'])[f], map_dir(name)


def label_query(be, x_np, tag_np, Tt):
    """Features, map entries read, candidates and true candidates of every triple of the whole pool of one query."""
    import torch
    from ellipse_recog.gpu import kernels_tri as KT
    from ellipse_recog.gpu import select_tri as ST
    dev = 'cuda'
    x = torch.as_tensor(np.asarray(x_np, np.float64), device=dev)
    tag = None if tag_np is None else torch.as_tensor(np.asarray(tag_np, np.int64), device=dev)
    P, T = ST.full_pool(x, be.cfg, int(be.cfg.take))
    if T == 0:
        return None
    ntup = torch.tensor([T], dtype=torch.int32, device=dev)
    h, good = KT.descriptors(x, P, ntup, float(be.cfg.order_slack))
    reads = ST.reads_of(be.grid, h, good, T, CCAP)
    F = ST.features(x, tag, P, good, reads)
    R = torch.as_tensor(Tt[:3, :3], device=dev)
    t = torch.as_tensor(Tt[:3, 3], device=dev)
    xw = x @ R.T + t
    perm = torch.as_tensor(KT.PERM3, device=dev).long()
    Pl = P.long()
    ntrue = torch.zeros(T, dtype=torch.int64, device=dev)
    ncand = torch.zeros(T, dtype=torch.int64, device=dev)
    CH = 10000
    for t0 in range(0, T, CH):
        t1 = min(T, t0 + CH)
        keys, _ = be.grid.candidates(h[6 * t0:6 * t1], good[6 * t0:6 * t1], None, nper=0, ccap=CCAP)
        if not len(keys):
            continue
        for c0 in range(0, len(keys), 1 << 23):
            k = keys[c0:c0 + (1 << 23)]
            slot = (k >> 32) & 0xffff
            row = k & 0xffffffff
            tri = slot // 6 + t0
            q = torch.gather(Pl[tri], 1, perm[slot % 6])
            mm = be.grid.mtup[row].long()
            ok = ((xw[q] - be.xm[mm]).norm(dim=2) < MATCH).all(1)
            ncand += torch.bincount(tri, minlength=T)
            ntrue += torch.bincount(tri[ok], minlength=T)
            del k, slot, row, tri, q, mm, ok
        del keys
    return dict(F=F.cpu().numpy().astype(np.float16), reads=reads.cpu().numpy().astype(np.int32),
                ncand=ncand.cpu().numpy().astype(np.int32), ntrue=ntrue.cpu().numpy().astype(np.int32),
                n=len(x_np))


def cmd_labels(a):
    import torch
    from lc import _frame
    for name in a.sets.split(','):
        out = SEL / 'labels' / f'{name}.npz'
        if out.exists():
            print(f'{out} exists')
            continue
        data, f, uids, TT, wd = queries(name)
        m = method(data)
        m.m.params['gpu']['lookup'] = LOOKUP
        m.m.params['gpu']['gpu_memory_gb'] = 8.0
        ecfg, sel = m.m.ecfg, m.m._map_select()
        if SEL not in wd.parents:
            wd = link_dir(wd, ecfg, sel)
        t0 = time.perf_counter()
        m.load(wd)
        be = m.m.backend
        be.opt.update(cell_cap=CCAP)
        print(f'{name}: map {wd} loaded in {time.perf_counter() - t0:.0f} s ({be.T} map triples)', flush=True)
        parts, t1 = [], time.perf_counter()
        for k, (i, uid) in enumerate(zip(f, uids)):
            lm = m.m.extract(_frame(uid, np.zeros((0, 3), np.float32)))
            r = label_query(be, lm.xyz, lm.tag, TT[k])
            if r is not None:
                r['frame'] = int(i)
                parts.append(r)
            if (k + 1) % 100 == 0:
                print(f'  {name}: {k + 1} queries, {time.perf_counter() - t1:.0f} s', flush=True)
        off = np.r_[0, np.cumsum([len(r['F']) for r in parts])]
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, F=np.concatenate([r['F'] for r in parts]), reads=np.concatenate([r['reads'] for r in parts]),
                 ncand=np.concatenate([r['ncand'] for r in parts]), ntrue=np.concatenate([r['ntrue'] for r in parts]),
                 off=off, frame=np.array([r['frame'] for r in parts]), n=np.array([r['n'] for r in parts]),
                 meta=json.dumps(dict(set=name, data=data, map=str(wd), lookup=LOOKUP, ccap=CCAP, match=MATCH,
                                      map_triples=int(be.T))))
        y = np.concatenate([r['ntrue'] for r in parts]) > 0
        print(f'{name}: {len(parts)} queries, {off[-1]} triples, found again {y.mean():.4f}, '
              f'{time.perf_counter() - t1:.0f} s', flush=True)
        del m, be
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['maps', 'labels'])
    ap.add_argument('--sets', default=','.join(TRAIN))
    a = ap.parse_args()
    {'maps': cmd_maps, 'labels': cmd_labels}[a.cmd](a)


if __name__ == '__main__':
    main()
