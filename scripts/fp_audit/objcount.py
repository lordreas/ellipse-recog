"""False-answer audit (docs/fp_audit.md), candidate "second landmark type": the count check (test2) split by landmark
type, for the map-only statistics and for the queries. The engine is not changed: its count step is called once more
on the same five (map views: fifty) candidates with the per-landmark output, and the matches are split into objects
(tag 0) and top-view corners (tag 1).

  objcount.py views MAPKEY          map-only step of a map with the split counts (Boreas Road Trip maps, single scan)
  objcount.py queries MAPKEY [--drives a,b]   every stored query of the route again, split counts at the five candidates
  objcount.py devviews SET / devqueries SET   the same on the development maps on disk (mulran_xs, nclt)

Outputs data/work/demos/fp_audit/obj/. The query call gets the scan alone (landmark files from the cache); the ground
truth is not read here.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'farm_check'))
import rt as RT  # noqa: E402
import fp_frames as F  # noqa: E402

NIGHT = next(p for p in (HERE.parents[1] / 'scripts' / 'boreas', Path('/home/leonard/git/ellipse-recog/.claude/worktrees/boreas-night/scripts/boreas'))
             if (p / 'rt_night.py').exists())   # rt_night.py on devel, else the old boreas-night worktree
OUT = F.OUT / 'obj'
REC: dict = {}
KEY2R = {'rt_glen_map': 'glen', 'rt_short_map': 'short', 'rt_farm_map': 'farm', 'rt_l0718_map': 'l0718',
         'rt_l0806_map': 'l0806', 'rt_l1204_map': 'l1204', 'rt_freeway_map': 'freeway'}


def hook(m):
    """Wrap m._decide_lm: after the engine's own decision, the per-landmark assignment of the same candidates and their
    8 moved copies, split by type; REC[frame uid] = (k, 3) test2 per candidate: all, objects, corners."""
    from ellipse_recog.core import lmrules as LR
    orig = m._decide_lm

    def wrapped(res, x, lm):
        out = orig(res, x, lm)
        o = m.lmrule
        order = np.lexsort((-res['votes'], -res['count']))[:o['top']]
        R, t = res['R'][order], res['t'][order]
        qt = np.zeros(len(x), np.int32) if getattr(lm, 'tag', None) is None else np.asarray(lm.tag, np.int32)
        dat = m.lmgrid.assign(LR.poses(R, t, True), x, qt, two_d=False)
        hit = np.asarray(dat['d3']) <= o['radius']
        k = len(order)
        cols = []
        for sel in (np.ones(len(x), bool), qt == 0, qt == 1):
            c = (hit & sel[None, :]).sum(1).reshape(k, -1).astype(float)
            cols.append(c[:, 0] - c[:, 1:].mean(1))
        REC[m._frame_uid] = np.stack(cols, 1)
        return out
    m._decide_lm = wrapped


def method():
    sys.path.insert(0, str(NIGHT))
    import rt_night as N
    lcm = N.method()
    hook(lcm.m)
    return N, lcm


def cmd_views(a):
    import map_null as MN
    N, lcm = method()
    R = KEY2R[a.key]
    DM, P, wd = N._map_drive(N.routes()[R])
    lcm.load(wd)
    out = OUT / f'{a.key}_views.npz'
    tmp = OUT / f'{a.key}_views_base.npz'
    OUT.mkdir(parents=True, exist_ok=True)
    REC.clear()
    top = lcm.m.lmrule['top']
    lcm.m.lmrule['top'] = 50
    t0 = time.perf_counter()
    try:
        MN.run_views(lcm.m, wd, tmp, 0, tag=f'fp_{a.key}', accum=False)
    finally:
        lcm.m.lmrule['top'] = top
    z = np.load(tmp)
    split = np.full(z['score'].shape + (3,), np.nan)
    for r, j in enumerate(z['view']):
        v = REC[f'mn_fp_{a.key}_{wd.parent.name}_{int(j)}']
        split[r, :len(v)] = v
    np.savez(out, **{k: z[k] for k in z.files}, split=split)
    print(a.key, 'views', len(z['view']), 'max |all - stored|', float(np.nanmax(np.abs(split[..., 0] - z['score']))),
          f'{time.perf_counter() - t0:.0f} s', flush=True)


def cmd_queries(a):
    import lc as L
    N, lcm = method()
    R = KEY2R[a.key]
    DM, P, wd = N._map_drive(N.routes()[R])
    lcm.load(wd)
    ex = lcm.m.extract
    f = F.load()
    f = f[(f['mkey'] == a.key) & (f['row'] == 'ours_uf')]
    drives = a.drives.split(',') if a.drives else sorted(f['seq'].unique())
    OUT.mkdir(parents=True, exist_ok=True)
    for q in drives:
        out = OUT / f'{a.key}__{q}_q.npy'
        if out.exists():
            continue
        g = f[f['seq'] == q]
        D = RT.Drive(q, RT.selection(q, RT.Q_STEP))
        pos = {int(s): k for k, s in enumerate(D.stamps)}
        rows = []
        t0 = time.perf_counter()
        for _, r in g.iterrows():
            i = pos[int(r['stamp'])]
            uid = D.uid(None, i)
            REC.clear()
            p = N.EMPTY if ex.path(uid).exists() else D.scan(None, i)
            est = lcm.m.localize(L._frame(uid, p), None)
            d = est.debug
            v = REC.get(uid)
            sc = np.asarray(d['lm_score'], float) if 'lm_score' in d else None
            pk = int(d['lm_pick']) if 'lm_pick' in d else -1
            rows.append((int(r['frame']), int(r['stamp']), pk,
                         np.nan if sc is None else sc[pk], float(d.get('lm_margin', np.nan)),
                         *(np.full(3, np.nan) if v is None else v[pk]),
                         np.nan if v is None else float(np.max(np.abs(v[:, 0] - sc)))))
        arr = np.array(rows, float)
        np.save(out, arr)
        print(a.key, q, len(arr), 'max |all - stored|', np.nanmax(arr[:, -1]), 'count equal to stored rows:',
              int(np.isclose(arr[:, 3], g['s'].to_numpy(float), equal_nan=True).sum()), 'of', len(arr),
              f'{time.perf_counter() - t0:.0f} s', flush=True)


# ---- development maps on disk (docs/map_null.md sections 14-15) ---------------------------------------------------
LB = Path('/home/leonard/git/ellipse-recog/data/work/demos/lidar_benchmarks')
DEVMAPS = {   # key of the map-only file -> (data set of the sensor values, map folder)
    'ours_u_Riverside01': ('mulran', LB / 'mulran_xs/maps/ours_u/ours_u_Riverside01/map'),
    'ours_u_DCC01': ('mulran', LB / 'mulran_xs/maps/ours_u/ours_u_DCC01/map'),
    'lm_test2': ('nclt', LB / 'nclt_xs/maps/ours_u/ours_u_2012-01-15/map'),
    'control_kitti00_lm_test2': ('nclt', LB / 'nclt_xs/maps/ours_u/ours_u_control_kitti00/map'),
}
DEVRUNS = {   # stored single-scan run file -> map key
    'mulran_xs/runs/ours_uf/Riverside03_own.jsonl': 'ours_u_Riverside01',
    'mulran_xs/runs/ours_uf/Riverside03_control.jsonl': 'ours_u_DCC01',
    'nclt_xs/runs/ours_uf/2012-05-26_own.jsonl': 'lm_test2',
    'nclt_xs/runs/ours_uf/2012-08-20_own.jsonl': 'lm_test2',
    'nclt_xs/runs/ours_uf/2012-05-26_control.jsonl': 'control_kitti00_lm_test2',
    'nclt_xs/runs/ours_uf/2012-08-20_control.jsonl': 'control_kitti00_lm_test2',
}


TESTRUNS = {  # locked test sets with maps on disk (evaluated once, after the choice)
    'mulran_xs/runs/ours_uf/DCC02_own.jsonl': 'ours_u_DCC01',
    'mulran_xs/runs/ours_uf/Riverside02_own.jsonl': 'ours_u_Riverside01',
    **{f'nclt_xs/runs/ours_uf/{s}_own.jsonl': 'lm_test2'
       for s in ('2012-02-04', '2012-03-17', '2012-06-15', '2012-09-28', '2012-11-16', '2013-02-23')},
}


def dev_method(data):
    import lc as L
    lcm = L.unified('ours_uf', data)
    hook(lcm.m)
    return lcm


def cmd_devviews(a):
    import map_null as MN
    data, wd = DEVMAPS[a.key]
    lcm = dev_method(data)
    lcm.load(wd)
    out = OUT / f'{a.key}_views.npz'
    tmp = OUT / f'{a.key}_views_base.npz'
    OUT.mkdir(parents=True, exist_ok=True)
    REC.clear()
    top = lcm.m.lmrule['top']
    lcm.m.lmrule['top'] = 50
    t0 = time.perf_counter()
    try:
        MN.run_views(lcm.m, wd, tmp, 0, tag=f'fp_{a.key}', accum=False)
    finally:
        lcm.m.lmrule['top'] = top
    z = np.load(tmp)
    split = np.full(z['score'].shape + (3,), np.nan)
    for r, j in enumerate(z['view']):
        v = REC[f'mn_fp_{a.key}_{wd.parent.name}_{int(j)}']
        split[r, :len(v)] = v
    np.savez(out, **{k: z[k] for k in z.files}, split=split)
    print(a.key, 'views', len(z['view']), 'max |all - stored|', float(np.nanmax(np.abs(split[..., 0] - z['score']))),
          f'{time.perf_counter() - t0:.0f} s', flush=True)


def cmd_devqueries(a):
    import data as Dm
    import lc as L
    for rel, key in (TESTRUNS if a.test else DEVRUNS).items():
        out = OUT / ('dev__' + rel.replace('/', '__').replace('.jsonl', '.npy'))
        if out.exists():
            continue
        data, wd = DEVMAPS[key]
        rs = [json.loads(x) for x in (LB / rel).read_text().splitlines() if x.strip()]
        D = Dm.dataset(rs[0]['data'])
        lcm = dev_method(data)
        lcm.load(wd)
        rows = []
        t0 = time.perf_counter()
        for r in rs:
            seq, i = r['seq'], int(r['frame'])
            uid = D.uid(seq, i)
            REC.clear()
            p = np.zeros((0, 3), np.float32) if lcm.m.extract.path(uid).exists() else D.scan(seq, i)
            est = lcm.m.localize(L._frame(uid, p), None)
            d = est.debug
            v = REC.get(uid)
            sc = np.asarray(d['lm_score'], float) if 'lm_score' in d else None
            pk = int(d['lm_pick']) if 'lm_pick' in d else -1
            s_st = float(r['lm_score'][int(r['lm_pick'])]) if isinstance(r.get('lm_score'), list) else np.nan
            rows.append((i, 0, pk, np.nan if sc is None else sc[pk], float(d.get('lm_margin', np.nan)),
                         *(np.full(3, np.nan) if v is None else v[pk]), s_st))
        arr = np.array(rows, float)
        np.save(out, arr)
        print(rel, len(arr), 'count equal to the stored rows:', int(np.isclose(arr[:, 3], arr[:, -1], equal_nan=True).sum()),
              'of', len(arr), f'{time.perf_counter() - t0:.0f} s', flush=True)


def cmd_accviews(a):
    """Accumulated map views of a Road Trip map (raw views, as rt_night.py accstats) with the split counts."""
    import lc as L
    import map_null as MN
    N, lcm = method()
    R = N.routes()[KEY2R[a.key]]
    D, P, wd = N._map_drive(R)
    lcm.load(wd)
    ex = lcm.m.extract

    def raw(j):
        uid = D.uid(None, int(j))
        return ex(L._frame(uid, N.EMPTY if ex.path(uid).exists() else D.scan(None, int(j))))
    out = OUT / f'{a.key}_accviews.npz'
    tmp = OUT / f'{a.key}_accviews_base.npz'
    REC.clear()
    top = lcm.m.lmrule['top']
    lcm.m.lmrule['top'] = 50
    t0 = time.perf_counter()
    try:
        MN.run_views(lcm.m, wd, tmp, 0, tag=f'fpacc_{a.key}', accum='raw', raw=raw)
    finally:
        lcm.m.lmrule['top'] = top
    z = np.load(tmp)
    split = np.full(z['score'].shape + (3,), np.nan)
    for r, j in enumerate(z['view']):
        v = REC[f'mn_fpacc_{a.key}_{wd.parent.name}_{int(j)}']
        split[r, :len(v)] = v
    np.savez(out, **{k: z[k] for k in z.files}, split=split)
    print(a.key, 'acc views', len(z['view']), f'{time.perf_counter() - t0:.0f} s', flush=True)


def cmd_accqueries(a):
    """Accumulated queries of a Road Trip route: the false answers and a random sample of the other queries."""
    import lc as L
    N, lcm = method()
    R = N.routes()[KEY2R[a.key]]
    DM, P, wd = N._map_drive(R)
    lcm.load(wd)
    f = F.load()
    f = f[(f['mkey'] == a.key) & (f['row'] == 'ours_ufa')]
    rng = np.random.default_rng(1)
    pick = f[(f['lab'] == 'wrong')].index.tolist() + rng.choice(f.index.to_numpy(), min(a.sample, len(f)), replace=False).tolist()
    f = f.loc[sorted(set(pick))]
    out = OUT / f'{a.key}_accq.npy'
    rows = []
    t0 = time.perf_counter()
    for q, g in f.groupby('seq'):
        D = N.FullDrive(q)
        acc = L.Accum(lcm, N.CachedViews(D, lcm.m.extract), None, np.load(N.odo_file(q)))
        for _, r in g.iterrows():
            i = D.pos[int(r['stamp'])]
            uid = D.uid(None, i)
            REC.clear()
            res = acc.query(int(i), D.scan(None, i), uid)
            v = REC.get(uid)
            sc, pk = res.get('lm_score'), res.get('lm_pick')
            rows.append((int(r['frame']), int(r['stamp']), -1 if pk is None else pk,
                         np.nan if sc is None else sc[pk], np.nan if res.get('lm_margin') is None else res['lm_margin'],
                         *(np.full(3, np.nan) if v is None or pk is None else v[pk]), float(r['s'])))
        print(q, len(rows), f'{time.perf_counter() - t0:.0f} s', flush=True)
        np.save(out, np.array(rows, float))
    arr = np.array(rows, float)
    print('count equal to the stored rows:', int(np.isclose(arr[:, 3], arr[:, -1], equal_nan=True).sum()), 'of', len(arr))


def cmd_lcdev(a):
    """Loop-closure development drive (KITTI dev and negatives, MulRan Riverside03): every block map built again
    (U's builder, temporary folder), its new views (map-only step, split counts) and the stored own queries of the
    block (split counts); the block map is deleted after use. Controls are not run: a further condition can only
    remove answers."""
    import shutil
    import data as Dm
    import lc as L
    import map_null as MN
    D = Dm.dataset(a.data)
    seq = a.key
    out = OUT / 'lc' / a.data / seq
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'done').exists():
        return
    rs = [json.loads(x) for x in (L.out_root(a.data) / 'runs' / 'ours_uf' / f'{seq}_lc_main.jsonl').read_text().splitlines()
          if x.strip()]
    by_block = {}
    for r in rs:
        by_block.setdefault(int(r['block']), []).append(r)
    lcm = dev_method(a.data)
    lcm.m.lmrule['top'] = 5
    root = F.OUT / 'lc_maps' / a.data
    prev, done = None, 0
    t0 = time.perf_counter()
    for b in range((D.n(seq) + L.BLOCK - 1) // L.BLOCK):
        key = f'ours_u_{seq}_b{b:03d}'
        cost = []
        r = L.block_map(D, root, seq, b, lcm, cost, prev, 'ours_u')
        wd, nkf = r
        if wd is None:
            prev = r
            continue
        new_map = prev is None or r != prev
        prev = r
        lcm.load(wd)
        if new_map and not (out / f'{key}_views.npz').exists():
            REC.clear()
            lcm.m.lmrule['top'] = 50
            try:
                MN.run_views(lcm.m, wd, out / f'{key}_views_base.npz', done, tag=f'fp_{a.data}')
            finally:
                lcm.m.lmrule['top'] = 5
            z = np.load(out / f'{key}_views_base.npz')
            split = np.full(z['score'].shape + (3,), np.nan)
            for k, j in enumerate(z['view']):
                v = REC[f'mn_fp_{a.data}_{wd.parent.name}_{int(j)}']
                split[k, :len(v)] = v
            np.savez(out / f'{key}_views.npz', **{k: z[k] for k in z.files}, split=split)
            (out / f'{key}_views_base.npz').unlink()
            done = nkf
        rows = []
        for q in by_block.get(b, []):
            i = int(q['frame'])
            uid = D.uid(seq, i)
            REC.clear()
            p = np.zeros((0, 3), np.float32) if lcm.m.extract.path(uid).exists() else D.scan(seq, i)
            est = lcm.m.localize(L._frame(uid, p), None)
            d = est.debug
            v = REC.get(uid)
            sc = np.asarray(d['lm_score'], float) if 'lm_score' in d else None
            pk = int(d['lm_pick']) if 'lm_pick' in d else -1
            s_st = float(q['lm_score'][int(q['lm_pick'])]) if isinstance(q.get('lm_score'), list) else np.nan
            rows.append((i, b, pk, np.nan if sc is None else sc[pk], float(d.get('lm_margin', np.nan)),
                         *(np.full(3, np.nan) if v is None else v[pk]), s_st))
        if rows:
            np.save(out / f'q_b{b:03d}.npy', np.array(rows, float))
        last_map = b == (D.n(seq) + L.BLOCK - 1) // L.BLOCK - 1
        nxt = L.block_limit(D, seq, b + 1) if not last_map else None
        if last_map or len(Dm.keyframes(D.poses(seq), np.arange(nxt))) != nkf:
            for c in (root / 'maps' / 'demos' / 'boreas' / 'engine').glob(f'{wd.parent.name}-*'):
                c.unlink()
            shutil.rmtree(wd.parent, ignore_errors=True)
            prev = None if not last_map else prev
    (out / 'done').write_text(f'{time.perf_counter() - t0:.0f} s\n')
    print(a.data, seq, 'done', f'{time.perf_counter() - t0:.0f} s', flush=True)


def cmd_lcacc(a):
    """One accumulated loop-closure query (KITTI 08 frame 913 of docs/map_null.md section 16): the block maps up to
    the query's block built again, their raw accumulated views (window exclusion applied later) with the split
    counts, then the query (scan + earlier scans by the GICP odometry)."""
    import shutil
    import data as Dm
    import lc as L
    import map_null as MN
    D = Dm.dataset(a.data)
    seq, frame = a.key, int(a.frame)
    out = OUT / 'lcacc' / a.data / seq
    out.mkdir(parents=True, exist_ok=True)
    lcm = dev_method_acc(a.data)
    root = F.OUT / 'lc_maps_acc' / a.data
    bq = frame // L.BLOCK
    prev, done = None, 0
    for b in range(bq + 1):
        r = L.block_map(D, root, seq, b, lcm, [], prev, 'ours_u')
        wd, nkf = r
        if wd is None or (prev is not None and r == prev):
            prev = r
            continue
        prev = r
        lcm.load(wd)
        key = f'ours_u_{seq}_b{b:03d}'
        if not (out / f'{key}_accviews.npz').exists():
            raw = MN.raw_fn(lcm, D, seq, Dm.keyframes(D.poses(seq), np.arange(L.block_limit(D, seq, b))), wd)
            REC.clear()
            lcm.m.lmrule['top'] = 50
            try:
                MN.run_views(lcm.m, wd, out / f'{key}_base.npz', done, tag=f'fpacc_{a.data}', accum='raw', raw=raw)
            finally:
                lcm.m.lmrule['top'] = 5
            z = np.load(out / f'{key}_base.npz')
            split = np.full(z['score'].shape + (3,), np.nan)
            for k, j in enumerate(z['view']):
                v = REC[f'mn_fpacc_{a.data}_{wd.parent.name}_{int(j)}']
                split[k, :len(v)] = v
            np.savez(out / f'{key}_accviews.npz', **{k: z[k] for k in z.files}, split=split)
            (out / f'{key}_base.npz').unlink()
        done = nkf
        if b < bq:
            shutil.rmtree(wd.parent, ignore_errors=True)
    acc = L.Accum(lcm, D, seq, L.odometry(D, L.out_root(a.data), seq))
    uid = D.uid(seq, frame)
    REC.clear()
    res = acc.query(frame, D.scan(seq, frame), uid)
    v = REC.get(uid)
    pk = res['lm_pick']
    rec = dict(frame=frame, block=bq, lm_score=res['lm_score'], pick=pk, lead=res['lm_margin'],
               split=None if v is None else v[pk].tolist())
    (out / f'q_{frame}.json').write_text(json.dumps(rec))
    shutil.rmtree(root, ignore_errors=True)
    print(json.dumps(rec), flush=True)


def dev_method_acc(data):
    import lc as L
    lcm = L.unified('ours_ufa', data)
    hook(lcm.m)
    return lcm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['views', 'queries', 'devviews', 'devqueries', 'lcdev', 'accviews', 'accqueries', 'lcacc'])
    ap.add_argument('--frame', default='0')
    ap.add_argument('--test', action='store_true')
    ap.add_argument('--sample', type=int, default=4000)
    ap.add_argument('--data', default='kitti')
    ap.add_argument('key', nargs='?', default='')
    ap.add_argument('--drives', default='')
    a = ap.parse_args()
    {'views': cmd_views, 'queries': cmd_queries, 'devviews': cmd_devviews, 'devqueries': cmd_devqueries,
     'lcdev': cmd_lcdev, 'accviews': cmd_accviews, 'accqueries': cmd_accqueries,
     'lcacc': cmd_lcacc}[a.cmd](a)


if __name__ == '__main__':
    main()
