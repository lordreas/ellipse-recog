"""Recall study (docs/recall_study.md): the development queries of the final single-scan design run again with every
hypothesis of the list of 50 recorded (test2 count of all landmarks, of objects, of corners; position, yaw, votes,
vote-group count) and the number of landmarks per type. The method sees the uid and the scan only; the truth is
attached by the evaluator side of this script (map builder poses and stored truth), never passed to `localize`.

  rec.py disk SET [--tag T] [--set-opt k=v ...]     SET: mxs, nclt, rt_short, rt_glen (maps on disk, own + control)
  rec.py lc DATA SEQ [--tag T] [--set-opt k=v ...]  loop-closure development drive (block maps rebuilt on the T9)
  rec.py views SET [--tag T] [--set-opt ...]        map-only step of the disk maps of SET with the same recording

Options (`--set-opt`, off by default; the default design is unchanged): backend options of `backend_tri`
(`test_radius`, `cell_cap`), `query_cap`, `query_take` (neighbours of the query triples).
Output: /media/leonard/T9/ellipse-recog/recall/rows/<tag>/ (npz per job).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
for p in ('lidar_benchmarks', 'farm_check', 'kitti_baselines', 'fp_audit', 'calibration'):
    sys.path.insert(0, str(HERE.parent / p))

MAIN = Path('/home/leonard/git/ellipse-recog')
LB = MAIN / 'data' / 'work' / 'demos' / 'lidar_benchmarks'
RTD = MAIN / 'data' / 'work' / 'demos' / 'boreas_rt'
BIG = Path('/media/leonard/T9/ellipse-recog/recall')
K = 50
REC: dict = {}

GLEN_DEV = ('2024-12-03-10-24', '2025-02-15-16-58', '2025-09-22-13-16', '2024-12-10-12-07')
DISK = {   # set -> list of (job name, data of the sensor values, map folder, run source)
    'mxs': [('Riverside03_own', 'mulran', LB / 'mulran_xs/maps/ours_u/ours_u_Riverside01/map',
             'mulran_xs/runs/ours_uf/Riverside03_own.jsonl'),
            ('Riverside03_control', 'mulran', LB / 'mulran_xs/maps/ours_u/ours_u_DCC01/map',
             'mulran_xs/runs/ours_uf/Riverside03_control.jsonl')],
    'nclt': [(f'{s}_{k}', 'nclt', LB / ('nclt_xs/maps/ours_u/ours_u_2012-01-15/map' if k == 'own' else
                                         'nclt_xs/maps/ours_u/ours_u_control_kitti00/map'),
              f'nclt_xs/runs/ours_uf/{s}_{k}.jsonl') for s in ('2012-05-26', '2012-08-20') for k in ('own', 'control')],
    'rt_short': [('short', 'boreas', RTD / 'maps/rt_short_map/map', 'rt_short_map')],
    # locked test set (run once, after the freeze of the chosen variants)
    'nclt_test': [(f'{s}_{k}', 'nclt', LB / ('nclt_xs/maps/ours_u/ours_u_2012-01-15/map' if k == 'own' else
                                              'nclt_xs/maps/ours_u/ours_u_control_kitti00/map'),
                   f'nclt_xs/runs/ours_uf/{s}_{k}.jsonl')
                  for s in ('2012-02-04', '2012-03-17', '2012-06-15', '2012-09-28', '2012-11-16', '2013-02-23')
                  for k in ('own', 'control')],
    'rt_glen': [('glen', 'boreas', RTD / 'maps/rt_glen_map/map', 'rt_glen_map')],
}


def hook(m):
    """Wrap m._decide_lm: after the engine's own decision, the hypotheses in decision order with the per-landmark
    test2 count split by type; REC[uid] = dict of arrays."""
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
        REC[m._frame_uid] = dict(split=np.stack(cols, 1), t=np.asarray(t, float),
                                 yaw=np.arctan2(R[:, 1, 0], R[:, 0, 0]),
                                 votes=np.asarray(res['votes'], float)[order],
                                 gcount=np.asarray(res['count'], float)[order],
                                 n=len(x), n_obj=int((qt == 0).sum()), fits=int(res.get('fits', 0)),
                                 cand=int(res.get('candidates', 0)), probes=int(res.get('probes', 0)),
                                 tuples=int(res.get('tuples', 0)))
        return out
    m._decide_lm = wrapped


def apply_opts(lcm, opts):
    """Variant options (all off by default)."""
    b = lcm.m.backend
    for kv in opts:
        k, v = kv.split('=')
        v = None if v == 'none' else float(v)
        if k == 'query_cap':
            b.cap = int(v)
        elif k == 'query_take':
            b.cfg.extra['query_take'] = int(v)
        elif k in ('test_radius',):
            b.opt[k] = v
        elif k in ('cell_cap',):
            b.opt[k] = None if v is None else int(v)
        else:
            raise ValueError(k)


def method(data, opts):
    import lc as L
    lcm = L.unified('ours_uf', 'nclt' if data == 'nclt' else 'kitti')
    hook(lcm.m)
    return lcm


def _empty(n_lm=0):
    return dict(split=np.full((K, 3), np.nan), t=np.full((K, 3), np.nan), yaw=np.full(K, np.nan),
                votes=np.full(K, np.nan), gcount=np.full(K, np.nan), n=n_lm, n_obj=0, fits=0, cand=0, probes=0,
                tuples=0)


def _pad(r):
    k = len(r['yaw'])
    out = dict(r)
    for key in ('split', 't'):
        a = np.full((K,) + r[key].shape[1:], np.nan)
        a[:k] = r[key]
        out[key] = a
    for key in ('yaw', 'votes', 'gcount'):
        a = np.full(K, np.nan)
        a[:k] = r[key]
        out[key] = a
    return out


def save(out, meta, recs, walls):
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = {k: np.array([r[k] for r in recs]) for k in recs[0]} if recs else {}
    np.savez(out, wall=np.array(walls), meta=json.dumps(meta), **arr)


def run_queries(lcm, queries, scan_of):
    import lc as L
    m = lcm.m
    top = m.lmrule['top']
    m.lmrule['top'] = K
    recs, walls = [], []
    try:
        for q in queries:
            uid = q['uid']
            REC.clear()
            p = np.zeros((0, 3), np.float32) if m.extract.path(uid).exists() else scan_of(q)
            t0 = time.perf_counter()
            est = m.localize(L._frame(uid, p), None)
            walls.append(time.perf_counter() - t0)
            r = REC.get(uid)
            recs.append(_empty(int(est.debug.get('n', 0))) if r is None else _pad(r))
    finally:
        m.lmrule['top'] = top
    return recs, walls


def disk_queries(name, data, src):
    """(queries, evaluator meta): uid, seq, frame for the method; truth and own/control for the evaluator."""
    if data == 'boreas':
        rows = []
        for f in sorted((RTD / 'runs').glob(f'{src}__*.jsonl')):
            seq = f.stem.split('__')[1]
            if src == 'rt_glen_map' and seq not in GLEN_DEV:
                continue
            for ln in f.read_text().splitlines():
                r = json.loads(ln)
                rows.append(dict(uid=f"rt_{r['seq']}_{int(r['stamp'])}", seq=r['seq'], frame=int(r['i']),
                                 stamp=int(r['stamp']), truth=r['truth'], own=r['kind'] != 'control',
                                 d_map=r['d_map'], direction=r['direction'], stored_label=r['label'],
                                 stored_accept=bool(r['accept']), stored_count=r['count']))
        return rows
    import data as Dm
    rs = [json.loads(x) for x in (LB / src).read_text().splitlines() if x.strip()]
    Dq = Dm.dataset(rs[0]['data'])
    out = []
    for r in rs:
        seq, i = r['seq'], int(r['frame'])
        s_st = float(r['lm_score'][int(r['lm_pick'])]) if isinstance(r.get('lm_score'), list) else np.nan
        out.append(dict(uid=Dq.uid(seq, i), seq=seq, frame=i, truth=Dq.poses(seq)[i].ravel().tolist(),
                        own=r['kind'] == 'own', stored_count=s_st, data=rs[0]['data']))
    return out


def scan_fn(data):
    def f(q):
        if data == 'boreas':
            import rt
            return rt.Drive(q['seq'], [q['stamp']]).scan(None, 0)
        import data as Dm
        return Dm.dataset(q.get('data', data)).scan(q['seq'], q['frame'])
    return f


def cmd_disk(a):
    outdir = BIG / 'rows' / a.tag
    for name, data, wd, src in DISK[a.set]:
        out = outdir / f'{a.set}__{name}.npz'
        if out.exists():
            continue
        lcm = method(data, a.set_opt)
        lcm.load(wd)
        apply_opts(lcm, a.set_opt)
        qs = disk_queries(name, data, src)
        if a.only:
            keep = set(json.loads(Path(a.only).read_text()).get(f'{a.set}__{name}', []))
            qs = [q for q in qs if q['uid'] in keep]
        t0 = time.perf_counter()
        recs, walls = run_queries(lcm, qs, scan_fn('boreas' if data == 'boreas' else qs[0].get('data', data) if qs else data))
        save(out, dict(set=a.set, job=name, data=data, wd=str(wd), opts=a.set_opt, queries=qs), recs, walls)
        print(a.set, name, len(qs), f'{time.perf_counter() - t0:.0f} s', flush=True)
        del lcm


def cmd_views(a):
    """Map-only step (every map view as a query against its map) with the recording, for the stats of a variant."""
    import map_null as MN
    outdir = BIG / 'views' / a.tag
    done = set()
    for name, data, wd, src in DISK[a.set]:
        if str(wd) in done:
            continue
        done.add(str(wd))
        key = wd.parent.name
        out = outdir / f'{key}.npz'
        if out.exists():
            continue
        lcm = method(data, a.set_opt)
        lcm.load(wd)
        apply_opts(lcm, a.set_opt)
        m = lcm.m
        REC.clear()
        top = m.lmrule['top']
        m.lmrule['top'] = K
        t0 = time.perf_counter()
        tmp = outdir / f'{key}_base.npz'
        try:
            MN.run_views(m, wd, tmp, 0, tag=f'rc_{a.tag}', accum=False)
        finally:
            m.lmrule['top'] = top
        z = np.load(tmp)
        recs = []
        for j in z['view']:
            recs.append(_pad(REC[f'mn_rc_{a.tag}_{wd.parent.name}_{int(j)}']))
        arr = {k: np.array([r[k] for r in recs]) for k in recs[0]}
        np.savez(out, **{k: z[k] for k in z.files}, **{'r_' + k: v for k, v in arr.items()})
        tmp.unlink()
        print('views', key, len(recs), f'{time.perf_counter() - t0:.0f} s', flush=True)


def _views(lcm, wd, out, start, tag):
    import map_null as MN
    m = lcm.m
    REC.clear()
    top = m.lmrule['top']
    m.lmrule['top'] = K
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + '_base.npz')
    try:
        MN.run_views(m, wd, tmp, start, tag=tag, accum=False)
    finally:
        m.lmrule['top'] = top
    z = np.load(tmp)
    recs = [_pad(REC[f'mn_{tag}_{wd.parent.name}_{int(j)}']) for j in z['view']]
    arr = {k: np.array([r[k] for r in recs]) for k in recs[0]} if recs else {}
    np.savez(out, **{k: z[k] for k in z.files}, **{'r_' + k: v for k, v in arr.items()})
    tmp.unlink()


def _drop(root, wd):
    for c in (root / 'maps' / 'demos' / 'boreas' / 'engine').glob(f'{wd.parent.name}-*'):
        c.unlink()
    shutil.rmtree(wd.parent, ignore_errors=True)


NIGHT = MAIN / '.claude' / 'worktrees' / 'boreas-night' / 'scripts' / 'boreas'
ACCMAPS = {   # set -> (data of the method, map key of map_null.FIXED_MAPS) for the accumulated map views
    'mxs': [('mulran', 'ours_u_Riverside01'), ('mulran', 'ours_u_DCC01')],
    'nclt': [('nclt', 'lm_test2'), ('nclt', 'control_kitti00_lm_test2')],
}


class CachedD:
    """Accum's view of a car drive: an empty scan when the landmark file of the view exists (no read of the scan)."""

    def __init__(self, D, ex):
        self.D, self.ex = D, ex

    def uid(self, s, j):
        return self.D.uid(s, j)

    def scan(self, s, j):
        if self.ex.path(self.D.uid(s, j)).exists():
            return np.zeros((0, 3), np.float32)
        return self.D.scan(s, j)


def acc_method(data):
    import lc as L
    if data == 'boreas':
        sys.path.insert(0, str(NIGHT))
        import rt_night as N
        lcm = N.method()
    else:
        lcm = L.unified('ours_ufa', data)
    hook(lcm.m)
    return lcm


def cmd_acc(a):
    """The accumulated query (lc.Accum: the scan and earlier scans every 10 m to 60 m by the scan-to-scan GICP
    odometry, no truth) of every development query of SET, with the recording."""
    import lc as L
    outdir = BIG / 'rows' / a.tag
    for name, data, wd, src in DISK[a.set]:
        out = outdir / f'{a.set}__{name}.npz'
        if out.exists():
            continue
        lcm = acc_method(data)
        lcm.load(wd)
        apply_opts(lcm, a.set_opt)
        m = lcm.m
        qs = disk_queries(name, data, src)
        if a.only:
            keep = set(json.loads(Path(a.only).read_text()).get(f'{a.set}__{name}', []))
            qs = [q for q in qs if q['uid'] in keep]
        if not qs:
            continue
        top = m.lmrule['top']
        m.lmrule['top'] = K
        recs, walls = [], []
        t0 = time.perf_counter()
        try:
            if data == 'boreas':
                import rt_night as N
                for seq in sorted({q['seq'] for q in qs}):
                    D = N.FullDrive(seq)
                    cv = N.CachedViews(D, m.extract)
                    acc = L.Accum(lcm, cv, None, np.load(N.odo_file(seq)))
                    for q in [q for q in qs if q['seq'] == seq]:
                        i = D.pos[int(q['stamp'])]
                        uid = D.uid(None, i)
                        q['uid_acc'] = uid
                        REC.clear()
                        t1 = time.perf_counter()
                        acc.query(int(i), cv.scan(None, i), uid)
                        walls.append(time.perf_counter() - t1)
                        r = REC.get(uid)
                        recs.append(_empty() if r is None else _pad(r))
            else:
                import data as Dm
                import xs as X
                Dq = Dm.dataset(qs[0]['data'])
                root = X.out_root(qs[0]['data'])
                for seq in sorted({q['seq'] for q in qs}):
                    fr = np.array([q['frame'] for q in qs if q['seq'] == seq], int)
                    acc = L.Accum(lcm, CachedD(Dq, m.extract), seq,
                                  X.odometry_at(Dq, root, seq, L.Accum.need(Dq, seq, fr, Dq.n(seq))))
                    cd = CachedD(Dq, m.extract)
                    for q in [q for q in qs if q['seq'] == seq]:
                        REC.clear()
                        t1 = time.perf_counter()
                        acc.query(int(q['frame']), cd.scan(seq, q['frame']), q['uid'])
                        walls.append(time.perf_counter() - t1)
                        r = REC.get(q['uid'])
                        recs.append(_empty() if r is None else _pad(r))
            qs = [q for q in qs if data != 'boreas' or 'uid_acc' in q] if data == 'boreas' else qs
        finally:
            m.lmrule['top'] = top
        save(out, dict(set=a.set, job=name, data=data, wd=str(wd), opts=a.set_opt, queries=qs, acc=True), recs, walls)
        print('acc', a.set, name, len(qs), f'{time.perf_counter() - t0:.0f} s', flush=True)
        del lcm


def cmd_accviews(a):
    """Accumulated map views (map_null.raw_query, the frozen form of docs/map_null.md section 15) of the car
    development maps with the recording (Road Trip: fp_audit/obj/<map>_accviews.npz has the split counts)."""
    import data as Dm
    import map_null as MN
    outdir = BIG / 'views' / a.tag
    for data, key in ACCMAPS[a.set]:
        out = outdir / f'{key}.npz'
        if out.exists():
            continue
        wd = MN.FIXED_MAPS[(data, key)]
        lcm = acc_method(data)
        lcm.load(wd)
        m = lcm.m
        dn, seq = MN.FIXED_SRC[(data, key)]
        D = Dm.dataset(dn)
        raw = MN.raw_fn(lcm, D, seq, Dm.keyframes(D.poses(seq), np.arange(D.n(seq)), 2.0), wd)
        REC.clear()
        top = m.lmrule['top']
        m.lmrule['top'] = K
        t0 = time.perf_counter()
        tmp = outdir / f'{key}_base.npz'
        try:
            MN.run_views(m, wd, tmp, 0, tag=f'rca_{a.tag}', accum='raw', raw=raw)
        finally:
            m.lmrule['top'] = top
        z = np.load(tmp)
        recs = [_pad(REC[f'mn_rca_{a.tag}_{wd.parent.name}_{int(j)}']) for j in z['view']]
        arr = {k: np.array([r[k] for r in recs]) for k in recs[0]}
        np.savez(out, **{k: z[k] for k in z.files}, **{'r_' + k: v for k, v in arr.items()})
        tmp.unlink()
        print('accviews', key, len(recs), f'{time.perf_counter() - t0:.0f} s', flush=True)


def cmd_lc(a):
    """Loop-closure development drive: every block map rebuilt (U's builder) in a temporary folder on the T9; the
    stored own queries of the block with the recording; then the control queries (every 10th frame) against the
    last block map of the control drive. Maps are deleted after use."""
    import data as Dm
    import lc as L
    D = Dm.dataset(a.data)
    seq = a.seq
    outdir = BIG / 'rows' / a.tag
    out = outdir / f'lc_{a.data}__{seq}.npz'
    if out.exists():
        return
    rs = [json.loads(x) for x in (L.out_root(a.data) / 'runs' / 'ours_uf' / f'{seq}_lc_main.jsonl').read_text()
          .splitlines() if x.strip()]
    by_block = {}
    for r in rs:
        by_block.setdefault(int(r['block']), []).append(r)
    lcm = method(a.data, a.set_opt)
    root = BIG / 'lc_maps' / a.tag / a.data
    prev = None
    recs, walls, qs = [], [], []
    t0 = time.perf_counter()
    nb = (D.n(seq) + L.BLOCK - 1) // L.BLOCK
    P = D.poses(seq)
    done, vdir = 0, outdir / f'lcviews_{a.data}__{seq}'
    for b in range(nb):
        r = L.block_map(D, root, seq, b, lcm, [], prev, 'ours_u')
        new_map = r[0] is not None and (prev is None or r != prev)
        wd, nkf = r
        prev = r
        if new_map and a.views:
            lcm.load(wd)
            apply_opts(lcm, a.set_opt)
            _views(lcm, wd, vdir / f'b{b:03d}.npz', done, f'rc_{a.tag}_{seq}')
            done = nkf
        if wd is not None and by_block.get(b):
            lcm.load(wd)
            apply_opts(lcm, a.set_opt)
            q = [dict(uid=D.uid(seq, int(x['frame'])), seq=seq, frame=int(x['frame']), block=b,
                      truth=P[int(x['frame'])].ravel().tolist(), own=True) for x in by_block[b]]
            rr, ww = run_queries(lcm, q, lambda qq: D.scan(qq['seq'], qq['frame']))
            recs += rr
            walls += ww
            qs += q
        last = b == nb - 1
        nxt = None if last else L.block_limit(D, seq, b + 1)
        if wd is not None and (last or len(Dm.keyframes(P, np.arange(max(nxt, 1)))) != nkf):
            _drop(root, wd)
            prev = None
    # control: every 10th frame against the last block map of the control drive
    if a.data == 'kitti' or a.data == 'mulran':
        try:
            mseq = D.CONTROL[seq]
        except (AttributeError, KeyError):
            mseq = None
        if mseq is not None:
            nm = D.n(mseq)
            wd, nkf = L.block_map(D, root, mseq, (nm + L.BLOCK - 1) // L.BLOCK - 1, lcm, [], None, 'ours_u')
            lcm.load(wd)
            apply_opts(lcm, a.set_opt)
            q = [dict(uid=D.uid(seq, int(i)), seq=seq, frame=int(i), block=-1, truth=P[int(i)].ravel().tolist(),
                      own=False, map_seq=mseq) for i in np.arange(0, D.n(seq), 10)]
            rr, ww = run_queries(lcm, q, lambda qq: D.scan(qq['seq'], qq['frame']))
            recs += rr
            walls += ww
            qs += q
            _drop(root, wd)
    save(out, dict(set=f'lc_{a.data}', job=seq, data=a.data, opts=a.set_opt, queries=qs), recs, walls)
    shutil.rmtree(root, ignore_errors=True)
    print('lc', a.data, seq, len(qs), f'{time.perf_counter() - t0:.0f} s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['disk', 'lc', 'views', 'acc', 'accviews'])
    ap.add_argument('set', nargs='?', default='')
    ap.add_argument('seq', nargs='?', default='')
    ap.add_argument('--data', default='kitti')
    ap.add_argument('--tag', default='base')
    ap.add_argument('--only', default='')
    ap.add_argument('--views', action='store_true')
    ap.add_argument('--set-opt', action='append', default=[])
    a = ap.parse_args()
    if a.cmd == 'lc':
        a.data, a.seq = a.set, a.seq
    {'disk': cmd_disk, 'lc': cmd_lc, 'views': cmd_views, 'acc': cmd_acc, 'accviews': cmd_accviews}[a.cmd](a)


if __name__ == '__main__':
    main()
