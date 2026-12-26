"""Final design with the third test F (docs/map_null.md section 17; docs/final_design_f.md): numbers on the car test
sets.

F can only remove answers. So per set only the queries that the two-test design answered run again (same map, same
engine; the engine now also gives the object-only count of every candidate, ``lm_obj``), and the map-only step runs
again on every map that gave an answer, so that the map files hold the object count of every view's hypotheses
(modes ``f3`` and ``f3_accr`` of map_null.py, new folders; the stored files stay untouched).

  ff.py fixed --data D --key K --mode f3|f3_accr      map-only step on a map on disk (map_null.py accstep)
  ff.py queries --bench B --method ours_uf|ours_ufa   the answered queries again on the maps on disk (kgl mxs nclt sejong)
  ff.py lc --bench klc|mlc --seq S [--modes f3,f3_accr] [--methods ours_uf,ours_ufa]
                                                      block maps rebuilt: map-only step and answered queries per block
  ff.py queries --bench klc|mlc|sejong --method ours_ufa --all --controls --odo stored|A
                                                      the control queries of the accumulated row (every stored one)
  ff.py audit2f3 --data D --seq S                    the audit's single-scan block views (fp_audit/obj/lc) as f3 files
  ff.py devcheck                                      NCLT development: engine lm_obj against the audit's object count

The ground truth is read only to label the rows (evaluation); the query calls get the scan alone.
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
os.environ.setdefault('KITTI_POSES', 'semantic')       # as scripts/paper_tables/rows.py (KITTI global localisation rows)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
for p in ('lidar_benchmarks', 'kitti_baselines', 'baseline_scale', 'paper_tables', 'fp_audit'):
    sys.path.insert(0, str(HERE.parent / p))
import data as Dm  # noqa: E402
import map_null as MN  # noqa: E402

OUT = Path('/home/leonard/git/ellipse-recog/data/work/demos/final_f')
AUD = Path('/home/leonard/git/ellipse-recog/data/work/demos/fp_audit')
T9 = Path('/media/leonard/T9/ellipse-recog/final_f')
MODE_OF = {'ours_uf': ('final', 20, 'f3'), 'ours_ufa': ('final_accrw', 100, 'f3_accrw')}
DATA = {'kgl': 'kitti', 'klc': 'kitti', 'mlc': 'mulran', 'mxs': 'mulran', 'nclt': 'nclt', 'sejong': 'mulran',
        'helipr': 'helipr'}


def answered(bench, method, everything=False):
    """Rows of the stored run that the two-test design answered (own and control), with their map key;
    ``everything``: every stored query with a map key (the accumulated row run again with another odometry)."""
    if bench == 'sejong':
        import rows as R
        d = R.ours_sejong(method)
        d['mkey'] = np.where(d['own'], 'ours_u_Sejong01', None)
    else:
        mode, mv, _ = MODE_OF[method]
        d = MN.rule_frame(bench, method, mode, mv)
    if everything:
        return d[d['mkey'].notna()].copy()
    return d[d['acc']].copy()


def controls(bench):
    """Every stored control query of the accumulated row of a loop-closure set or of Sejong (klc, mlc, sejong), with
    the key of its map: KITTI loop closure lc.py --kind control (every 10th frame against the last block map of
    CONTROL[seq]); MulRan loop closure xs.py --control (every 10th query against D.control_map); Sejong the two control
    parts of rows.ours_sejong (Sejong02 on DCC01, DCC02 on Sejong01)."""
    if bench == 'sejong':
        import rows as R
        d = R.ours_sejong('ours_ufa')
        d = d[~d['own']].copy()
        d['mkey'] = 'ours_u_' + d['map'].astype(str)
        d['s'] = [(-np.inf if not isinstance(sc, list) or p is None or (isinstance(p, float) and np.isnan(p))
                   else float(sc[int(p)])) for sc, p in zip(d['lm_score'], d['lm_pick'])]
        d['g'] = pd.to_numeric(d['lm_margin'], errors='coerce').fillna(-np.inf).to_numpy()
    else:
        d = MN.rule_frame(bench, 'ours_ufa', 'final_accrw', 100)
        d = d[~d['own']].copy()
    if d['mkey'].isna().any():
        raise ValueError(f'{bench}: control query without a map key')
    return d


def control_odometry(D, bench, seq, frames, odo):
    """The odometry of the control queries of ``seq``, in the form of the stored control run. KITTI loop closure: the
    whole drive (lc.odometry, kitti_lc/kf, as lc.py --kind control). MulRan: xs.odometry_at (mulran_xs/kf, as xs.py
    --control). The MulRan loop-closure drives have no repair-A file in mulran_xs/kf; there the whole-drive file of
    the loop-closure run (mulran_lc/kf/<seq>/rel_a.npy) is read when the steps needed form one chain from step 1
    (the guess of lc.odo_chain then starts at the same step; both forms give the same steps, checked on Riverside02:
    equal to the last bit). Never computes new odometry (raises instead)."""
    import lc as L
    import xs as X
    rep = {'A': True, 'stored': False}[odo]
    if bench == 'klc':
        f = L.out_root('kitti') / 'kf' / seq / ('rel_a.npy' if rep else 'rel.npy')
        if not f.exists():
            raise FileNotFoundError(f)
        return L.odometry(D, L.out_root('kitti'), seq, repair=rep)
    need = L.Accum.need(D, seq, np.asarray(frames, int), D.n(seq))
    f = X.out_root('mulran') / 'kf' / seq / ('rel_a.npz' if rep else 'rel.npz')
    if f.exists() and np.isin(need, np.load(f)['done']).all():
        return X.odometry_at(D, X.out_root('mulran'), seq, need, repair=rep)
    g = L.out_root('mulran') / 'kf' / seq / 'rel_a.npy'
    if rep and g.exists() and need[0] == 1 and (np.diff(need) == 1).all():
        return L.odometry(D, L.out_root('mulran'), seq, repair=True)
    raise FileNotFoundError(f'{f}: does not cover the steps of the control queries of {seq}')


def odometry_of(D, bench, data, seq, frames, odo):
    """The odometry of the accumulated query, chosen explicitly (docs/proof/design_changes_review.md finding 3):
    odo 'A' (repair A, lc.odo_chain, files rel_a.*) or 'stored' (files rel.*). KITTI and MulRan loop closure: whole
    sequence (lc.odometry); the other sets: the frames the windows need (xs.odometry_at)."""
    import lc as L
    import xs as X
    rep = {'A': True, 'stored': False}[odo]
    th = int(os.environ.get('FF_ODO_THREADS', '1'))   # GICP threads (several sequences run in parallel)
    if bench in ('kgl', 'klc'):
        return L.odometry(D, L.out_root('kitti'), seq, threads=th, repair=rep)
    if bench == 'mlc':
        return L.odometry(D, L.out_root(data), seq, threads=th, repair=rep)
    return X.odometry_at(D, X.out_root(data), seq, L.Accum.need(D, seq, np.asarray(frames, int), D.n(seq)), threads=th,
                         repair=rep)


def qname(bench, meth, odo, everything):
    return f'{bench}_{meth}' + ('' if odo == 'stored' and not everything else f'_all_odo{odo}')


def _row(r, extra):
    out = dict(extra)
    for k in ('lm_score', 'lm_pick', 'lm_margin', 'lm_obj'):
        out[k] = r.get(k)
    T = r.get('T')                                   # the answer pose (label of the rows run in full, --all)
    out['est'] = None if T is None else [float(v) for v in np.asarray(T).ravel()]
    return out


def method():
    import lc as L
    return L.unified('ours_uf', 'kitti')       # ours_uf_car; NCLT: replaced below


def _raw_nocheck(lcm, D, seq, kf_idx, wd):
    """map_null.raw_fn without its pose check, for the KITTI global-localisation maps: they were built (2026-12-09)
    with the poses kitti_baselines/kitti.py gave then; kitti.py changed on 2026-12-19, so its poses differ from the
    map keyframes by up to 5 m, and its 2 m keyframes are other frames in places. The frame of each map keyframe is found
    instead by an exact match of its position among the SemanticKITTI poses (distance 0); raw(j) reads the landmark
    file of that frame by its uid; the window uses the map's own keyframe poses."""
    from scipy.spatial import cKDTree
    import kitti as KB
    from ellipse_recog.landmarks.base import Landmarks
    K = np.load(wd / 'landmarks.npz')['keyframes']
    # the frames of the map keyframes: exact match of the keyframe positions among the SemanticKITTI poses
    dist, kf_idx = cKDTree(KB.poses(seq, 'sem')[:, :3, 3]).query(K[:, :3, 3])
    if dist.max() > 1e-6 or not (np.diff(kf_idx) > 0).all():
        raise ValueError(f'{wd}: map keyframes not found among the poses of {seq}')
    ex = lcm.m.extract

    def raw(j):
        uid = D.uid(seq, int(kf_idx[j]))
        if ex.path(uid).exists():
            return Landmarks.load(ex.path(uid))
        import lc as L
        return ex(L._frame(uid, D.scan(seq, int(kf_idx[j]))))
    return raw


class Cached:
    """The data set as lc.Accum reads it, with an empty scan where the landmark file of the frame exists (the extractor
    then reads the file; same landmarks, no read of the scan from the NAS)."""

    def __init__(self, D, ex):
        self.D, self.ex = D, ex

    def uid(self, s, j):
        return self.D.uid(s, j)

    def scan(self, s, j):
        return np.zeros((0, 3), np.float32) if self.ex.path(self.D.uid(s, j)).exists() else self.D.scan(s, j)

    def __getattr__(self, k):
        return getattr(self.D, k)


def cmd_fixed(a):
    MN.set_mode(a.mode)
    sys.argv = ['map_null.py']
    if a.key.startswith('kgl_u_') and MN.MODE_METHOD[a.mode][1] == 'raw':
        orig = MN.raw_fn
        MN.raw_fn = _raw_nocheck
        try:
            MN.cmd_accstep(argparse.Namespace(mode=a.mode, data=a.data, key=a.key))
        finally:
            MN.raw_fn = orig
        return
    MN.cmd_accstep(argparse.Namespace(mode=a.mode, data=a.data, key=a.key))


def cmd_queries(a):
    """Answered queries of a set whose maps are on disk, again, with lm_obj."""
    if a.controls:
        return cmd_controls(a)
    import lc as L
    import xs as X
    bench, meth = a.bench, a.method
    out = OUT / 'q' / f'{qname(bench, meth, a.odo, a.all)}.jsonl'
    if out.exists():
        print(out, 'exists')
        return
    d = answered(bench, meth, a.all)
    data = DATA[bench]
    D = Dm.dataset(data)
    lcm = L.unified(meth, data)
    rows = []
    t0 = time.perf_counter()
    for key, g in d.groupby('mkey'):
        wd = MN.FIXED_MAPS[(data, key)]
        lcm.load(wd)
        acc = {}
        for seq, gg in g.groupby('seq'):
            if meth == 'ours_ufa':
                fr = d.loc[d['seq'] == seq, 'frame'].astype(int).to_numpy() if a.all else gg['frame'].astype(int).to_numpy()
                acc = L.Accum(lcm, Cached(D, lcm.m.extract), seq, odometry_of(D, bench, data, seq, fr, a.odo))
            for r in gg.itertuples():
                i = int(r.frame)
                uid = D.uid(seq, i)
                p = np.zeros((0, 3), np.float32) if lcm.m.extract.path(uid).exists() else D.scan(seq, i)
                res = acc.query(i, p, uid) if meth == 'ours_ufa' else lcm.query(p, uid)
                rows.append(_row(res, dict(bench=bench, method=meth, odo=a.odo, seq=seq, frame=i, own=bool(r.own), mkey=key,
                                           s_st=float(r.s) if 's' in d else None,
                                           g_st=float(r.g) if 'g' in d else None,
                                           S_st=float(r.S), G_st=float(r.G))))
        print(bench, meth, key, len(rows), f'{time.perf_counter() - t0:.0f} s', flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(''.join(json.dumps(r) + '\n' for r in rows))


def cmd_controls(a):
    """The control queries of the accumulated row of klc, mlc and Sejong (ff.py queries --all --controls --odo O),
    every stored one, on the map of the stored control run; output q/<bench>_ours_ufa_all_odo<O>_ctl.jsonl. KITTI
    loop closure: the last block map of CONTROL[seq] is built again (lc.block_map, as lc.py --kind control) and deleted
    after use; MulRan: the fixed maps of mulran_xs."""
    import lc as L
    bench = a.bench
    if bench not in ('klc', 'mlc', 'sejong') or a.method != 'ours_ufa' or not a.all:
        raise SystemExit('--controls: --bench klc|mlc|sejong --method ours_ufa --all')
    out = OUT / 'q' / f'{qname(bench, a.method, a.odo, True)}_ctl.jsonl'
    if out.exists():
        print(out, 'exists')
        return
    d = controls(bench)
    data = DATA[bench]
    D = Dm.dataset(data)
    lcm = L.unified(a.method, data)
    root = T9 / 'lc_maps' / data
    rows = []
    t0 = time.perf_counter()
    for key, g in d.groupby('mkey'):
        built = None
        if (data, key) in MN.FIXED_MAPS:
            wd = MN.FIXED_MAPS[(data, key)]
        else:                                  # KITTI: ours_u_<seq>_b<block>, the map of lc.py --kind control
            mseq, b = key[len('ours_u_'):].rsplit('_b', 1)
            wd, _ = L.block_map(D, root, mseq, int(b), lcm, [], None, 'ours_u')
            if wd is None:
                raise ValueError(f'{key}: no map')
            built = wd
        lcm.load(wd)
        for seq, gg in g.groupby('seq'):
            seq = str(seq)
            fr = gg['frame'].astype(int).to_numpy()
            acc = L.Accum(lcm, Cached(D, lcm.m.extract), seq, control_odometry(D, bench, seq, fr, a.odo))
            for r in gg.itertuples():
                i = int(r.frame)
                uid = D.uid(seq, i)
                p = np.zeros((0, 3), np.float32) if lcm.m.extract.path(uid).exists() else D.scan(seq, i)
                res = acc.query(i, p, uid)
                pk = r.lm_pick
                rows.append(_row(res, dict(bench=bench, method=a.method, odo=a.odo, seq=seq, frame=i, own=False, mkey=key,
                                           s_st=float(r.s), g_st=float(r.g), S_st=float(r.S), G_st=float(r.G),
                                           pick_st=None if pk is None or (isinstance(pk, float) and np.isnan(pk)) else int(pk),
                                           est_st=None if r.est is None or (isinstance(r.est, float) and np.isnan(r.est))
                                           else [float(v) for v in r.est])))
        if built is not None:
            for c in (root / 'maps' / 'demos' / 'boreas' / 'engine').glob(f'{built.parent.name}-*'):
                c.unlink()
            shutil.rmtree(built.parent, ignore_errors=True)
        print(bench, 'controls', key, len(rows), f'{time.perf_counter() - t0:.0f} s', flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(''.join(json.dumps(r) + '\n' for r in rows))


def cmd_lc(a):
    """Loop closure: every block map of drive S rebuilt (the reuse rule of lc.block_map), the map-only step on its new
    views in the given modes, and the answered queries of the block (single scan and accumulated) again; the block
    map is deleted after use."""
    import lc as L
    data = DATA[a.bench]
    D = Dm.dataset(data)
    seq = a.seq
    modes = [m for m in a.modes.split(',') if m]
    meths = [m for m in a.methods.split(',') if m]
    todo = {}
    for meth in meths:
        d = answered(a.bench, meth, a.all)
        d = d[d['own'] & (d['seq'].astype(str) == seq)]
        todo[meth] = {b: g for b, g in d.groupby(d['block'].astype(int))}
    nb = (D.n(seq) + L.BLOCK - 1) // L.BLOCK
    b0, b1 = a.b0, min(a.b1 or nb, nb)        # a chunk of blocks (shared GPU lock held for a short time)
    if b0 >= nb:
        return
    outs = {m: OUT / 'q' / f'{qname(a.bench, m, a.odo, a.all)}_{seq}_b{b0:03d}.jsonl' for m in meths}
    if all(o.exists() for o in outs.values()):
        print(seq, b0, 'exists')
        return
    lcm = L.unified('ours_uf', data)
    acc = L.Accum(lcm, Cached(D, lcm.m.extract), seq, odometry_of(D, a.bench, data, seq, [], a.odo)) \
        if 'ours_ufa' in meths else None
    root = T9 / 'lc_maps' / data
    prev, done, nprev = None, 0, None
    if b0 > 0:                                # the map of the block before the chunk: its views ran in the chunk before
        lim = L.block_limit(D, seq, b0 - 1)
        nprev = len(Dm.keyframes(D.poses(seq), np.arange(lim))) if lim > 0 else None
        done = nprev or 0
    rows = {m: [] for m in meths}
    t0 = time.perf_counter()
    last_needed = max([b for m in meths for b in todo[m]] + [-1])
    for b in range(b0, b1):
        key = f'ours_u_{seq}_b{b:03d}'
        r = L.block_map(D, root, seq, b, lcm, [], prev, 'ours_u')
        wd, nkf = r
        if wd is None:
            prev = r
            continue
        new_map = (prev is None and nkf != nprev) or (prev is not None and r != prev)
        prev = r
        lcm.load(wd)
        if new_map:
            for mo in modes:
                f = MN.srcdir(mo) / data / f'{key}.npz'
                if f.exists():
                    continue
                accum = MN.MODE_METHOD[mo][1]
                raw = MN.raw_fn(lcm, D, seq, Dm.keyframes(D.poses(seq), np.arange(L.block_limit(D, seq, b))), wd) \
                    if accum == 'raw' else None
                lcm.m.lmrule['top'] = 50
                try:
                    nrun, dt = MN.run_views(lcm.m, wd, f, done, tag=f'f3{data}', accum=accum, raw=raw)
                finally:
                    lcm.m.lmrule['top'] = 5
                print(f'{key} {mo}: {nkf} keyframes, {nrun} views in {dt:.1f} s', flush=True)
            done = nkf
        for meth in meths:
            g = todo[meth].get(b)
            if g is None:
                continue
            for q in g.itertuples():
                i = int(q.frame)
                uid = D.uid(seq, i)
                p = np.zeros((0, 3), np.float32) if lcm.m.extract.path(uid).exists() else D.scan(seq, i)
                res = acc.query(i, p, uid) if meth == 'ours_ufa' else lcm.query(p, uid)
                rows[meth].append(_row(res, dict(bench=a.bench, method=meth, odo=a.odo, seq=seq, frame=i, own=True, block=b,
                                                 mkey=q.mkey, s_st=float(q.s), g_st=float(q.g),
                                                 S_st=float(q.S), G_st=float(q.G))))
        # delete the map once the next block uses another one (or at the end)
        nxt_same = b + 1 < b1 and len(Dm.keyframes(D.poses(seq), np.arange(L.block_limit(D, seq, b + 1)))) == nkf
        if not nxt_same:
            for c in (root / 'maps' / 'demos' / 'boreas' / 'engine').glob(f'{wd.parent.name}-*'):
                c.unlink()
            shutil.rmtree(wd.parent, ignore_errors=True)
            if prev is not None:
                nprev = prev[1]
            prev = None
            if not modes and b >= last_needed:
                break
        if b % 10 == 0:
            print(seq, 'block', b, 'of', nb, {m: len(v) for m, v in rows.items()}, f'{time.perf_counter() - t0:.0f} s',
                  flush=True)
    for meth in meths:
        outs[meth].parent.mkdir(parents=True, exist_ok=True)
        outs[meth].write_text(''.join(json.dumps(r) + '\n' for r in rows[meth]))
    print(a.bench, seq, 'done', {m: len(v) for m, v in rows.items()}, f'{time.perf_counter() - t0:.0f} s', flush=True)


def cmd_audit2f3(a):
    """The audit's single-scan block views (fp_audit/obj/lc/<data>/<seq>, split counts of the same engine run) as
    map-only files of mode f3 (obj = the object column of the split)."""
    src = AUD / 'obj' / 'lc' / a.data / a.seq
    dst = MN.srcdir('f3') / a.data
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(src.glob('*_views.npz')):
        z = np.load(p)
        f = dst / p.name.replace('_views.npz', '.npz')
        if f.exists():
            continue
        np.savez(f, **{k: z[k] for k in z.files if k != 'split'}, obj=z['split'][..., 1])
        n += 1
    print(a.data, a.seq, n, 'files')


def cmd_devcheck(a):
    """NCLT development (2012-05-26 against 2012-01-15): the engine's lm_obj at the pick against the audit's object
    count (objcount.py), every query; and the new map-only file against the audit's views file."""
    import lc as L
    D = Dm.dataset('nclt')
    lcm = L.unified('ours_uf', 'nclt')
    lcm.load(MN.FIXED_MAPS[('nclt', 'lm_test2')])
    aud = np.load(AUD / 'obj' / 'dev__nclt_xs__runs__ours_uf__2012-05-26_own.npy')
    rows = []
    for r in aud:
        i = int(r[0])
        uid = D.uid('2012-05-26', i)
        p = np.zeros((0, 3), np.float32) if lcm.m.extract.path(uid).exists() else D.scan('2012-05-26', i)
        res = lcm.query(p, uid)
        if res.get('lm_pick') is None:
            rows.append((i, np.nan, np.nan, r[6], r[3]))
            continue
        k = int(res['lm_pick'])
        rows.append((i, res['lm_obj'][k], res['lm_score'][k], r[6], r[3]))
    x = np.array(rows, float)
    ok = np.isfinite(x[:, 1]) & np.isfinite(x[:, 3])
    rep = dict(queries=len(x), compared=int(ok.sum()),
               max_abs_o=float(np.max(np.abs(x[ok, 1] - x[ok, 3]))) if ok.any() else None,
               max_abs_s=float(np.nanmax(np.abs(x[ok, 2] - x[ok, 4]))) if ok.any() else None)
    z1 = np.load(MN.srcdir('f3') / 'nclt' / 'lm_test2.npz')
    z0 = np.load(AUD / 'obj' / 'lm_test2_views.npz')
    rep['views_max_abs_obj'] = float(np.nanmax(np.abs(z1['obj'] - z0['split'][..., 1])))
    rep['views_max_abs_score'] = float(np.nanmax(np.abs(z1['score'] - z0['score'])))
    print(json.dumps(rep), flush=True)
    (OUT / 'devcheck.json').parent.mkdir(parents=True, exist_ok=True)
    (OUT / 'devcheck.json').write_text(json.dumps(rep, indent=1))


def cmd_odo(a):
    """Odometry of every query sequence of the accumulated row of a set (CPU only; before the GPU queries), with the
    count of large time ratios of each sequence (lc.time_ratio_count; no limit applied)."""
    import lc as L
    d = answered(a.bench, 'ours_ufa', True)
    data = DATA[a.bench]
    D = Dm.dataset(data)
    seqs = [a.seq] if a.seq else sorted(d['seq'].astype(str).unique())
    rep = {}
    for seq in seqs:
        t0 = time.perf_counter()
        fr = d.loc[d['seq'].astype(str) == seq, 'frame'].astype(int).to_numpy()
        odometry_of(D, a.bench, data, seq, fr, a.odo)
        rep[seq] = dict(L.time_ratio_count(L.ref_times(D, seq)), s=time.perf_counter() - t0)
        print(a.bench, seq, json.dumps(rep[seq]), flush=True)
    f = OUT / 'odo_ratio' / f'{a.bench}_{a.seq or "all"}.json'        # one file per process (parallel runs)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({f'{a.bench}/{k}': v for k, v in rep.items()}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['fixed', 'queries', 'lc', 'audit2f3', 'devcheck', 'odo'])
    ap.add_argument('--odo', choices=['stored', 'A'], default=None,
                    help='odometry of the accumulated query (explicit; review finding 3)')
    ap.add_argument('--all', action='store_true', help='every stored query, not only the answered ones')
    ap.add_argument('--controls', action='store_true',
                    help='queries: the control queries of klc, mlc, sejong (accumulated row, with --all)')
    ap.add_argument('--data', default='')
    ap.add_argument('--key', default='')
    ap.add_argument('--mode', default='f3')
    ap.add_argument('--bench', default='')
    ap.add_argument('--method', default='ours_uf')
    ap.add_argument('--seq', default='')
    ap.add_argument('--modes', default='f3,f3_accr')
    ap.add_argument('--methods', default='ours_uf,ours_ufa')
    ap.add_argument('--b0', type=int, default=0)
    ap.add_argument('--b1', type=int, default=0)
    a = ap.parse_args()
    if a.cmd in ('queries', 'lc', 'odo') and a.odo is None:
        ap.error('--odo stored|A is required')
    {'fixed': cmd_fixed, 'queries': cmd_queries, 'lc': cmd_lc, 'audit2f3': cmd_audit2f3,
     'devcheck': cmd_devcheck, 'odo': cmd_odo}[a.cmd](a)


if __name__ == '__main__':
    main()
