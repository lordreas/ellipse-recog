"""Experiment M32: KITTI loop closure with block maps built from odometry poses (docs/proof/lc_odometry_maps.md).

The stored loop-closure rows build the map of a query from the earlier scans of the same drive placed with the true
poses. Here the map poses are the chained scan-to-scan GICP odometry of repair A (lc.odo_chain, files
kitti_lc/kf/<seq>/rel_a.npy; P_0 = I, P_j = P_{j-1} rel_j^-1). Everything else is the frozen final design: the
same 2 m keyframe rule (now on the odometry poses), the same block rule (lc.block_map), the same engine and
configuration (lc.unified 'ours_uf'), the same map-only step (map_null.run_views, modes f3 and f3_accr) and the same
decision (map_null.decide_rows: two tests, and with the third test F). Only the poses given to the map builder change.

  lc_odo.py run --seq S [--b0 B --b1 B]   odometry block maps, map-only step on the new views, every own query of the
                                           blocks (single scan and accumulated); the controls with the last block map
  lc_odo.py run --seq S --truth ...       check of the wrapper: the same code with the true poses (other folders)
  lc_odo.py check --seq S                 the truth run against the stored rows (count s and lead g)
  lc_odo.py table                         decision and scoring (reads the ground truth; evaluation only)
  --odo A (MulRan)                        the MulRan maps and accumulated queries with the repair-A odometry
                                           (rel_a.npy; folders odoA/ and truthA/, outputs with the suffix A)

Ground truth: read only by ``table`` and ``check`` (scoring) and by the ``--truth`` check run. The map builder and
``localize`` of the odometry run get the odometry poses and the scans only.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
os.environ.setdefault('KITTI_POSES', 'semantic')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in ('final_f', 'lidar_benchmarks', 'kitti_baselines', 'baseline_scale', 'paper_tables', 'fp_audit'):
    sys.path.insert(0, str(REPO / 'scripts' / p))
import data as Dm  # noqa: E402
import ff  # noqa: E402
import lc as L  # noqa: E402
import map_null as MN  # noqa: E402

WORK = REPO / 'data' / 'work' / 'demos' / 'lc_odo'          # small outputs (rows, map-only files, tables)
T9 = Path('/media/leonard/T9/ellipse-recog/lc_odo_maps')    # block maps (deleted after use)
SEQS = {'kitti': ('00', '02', '05', '06', '08'), 'mulran': ('KAIST01', 'KAIST02', 'KAIST03', 'DCC03', 'Riverside02')}
ODO = {'kitti': 'A', 'mulran': 'stored'}     # MulRan default: its stored odometry (rel.npy, before repair A)
SUFFIX = ''        # 'A': MulRan with the repair-A odometry (--odo A; files rel_a.npy, own folders and outputs)
# MulRan control queries: every 10th query (xs.SUB) of drive Y against the last block map of MCONTROL[Y], a
# loop-closure drive of another place (the place rule of MulRan.control_map: KAIST -> DCC, DCC -> Riverside,
# Riverside -> DCC; its control maps DCC01 and Riverside01 have no odometry on disk)
MCONTROL = {'KAIST01': 'DCC03', 'KAIST02': 'DCC03', 'KAIST03': 'DCC03', 'DCC03': 'Riverside02', 'Riverside02': 'DCC03'}
BENCH = {'kitti': 'klc', 'mulran': 'mlc'}
MODES = ('f3', 'f3_accr')
METHODS = ('ours_uf', 'ours_ufa')
ORIG_MN = (MN.OUT, MN.groups)     # map_null's own folders and groups (the stored rows)
FMODE = {'ours_uf': ('f3', 20), 'ours_ufa': ('f3_accrw', 100)}     # map-only files and least views (ff.MODE_OF)


def tag(truth):
    return ('truth' if truth else 'odo') + SUFFIX


def set_odo(data, odo):
    """--odo A on MulRan: the repair-A odometry for the maps and the accumulated queries, in folders of its own."""
    global SUFFIX
    if odo == 'A' and data == 'mulran':
        ODO['mulran'], SUFFIX = 'A', 'A'
    elif odo not in ('', ODO.get(data, odo)):
        raise ValueError(f'--odo {odo} not available for {data}')


def odo_poses(data, seq):
    """Chained odometry poses T_{0 <- j} (as lc.Accum chains them): KITTI repair A (rel_a.npy), MulRan the stored
    odometry (rel.npy). No ground truth."""
    rel = np.load(L.out_root(data) / 'kf' / seq / ('rel_a.npy' if ODO[data] == 'A' else 'rel.npy'))
    P = np.tile(np.eye(4), (len(rel), 1, 1))
    for j in range(1, len(rel)):
        P[j] = P[j - 1] @ np.linalg.inv(rel[j])
    return P, rel


class PosesD:
    """The KITTI loader with the map poses replaced: odometry (experiment) or the truth (check run only)."""

    def __init__(self, D, truth):
        self.D, self.truth = D, truth

    @functools.lru_cache(maxsize=None)
    def poses(self, seq):
        return self.D.poses(seq) if self.truth else odo_poses(self.D.name, seq)[0]

    def __getattr__(self, k):
        return getattr(self.D, k)


def nkf(D, seq, b):
    lim = L.block_limit(D, seq, b)
    return len(Dm.keyframes(D.poses(seq), np.arange(lim))) if lim > 0 else 0


def keys(D, seq, pre):
    """[(block, key or None)]: the reuse rule of lc.block_map; key = name of the first block with that keyframe set."""
    out, prev = [], None
    for b in range((D.n(seq) + L.BLOCK - 1) // L.BLOCK):
        k = nkf(D, seq, b)
        if k == 0:
            out.append((b, None))
            continue
        if prev is None or prev[1] != k:
            prev = (f'{pre}_{seq}_b{b:03d}', k)
        out.append((b, prev[0]))
    return out


def setup_mn(D, truth):
    """map_null with its folders moved into WORK/<tag>/map_null and the groups of these block maps (one group per
    drive: a block map's statistics hold the views of the earlier block maps of its drive, as for the stored rows)."""
    MN.OUT = WORK / tag(truth) / 'map_null'
    pre = f'{tag(truth)}_u'

    @functools.lru_cache(maxsize=None)
    def groups(data):
        # keys with a map-only file only (a block map that could not be built has none; lc_keys(check=True))
        return [list(dict.fromkeys(k for _, k in keys(D, s, pre) if k is not None and MN.src(data, k) is not None))
                for s in SEQS[data]]
    MN.groups = groups
    MN._BG.clear()
    return pre


def _row(r, extra):
    out = dict(extra)
    for k in ('lm_score', 'lm_pick', 'lm_margin', 'lm_obj', 'views'):
        out[k] = r.get(k)
    T = r.get('T')
    out['est'] = None if T is None else [float(v) for v in np.asarray(T).ravel()]
    return out


def cmd_run(a):
    data = a.data
    D0 = Dm.dataset(data)
    D = PosesD(D0, a.truth)
    pre = setup_mn(D, a.truth)
    seq = a.seq
    nb = (D.n(seq) + L.BLOCK - 1) // L.BLOCK
    b0, b1 = a.b0, min(a.b1 or nb, nb)
    meths = [m for m in a.methods.split(',') if m]
    modes = [m for m in a.modes.split(',') if m]
    out = WORK / tag(a.truth) / 'q' / f'{data}_{seq}_b{b0:03d}_{b1:03d}.jsonl'
    if out.exists():
        print(out, 'exists')
        return
    lcm = L.unified('ours_uf', data)
    rel = odo_poses(data, seq)[1]                     # the query's accumulation odometry: repair A in both runs (as stored)
    acc = L.Accum(lcm, ff.Cached(D, lcm.m.extract), seq, rel) if 'ours_ufa' in meths else None
    root = T9 / tag(a.truth)
    kk = dict(keys(D, seq, pre))
    rows, t0, prev = [], time.perf_counter(), None
    qset = None if data == 'kitti' else set(D0.sampled(seq).tolist())
    for b in range(b0, b1):
        frames = np.arange(L.BLOCK * b, min(D.n(seq), L.BLOCK * (b + 1)))
        if qset is not None:                    # MulRan: queries every 1 m (lc.run_ours)
            frames = np.asarray([i for i in frames if int(i) in qset], int)
        if a.frames:
            frames = frames[:a.frames]
        r = L.block_map(D, root, seq, b, lcm, [], prev, pre)
        wd, nk = r
        prev = r
        key = kk[b]
        if wd is not None:
            lcm.load(wd)
            first = key == f'{pre}_{seq}_b{b:03d}'
            done = nkf(D, seq, b - 1) if b > 0 else 0
            for mo in (modes if first else []):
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
                print(f'{key} {mo}: {nk} keyframes, {nrun} views from {done} in {dt:.1f} s', flush=True)
        for meth in meths:
            for i in frames:
                i = int(i)
                base = dict(method=meth, seq=seq, frame=i, own=True, block=b, mkey=key if wd is not None else None,
                            map_keyframes=nk)
                if wd is None:
                    rows.append(_row({}, base))
                    continue
                uid = D.uid(seq, i)
                p = np.zeros((0, 3), np.float32) if lcm.m.extract.path(uid).exists() else D.scan(seq, i)
                res = acc.query(i, p, uid) if meth == 'ours_ufa' else lcm.query(p, uid)
                rows.append(_row(res, base))
        ctl = D0.CONTROL if data == 'kitti' else MCONTROL
        if b == nb - 1 and wd is not None and not a.frames and (data == 'kitti' or SUFFIX):
            # controls: every 10th frame (KITTI) / every 10th query (MulRan) of Y on the last map of X
            for y in [y for y in SEQS[data] if ctl[y] == seq]:
                accy = L.Accum(lcm, ff.Cached(D, lcm.m.extract), y, odo_poses(data, y)[1]) if 'ours_ufa' in meths else None
                yq = range(0, D.n(y), 10) if data == 'kitti' else [int(i) for i in D0.sampled(y)[::10]]
                for meth in meths:
                    for i in yq:
                        uid = D.uid(y, i)
                        p = np.zeros((0, 3), np.float32) if lcm.m.extract.path(uid).exists() else D.scan(y, i)
                        res = accy.query(i, p, uid) if meth == 'ours_ufa' else lcm.query(p, uid)
                        rows.append(_row(res, dict(method=meth, seq=y, frame=i, own=False, block=None, mkey=key,
                                                   map=seq, map_keyframes=nk)))
                print(seq, 'controls of', y, 'done', flush=True)
        nxt_same = b + 1 < b1 and kk.get(b + 1) == key
        if wd is not None and not nxt_same:
            for c in (root / 'maps' / 'demos' / 'boreas' / 'engine').glob(f'{wd.parent.name}-*'):
                c.unlink()
            shutil.rmtree(wd.parent, ignore_errors=True)
            prev = None
        print(seq, 'block', b, 'of', nb, len(rows), f'{time.perf_counter() - t0:.0f} s', flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    print(seq, b0, b1, 'done', len(rows), f'{time.perf_counter() - t0:.0f} s', flush=True)


# ---- evaluation (reads the ground truth) ---------------------------------------------------------------------------
def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def load_rows(truth, data='kitti'):
    fs = sorted((WORK / tag(truth) / 'q').glob(f'{data}_*.jsonl'))
    d = pd.DataFrame([json.loads(x) for f in fs for x in f.read_text().splitlines() if x.strip()])
    d['seq'] = d['seq'].astype(str)
    return d.drop_duplicates(['method', 'seq', 'frame', 'own']).reset_index(drop=True)


def cmd_check(a):
    """Truth run against the stored rows (runs/ours_uf, ours_ufa): count s at the pick, lead g, answer pose."""
    data = a.data
    d = load_rows(True, data)
    res = {}
    for meth in METHODS:
        x = d[(d['method'] == meth) & d['own']]
        if not len(x):
            continue
        st = {}
        for s in x['seq'].unique():
            # single scan: the stored run; accumulated: the stored re-run with the A odometry (final_f/q, ff.py lc --all)
            fs = [L.out_root(data) / 'runs' / meth / f'{s}_lc_main.jsonl'] if meth == 'ours_uf' else \
                sorted((ff.OUT / 'q').glob(f'{BENCH[data]}_ours_ufa_all_odoA_{s}_b*.jsonl'))
            for f in fs:
                for ln in f.read_text().splitlines():
                    r = json.loads(ln)
                    st[(s, int(r['frame']))] = r
        n = eq = est_eq = 0
        diff = []
        for r in x.itertuples():
            q = st.get((r.seq, int(r.frame)))
            if q is None:
                continue
            n += 1
            s1, g1 = MN.sg([dict(lm_score=r.lm_score, lm_pick=r.lm_pick, lm_margin=r.lm_margin, est=r.est)])[:2]
            s0, g0 = MN.sg([q])[:2]
            ok = np.allclose([s1[0], g1[0]], [s0[0], g0[0]], equal_nan=True) or (s1[0] == s0[0] and g1[0] == g0[0])
            eq += int(ok)
            if not ok:
                diff.append((r.seq, int(r.frame), float(s0[0]), float(s1[0]), float(g0[0]), float(g1[0])))
            e0, e1 = q.get('est'), r.est
            est_eq += int((e0 is None and e1 is None) or (e0 is not None and e1 is not None
                                                           and np.allclose(e0, e1, atol=1e-4)))
        res[meth] = dict(compared=n, s_g_equal=eq, est_equal=est_eq, first_diffs=diff[:10])
        print(meth, json.dumps(res[meth]), flush=True)
    # map-only files of the truth run against the stored files of the same block map (map_null's own folders)
    mo = {}
    for mode in MODES:
        for f in sorted((WORK / tag(True) / 'map_null' / f'src_{mode}' / data).glob('*.npz')):
            g = ORIG_MN[0] / f'src_{mode}' / data / ('ours_u_' + f.stem.split('_u_', 1)[1] + '.npz')
            if not g.exists():
                continue
            A, B = np.load(f), np.load(g)
            mo[f'{mode}/{f.stem}'] = bool(sorted(A.files) == sorted(B.files) and all(
                A[k].shape == B[k].shape and A[k].tobytes() == B[k].tobytes() for k in A.files))
    res['map_only_bit_identical'] = mo
    print('map-only', json.dumps(mo), flush=True)
    (WORK / ('check_truth.json' if data == 'kitti' else f'check_truth_{data}{SUFFIX}.json')).write_text(json.dumps(res, indent=1))


def score(d, D0, Dp):
    """te, re of each answer against the truth, relative to the map (definition in the report): the answer is moved
    through the true pose of the map keyframe nearest to it in the map frame (k*): T' = P_gt[k*] P_map[k*]^-1 T.
    Also the best value over the map keyframes within 10 m of the answer (te_best: a bound for a wrong k*)."""
    te, re_, te_b, re_b, dk = (np.full(len(d), np.inf) for _ in range(5))
    kfcache = {}
    for n, r in enumerate(d.itertuples()):
        if r.est is None or (isinstance(r.est, float) and np.isnan(r.est)):
            continue
        T = np.asarray(r.est, float).reshape(4, 4)
        ms = r.seq if r.own else str(r.map)
        b = int(r.block) if r.own else (Dp.n(ms) + L.BLOCK - 1) // L.BLOCK - 1
        if (ms, b) not in kfcache:
            kfcache[(ms, b)] = Dm.keyframes(Dp.poses(ms), np.arange(L.block_limit(Dp, ms, b)))
        kf = kfcache[(ms, b)]
        Pm, Pg = Dp.poses(ms)[kf], D0.poses(ms)[kf]
        Tq = D0.poses(r.seq)[int(r.frame)]
        dist = np.linalg.norm(Pm[:, :3, 3] - T[:3, 3], axis=1)
        cand = np.unique(np.r_[np.argmin(dist), np.flatnonzero(dist <= 10.0)])
        e = []
        for k in cand:
            Tt = Pg[k] @ np.linalg.inv(Pm[k]) @ T
            e.append((float(np.linalg.norm(Tt[:3, 3] - Tq[:3, 3])), rot_deg(Tt[:3, :3].T @ Tq[:3, :3])))
        k0 = int(np.argmin(dist))
        i0 = int(np.flatnonzero(cand == k0)[0])
        te[n], re_[n] = e[i0]
        j = int(np.argmin([x[0] for x in e]))
        te_b[n], re_b[n] = e[j]
        dk[n] = dist[k0]
    d = d.copy()
    d['te'], d['re'], d['te_best'], d['re_best'], d['d_kf'] = te, re_, te_b, re_b, dk
    return d


def labels(te, re_, acc):
    lab = np.where((te <= 2) & (re_ <= 5), 'found', np.where(te <= 15, 'near', 'wrong'))
    return np.where(acc, lab, 'refused')


def decide(d, D, truth, meth, data):
    setup_mn(D, truth)
    d = d.reset_index(drop=True).copy()
    d['s'] = MN.sg(d.to_dict('records'))[0]
    d['g'] = pd.to_numeric(d['lm_margin'], errors='coerce').fillna(-np.inf).to_numpy()
    mode, mv = FMODE[meth]
    MN.set_mode(mode)
    two = MN.decide_rows(d.copy(), data, mv, third=False)
    three = MN.decide_rows(d.copy(), data, mv, third=True)
    MN.set_mode('')
    d['acc2'], d['acc3'] = two['acc'].to_numpy(), three['acc'].to_numpy()
    d['S'], d['G'], d['F'] = three['S'], three['G'], three['F']
    return d


def counts(x, col):
    own = x['own'].to_numpy(bool)
    lab = x[col].to_numpy()
    out = {k: int(((lab == k) & own).sum()) for k in ('found', 'near', 'wrong', 'refused')}
    out['queries'] = int(own.sum())
    out['controls'] = int((~own).sum())
    out['control_answers'] = int(((lab != 'refused') & ~own).sum())
    return out


def stored(meth, data):
    """The stored true-pose rows: single scan = <bench>_ours_uf3 (stored engine run, two tests and F); accumulated:
    KITTI klc_ours_ufa3_odoA (every query again with the A odometry) with its two-test decision, MulRan
    mlc_ours_ufa3 (stored odometry, the odometry of the MulRan odometry maps)."""
    import ff_table as FT
    MN.OUT, MN.groups = ORIG_MN
    MN.groups.cache_clear()
    MN._BG.clear()
    if meth == 'ours_uf' or (data == 'mulran' and not SUFFIX):
        d, _ = FT.car_set(BENCH[data], meth)
        d['l2'], d['l3'] = d['lab2'].replace('none', 'refused'), d['lab3'].replace('none', 'refused')
    else:
        # KITTI / MulRan with --odo A: the stored queries run again with the A odometry (final_design_f.md section 8);
        # own queries without a map (KITTI blocks 0-1, MulRan frames 0-999) are not in it: added as refused
        _, _, d = FT.odoa_set(BENCH[data])
        d = d.copy()
        te, re_ = d['te'].to_numpy(float), d['re'].to_numpy(float)
        est = d['est'].notna().to_numpy()
        d['l3'] = labels(te, re_, d['acc'].to_numpy(bool))
        # two tests: S, G of the same map files (equal to those of mode final_accrw, docs/final_design_f.md section 2)
        d['l2'] = labels(te, re_, est & (d['S'].to_numpy(float) >= 3) & (d['G'].to_numpy(float) >= 3))
    d['seq'] = d['seq'].astype(str)
    return d


def drift(D0, Dp, data):
    """Drift of the odometry map inside each distinct block map: the map keyframe positions after the best rigid
    alignment (no scale) to the true positions; max and RMS residual, and the error of the newest keyframe with the
    first keyframe fixed (start-anchored)."""
    out = {}
    for s in SEQS[data]:
        res = []
        for b, k in keys(Dp, s, 'odo_u'):
            if k is None or k != f'odo_u_{s}_b{b:03d}':
                continue
            kf = Dm.keyframes(Dp.poses(s), np.arange(L.block_limit(Dp, s, b)))
            if len(kf) < 3:
                continue
            A, B = Dp.poses(s)[kf][:, :3, 3], D0.poses(s)[kf][:, :3, 3]
            ca, cb = A.mean(0), B.mean(0)
            U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
            S = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
            R = Vt.T @ S @ U.T
            r = np.linalg.norm((A - ca) @ R.T + cb - B, axis=1)
            T0 = D0.poses(s)[kf[0]] @ np.linalg.inv(Dp.poses(s)[kf[0]])
            end = np.linalg.norm((T0[:3, :3] @ A[-1] + T0[:3, 3]) - B[-1])
            path = float(np.sum(np.linalg.norm(np.diff(B, axis=0), axis=1)))
            res.append(dict(block=b, keyframes=len(kf), path_m=path, max_m=float(r.max()),
                            rms_m=float(np.sqrt((r ** 2).mean())), end_m=float(end)))
        out[s] = res
    return out


def cmd_table(a):
    res = json.loads((WORK / 'table.json').read_text()) if (WORK / 'table.json').exists() else {}
    for data in a.data.split(','):
        set_odo(data, a.odo)
        res[data + SUFFIX] = table(data)
    (WORK / 'table.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float)[:8000])


def table(data):
    D0 = Dm.dataset(data)
    Dp = PosesD(D0, False)
    d = load_rows(False, data)
    res = {'drift': {}, 'rows': {}}
    dr = drift(D0, Dp, data)
    for s, r in dr.items():
        mx = np.array([x['max_m'] for x in r])
        en = np.array([x['end_m'] for x in r])
        res['drift'][s] = dict(maps=len(r), max_median=float(np.median(mx)), max_max=float(mx.max()),
                               end_median=float(np.median(en)), end_max=float(en.max()),
                               last_path_m=r[-1]['path_m'], last_max_m=r[-1]['max_m'], last_end_m=r[-1]['end_m'])
    allmx = np.concatenate([[x['max_m'] for x in r] for r in dr.values()])
    res['drift']['all'] = dict(maps=int(len(allmx)), max_median=float(np.median(allmx)), max_max=float(allmx.max()))
    for meth in METHODS:
        x = d[d['method'] == meth]
        if not len(x):
            continue
        x = decide(x, Dp, False, meth, data)
        x = score(x, D0, Dp)
        te, re_ = x['te'].to_numpy(float), x['re'].to_numpy(float)
        x['l2'] = labels(te, re_, x['acc2'].to_numpy(bool))
        x['l3'] = labels(te, re_, x['acc3'].to_numpy(bool))
        x['l3b'] = labels(x['te_best'].to_numpy(float), x['re_best'].to_numpy(float), x['acc3'].to_numpy(bool))
        st = stored(meth, data)
        for s in list(SEQS[data]) + ['all']:
            xs = x if s == 'all' else x[x['seq'] == s]
            ss = st if s == 'all' else st[st['seq'] == s]
            res['rows'][f'{meth}/{s}'] = dict(odo_two=counts(xs[xs['own']], 'l2'), odo_three=counts(xs[xs['own']], 'l3'),
                                              odo_three_bestk=counts(xs[xs['own']], 'l3b'),
                                              ctrl_two=counts(xs[~xs['own']], 'l2'),
                                              ctrl_three=counts(xs[~xs['own']], 'l3'),
                                              true_three=counts(ss[ss['own']], 'l3'),
                                              true_two=counts(ss[ss['own']], 'l2'))
            miss = int(xs['own'].sum()) - int(ss['own'].sum())    # KITTI accumulated: blocks 0-1 (no map) not stored
            for k in ('true_three', 'true_two'):
                res['rows'][f'{meth}/{s}'][k]['refused'] += miss
                res['rows'][f'{meth}/{s}'][k]['queries'] += miss
            res['rows'][f'{meth}/{s}']['true_added_refused'] = miss
        w = x[x['l3'].isin(['wrong']) | x['l2'].isin(['wrong']) | (~x['own'] & (x['l2'] != 'refused'))]
        res[f'wrong/{meth}'] = [dict(seq=r.seq, frame=int(r.frame), own=bool(r.own), te=float(r.te), te_best=float(r.te_best),
                                     re=float(r.re), S=float(r.S), G=float(r.G), F=float(r.F), two=r.l2, three=r.l3)
                                for r in w.itertuples()]
        near = x[x['own'] & (x['l3'] == 'near')]
        res[f'near/{meth}'] = dict(n=int(len(near)), te_median=float(near['te'].median()) if len(near) else None,
                                   d_kf_median=float(x.loc[x['acc3'] & x['own'], 'd_kf'].median()))
        x[['method', 'seq', 'frame', 'own', 'block', 'mkey', 's', 'g', 'S', 'G', 'F', 'acc2', 'acc3', 'te', 're', 'te_best',
           're_best', 'd_kf', 'l2', 'l3']].to_parquet(WORK / f'rows_{data}{SUFFIX}_{meth}.parquet')
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'check', 'table'])
    ap.add_argument('--seq', default='')
    ap.add_argument('--data', default='kitti', help='kitti or mulran (table: comma list)')
    ap.add_argument('--b0', type=int, default=0)
    ap.add_argument('--b1', type=int, default=0)
    ap.add_argument('--truth', action='store_true', help='check run: the map with the true poses (other folders)')
    ap.add_argument('--frames', type=int, default=0, help='check run: only the first n frames of each block')
    ap.add_argument('--methods', default='ours_uf,ours_ufa')
    ap.add_argument('--modes', default='f3,f3_accr')
    ap.add_argument('--odo', default='', help="MulRan: 'A' for the repair-A odometry (default: the stored odometry)")
    a = ap.parse_args()
    if a.cmd != 'table':
        set_odo(a.data, a.odo)
    {'run': cmd_run, 'check': cmd_check, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
