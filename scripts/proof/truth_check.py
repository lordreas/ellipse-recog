"""Truth check by scan registration on NCLT and on the Road Trip summer loops (docs/proof/truth_check_nclt_rt.md).
Evaluation only: no method runs, no stored answer or threshold changes. The registration starts from the stored
truth only; the stored answers of ours and of BEVPlace++ enter only as extra poses at which the fitness is measured
and which are compared with the registered pose.

Procedure: the one of docs/proof/truth_corrected.md (scripts/proof/truth_fix.py), adapted:

  local map   map-session keyframes (one per 2 m of path) within 30 m (horizontal) of the stored query truth, each
              placed with the map session's stored truth, merged, cut to 80 m, 0.25 m voxels
  start (a)   the stored truth
  start (b)   grid search around the stored truth: 0.5 m grid within +-12 m, heading -2 / 0 / +2 deg; score = share of
              the query points (0.5 m voxels, ground left out) in an occupied map voxel (grown by one voxel in x, y).
              CHANGE: ground left out = points more than 0.7 m above the ground height of the scan (5 % quantile of
              the heights of the points 3-20 m away), instead of the fixed "1.2 m below the sensor" of MulRan (the
              sensor height differs: NCLT body frame near the ground, Road Trip roof 2.2 m)
  GICP        small_gicp, voxels 1.0 / 0.5 / 0.25 m, correspondences within 5 / 2 / 1 m, 40 / 30 / 30 iterations,
              from both starts; registered pose = end pose with the higher fitness
  quality     both starts end within 0.5 m and 1 deg; fitness >= 0.5; a map keyframe within 15 m of the registered
              position
  fitness     share of the query points (0.25 m voxels) with a map point within 0.5 m; inlier RMSE = RMS distance
              of those points. ADDED: both measured at the stored truth, at the registered pose, at our answer and
              at the BEVPlace++ answer (NCLT)

  truth_check.py plan [--only main|mulran]    query lists (seeded samples) and map keyframes per set
  truth_check.py run SET --part i --nparts n  register block i of the queries of SET (SET: nclt, rt_l0718, rt_l0806,
                                              full_rt_l0718, full_rt_l0806 = every own query of the loop,
                                              mulran_DCC02 / _Riverside02 / _Sejong02 = control samples)
  truth_check.py merge                        merge parts into res/<SET>.parquet
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MAIN = Path('/home/leonard/git/ellipse-recog')
sys.path[:0] = [str(ROOT / 'scripts' / 'lidar_benchmarks'), str(ROOT / 'scripts' / 'boreas'),
                str(ROOT / 'scripts' / 'proof')]
import truth_fix as TF  # noqa: E402  (grid search, occupancy grid, rotation helpers of the MulRan correction)

OUT = Path('/media/leonard/T9/ellipse-recog/truth_check_20261229')
CACHE = Path(os.environ.get('TRUTH_CACHE', '/home/leonard/git/ellipse-recog/data/work/truth_full/cache'))
# scan cache on the main disk (2026-12-30); the T9 is needed by other runs
ROWS = MAIN / 'data' / 'work' / 'demos' / 'paper_tables' / 'rows'
FROWS = MAIN / 'data' / 'work' / 'demos' / 'final_f' / 'rows'
FRAMES = MAIN / 'data' / 'work' / 'demos' / 'fp_audit' / 'frames.pkl'
SEED = 20261229
NCLT_MAP = '2012-01-15'
RT_LOOPS = {'rt_l0718': ('2025-07-18-10-00', 'rt_l0718_map'), 'rt_l0806': ('2025-08-06-06-33', 'rt_l0806_map')}
N_NCLT_IN, N_NCLT_NONE = 500, 500
N_RT_OUT, N_RT_IN = 600, 300
N_MULRAN = 300          # MulRan control: answers of ours per sequence
GROUND_UP = 0.7           # grid score: points more than 0.7 m above the ground height of the scan
R_LOCAL, CROP, VOX = TF.R_LOCAL, TF.CROP, TF.VOX_CACHE
STAGES = TF.STAGES
SAME_T, SAME_R, FIT_R, FIT_MIN, COVER_R = TF.SAME_T, TF.SAME_R, TF.FIT_R, TF.FIT_MIN, TF.COVER_R


def P16(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, str):
        v = json.loads(v)
    return np.asarray(v, float).reshape(4, 4)


def inside(te, re):
    return (te <= 2.0) & (re <= 5.0)


# ---- data access ---------------------------------------------------------------------------------------------------
class NcltSrc:
    def __init__(self):
        import data as Dm
        self.D = Dm.dataset('nclt')

    def map_poses(self):
        k = np.asarray(self.D.sampled(NCLT_MAP, 2.0), int)
        return k, self.D.poses(NCLT_MAP)[k]

    def scan(self, sess, key):
        return self.D.scan(sess, int(key))


class RtSrc:
    def __init__(self, loop):
        import rt_night as RN
        self.RN, self.RT = RN, RN.RT
        self.mdrive = RT_LOOPS[loop][0]
        self.seqs = {}

    def S(self, s):
        if s not in self.seqs:
            from ellipse_recog.boreas.sequence import Sequence
            self.seqs[s] = Sequence(self.RT.seqname(s), root=self.RN.LINKS, require_complete=False)
        return self.seqs[s]

    def map_poses(self):
        D = self.RN.ListedDrive(self.mdrive, self.RT.selection(self.mdrive, self.RT.KF_STEP))
        return D.stamps.astype(np.int64), D.poses()

    def scan(self, sess, key):
        p = self.S(sess).deskewed_scan(int(key))[:, :3].astype(np.float32)
        return p[np.linalg.norm(p, axis=1) > 1.0]


class MulranSrc:
    """MulRan control set: map session of truth_fix.py (DCC01, Riverside01, Sejong01), keyframes one per 2 m."""

    def __init__(self, seq):
        import data as Dm
        self.D = Dm.dataset('mulran')
        self.seq, self.mdrive = seq, TF.MAPS[seq]

    def map_poses(self):
        k = np.asarray(self.D.sampled(self.mdrive, TF.KEY_STEP), int)
        return k, self.D.poses(self.mdrive)[k]

    def scan(self, sess, key):
        return self.D.scan(sess, int(key))


def source(setname):
    if setname == 'nclt' or setname.startswith('full_nclt_'):
        return NcltSrc()
    if setname.startswith('mulran_'):
        return MulranSrc(setname[7:])
    return RtSrc(setname.replace('full_', ''))


def cached(src, sess, key):
    """Scan (sensor frame as the methods read it, points within 1 m removed), 0.25 m voxels; cached on the T9."""
    import small_gicp
    f = CACHE / sess / f'{int(key)}.npy'
    if f.exists():
        try:
            return np.load(f)
        except Exception:  # noqa: BLE001  (partial file of a killed job)
            pass
    p = src.scan(sess, key).astype(np.float64)
    v = small_gicp.voxelgrid_sampling(p, VOX).points()[:, :3].astype(np.float32)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f'.tmp{os.getpid()}.npy')
    np.save(tmp, v)
    os.replace(tmp, f)
    return v


# ---- plan ----------------------------------------------------------------------------------------------------------
def _rows(name, cols=None):
    return pd.read_parquet(ROWS / f'{name}.parquet', columns=cols)


def plan_nclt(rng):
    import data as Dm
    D = Dm.dataset('nclt')
    o = _rows('nclt_ours_uf')
    o = o[o['own']].reset_index(drop=True)
    b = _rows('nclt_bevplace')
    b = b[b['own']].set_index(['seq', 'frame'])
    f3 = pd.read_parquet(FROWS / 'nclt_ours_uf3.parquet', columns=['own', 'seq', 'frame', 'lab3'])
    f3 = f3[f3['own']].set_index(['seq', 'frame'])['lab3']
    key = list(zip(o['seq'], o['frame']))
    bo = b.loc[key].reset_index()
    acc, ins = o['acc'].to_numpy(), inside(o['te'], o['re']).to_numpy()
    bacc, bins_ = bo['acc'].to_numpy(), inside(bo['te'], bo['re']).to_numpy()
    grp = {'ours_out': np.flatnonzero(acc & ~ins),
           'ours_in': np.sort(rng.choice(np.flatnonzero(acc & ins), N_NCLT_IN, replace=False)),
           'none': np.sort(rng.choice(np.flatnonzero(~acc), N_NCLT_NONE, replace=False)),
           'bev_out': np.flatnonzero(bacc & ~bins_)}
    sel = np.unique(np.concatenate(list(grp.values())))
    rec = []
    for i in sel:
        r, rb = o.iloc[i], bo.iloc[i]
        Tq = D.poses(r['seq'])[int(r['frame'])]
        rec.append(dict(set='nclt', seq=r['seq'], frame=int(r['frame']), key=int(r['frame']),
                        groups=','.join(g for g, v in grp.items() if i in set(v.tolist())),
                        Tq=Tq.ravel().tolist(),
                        ours=P16(r['est']).ravel().tolist() if r['acc'] else None,
                        ours_te=float(r['te']) if r['acc'] else np.nan, ours_re=float(r['re']) if r['acc'] else np.nan,
                        ours_lab3=f3.get((r['seq'], int(r['frame'])), 'none'),
                        bev=P16(rb['est']).ravel().tolist() if rb['acc'] else None,
                        bev_te=float(rb['te']) if rb['acc'] else np.nan, bev_re=float(rb['re']) if rb['acc'] else np.nan))
    return pd.DataFrame(rec), {g: int(len(v)) for g, v in grp.items()}


def _rt_frames():
    import pickle
    with open(FRAMES, 'rb') as fh:
        f = pickle.load(fh)
    return f[(f['row'] == 'ours_uf') & f['set'].isin(list(RT_LOOPS)) & f['own']].reset_index(drop=True)


def _rt_rec(r, groups, setname):
    acc = bool(r['acc'])
    return dict(set=setname, seq=r['seq'], frame=int(r['frame']), key=int(r['stamp']), groups=groups,
                direction=r['direction'], Tq=list(r['truth']),
                ours=list(r['est']) if acc else None, ours_te=float(r['te']) if acc else np.nan,
                ours_re=float(r['re']) if acc else np.nan, ours_lab=r['lab'], ours_lab3=None, bev=None,
                bev_te=np.nan, bev_re=np.nan)


def plan_rt(rng, loop):
    f = _rt_frames()
    f = f[f['set'] == loop].reset_index(drop=True)
    acc = f['acc'].to_numpy()
    ins = inside(f['te'], f['re']).to_numpy()
    grp = {'ours_out': np.sort(rng.choice(np.flatnonzero(acc & ~ins), N_RT_OUT, replace=False)),
           'ours_in': np.sort(rng.choice(np.flatnonzero(acc & ins), N_RT_IN, replace=False))}
    rec = [_rt_rec(f.iloc[i], g, loop) for g, v in grp.items() for i in v]
    full = [_rt_rec(f.iloc[i], 'all', f'full_{loop}') for i in range(len(f))]
    return pd.DataFrame(rec), pd.DataFrame(full), {g: int(len(v)) for g, v in grp.items()} | {
        'outside_total': int((acc & ~ins).sum()), 'inside_total': int((acc & ins).sum()), 'queries': int(len(f))}


def plan_nclt_full():
    """Every own query of the six NCLT test sessions (2026-12-30): the full correction; answers of ours and of
    BEVPlace++ only for the three-way fitness."""
    import data as Dm
    D = Dm.dataset('nclt')
    o = _rows('nclt_ours_uf')
    o = o[o['own']].reset_index(drop=True)
    b = _rows('nclt_bevplace')
    b = b[b['own']].set_index(['seq', 'frame'])
    bo = b.loc[list(zip(o['seq'], o['frame']))].reset_index()
    f3 = pd.read_parquet(FROWS / 'nclt_ours_uf3.parquet', columns=['own', 'seq', 'frame', 'lab3'])
    f3 = f3[f3['own']].set_index(['seq', 'frame'])['lab3']
    out = {}
    for seq in D.TEST:
        rec = []
        for i in np.flatnonzero((o['seq'] == seq).to_numpy()):
            r, rb = o.iloc[i], bo.iloc[i]
            ins = bool(inside(r['te'], r['re']))
            rec.append(dict(set=f'full_nclt_{seq}', seq=seq, frame=int(r['frame']), key=int(r['frame']),
                            groups='none' if not r['acc'] else ('ours_in' if ins else 'ours_out'),
                            Tq=D.poses(seq)[int(r['frame'])].ravel().tolist(),
                            ours=P16(r['est']).ravel().tolist() if r['acc'] else None,
                            ours_te=float(r['te']) if r['acc'] else np.nan, ours_re=float(r['re']) if r['acc'] else np.nan,
                            ours_lab3=f3.get((seq, int(r['frame'])), 'none'),
                            bev=P16(rb['est']).ravel().tolist() if rb['acc'] else None,
                            bev_te=float(rb['te']) if rb['acc'] else np.nan,
                            bev_re=float(rb['re']) if rb['acc'] else np.nan))
        out[seq] = pd.DataFrame(rec)
    return out


def plan_mulran(rng, seq):
    """Control on MulRan: seeded sample of answers of ours (single scan, two tests), every label; for the fitness at
    our answer, which the corrected-truth files of truth_fix.py do not hold."""
    import data as Dm
    D = Dm.dataset('mulran')
    o = _rows(f"{TF.SETOF[seq]}_ours_uf")
    o = o[o['own'] & (o['seq'] == seq) & o['acc']].reset_index(drop=True)
    sel = np.sort(rng.choice(len(o), N_MULRAN, replace=False))
    rec = []
    for i in sel:
        r = o.iloc[i]
        rec.append(dict(set=f'mulran_{seq}', seq=seq, frame=int(r['frame']), key=int(r['frame']),
                        groups='ours_in' if inside(r['te'], r['re']) else 'ours_out',
                        Tq=D.poses(seq)[int(r['frame'])].ravel().tolist(), ours=P16(r['est']).ravel().tolist(),
                        ours_te=float(r['te']), ours_re=float(r['re']), bev=None, bev_te=np.nan, bev_re=np.nan))
    return pd.DataFrame(rec)


def map_keys_near(mk_xy, Tq_xy):
    from scipy.spatial import cKDTree
    d, _ = cKDTree(Tq_xy).query(mk_xy)
    return d <= R_LOCAL + 2.0


def cmd_plan(a):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'plan').mkdir(exist_ok=True)
    fi = OUT / 'plan' / 'info.json'
    info = json.loads(fi.read_text()) if fi.exists() else {}
    sets = {}
    if a.only in ('', 'main'):
        rng = np.random.default_rng(SEED)
        q, info['nclt'] = plan_nclt(rng)
        sets['nclt'] = q
        for loop in RT_LOOPS:
            q, full, info[loop] = plan_rt(rng, loop)
            sets[loop], sets[f'full_{loop}'] = q, full
    if a.only == 'nclt_full':
        for seq, q in plan_nclt_full().items():
            sets[f'full_nclt_{seq}'] = q
    if a.only in ('', 'mulran'):
        rng = np.random.default_rng(SEED + 1)
        for seq in TF.MAPS:
            sets[f'mulran_{seq}'] = plan_mulran(rng, seq)
    for name, q in sets.items():
        src = source(name)
        mk, mp = src.map_poses()
        Tq = np.stack([np.asarray(v).reshape(4, 4) for v in q['Tq']])
        keep = map_keys_near(mp[:, :2, 3], Tq[:, :2, 3])
        q.to_parquet(OUT / 'plan' / f'{name}.parquet')
        np.savez(OUT / 'plan' / f'{name}_map.npz', keys=mk[keep], poses=mp[keep], all_xy=mp[:, :2, 3])
        info.setdefault('sizes', {})[name] = dict(queries=int(len(q)), map_keys=int(keep.sum()))
        print(name, len(q), 'queries', int(keep.sum()), 'map keyframes', flush=True)
    fi.write_text(json.dumps(info, indent=1))


# ---- registration --------------------------------------------------------------------------------------------------
def ground_z(src):
    r = np.hypot(src[:, 0], src[:, 1])
    z = src[(r > 3) & (r < 20), 2]
    return float(np.quantile(z, 0.05)) if len(z) > 50 else float(np.quantile(src[:, 2], 0.05))


def fit_rmse(tree, src, T):
    p = src @ T[:3, :3].T + T[:3, 3]
    d, _ = tree.query(p, distance_upper_bound=FIT_R)
    ok = np.isfinite(d)
    return float(ok.mean()), float(np.sqrt(np.mean(d[ok] ** 2))) if ok.any() else np.nan


def rel(Ta, Tb):
    """Pose Tb relative to Ta: translation (world) dx, dy, dz; rotation Ra^T Rb split into yaw, roll, pitch, tilt."""
    d = Tb[:3, 3] - Ta[:3, 3]
    R = Ta[:3, :3].T @ Tb[:3, :3]
    return dict(dx=float(d[0]), dy=float(d[1]), dz=float(d[2]), dh=float(np.hypot(d[0], d[1])),
                dt=float(np.linalg.norm(d)), yaw=TF.yaw_deg(R),
                roll=float(np.degrees(np.arctan2(R[2, 1], R[2, 2]))),
                pitch=float(np.degrees(np.arcsin(np.clip(-R[2, 0], -1, 1)))),
                tilt=float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))), rot=TF.rot_deg(R))


def world_tilt(T):
    return float(np.degrees(np.arccos(np.clip(T[2, 2], -1, 1))))


def register(row, mk, mp, mk_all_xy, get, msess, threads=2):
    import small_gicp
    from scipy.spatial import cKDTree
    Tq = np.asarray(row['Tq'], float).reshape(4, 4)
    near = np.flatnonzero(np.hypot(*(mp[:, :2, 3] - Tq[:2, 3]).T) <= R_LOCAL)
    rec = dict(set=row['set'], seq=row['seq'], frame=int(row['frame']), key=int(row['key']), n_keys=int(len(near)))
    if len(near) == 0:
        rec['status'] = 'no map keyframe within 30 m'
        return rec
    iq = np.linalg.inv(Tq)
    parts = []
    for j in near:
        X = iq @ mp[j]
        parts.append(get(msess, mk[j]).astype(np.float64) @ X[:3, :3].T + X[:3, 3])
    tgt = np.concatenate(parts)
    tgt = tgt[np.linalg.norm(tgt[:, :2], axis=1) <= CROP]
    tgt = small_gicp.voxelgrid_sampling(tgt, VOX).points()[:, :3]
    src = get(row['seq'], row['key']).astype(np.float64)
    zg = ground_z(src)
    TF.GRID_ZMIN = zg + GROUND_UP                       # grid_search of truth_fix reads this module value
    Tg, g1, g2, g0 = TF.grid_search(tgt, src)
    rec.update(ground_z=zg, grid_x=float(Tg[0, 3]), grid_y=float(Tg[1, 3]), grid_yaw=TF.yaw_deg(Tg[:3, :3]),
               grid_score=g1, grid_second=g2, grid_at_truth=g0)
    pre = [(small_gicp.preprocess_points(tgt, ds, num_threads=threads),
            small_gicp.preprocess_points(src, ds, num_threads=threads)[0], mc, it) for ds, mc, it in STAGES]
    tree = cKDTree(tgt)
    srcd = small_gicp.voxelgrid_sampling(src, 0.25).points()[:, :3]
    rec['fit_truth'], rec['rmse_truth'] = fit_rmse(tree, srcd, np.eye(4))
    W = {}
    for tag, X0 in (('a', np.eye(4)), ('b', Tg)):
        X = X0.copy()
        for (tpc, ttree), spc, mc, it in pre:
            r = small_gicp.align(tpc, spc, ttree, X, registration_type='GICP', max_correspondence_distance=mc,
                                 num_threads=threads, max_iterations=it)
            X = np.asarray(r.T_target_source)
        f, e = fit_rmse(tree, srcd, X)
        rec.update({f'{tag}_fit': f, f'{tag}_rmse': e, f'{tag}_move': float(np.linalg.norm(X[:3, 3] - X0[:3, 3]))})
        W[tag] = Tq @ X
    rec['ab_dt'] = float(np.linalg.norm(W['a'][:3, 3] - W['b'][:3, 3]))
    rec['ab_dr'] = TF.rot_deg(W['a'][:3, :3].T @ W['b'][:3, :3])
    tag = 'a' if rec['a_fit'] >= rec['b_fit'] else 'b'
    Wc = W[tag]
    rec['fit'], rec['rmse'] = rec[f'{tag}_fit'], rec[f'{tag}_rmse']
    rec['W'] = Wc.ravel().tolist()
    rec.update({f'off_{k}': v for k, v in rel(Tq, Wc).items()})
    rec['tilt_stored'], rec['tilt_reg'] = world_tilt(Tq), world_tilt(Wc)
    for m in ('ours', 'bev'):
        E = P16(row.get(m))
        if E is None:
            continue
        rec[f'fit_{m}'], rec[f'rmse_{m}'] = fit_rmse(tree, srcd, iq @ E)
        rv = rel(Wc, E)
        rec[f'{m}_te_reg'], rec[f'{m}_re_reg'] = rv['dt'], rv['rot']
        rec[f'{m}_dz_reg'], rec[f'{m}_tilt_reg'], rec[f'{m}_yaw_reg'] = rv['dz'], rv['tilt'], rv['yaw']
        rs = rel(Tq, E)
        rec[f'{m}_tilt_st'], rec[f'{m}_yaw_st'], rec[f'{m}_dz_st'] = rs['tilt'], rs['yaw'], rs['dz']
        rec[f'tilt_{m}'] = world_tilt(E)
    rec['d_map'] = float(np.min(np.hypot(*(mk_all_xy - Wc[:2, 3]).T)))
    if not (rec['ab_dt'] <= SAME_T and rec['ab_dr'] <= SAME_R):
        rec['status'] = 'starts disagree'
    elif rec['fit'] < FIT_MIN:
        rec['status'] = 'low fitness'
    elif rec['d_map'] > COVER_R:
        rec['status'] = 'no map keyframe within 15 m'
    else:
        rec['status'] = 'ok'
    return rec


def cmd_run(a):
    q = pd.read_parquet(OUT / 'plan' / f'{a.set}.parquet')
    z = np.load(OUT / 'plan' / f'{a.set}_map.npz')
    mk, mp, mk_all_xy = z['keys'], z['poses'], z['all_xy']
    src = source(a.set)
    msess = NCLT_MAP if isinstance(src, NcltSrc) else src.mdrive
    q = q.sort_values(['seq', 'frame']).reset_index(drop=True)
    mine = np.array_split(np.arange(len(q)), a.nparts)[a.part]
    if a.limit:
        mine = mine[:a.limit]
    outd = OUT / ('reg_test' if a.limit else 'reg') / a.set
    outd.mkdir(parents=True, exist_ok=True)
    need, seen = [], set()
    for i in mine:
        Tq = np.asarray(q.at[i, 'Tq']).reshape(4, 4)
        for j in np.flatnonzero(np.hypot(*(mp[:, :2, 3] - Tq[:2, 3]).T) <= R_LOCAL):
            if int(mk[j]) not in seen:
                seen.add(int(mk[j]))
                need.append((msess, int(mk[j])))
        need.append((q.at[i, 'seq'], int(q.at[i, 'key'])))
    done, cv = set(), threading.Condition()

    def fetch():
        for s, k in need:
            try:
                cached(src, s, k)
            except Exception as e:  # noqa: BLE001
                print('read error', s, k, e, flush=True)
            with cv:
                done.add((s, k))
                cv.notify_all()

    def get(s, k):
        with cv:
            cv.wait_for(lambda: (s, int(k)) in done, timeout=900)
        return cached(src, s, k)

    threading.Thread(target=fetch, daemon=True).start()
    chunk, t0, n_done = 50, time.time(), 0
    for c0 in range(0, len(mine), chunk):
        f_out = outd / f'p{a.part:02d}_{c0:06d}.parquet'
        idx = mine[c0:c0 + chunk]
        if f_out.exists():
            continue
        recs = []
        for i in idx:
            row = q.iloc[i].to_dict()
            try:
                rec = register(row, mk, mp, mk_all_xy, get, msess, threads=a.threads)
            except Exception as e:  # noqa: BLE001
                rec = dict(set=a.set, seq=row['seq'], frame=int(row['frame']), key=int(row['key']),
                           status=f'error {type(e).__name__}: {str(e)[:120]}')
            recs.append(rec)
        n_done += len(idx)
        pd.DataFrame(recs).to_parquet(f_out)
        ok = sum(r.get('status') == 'ok' for r in recs)
        print(f'{a.set} part {a.part} {c0 + len(idx)}/{len(mine)} ok {ok}/{len(recs)} '
              f'{(time.time() - t0) / n_done:.2f} s/query', flush=True)


def cmd_merge(a):
    (OUT / 'res').mkdir(exist_ok=True)
    for d in sorted((OUT / 'reg').glob('*')):
        fs = sorted(d.glob('p*.parquet'))
        if not fs:
            continue
        r = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True).drop_duplicates(['seq', 'frame'])
        q = pd.read_parquet(OUT / 'plan' / f'{d.name}.parquet').drop(columns=['set'])
        m = q.merge(r, on=['seq', 'frame', 'key'], how='left').sort_values(['seq', 'frame'])
        m.to_parquet(OUT / 'res' / f'{d.name}.parquet')
        print(d.name, len(m), m['status'].value_counts(dropna=False).to_dict())


FIX = Path('/media/leonard/T9/ellipse-recog/truth_fix/truth')
EXPORT_COLS = ['seq', 'frame', 'key', 'n_keys', 'status', 'grid_x', 'grid_y', 'grid_yaw', 'grid_score', 'grid_second',
               'grid_at_truth', 'fit_truth', 'rmse_truth', 'a_fit', 'a_move', 'b_fit', 'b_move', 'ab_dt', 'ab_dr', 'fit',
               'rmse', 'W', 'd_map']


def cmd_export(a):
    """Corrected truth files beside the MulRan ones (format of that folder's README): one per Road Trip loop
    (rt_l0718, rt_l0806) and per NCLT test session (nclt_<session>), written only when every query is registered."""
    for f in sorted((OUT / 'res').glob('full_*.parquet')):
        d = pd.read_parquet(f)
        if d['status'].isna().any():
            print('skip (not complete)', f.name, int(d['status'].isna().sum()), 'queries left')
            continue
        cols = [c for c in EXPORT_COLS + ['direction'] if c in d]
        e = d[cols].copy()
        if f.stem.startswith('full_rt_'):
            e = e.rename(columns={'key': 'stamp'})
        else:
            e = e.drop(columns=['key'])
        for k, c in (('off_x', 'off_dx'), ('off_y', 'off_dy'), ('off_z', 'off_dz'), ('off_yaw', 'off_yaw'),
                     ('off_rot', 'off_rot'), ('off_roll', 'off_roll'), ('off_pitch', 'off_pitch'),
                     ('off_tilt', 'off_tilt')):
            e[k] = d[c]
        name = f.stem.replace('full_', '')
        e.to_parquet(FIX / f'{name}.parquet')
        print('wrote', FIX / f'{name}.parquet', len(e), 'ok', int((e['status'] == 'ok').sum()), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    pl = sp.add_parser('plan')
    pl.add_argument('--only', default='', choices=['', 'main', 'mulran', 'nclt_full'])
    b = sp.add_parser('run')
    b.add_argument('set')
    b.add_argument('--part', type=int, default=0)
    b.add_argument('--nparts', type=int, default=1)
    b.add_argument('--limit', type=int, default=0)
    b.add_argument('--threads', type=int, default=2)
    sp.add_parser('merge')
    sp.add_parser('export')
    a = ap.parse_args()
    {'plan': cmd_plan, 'run': cmd_run, 'merge': cmd_merge, 'export': cmd_export}[a.cmd](a)


if __name__ == '__main__':
    main()
