"""Front-end study on Oxford Spires: what the IMU levelling of the query costs, and the vertical from the scene.

Front-end C (objects + topview@r03) on the tuning queries (1 s submaps) with four levelling rotations:
  imu      the IMU gravity of the chain file (reference; the stored landmarks)
  oracle   ORACLE: the vertical of the ground truth in the scan frame (an audit row, never a method)
  scene    the scene vertical, no IMU (ellipse_recog.landmarks.scene_gravity.estimate_up_multi)
  hybrid   the scene vertical started from the IMU vertical (estimate_up with u0 = IMU)

  ups       per tuning query: the four verticals, the scene quality, and the landmarks of oracle / scene / hybrid
            (cache: OUT/ups_tune.npz, OUT/lm/<variant>/<uid>.npz); 2 worker processes
  tilt      tilt error tables (ORACLE) and the constant-offset check of the IMU vertical
  repeat    repeatability (fe_repeat.bench) of every variant against the stored TLS maps
  queries --variant V [--limit N]   engine on the tuning queries (own map, both control maps; GPU, run under the lock)
  eval      decision from the STORED map statistics, scoring, diagnosis per variant (ORACLE)
  nogyro    part 3: the 1 s submap with no IMU (identity GICP start, no gyro) on a sample, repeatability only

Only the query side changes: the stored TLS maps (copied to OUT/maps for the engine caches) and the stored map
statistics of the final design are used. The landmarks are levelled for the engine with the same rotation that the
detector used, and the pose of the scan frame is T_map_level @ R.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'src'))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'scripts' / 'study'))
import fe_repeat as FR  # noqa: E402
import tls_bench as B  # noqa: E402

from ellipse_recog.landmarks import scene_gravity as SG  # noqa: E402

OUT = Path('/media/leonard/T9/ellipse-recog/spires_frontend/gravity')
DETS = ('objects', 'topview@r03')
VARIANTS = ('imu', 'oracle', 'scene', 'hybrid', 'scene2')
SF = Path('/media/leonard/T9/ellipse-recog/spires_final')


def ang(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


# ---- ups and landmarks ---------------------------------------------------------------------------------------------
def lm_path(variant, uid):
    return OUT / 'lm' / variant / f'{uid}.npz'


def _ups_job(r):
    uid = r['uid']
    f = OUT / 'ups' / f'{uid}.npz'
    if f.exists():
        return 'cached'
    p, R_imu = B.load_cloud(r, 'sub')
    up_imu = np.load(B.OUT / 'chain' / f'{uid}.npz')['up']
    up_imu = up_imu / np.linalg.norm(up_imu)
    t0 = time.perf_counter()
    u_sc, q_sc = SG.estimate_up_multi(p)
    t1 = time.perf_counter()
    u_hy, q_hy = SG.estimate_up(p, u0=up_imu)
    t2 = time.perf_counter()
    # ORACLE (the audit only): the vertical of the ground truth in the scan frame
    up_true = B.truth()[uid][:3, :3].T @ np.array([0.0, 0.0, 1.0])
    rec = dict(up_imu=up_imu, up_true=up_true, up_scene=u_sc, up_hybrid=u_hy, sig_scene=q_sc['sigma_deg'],
               sig_hybrid=q_hy['sigma_deg'], nw=q_sc['n_wall'], nf=q_sc['n_floor'], nsol=q_sc.get('n_sol', 0),
               t_scene=t1 - t0, t_hybrid=t2 - t1, n_points=len(p))
    tdet = {}
    for v, u in (('oracle', up_true), ('scene', u_sc), ('hybrid', u_hy)):
        R = B.level_rotation(u)
        for det in DETS:
            g = lm_path(v, uid).with_name(f'{uid}.{det}.npz')
            o = B.run_detector(det, p, R, side='mobile')
            tdet[f'{v}_{det}'] = o['t']
            g.parent.mkdir(parents=True, exist_ok=True)
            np.savez(g, xyz=o['xyz'], score=o['score'], size=o['size'], R=R)
    rec.update({f't_{k}': x for k, x in tdet.items()})
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f'{uid}.{os.getpid()}.tmp.npz')
    np.savez(tmp, **rec)
    tmp.replace(f)
    return 'ok'


def _scene2_job(r):
    """scene2: estimate_up_multi with select='prefer_z' (the first run 'scene' used select='max')."""
    uid = r['uid']
    f = OUT / 'ups2' / f'{uid}.npz'
    if f.exists():
        return 'cached'
    p, _ = B.load_cloud(r, 'sub')
    t0 = time.perf_counter()
    u, q = SG.estimate_up_multi(p, select='prefer_z')
    t1 = time.perf_counter()
    R = B.level_rotation(u)
    for det in DETS:
        o = B.run_detector(det, p, R, side='mobile')
        g = lm_path('scene2', uid).with_name(f'{uid}.{det}.npz')
        g.parent.mkdir(parents=True, exist_ok=True)
        np.savez(g, xyz=o['xyz'], score=o['score'], size=o['size'], R=R)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f'{uid}.{os.getpid()}.tmp.npz')
    np.savez(tmp, up_scene2=u, sig_scene2=q['sigma_deg'], t_scene2=t1 - t0)
    tmp.replace(f)
    return 'ok'


def cmd_scene2(a):
    from multiprocessing import Pool
    rows = FR.tuning_queries().to_dict('records')
    with Pool(a.workers) as pl:
        for i, s in enumerate(pl.imap_unordered(_scene2_job, rows, chunksize=2)):
            if i % 100 == 0:
                print(f'{i}/{len(rows)} {s}', flush=True)
    uids = [r['uid'] for r in rows]
    z = [np.load(OUT / 'ups2' / f'{u}.npz') for u in uids]
    np.savez(OUT / 'ups_scene2_tune.npz', uid=np.array(uids), **{k: np.stack([x[k] for x in z]) for k in z[0].files})
    print('done', OUT / 'ups_scene2_tune.npz', flush=True)


def cmd_ups(a):
    from multiprocessing import Pool
    Q = FR.tuning_queries()
    if a.limit:
        Q = Q.groupby('site', group_keys=False).head(a.limit)
    rows = Q.to_dict('records')
    t0 = time.time()
    with Pool(a.workers) as pl:
        for i, s in enumerate(pl.imap_unordered(_ups_job, rows, chunksize=2)):
            if i % 50 == 0:
                print(f'{i}/{len(rows)} {s} {time.time() - t0:.0f}s', flush=True)
    collect()


def collect():
    Q = FR.tuning_queries()
    recs = {}
    for r in Q.itertuples():
        f = OUT / 'ups' / f'{r.uid}.npz'
        if f.exists():
            recs[r.uid] = dict(np.load(f))
    uids = list(recs)
    keys = list(next(iter(recs.values())).keys())
    np.savez(OUT / 'ups_tune.npz', uid=np.array(uids), **{k: np.stack([recs[u][k] for u in uids]) for k in keys})
    print(f'{len(uids)} of {len(Q)} queries in', OUT / 'ups_tune.npz', flush=True)


def ups_table() -> pd.DataFrame:
    z = np.load(OUT / 'ups_tune.npz')
    d = pd.DataFrame({'uid': z['uid']})
    for k in z.files:
        if k != 'uid' and z[k].ndim == 1:
            d[k] = z[k]
    for k in ('up_imu', 'up_true', 'up_scene', 'up_hybrid'):
        d[k] = list(z[k])
    Q = FR.tuning_queries()[['uid', 'sequence', 'site', 'env']]
    return d.merge(Q, on='uid')


def up_of(variant: str) -> dict:
    if variant == 'scene2':
        z = np.load(OUT / 'ups_scene2_tune.npz')
        return dict(zip(z['uid'].tolist(), z['up_scene2']))
    d = ups_table()
    return dict(zip(d.uid, d[f'up_{"true" if variant == "oracle" else variant}']))


def lm_variant(variant: str, uid: str):
    """xyz (scan frame), |score|, size, tag of front-end C under one levelling."""
    xs, ss, zs, tg = [], [], [], []
    for tag, det in enumerate(DETS):
        if variant == 'imu':
            z = B.load_lm(det, 'sub', uid)
        else:
            z = np.load(lm_path(variant, uid).with_name(f'{uid}.{det}.npz'))
        x = np.asarray(z['xyz'], np.float64).reshape(-1, 3)
        xs.append(x), ss.append(np.abs(z['score'])), zs.append(np.asarray(z['size'])), \
            tg.append(np.full(len(x), tag, np.int8))
    return np.concatenate(xs), np.concatenate(ss).astype(np.float32), np.concatenate(zs).astype(np.float32), \
        np.concatenate(tg)


# ---- tilt error (ORACLE) --------------------------------------------------------------------------------------------
def _st(x):
    x = np.asarray(x, float)
    return f'{np.median(x):.2f} / {np.percentile(x, 90):.2f} / {np.percentile(x, 95):.2f} / {np.max(x):.2f}'


def tangent(u, ref):
    """Small-angle error vector of u against ref (rad), in the scan frame: ref x u."""
    return np.cross(ref, u)


def cmd_tilt(a):
    d = ups_table()
    for v in ('imu', 'scene', 'hybrid'):
        d[f'e_{v}'] = [ang(u, t) for u, t in zip(d[f'up_{v}'], d.up_true)]
    d['tilt'] = [ang(t, [0, 0, 1.0]) for t in d.up_true]
    print(f'{len(d)} tuning queries; tilt error deg (ORACLE), median / p90 / p95 / max')
    print('| group | n | IMU | scene | hybrid |\n|---|---|---|---|---|')
    groups = [('all', d)] + [(e, g) for e, g in d.groupby('env')] + [(s, g) for s, g in d.groupby('site')] + \
        [(f'{s} {e}', g) for (s, e), g in d.groupby(['site', 'env'])]
    for k, g in groups:
        print(f'| {k} | {len(g)} | {_st(g.e_imu)} | {_st(g.e_scene)} | {_st(g.e_hybrid)} |')
    print('\nfailure cases (scene error > 3 deg):')
    pd.set_option('display.width', 250)
    cols = ['uid', 'sequence', 'env', 'tilt', 'e_imu', 'e_scene', 'e_hybrid', 'sig_scene', 'nw', 'nf', 'nsol']
    print(d[d.e_scene > 3][cols].round(2).to_string(index=False))
    print('\nscene error against its quality sigma_deg (bins):')
    d['qb'] = pd.cut(d.sig_scene, [0, 0.05, 0.1, 0.2, 0.5, np.inf])
    print(d.groupby('qb', observed=True).agg(n=('e_scene', 'size'), med=('e_scene', 'median'),
                                             p95=('e_scene', lambda x: np.percentile(x, 95)),
                                             mx=('e_scene', 'max')).round(2).to_string())
    print('\nby device tilt (deg):')
    d['tb'] = pd.cut(d.tilt, [0, 10, 20, 30, 40, 90])
    print(d.groupby('tb', observed=True).agg(n=('e_scene', 'size'), imu=('e_imu', 'median'),
                                             scene=('e_scene', 'median'), scene_max=('e_scene', 'max'),
                                             hyb_max=('e_hybrid', 'max')).round(2).to_string())
    # constant offset of the IMU vertical in the scan frame (calibration of the IMU-to-LiDAR rotation)
    print('\nIMU vertical: mean error vector in the scan frame (ORACLE; deg; x, y, z components of truth x imu)')
    E = np.stack([tangent(u, t) for u, t in zip(d.up_imu, d.up_true)])
    d[['ex', 'ey', 'ez']] = np.degrees(E)
    print(d.groupby('sequence')[['ex', 'ey', 'ez']].agg(['mean', 'std']).round(2).to_string())
    m = np.degrees(E.mean(0))
    print('all: mean', m.round(3), 'norm', round(float(np.linalg.norm(m)), 3), 'deg')
    # remove it: rotate every IMU vertical by the mean offset (fitted on tuning = a tuned value); also leave one
    # sequence out (fitted on the other tuning sequences)
    from scipy.spatial.transform import Rotation

    def corrected(rows, off):
        Rc = Rotation.from_rotvec(-off).as_matrix()      # u_true ~ Rot(-e) u_imu with e = truth x imu
        return [ang(Rc @ u, t) for u, t in zip(rows.up_imu, rows.up_true)]
    allc = corrected(d, E.mean(0))
    loo = np.empty(len(d))
    for s in d.sequence.unique():
        k = (d.sequence == s).to_numpy()
        loo[k] = corrected(d[k], E[~k].mean(0))
    d['e_imu_c'], d['e_imu_loo'] = allc, loo
    print('| group | IMU | IMU minus mean offset (fitted on all tuning) | IMU minus offset (leave one sequence out) |')
    print('|---|---|---|---|')
    for k, g in [('all', d)] + [(e, g) for e, g in d.groupby('env')] + [(s, g) for s, g in d.groupby('sequence')]:
        print(f'| {k} | {_st(g.e_imu)} | {_st(g.e_imu_c)} | {_st(g.e_imu_loo)} |')
    print('\nprocessor time per query (ms, 1 thread): scene (5 starts) median %.0f p95 %.0f; hybrid median %.0f p95 '
          '%.0f' % (1e3 * d.t_scene.median(), 1e3 * d.t_scene.quantile(.95), 1e3 * d.t_hybrid.median(),
                    1e3 * d.t_hybrid.quantile(.95)))
    d.drop(columns=['up_imu', 'up_true', 'up_scene', 'up_hybrid']).to_csv(OUT / 'tilt_tune.csv', index=False)


# ---- repeatability -------------------------------------------------------------------------------------------------
def stored_maps():
    import cand_cover as CC
    maps = {}
    for site in (B.CC, B.KC, B.OQ):
        z = np.load(CC.map_dir('objects+topview@r03', site, 'v5sub') / 'landmarks.npz')
        maps[site] = (z['xyz'], z['tag'])
    return maps


def cmd_repeat(a):
    maps = stored_maps()
    pd.set_option('display.width', 250)
    have = set(ups_table().uid)
    Q = FR.tuning_queries()
    Q = Q[Q.uid.isin(have)]
    print(f'{len(Q)} queries')
    for v in a.variants.split(','):
        d = FR.bench(lambda uid: (lambda x: (x[0], x[3]))(lm_variant(v, uid)), maps, queries=Q)
        d.to_csv(OUT / f'repeat_{v}.csv', index=False)
        print(f'## {v}')
        print(FR.table(d).to_string(index=False))
        print(FR.table(d, by=('tag', 'site', 'env')).to_string(index=False), flush=True)


# ---- engine runs ---------------------------------------------------------------------------------------------------
def setup_fs(variant: str):
    """final_spires with this variant's query landmarks and levelling; maps copied to OUT/maps (engine caches are
    written beside them), stored map statistics read in place."""
    import final_spires as FS
    FS.MAPS = OUT / 'w' / 'maps'
    FS.RES = OUT / 'runs' / variant
    FS.STATS = SF / 'stats'                  # read only (decision)
    for site in FS.DEV:
        src, dst = SF / 'w' / 'maps' / f'{site}-{FS.SPEC}-v5sub', FS.map_dir(site, 'sub')
        if not (dst / 'landmarks.npz').exists():
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / 'landmarks.npz', dst / 'landmarks.npz')
            if (src / '.built').exists():
                shutil.copy2(src / '.built', dst / '.built')
    ups = up_of(variant) if variant != 'imu' else None

    def lm_raw(cloud, uid, cap_corners=None):
        assert cloud == 'sub' and cap_corners is None
        return lm_variant(variant, uid)

    def up_rotation(uid):
        if variant == 'imu':
            return B.level_rotation(np.load(B.OUT / 'chain' / f'{uid}.npz')['up'])
        return B.level_rotation(ups[uid])
    FS.lm_raw, FS.up_rotation = lm_raw, up_rotation
    return FS


def cmd_queries(a):
    FS = setup_fs(a.variant)
    ns = argparse.Namespace(split='tune', cloud='sub', acc=False, limit=a.limit)
    if not a.limit:
        have = set(up_of(a.variant)) if a.variant != 'imu' else None
        if have is not None and len(have) < 1294:
            raise SystemExit(f'only {len(have)} queries have landmarks')
    FS.cmd_queries(ns)


def cmd_eval(a):
    import final_spires_eval as EV
    pd.set_option('display.width', 250)
    for v in a.variants.split(','):
        FS = setup_fs(v)
        EV.FS = FS
        f = FS.RES / ('smoke_tune_sub_single.pkl' if a.smoke else 'tune_sub_single.pkl')
        if not f.exists():
            print('missing', f)
            continue
        d = EV.errors(EV.decide(pd.read_pickle(f)))
        print(f'## {v} ({f.name})')
        print(EV.HDR)
        print('\n'.join(EV.ours_table(d, v)))
        own = d[d['own']]
        tp = own['ans'] & own['tp_pose']
        print('TP indoor', int((tp & (own.env == 'indoor')).sum()), 'of', int((own.env == 'indoor').sum()),
              '; outdoor', int((tp & (own.env == 'outdoor')).sum()), 'of', int((own.env == 'outdoor').sum()))
        print('TP per site and env:', tp.groupby([own.site, own.env]).sum().to_dict())
        if a.diag:
            print('\n'.join(EV.diagnosis(d, v)[:40]))
        d[['form', 'map_site', 'uid', 'site', 'env', 's', 'g', 'o', 'S', 'G', 'Fc', 'ans', 'te', 're',
           'tp_pose']].to_csv(OUT / f'eval_{v}{"_smoke" if a.smoke else ""}.csv', index=False)
    print('levels of the stored map statistics:')
    for site in (B.CC, B.KC, B.OQ):
        print(EV.mapstat(site, 'sub', 'single').summary())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['ups', 'collect', 'tilt', 'repeat', 'queries', 'eval', 'nogyro', 'scene2'])
    ap.add_argument('--variant', default='imu', choices=VARIANTS)
    ap.add_argument('--variants', default='imu,oracle,scene,hybrid')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--diag', action='store_true')
    ap.add_argument('--n', type=int, default=100)
    a = ap.parse_args()
    if a.cmd == 'nogyro':
        import fe_gravity_nogyro as NG
        return NG.run(a)
    {'ups': cmd_ups, 'collect': lambda a: collect(), 'tilt': cmd_tilt, 'repeat': cmd_repeat, 'queries': cmd_queries,
     'eval': cmd_eval, 'scene2': cmd_scene2}[a.cmd](a)


if __name__ == '__main__':
    main()
