"""Part 3 of the levelling study (fe_gravity.py nogyro): does the 1 s submap need the IMU?

The stored submap (spires_submap.chain) de-skews every scan with the gyro and starts each scan-to-scan GICP with the
gyro rotation. Here: no de-skew, GICP start = identity rotation and the translation of the previous pair (constant
velocity, from the GICP itself), same GICP values (0.25 m down-sampling, 1 m correspondences, 30 iterations), and the
scene vertical (estimate_up_multi) for the levelling: no IMU at all. Same detectors (front-end C). Output: landmarks
under OUT/lm/nogyro and the repeatability table against the stored TLS maps, beside the 'scene' variant (stored
submap, scene vertical) on the same queries. ORACLE only in the repeatability and the tilt error.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

import fe_gravity as G
# NOGYRO_MODE: 'none' = no de-skew and identity start (no IMU); 'deskew' = gyro de-skew, identity start;
# 'init' = no de-skew, gyro start value. The variant name is nogyro, nogyro_deskew, nogyro_init.
MODE = os.environ.get('NOGYRO_MODE', 'none')
VAR = 'nogyro' if MODE == 'none' else f'nogyro_{MODE}'
import fe_repeat as FR
import tls_bench as B
from ellipse_recog.landmarks import scene_gravity as SG
from ellipse_recog.spires_submap import DOWNSAMPLE, MAX_CORR


def submap_noimu(row):
    import small_gicp
    s = B.seq(row['sequence'])
    k = int(row['scan'])
    st = s.times
    idx = [j for j in range(k, -1, -1) if st[k] - st[j] <= B.SUB_SPAN_S + 1e-6][::-1]
    pts = {j: s.points(j, deskew=(MODE == 'deskew')).astype(np.float64) for j in idx}
    T, t_prev = {k: np.eye(4)}, np.zeros(3)
    fit = []
    for j in idx[::-1][1:]:
        nxt = idx[idx.index(j) + 1]
        init = np.eye(4)
        if MODE == 'init':
            from ellipse_recog.spires_submap import imu_rotation
            init[:3, :3] = imu_rotation(s, st[j], st[nxt])
        init[:3, 3] = t_prev
        r = small_gicp.align(pts[nxt], pts[j], init, registration_type='GICP', downsampling_resolution=DOWNSAMPLE,
                             max_correspondence_distance=MAX_CORR, num_threads=1, max_iterations=30)
        rel = np.asarray(r.T_target_source)
        t_prev = rel[:3, 3]
        T[j] = T[nxt] @ rel
        fit.append(r.num_inliers)
    return np.concatenate([pts[j] @ T[j][:3, :3].T + T[j][:3, 3] for j in idx]), idx, T


def _job(r):
    uid = r['uid']
    f = G.lm_path(VAR, uid).with_name(f'{uid}.meta.npz')
    if f.exists():
        return 'cached'
    t0 = time.perf_counter()
    p, idx, T = submap_noimu(r)
    t1 = time.perf_counter()
    u, q = SG.estimate_up_multi(p)
    R = B.level_rotation(u)
    for det in G.DETS:
        o = B.run_detector(det, p, R, side='mobile')
        g = G.lm_path(VAR, uid).with_name(f'{uid}.{det}.npz')
        g.parent.mkdir(parents=True, exist_ok=True)
        np.savez(g, xyz=o['xyz'], score=o['score'], size=o['size'], R=R)
    # stored chain (gyro): relative rotation of the oldest scan, for the drift of the IMU-free chain (no truth)
    z = np.load(B.OUT / 'chain' / f'{uid}.npz')
    Tg = dict(zip(z['idx'].tolist(), z['T']))
    j0 = idx[0]
    drot = np.degrees(np.arccos(np.clip((np.trace(Tg[j0][:3, :3].T @ T[j0][:3, :3]) - 1) / 2, -1, 1))) \
        if j0 in Tg else np.nan
    dtr = float(np.linalg.norm(Tg[j0][:3, 3] - T[j0][:3, 3])) if j0 in Tg else np.nan
    up_true = B.truth()[uid][:3, :3].T @ np.array([0.0, 0.0, 1.0])      # ORACLE (audit)
    np.savez(f, up=u, sig=q['sigma_deg'], e_tilt=G.ang(u, up_true), t_submap=t1 - t0, drot=drot, dtr=dtr,
             n=len(p))
    return 'ok'


def run(a):
    from multiprocessing import Pool
    Q = FR.tuning_queries()
    S = Q.sample(n=a.n, random_state=0).reset_index(drop=True)
    with Pool(a.workers) as pl:
        for i, s in enumerate(pl.imap_unordered(_job, S.to_dict('records'))):
            if i % 20 == 0:
                print(i, s, flush=True)
    meta = pd.DataFrame([dict(uid=u, **{k: float(v) for k, v in np.load(
        G.lm_path(VAR, u).with_name(f'{u}.meta.npz')).items() if k != 'up'}) for u in S.uid])
    meta = meta.merge(S[['uid', 'site', 'env']], on='uid')
    print(meta.describe().round(3).to_string())
    print('tilt error of the scene vertical on the IMU-free submap (ORACLE): median / p90 / p95 / max',
          G._st(meta.e_tilt))
    print('IMU-free chain against the gyro chain, oldest scan: rotation deg median / p95',
          round(meta.drot.median(), 3), round(meta.drot.quantile(.95), 3), '; translation m median / p95',
          round(meta.dtr.median(), 3), round(meta.dtr.quantile(.95), 3))
    maps = G.stored_maps()
    pd.set_option('display.width', 250)
    for v in (('imu', 'scene', VAR) if MODE == 'none' else (VAR,)):
        d = FR.bench(lambda uid: (lambda x: (x[0], x[3]))(G.lm_variant(v, uid)), maps, queries=S)
        d.to_csv(G.OUT / f'repeat_{v}_nogyro_sample.csv', index=False)
        print(f'## {v} ({len(S)} queries)')
        print(FR.table(d).to_string(index=False), flush=True)
