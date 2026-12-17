"""Comparison with the colleague's OKVIS2-X configuration (docs/lamaria_colcfg.md): evaluation (reads the truth).

  colcfg_eval.py runs [--cfgs C0 C1 C2 C3 C4 VIO]   per run -> data/work/demos/lamaria_colcfg/eval/<cfg>_r<k>_<seq>.json
  colcfg_eval.py table                               tables -> data/work/demos/lamaria_colcfg/tables.md, eval_runs.csv
  colcfg_eval.py runs|table --study gnss             GNSS study (docs/lamaria_gnssokvis.md): rows C1 (stored runs),
      G0 (C1 with the GNSS build, GPS off), G1, G2 (C1 + GNSS) and GNSS (the filtered fixes alone); runs of the GNSS
      runs at data/work/demos/lamaria_gnssokvis/r<k>/<seq>/<cfg>/raw, output there (eval/, tables.md, eval_runs.csv).

Runs: C0 = row lc of the full-SLAM study (lamaria_slam/r1-r5, same binary, our configuration); VIO = row log there
(reference for the drift of the aerial work, no loop closures); C1-C4 = lamaria_colcfg/r<k>/<seq>/<cfg>/raw.
Metrics (slam_eval.py functions): causal and final ATE (SE(3), Sim(3), scale of the Sim(3) fit), final-BA ATE
(final_ba_trajectory.csv; equal to final when the configuration has no final BA), applied closures, wrong (position
error above 0.5 m, on the 20 Hz runs also rotation above 2 deg) and wrong place (position error above 5 m).
Drift of 60 s windows: non-overlapping windows of the causal trajectory; the estimate is aligned to the truth by the
rigid pose at the frame nearest to the window centre (C = T_GS(tc) T_WS(tc)^-1); drift = largest distance between
the aligned estimate and the truth in the window (the definition of docs/lamaria_aerial0.md). Window scale: path
length of the estimate / path length of the truth in the window, both sampled once per second (the frame-rate path
length counts the jitter of the causal positions).
No-alignment error (GNSS rows): the GNSS fixes are given to OKVIS in the truth frame (LV95 minus a fixed offset,
gnss_prep.py), so OKVIS's GPS extrinsics T_GW map its poses into the truth frame. Causal: p_G = T_GW p_W with the T_GW
published with the frame (causal_T_GW.csv; frames before the GPS initialisation, T_GW = identity, are counted as not
available); final: final_ba_global_trajectory.csv (positions in G after the final BA). RMS of the horizontal and of
the 3D distance to the truth, without any fit. Heights: the GNSS heights are WGS84-ellipsoidal (no geoid model is
installed), the truth heights are not; the tables give the horizontal error and the mean vertical offset (it holds the
height-datum difference, not corrected) and no 3D error. GNSS row: the kept fixes (gnss/<seq>/fixes.csv) against the truth at
the fix times: the same ATE (SE(3), Sim(3)) and the no-alignment error.
Online extrinsics: FRAME lines of the saved map (extrinsics.txt; after the final BA when the configuration has one),
the last state: baseline |r_SC0 - r_SC1|, rotation and translation of each T_SC against the configured value.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import slam_eval as S  # noqa: E402

COL = C.MAIN / 'data' / 'work' / 'demos' / 'lamaria_colcfg'
CFGS = ['VIO', 'C0', 'C1', 'C2', 'C3', 'C4']
DEV2 = {'sequence_1_19', 'R_10_hard', 'sequence_1_20'}
GNS = C.MAIN / 'data' / 'work' / 'demos' / 'lamaria_gnssokvis'
JUMP_M = 1.0   # a frame-to-frame step of the causal position above 1 m (above 10 m/s at 10 Hz) is a jump
GNSS_CFGS = ['C1', 'G0', 'G1', 'G2', 'G3', 'G4', 'G5', 'G4a', 'G4b', 'G4c', 'GNSS']   # G4a-c: trial settings of G4 (dev runs)
GNSS_SEQS = ['sequence_2_11', 'R_11_5cp', 'R_12_10cp', 'sequence_1_19', 'R_13_15cp', 'sequence_1_20']   # runs with GNSS


def run_dir(cfg: str, rep: int, seq: str) -> Path:
    if cfg == 'C0':
        return S.run_dir(rep, seq, 'lc')
    if cfg == 'VIO':
        return S.run_dir(rep, seq, 'log')
    if cfg.startswith('G'):
        return GNS / f'r{rep}' / seq / cfg / 'raw'
    return COL / f'r{rep}' / seq / cfg / 'raw'


def reps_of(cfg: str) -> list[int]:
    return [1, 2, 3, 4, 5] if cfg in ('C0', 'VIO') else [1, 2, 3]


def drift(t, P, Q, tg, Tg, win=60.0) -> dict:
    Tt, ok = C.interp_poses(tg, Tg, t)
    j = np.searchsorted(tg, t).clip(1, len(tg) - 1)
    ok &= (tg[j] - tg[j - 1]) * 1e-9 <= 1.1
    t, P, Q, Tt = t[ok], P[ok], Q[ok], Tt[ok]
    ts = (t - t[0]) * 1e-9
    E = C.T_of(P, Q)
    d, sc, jump = [], [], []
    step = np.r_[0.0, np.linalg.norm(np.diff(P, axis=0), axis=1)]   # frame-to-frame step of the causal position
    for k in range(int(ts[-1] // win)):
        m = (ts >= k * win) & (ts < (k + 1) * win)
        if m.sum() < 10:
            continue
        idx = np.flatnonzero(m)
        c = idx[np.argmin(np.abs(ts[idx] - (k + 0.5) * win))]
        A = Tt[c] @ C.inv(E[c][None])[0]
        pe = (A[:3, :3] @ P[idx].T).T + A[:3, 3]
        d.append(float(np.linalg.norm(pe - Tt[idx, :3, 3], axis=1).max()))
        sub = idx[np.unique(np.floor(ts[idx]).astype(int), return_index=True)[1]]   # one frame per second (no jitter)
        lg = np.linalg.norm(np.diff(Tt[sub, :3, 3], axis=0), axis=1).sum()
        le = np.linalg.norm(np.diff(P[sub], axis=0), axis=1).sum()
        sc.append(float(le / lg) if lg > 1.0 else float('nan'))
        jump.append(bool(step[idx[1:]].max() > JUMP_M) if len(idx) > 1 else False)
    return dict(drift=d, scale=sc, jump=jump)


def extrinsics(d: Path, cfg_file: Path) -> dict | None:
    f = d / 'extrinsics.txt'
    if not f.exists() or f.stat().st_size == 0:
        return None
    a = np.loadtxt(f, usecols=(1, 2, 4, 5, 6, 7, 8, 9, 10))     # state id, cam, r(3), q(4)
    out = {}
    est = {}
    for cam in (0, 1):
        r = a[a[:, 1] == cam]
        last = r[np.argmax(r[:, 0])]
        est[cam] = C.T_of(last[2:5], last[5:9])[0]
        allr = r[:, 2:5]
        out[f'cam{cam}_t_spread_mm'] = float(1000 * np.linalg.norm(allr - allr.mean(0), axis=1).max())
    # configured T_SC (first two T_SC matrices of the configuration)
    txt = cfg_file.read_text()
    mats = []
    for m in re.finditer(r'T_SC:\s*\[([^\]]*)\]', txt):
        v = np.array([float(x) for x in m.group(1).replace('\n', ' ').split(',') if x.strip()])
        mats.append(v.reshape(4, 4))
    for cam in (0, 1):
        D = C.inv(mats[cam][None])[0] @ est[cam]
        out[f'cam{cam}_drot_deg'] = float(np.degrees(Rotation.from_matrix(D[:3, :3]).magnitude()))
        out[f'cam{cam}_dt_mm'] = float(1000 * np.linalg.norm(est[cam][:3, 3] - mats[cam][:3, 3]))
    out['baseline_mm'] = float(1000 * np.linalg.norm(est[0][:3, 3] - est[1][:3, 3]))
    out['baseline_cfg_mm'] = float(1000 * np.linalg.norm(mats[0][:3, 3] - mats[1][:3, 3]))
    R01 = est[0][:3, :3].T @ est[1][:3, :3]
    R01c = mats[0][:3, :3].T @ mats[1][:3, :3]
    out['rel_rot_change_deg'] = float(np.degrees(Rotation.from_matrix(R01c.T @ R01).magnitude()))
    out['T_SC0'] = est[0].tolist()
    out['T_SC1'] = est[1].tolist()
    return out


def no_align(t, P, tg, Tg) -> dict:
    Tt, ok = C.interp_poses(tg, Tg, t)
    j = np.searchsorted(tg, t).clip(1, len(tg) - 1)
    ok &= (tg[j] - tg[j - 1]) * 1e-9 <= 1.1
    e = P[ok] - Tt[ok, :3, 3]
    if not len(e):
        return dict(n=0, h=float('nan'), d3=float('nan'))
    return dict(n=int(ok.sum()), h=float(np.sqrt((e[:, :2] ** 2).sum(1).mean())), d3=float(np.sqrt((e ** 2).sum(1).mean())),
                h_med=float(np.median(np.linalg.norm(e[:, :2], axis=1))), z_mean=float(e[:, 2].mean()))


def gnss_only(seq: str) -> dict:
    x = pd.read_csv(GNS / 'gnss' / seq / 'fixes.csv')
    x = x[x.kept == 1]
    t = x.t_ns.to_numpy(np.int64)
    P = x[['E', 'N', 'H']].to_numpy(float)
    tg, Tg, _ = C.truth_imu(seq, C.okvis_trajectory(seq, 'log'))
    a = S.ate(t, P, tg, Tg)
    return dict(cfg='GNSS', rep=1, seq=seq, causal=a, final=a, final_ba=a, na_causal=no_align(t, P, tg, Tg),
                na_final=no_align(t, P, tg, Tg), win60=dict(drift=[float('nan')], scale=[float('nan')]), applied=0,
                wrong=0, wrong_place=0, wall_s=None, restarts=0, run_scale=float('nan'), extrinsics=None,
                n_fix=int(len(x)))


def gnss_extra(d: Path, c: pd.DataFrame, tg, Tg) -> dict:
    out = {}
    g = d / 'causal_T_GW.csv'
    if g.exists():
        w = pd.read_csv(g).drop_duplicates('state_id', keep='first')
        m = c.merge(w, on='state_id', suffixes=('', '_g'))
        qg = m[['qx_g', 'qy_g', 'qz_g', 'qw_g']].to_numpy(float)
        rg = m[['px_g', 'py_g', 'pz_g']].to_numpy(float)
        init = (np.abs(rg).sum(1) > 0) | (np.abs(qg[:, 3]) < 1.0 - 1e-12)
        R = Rotation.from_quat(qg).as_matrix()
        P = np.einsum('nij,nj->ni', R, m[['px', 'py', 'pz']].to_numpy(float)) + rg
        t = m['t_ns'].to_numpy(np.int64)
        out['na_causal'] = no_align(t[init], P[init], tg, Tg)
        out['gps_init_share'] = float(init.mean())
        out['gps_init_s'] = float((t[init][0] - t[0]) * 1e-9) if init.any() else None
    fg = d / 'final_ba_global_trajectory.csv'
    fb = d / 'final_ba_trajectory.csv'
    if fg.exists() and fg.stat().st_size > 100:
        b = pd.read_csv(fg, skipinitialspace=True)
        l = pd.read_csv(fb, skipinitialspace=True, index_col=False)
        same = len(l) == len(b) and np.allclose(b[['p_GA_G_x', 'p_GA_G_y', 'p_GA_G_z']].to_numpy(float),
                                                l[['p_WS_W_x', 'p_WS_W_y', 'p_WS_W_z']].to_numpy(float), atol=1e-6)
        out['gps_never_init'] = bool(same)   # T_GW still identity at the end: no global pose
        mode = l['gpsMode'].to_numpy()[l['NrGps'].to_numpy() > 0]   # GPS status when each fix was added
        out['n_reinit'] = int(((mode[1:] == 4) & (mode[:-1] != 4)).sum())
        out['gps_mode_counts'] = {int(k): int(v) for k, v in zip(*np.unique(mode, return_counts=True))}
        if same:
            return out
        out['na_final'] = no_align(b['timestamp'].to_numpy(np.int64),
                                   b[['p_GA_G_x', 'p_GA_G_y', 'p_GA_G_z']].to_numpy(float), tg, Tg)
    return out


def eval_run(cfg: str, rep: int, seq: str) -> dict | None:
    if cfg == 'GNSS':
        return gnss_only(seq) if rep == 1 else None
    d = run_dir(cfg, rep, seq)
    if not (d / 'done').exists():
        return None
    c, f, restarts = S.trajectories(d)
    tg, Tg, info = C.truth_imu(seq, C.okvis_trajectory(seq, 'log'))
    t = c['t_ns'].to_numpy(np.int64)
    P = c[['px', 'py', 'pz']].to_numpy(float)
    Q = c[['qx', 'qy', 'qz', 'qw']].to_numpy(float)
    Tt, ok = C.interp_poses(tg, Tg, t)
    scale, _ = C.chord_scale(P[ok], Tt[ok, :3, 3], t[ok] * 1e-9, 10.0)
    tf = f['timestamp'].to_numpy(np.int64)
    Pf = f[['p_WS_W_x', 'p_WS_W_y', 'p_WS_W_z']].to_numpy(float)
    out = dict(cfg=cfg, rep=rep, seq=seq, causal=S.ate(t, P, tg, Tg), final=S.ate(tf, Pf, tg, Tg),
               restarts=restarts, run_scale=scale)
    fb = d / 'final_ba_trajectory.csv'
    if fb.exists() and fb.stat().st_size > 200:
        b = pd.read_csv(fb, skipinitialspace=True, index_col=False)
        out['final_ba'] = S.ate(b['timestamp'].to_numpy(np.int64),
                                b[['p_WS_W_x', 'p_WS_W_y', 'p_WS_W_z']].to_numpy(float), tg, Tg)
    out['win60'] = drift(t, P, Q, tg, Tg, 60.0)
    cl = S.closures(d, seq, tg, Tg, scale)
    app = [x for x in cl if x['status'] == 'applied']
    out.update(applied=len(app), wrong=sum(1 for x in app if x.get('right') is False),
               wrong_place=sum(1 for x in app if (x.get('e_m') or 0) > 5.0))
    el = None
    for line in open(d / 'okvis.log'):
        if 'Elapsed (wall clock)' in line:
            v = line.split()[-1].split(':')
            el = sum(float(x) * 60 ** k for k, x in enumerate(reversed(v)))
    out['wall_s'] = el
    if (d / 'timing.csv').exists():
        tm = pd.read_csv(d / 'timing.csv').iloc[0]
        out['run_s'], out['final_ba_s'] = float(tm['run_s']), float(tm['final_ba_s'])
    out['extrinsics'] = extrinsics(d, d.parent / 'okvis.yaml')
    if cfg.startswith('G') and cfg != 'G0':
        out.update(gnss_extra(d, c, tg, Tg))
    return out


def runs(cfgs, seqs):
    for cfg in cfgs:
        if cfg == 'C1' and cfgs == GNSS_CFGS:
            continue                                   # stored C1 runs: their eval/*.json of the colcfg study is read
        od = (GNS if cfg.startswith('G') else COL) / 'eval'
        od.mkdir(parents=True, exist_ok=True)
        for rep in reps_of(cfg):
            for seq in seqs:
                r = eval_run(cfg, rep, seq)
                if r is None:
                    continue
                (od / f'{cfg}_r{rep}_{seq}.json').write_text(json.dumps(r))
                print(cfg, rep, seq, 'causal %.2f/%.2f s %.3f | final %.2f | drift60 med %.2f | lc %d (wrong %d, place %d)' % (
                    r['causal']['se3'], r['causal']['sim3'], r['causal']['sim3_scale'], r['final']['se3'],
                    np.median(r['win60']['drift']), r['applied'], r['wrong'], r['wrong_place']), flush=True)


def frame(study: str = 'colcfg') -> pd.DataFrame:
    rows = []
    files = sorted((COL / 'eval').glob('*.json'))
    if study == 'gnss':
        files = [p for p in files if p.name.startswith('C1_')] + sorted((GNS / 'eval').glob('*.json'))
    for p in files:
        r = json.loads(p.read_text())
        nac, naf = r.get('na_causal') or {}, r.get('na_final') or {}
        e = r.get('extrinsics') or {}
        fb = r.get('final_ba', r['final'])
        dr = np.array(r['win60']['drift'])
        jp = np.array(r['win60'].get('jump', [False] * len(dr)), bool)
        drn = dr[~jp] if (~jp).any() else np.array([np.nan])
        ws = np.array(r['win60']['scale'])
        rows.append(dict(cfg=r['cfg'], rep=r['rep'], seq=r['seq'], c_se3=r['causal']['se3'], c_sim3=r['causal']['sim3'],
                         c_scale=r['causal']['sim3_scale'], f_se3=r['final']['se3'], f_sim3=r['final']['sim3'],
                         f_scale=r['final']['sim3_scale'], ba_se3=fb['se3'], ba_sim3=fb['sim3'],
                         ba_scale=fb['sim3_scale'], run_scale=r['run_scale'],
                         d60_med=float(np.median(dr)), d60_p95=float(np.percentile(dr, 95)), n_win=len(dr),
                         d60_med_nj=float(np.median(drn)), jump_win_share=float(jp.mean()) if len(jp) else 0.0,
                         w60_scale_med=float(np.nanmedian(ws)),
                         applied=r['applied'], wrong=r['wrong'], wrong_place=r['wrong_place'], wall_s=r['wall_s'],
                         final_ba_s=r.get('final_ba_s'), restarts=r['restarts'],
                         baseline_mm=e.get('baseline_mm'), baseline_cfg_mm=e.get('baseline_cfg_mm'),
                         cam0_drot=e.get('cam0_drot_deg'), cam1_drot=e.get('cam1_drot_deg'),
                         cam0_dt=e.get('cam0_dt_mm'), cam1_dt=e.get('cam1_dt_mm'),
                         rel_rot=e.get('rel_rot_change_deg'), na_c_h=nac.get('h'),
                         na_f_h=naf.get('h'), na_f_z=naf.get('z_mean'), na_c_z=nac.get('z_mean'), gps_init_s=r.get('gps_init_s'),
                         gps_init_share=r.get('gps_init_share'), n_reinit=r.get('n_reinit'),
                         gps_never_init=r.get('gps_never_init')))
    return pd.DataFrame(rows)


def ms(v, f='.2f') -> str:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return '-'
    return f'{v.mean():{f}} ± {v.std(ddof=1):{f}}' if len(v) > 1 else f'{v.mean():{f}}'


def table(study: str = 'colcfg'):
    d = frame(study)
    root = GNS if study == 'gnss' else COL
    order = GNSS_CFGS if study == 'gnss' else CFGS
    set_a, set_b = S.SET_A, S.SET_B
    if study == 'gnss':
        set_a, set_b = [x for x in S.SET_A if x in GNSS_SEQS], [x for x in S.SET_B if x in GNSS_SEQS]
        d = d[d.seq.isin(GNSS_SEQS)]
    d.to_csv(root / 'eval_runs.csv', index=False)
    cfgs = [c for c in order if c in set(d.cfg)]
    lab = [{'G0': 'G0 (1 run)', 'G3': 'G3 (1 rep.)', 'G4': 'G4 (1 rep.)', 'G5': 'G5 (1 rep.)', 'G4a': 'G4a (trial)',
            'G4b': 'G4b (trial)', 'G4c': 'G4c (trial)', 'GNSS': 'GNSS only'}.get(c, c) if study == 'gnss' else c for c in cfgs]
    L = ['#### Summary: per set, mean over the runs of the median over the repetitions (robust to a diverged run)', '',
         '| Metric | Set | ' + ' | '.join(lab) + ' |', '|---|---|' + '---|' * len(cfgs)]
    for key, name, f in (('c_sim3', 'Causal ATE Sim(3) [m]', '.2f'), ('c_se3', 'Causal ATE SE(3) [m]', '.2f'),
                         ('ba_sim3', 'Final ATE after final BA, Sim(3) [m]', '.2f'),
                         ('ba_se3', 'Final ATE after final BA, SE(3) [m]', '.2f'),
                         ('c_scale', 'Sim(3) scale, causal', '.3f'),
                         ('w60_scale_med', 'Path ratio est./truth, 60 s windows', '.3f'),
                         ('d60_med', '60 s drift, median [m]', '.2f'), ('d60_p95', '60 s drift, 95% [m]', '.2f'),
                         ('wall_s', 'Wall time [s]', '.0f')) + (
                        (('d60_med_nj', '60 s drift, median, windows without a jump of the causal pose [m]', '.2f'),
                         ('jump_win_share', 'Share of 60 s windows with a jump (step > 1 m between frames)', '.2f'),
                         ('na_c_h', 'No-alignment error, causal, horizontal RMS [m]', '.2f'),
                         ('na_f_h', 'No-alignment error, after final BA, horizontal RMS [m]', '.2f'),
                         ('na_f_z', 'Mean vertical offset in the GNSS frame, after final BA [m]', '.1f'))
                        if study == 'gnss' else ()):
        for sn, seqs in (('A', set_a), ('B', set_b)):
            cells = []
            for c in cfgs:
                g = d[(d.cfg == c) & d.seq.isin(seqs)].groupby('seq')[key].median()
                cells.append(f'{g.mean():{f}}' if len(g) else '-')
            L.append(f'| {name} | {sn} | ' + ' | '.join(cells) + ' |')
    L.append('')
    metrics = [('c_se3', 'Causal ATE, SE(3) [m]', '.2f'), ('c_sim3', 'Causal ATE, Sim(3) [m]', '.2f'),
               ('c_scale', 'Scale of the Sim(3) fit, causal (1/scale - 1 = length error of the estimate)', '.3f'),
               ('f_se3', 'Final ATE (loop-closed, before final BA), SE(3) [m]', '.2f'),
               ('f_sim3', 'Final ATE (loop-closed, before final BA), Sim(3) [m]', '.2f'),
               ('ba_se3', 'Final ATE after final BA, SE(3) [m] (= final without final BA)', '.2f'),
               ('ba_sim3', 'Final ATE after final BA, Sim(3) [m]', '.2f'),
               ('ba_scale', 'Scale of the Sim(3) fit, after final BA', '.3f'),
               ('d60_med', 'Drift of 60 s windows, median per run [m]', '.2f'),
               ('d60_p95', 'Drift of 60 s windows, 95th percentile per run [m]', '.2f'),
               ('w60_scale_med', 'Path length ratio estimate / truth in 60 s windows (1 s samples), median per run', '.3f'),
               ('wall_s', 'Wall time [s]', '.0f')]
    if study == 'gnss':
        metrics += [('d60_med_nj', 'Drift of 60 s windows without a jump of the causal pose (step > 1 m), median per run [m]', '.2f'),
                    ('jump_win_share', 'Share of the 60 s windows with a jump of the causal pose', '.2f'),
                    ('gps_init_share', 'Share of the causal frames with a global pose (T_GW initialised)', '.2f'),
                    ('na_c_h', 'No-alignment error, causal (frames after the GPS initialisation), horizontal RMS [m]', '.2f'),
                    ('na_f_h', 'No-alignment error after final BA, horizontal RMS [m]', '.2f'),
                    ('na_f_z', 'Mean vertical offset in the GNSS frame after final BA (height datum not corrected) [m]', '.1f'),
                    ('gps_init_s', 'Time from the first frame to the GPS initialisation (T_GW available) [s]', '.0f')]
    for key, title, f in metrics:
        L += [f'#### {title}', '', '| Run | ' + ' | '.join(lab) + ' |', '|---|' + '---|' * len(cfgs)]
        for sn, seqs in (('A', set_a), ('B', set_b)):
            for seq in seqs:
                cells = [ms(d[(d.cfg == c) & (d.seq == seq)][key], f) for c in cfgs]
                L.append(f'| {seq}{" (dev. 2)" if seq in DEV2 else ""} | ' + ' | '.join(cells) + ' |')
            cells = []
            for c in cfgs:
                g = d[(d.cfg == c) & d.seq.isin(seqs)].groupby('seq')[key].mean()
                cells.append(f'{g.mean():{f}}' + ('' if len(g) == len(seqs) else f' ({len(g)} runs)') if len(g) else '-')
            L.append(f'| **set {sn}, mean of the run means** | ' + ' | '.join(cells) + ' |')
        L.append('')
    L += ['#### Closures applied (mean per repetition) / wrong / wrong place (totals over the repetitions)', '',
          '| Run | ' + ' | '.join(lab) + ' |', '|---|' + '---|' * len(cfgs)]
    for seq in set_a + set_b:
        cells = []
        for c in cfgs:
            g = d[(d.cfg == c) & (d.seq == seq)]
            cells.append(f'{g.applied.mean():.1f} / {int(g.wrong.sum())} / {int(g.wrong_place.sum())}' if len(g) else '-')
        L.append(f'| {seq} | ' + ' | '.join(cells) + ' |')
    L.append('')
    L += ['#### Online extrinsics at the end (mean ± std over the repetitions)', '',
          '| Run | Cfg | Baseline est. [mm] (configured) | cam0 rot. change [deg] | cam1 rot. change [deg] | '
          'cam0 transl. change [mm] | cam1 transl. change [mm] | rel. rotation change [deg] |',
          '|---|---|---|---|---|---|---|---|']
    for seq in set_a + set_b:
        for c in (('C1', 'G0', 'G1', 'G2') if study == 'gnss' else ('C1', 'C2')):
            g = d[(d.cfg == c) & (d.seq == seq)].dropna(subset=['baseline_mm'])
            if not len(g):
                continue
            L.append(f'| {seq} | {c} | {ms(g.baseline_mm, ".1f")} ({g.baseline_cfg_mm.iloc[0]:.1f}) | '
                     f'{ms(g.cam0_drot)} | {ms(g.cam1_drot)} | {ms(g.cam0_dt, ".1f")} | {ms(g.cam1_dt, ".1f")} | '
                     f'{ms(g.rel_rot)} |')
    (root / 'tables.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['runs', 'table'])
    ap.add_argument('--cfgs', nargs='+', default=None)
    ap.add_argument('--seqs', nargs='+', default=None)
    ap.add_argument('--study', choices=['colcfg', 'gnss'], default='colcfg')
    a = ap.parse_args()
    g = a.study == 'gnss'
    cfgs = a.cfgs or (GNSS_CFGS if g else CFGS)
    seqs = a.seqs or (GNSS_SEQS if g else S.SET_A + S.SET_B)
    if a.cmd == 'runs':
        runs(cfgs, seqs)
    else:
        table(a.study)


if __name__ == '__main__':
    main()
