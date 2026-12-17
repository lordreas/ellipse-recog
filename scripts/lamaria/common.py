"""Shared readers of the LaMAria scripts: paths, pseudo ground truth in the IMU frame, OKVIS2-X export files.

Frames. OKVIS2-X estimates T_WS: the pose of the IMU (S, the right IMU of the glasses, the "body" of the calibration
files) in its own gravity-aligned world W. The pseudo ground-truth files give the pose of a body in the survey frame G,
quaternion order x, y, z, w. The body of the file is not the same in every sequence: in the controlled set (R_*) the
file is the trajectory of the device frame, which is camera 0 (measured on R_11_5cp: the relative rotations of the file
and of OKVIS differ by the fixed rotation of camera 0 in the IMU frame, to 0.5 deg). ``truth_imu`` finds the body of a
file from the relative rotations of the file and of an OKVIS run (a fixed rotation of identity = IMU, of R_S_C0 =
camera 0) and returns the truth as IMU poses T_GS.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

REPO = Path(__file__).resolve().parents[2]                       # code (a worktree or the main checkout)
MAIN = Path(os.environ.get('MAIN_CHECKOUT', '/home/leonard/git/ellipse-recog'))   # data and outputs
DATA = MAIN / 'data' / 'datasets' / 'lamaria' / 'training'
# LAMARIA_LAM / LAMARIA_COV: other roots of the run, prep and unit folders (the full-SLAM study keeps one root per
# repetition under data/work/demos/lamaria_slam, docs/lamaria_slam.md); default: the folders of the earlier studies
LAM = Path(os.environ['LAMARIA_LAM']) if os.environ.get('LAMARIA_LAM') else MAIN / 'data' / 'work' / 'demos' / 'lamaria'
WORK = LAM / 'okvis'
T9_WORK = Path('/media/leonard/T9/ellipse-recog/work/lamaria')    # large outputs of new runs (linked under WORK)
# version 2 (covariance-aware loop detection, docs/lamaria_cov.md): own outputs; version 1 folders are read only
COV = Path(os.environ['LAMARIA_COV']) if os.environ.get('LAMARIA_COV') else MAIN / 'data' / 'work' / 'demos' / 'lamaria_cov'
COV_T9 = Path('/media/leonard/T9/ellipse-recog/work/lamaria_cov')
# the OKVIS2-X run that is the odometry state of both methods: 'log' = VIO with the loop-closure log of the front-end
# (the baseline's candidates come from the same run); 'vio' = the first VIO runs (development diagnostics d0-d2)
STATE = os.environ.get('LAMARIA_STATE', 'log')
UNITS = LAM / ('units' if STATE == 'log' else f'units_{STATE}')


def state_of(seq: str) -> str:
    """The run that is the odometry state of a sequence: the log run when its prep files exist (or no other), else the
    plain VIO run (sequence_3_17: no log run, see docs/lamaria_loop_closure.md section 8)."""
    if STATE != 'log':
        return STATE
    if (LAM / 'prep' / seq / 'log' / 'snaps.npz').exists() or not (LAM / 'prep' / seq / 'vio' / 'snaps.npz').exists():
        return 'log'
    return 'vio' 
SNAP_DTYPE = np.dtype([('id', '<u8'), ('x', '<f8', 3), ('quality', '<f8'), ('last_obs_state', '<u8'),
                       ('last_obs_t', '<u8'), ('in_estimator', 'u1'), ('n_frames', '<u4'), ('n_keyframes', '<u4')])


def T_of(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p, q = np.atleast_2d(np.array(p, float)), np.atleast_2d(np.array(q, float))     # copies (pandas arrays are read-only)
    T = np.tile(np.eye(4), (len(p), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(q).as_matrix()
    T[:, :3, 3] = p
    return T


def inv(T: np.ndarray) -> np.ndarray:
    R, t = T[..., :3, :3], T[..., :3, 3]
    out = np.zeros_like(T)
    out[..., :3, :3] = np.swapaxes(R, -1, -2)
    out[..., :3, 3] = -np.einsum('...ji,...j->...i', R, t)
    out[..., 3, 3] = 1.0
    return out


def calibration(seq: str) -> dict:
    return json.loads((DATA / seq / 'pinhole_calibrations' / f'{seq}.json').read_text())


def T_S_C(seq: str, cam: str = 'cam0') -> np.ndarray:
    e = calibration(seq)[cam]['T_b_s']
    return T_of(np.array(e['tvec']), np.array(e['qvec']))[0]


def okvis_trajectory(seq: str, mode: str) -> pd.DataFrame:
    """Causal trajectory of a run: the state published right after each frame (one row per state)."""
    c = pd.read_csv(WORK / seq / mode / 'raw' / 'causal_trajectory.csv')
    return c.drop_duplicates('state_id', keep='first').reset_index(drop=True)


def truth_file(seq: str) -> np.ndarray:
    return np.loadtxt(DATA / seq / 'ground_truth' / 'pGT' / f'{seq}.txt')


def truth_imu(seq: str, traj: pd.DataFrame):
    """(t_ns (N,), T_GS (N, 4, 4), info): the truth as IMU poses. ``traj``: an OKVIS trajectory of the sequence, read
    only for its relative rotations (they decide which body the file holds)."""
    g = truth_file(seq)
    tg = g[:, 0]
    tc = traj['t_ns'].to_numpy(float)
    Rv = Slerp(tc, Rotation.from_quat(traj[['qx', 'qy', 'qz', 'qw']].to_numpy(float)))(np.clip(tg, tc[0], tc[-1]))
    Rg = Rotation.from_quat(g[:, 4:8])
    k = max(1, int(round(2e9 / np.median(np.diff(tg)))))
    rv, rg = (Rv[:-k].inv() * Rv[k:]).as_rotvec(), (Rg[:-k].inv() * Rg[k:]).as_rotvec()
    inside = (tg[:-k] >= tc[0]) & (tg[k:] <= tc[-1])
    m = inside & (np.linalg.norm(rv, axis=1) > np.radians(5)) & (np.linalg.norm(rv, axis=1) < np.radians(120))
    X, _ = Rotation.align_vectors(rv[m], rg[m])                      # rotvec_okvis = X rotvec_file
    T_SC0 = T_S_C(seq, 'cam0')
    a_imu = float(np.degrees(X.magnitude()))
    a_c0 = float(np.degrees((Rotation.from_matrix(T_SC0[:3, :3]).inv() * X).magnitude()))
    T_GB = T_of(g[:, 1:4], g[:, 4:8])
    if a_imu < 3.0:
        body, T_GS = 'imu', T_GB
    elif a_c0 < 3.0:
        body, T_GS = 'cam0', T_GB @ inv(T_SC0)
    else:
        raise ValueError(f'{seq}: body of the truth file not recognised (angle to IMU {a_imu:.1f}, to cam0 {a_c0:.1f})')
    return tg.astype(np.int64), T_GS, dict(truth_body=body, angle_to_imu_deg=a_imu, angle_to_cam0_deg=a_c0,
                                           rotation_pairs=int(m.sum()))


def interp_poses(t_src: np.ndarray, T_src: np.ndarray, t: np.ndarray):
    """Poses at the times t (linear position, slerp) and the mask of the times inside the source span."""
    ok = (t >= t_src[0]) & (t <= t_src[-1])
    tt = np.clip(t, t_src[0], t_src[-1]).astype(float)
    p = np.c_[[np.interp(tt, t_src, T_src[:, k, 3]) for k in range(3)]].T
    R = Slerp(t_src.astype(float), Rotation.from_matrix(T_src[:, :3, :3]))(tt)
    out = np.tile(np.eye(4), (len(t), 1, 1))
    out[:, :3, :3] = R.as_matrix()
    out[:, :3, 3] = p
    return out, ok


def chord_scale(p_okvis: np.ndarray, p_truth: np.ndarray, t_s: np.ndarray, dt: float = 10.0):
    """Median ratio of the chord lengths over ``dt`` seconds, OKVIS / truth, over the chords with motion; n chords."""
    k = max(1, int(round(dt / np.median(np.diff(t_s)))))
    dg = np.linalg.norm(p_truth[k:] - p_truth[:-k], axis=1)
    dv = np.linalg.norm(p_okvis[k:] - p_okvis[:-k], axis=1)
    m = dg > 0.3 * dt
    return (float(np.median(dv[m] / dg[m])) if m.any() else float('nan')), int(m.sum())


def snapshots(seq: str, mode: str):
    """(index frame, records, ptr): the causal landmark snapshots of the export app."""
    raw = WORK / seq / mode / 'raw'
    si = pd.read_csv(raw / 'causal_snapshots_index.csv')
    data = np.memmap(raw / 'causal_snapshots.bin', dtype=SNAP_DTYPE, mode='r')   # several GB: not read at once
    assert len(data) == int(si['count'].sum()), (len(data), int(si['count'].sum()))
    return si, data, np.r_[0, np.cumsum(si['count'].to_numpy())].astype(np.int64)
