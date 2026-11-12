"""Convert the raw output of ``okvis_app_export`` into the export files of one EuRoC sequence.

Input:  data/work/demos/euroc/okvis/<SEQ>/raw/   (written by external/okvis2-x/build/minimal/okvis_app_export)
Output: data/work/demos/euroc/okvis/<SEQ>/       trajectory.csv, trajectory_final.csv, keyframes.csv,
        landmarks.csv, observations.csv, covariance.npz, snapshots.npz, camera.json (see README.md there).

Usage: env -u PYTHONPATH uv run python scripts/okvis/convert.py V1_01_easy [--config PATH]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
WORK = REPO / 'data' / 'work' / 'demos' / 'euroc' / 'okvis'
CONFIG = REPO / 'external' / 'okvis2-x' / 'config' / 'euroc' / 'okvis2-export.yaml'

SNAP_DTYPE = np.dtype([('id', '<u8'), ('x', '<f8', 3), ('quality', '<f8'), ('last_obs_state', '<u8'),
                       ('last_obs_t', '<u8'), ('in_estimator', 'u1'), ('n_frames', '<u4'), ('n_keyframes', '<u4')])


# ----------------------------------------------------------------------------------------------- camera
def read_camera_config(path: Path) -> dict:
    """Intrinsics, distortion and extrinsics of the OKVIS configuration file (OpenCV YAML)."""
    import cv2
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    cams = []
    node = fs.getNode('cameras')
    for i in range(node.size()):
        c = node.at(i)
        T_SC = np.array([c.getNode('T_SC').at(k).real() for k in range(16)]).reshape(4, 4)
        cams.append(dict(
            index=i,
            image_dimension=[int(c.getNode('image_dimension').at(k).real()) for k in range(2)],
            focal_length=[c.getNode('focal_length').at(k).real() for k in range(2)],
            principal_point=[c.getNode('principal_point').at(k).real() for k in range(2)],
            distortion_type=c.getNode('distortion_type').string(),
            distortion_coefficients=[c.getNode('distortion_coefficients').at(k).real()
                                     for k in range(c.getNode('distortion_coefficients').size())],
            T_SC=T_SC.tolist()))
    imu = fs.getNode('imu_parameters')
    T_BS = np.array([imu.getNode('T_BS').at(k).real() for k in range(16)]).reshape(4, 4)
    fs.release()
    return dict(cameras=cams, T_BS=T_BS.tolist())


def project(cam: dict, p_C: np.ndarray, jac: bool = False):
    """Pinhole + radial-tangential projection of camera-frame points (N, 3); optional Jacobian (N, 2, 3)."""
    fx, fy = cam['focal_length']
    cx, cy = cam['principal_point']
    k1, k2, p1, p2 = cam['distortion_coefficients'][:4]
    x, y, z = p_C[:, 0], p_C[:, 1], p_C[:, 2]
    xn, yn = x / z, y / z
    r2 = xn * xn + yn * yn
    rad = 1 + k1 * r2 + k2 * r2 * r2
    xd = xn * rad + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn)
    yd = yn * rad + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn
    uv = np.stack([fx * xd + cx, fy * yd + cy], 1)
    if not jac:
        return uv
    dr = k1 + 2 * k2 * r2                           # d rad / d r2
    D = np.empty((len(x), 2, 2))
    D[:, 0, 0] = rad + 2 * xn * xn * dr + 2 * p1 * yn + 6 * p2 * xn
    D[:, 0, 1] = 2 * xn * yn * dr + 2 * p1 * xn + 2 * p2 * yn
    D[:, 1, 0] = 2 * xn * yn * dr + 2 * p1 * xn + 2 * p2 * yn
    D[:, 1, 1] = rad + 2 * yn * yn * dr + 6 * p1 * yn + 2 * p2 * xn
    N = np.zeros((len(x), 2, 3))
    N[:, 0, 0] = 1 / z
    N[:, 0, 2] = -x / z ** 2
    N[:, 1, 1] = 1 / z
    N[:, 1, 2] = -y / z ** 2
    F = np.array([[fx, 0], [0, fy]])
    return uv, F @ D @ N


# ----------------------------------------------------------------------------------------------- g2o
def quat_to_R(q: np.ndarray) -> np.ndarray:
    """(N, 4) quaternions x y z w -> (N, 3, 3)."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(q).as_matrix()


def parse_g2o(path: Path) -> dict:
    """States, camera extrinsics per state, landmarks and observations of OKVIS ``Component::save``."""
    st, frames, lms, obs = [], [], [], []
    with open(path) as f:
        for line in f:
            tag = line[:6]
            if tag == 'VERTEX':
                if line.startswith('VERTEX_SE3:QUAT_TIME'):
                    v = line.split()
                    st.append((int(v[1]), int(v[9]), *map(float, v[2:9])))
                elif line.startswith('VERTEX_TRACKXYZ'):
                    v = line.split()
                    lms.append((int(v[1]), float(v[2]), float(v[3]), float(v[4]), float(v[5])))
            elif tag == 'FRAME ':
                v = line.split()
                frames.append((int(v[1]), int(v[2]), *map(float, v[4:11])))
            elif tag == 'EDGE_O':
                v = line.split()
                obs.append((int(v[1]), int(v[2]), int(v[3]), int(v[4]), *map(float, v[5:11])))
    st = np.array(st, dtype=object)
    out = dict(
        state_id=np.array([s[0] for s in st], dtype=np.int64),
        state_t=np.array([s[1] for s in st], dtype=np.int64),
        state_pq=np.array([s[2:] for s in st], dtype=np.float64),
        frame=np.array(frames, dtype=np.float64),
        lm=np.array(lms, dtype=np.float64),
        lm_id=np.array([l[0] for l in lms], dtype=np.int64),
        obs_state=np.array([o[0] for o in obs], dtype=np.int64),
        obs_cam=np.array([o[1] for o in obs], dtype=np.int64),
        obs_kpt=np.array([o[2] for o in obs], dtype=np.int64),
        obs_lm=np.array([o[3] for o in obs], dtype=np.int64),
        obs_uv=np.array([o[4:6] for o in obs], dtype=np.float64),
        obs_info=np.array([o[6:10] for o in obs], dtype=np.float64).reshape(-1, 2, 2))
    return out


# ----------------------------------------------------------------------------------------------- main
def read_okvis_traj(path: Path) -> pd.DataFrame:
    """OKVIS final trajectory csv: timestamp, p_WS_W, q_WS (x y z w), v, b_g, b_a, NrGps, SID, gpsMode, kfId."""
    rows = []
    with open(path) as f:
        next(f)
        for line in f:
            v = [x.strip() for x in line.strip().strip(',').split(',')]
            rows.append((int(v[0]), *map(float, v[1:8]), int(v[18]), int(v[20]) if len(v) > 20 else -1))
    return pd.DataFrame(rows, columns=['t_ns', 'px', 'py', 'pz', 'qx', 'qy', 'qz', 'qw', 'state_id',
                                       'ref_keyframe_id'])


def snapshot_covariance(cam: dict, ct: pd.DataFrame, g: dict, snap_id: np.ndarray, snap_x: np.ndarray,
                        snap_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Conditional covariance of every snapshot row from the final-graph observations up to the snapshot time,
    evaluated at the snapshot position and the causal poses of the observing states."""
    P = len(snap_id)
    srow = np.searchsorted(g['state_id'], g['obs_state'])
    obs_t = g['state_t'][srow]
    snap = pd.DataFrame(dict(row=np.arange(P), lm_id=snap_id, t_k=snap_t))
    obs = pd.DataFrame(dict(oi=np.arange(len(obs_t)), lm_id=g['obs_lm'], t=obs_t))
    m = snap.merge(obs, on='lm_id')
    m = m[m.t <= m.t_k]
    cid = ct.state_id.to_numpy(np.int64)
    corder = np.argsort(cid)
    st = g['obs_state'][m.oi.to_numpy()]
    pos = np.clip(np.searchsorted(cid[corder], st), 0, len(cid) - 1)
    have = cid[corder][pos] == st
    m = m[have]
    crow = corder[pos[have]]
    oi = m.oi.to_numpy()
    row = m.row.to_numpy()
    R_WS = quat_to_R(ct[['qx', 'qy', 'qz', 'qw']].to_numpy()[crow])
    t_WS = ct[['px', 'py', 'pz']].to_numpy()[crow]
    camidx = g['obs_cam'][oi]
    H = np.zeros((P, 3, 3))
    for c, cc in enumerate(cam['cameras']):
        k = camidx == c
        T_SC = np.array(cc['T_SC'])
        R_WC = R_WS[k] @ T_SC[:3, :3]
        t_WC = np.einsum('kij,j->ki', R_WS[k], T_SC[:3, 3]) + t_WS[k]
        R_CW = np.swapaxes(R_WC, 1, 2)
        p_C = np.einsum('kij,kj->ki', R_CW, snap_x[row[k]] - t_WC)
        front = p_C[:, 2] > 1e-3
        _, Jc = project(cc, np.where(front[:, None], p_C, [0, 0, 1]), jac=True)
        J = Jc @ R_CW
        Hk = np.swapaxes(J, 1, 2) @ g['obs_info'][oi[k]] @ J
        Hk[~front] = 0
        np.add.at(H, row[k], Hk)
    n = np.bincount(row, minlength=P)
    eig = np.linalg.eigvalsh(H)
    ok = (eig[:, 0] > 1e-9 * np.maximum(eig[:, 2], 1e-30)) & (eig[:, 0] > 0)
    cov = np.full((P, 3, 3), np.nan)
    cov[ok] = np.linalg.inv(H[ok])
    return cov, n


def convert(seq: str, config: Path) -> dict:
    out = WORK / seq
    raw = out / 'raw'
    info = {}

    # camera json
    cam = read_camera_config(config)
    cam['config_file'] = str(config.resolve().relative_to(REPO))
    cam['frames'] = ('T_SC maps camera C into IMU S (p_S = T_SC p_C); T_BS maps IMU S into body B '
                     '(identity for EuRoC). Distortion radialtangential: k1 k2 p1 p2 (OpenCV order).')
    (out / 'camera.json').write_text(json.dumps(cam, indent=1))

    # causal trajectory
    ct = pd.read_csv(raw / 'causal_trajectory.csv')
    ct = ct.drop_duplicates('state_id', keep='first')
    ct[['t_ns', 'px', 'py', 'pz', 'qx', 'qy', 'qz', 'qw', 'state_id', 'is_keyframe', 'tracking_quality',
        'recognised_place']].to_csv(out / 'trajectory.csv', index=False, float_format='%.9f')
    info['n_frames_causal'] = len(ct)

    # final trajectory (after final BA)
    ft = read_okvis_traj(raw / 'final_ba_trajectory.csv')
    ft.to_csv(out / 'trajectory_final.csv', index=False, float_format='%.9f')
    lc = read_okvis_traj(raw / 'final_trajectory.csv')
    lc.to_csv(out / 'trajectory_loopclosed.csv', index=False, float_format='%.9f')
    info['n_frames_final'] = len(ft)

    # graph
    g = parse_g2o(raw / 'final_map.g2o')
    kf_causal = dict(zip(ct.state_id.to_numpy(), ct.is_keyframe.to_numpy()))
    flags = pd.read_csv(raw / 'final_state_flags.csv') if (raw / 'final_state_flags.csv').exists() else None
    kf_final = dict(zip(flags.state_id, flags.is_keyframe)) if flags is not None else {}
    kf = pd.DataFrame(dict(state_id=g['state_id'], t_ns=g['state_t']))
    for i, c in enumerate(['px', 'py', 'pz', 'qx', 'qy', 'qz', 'qw']):
        kf[c] = g['state_pq'][:, i]
    kf['is_keyframe_causal'] = [int(kf_causal.get(s, -1)) for s in g['state_id']]
    kf['is_keyframe_final'] = [int(kf_final.get(s, -1)) for s in g['state_id']]
    kf['n_obs'] = np.bincount(np.searchsorted(g['state_id'], g['obs_state']), minlength=len(kf))
    kf.to_csv(out / 'keyframes.csv', index=False, float_format='%.9f')
    info['n_states_graph'] = len(kf)

    # landmarks
    lm = g['lm']
    lm_id = g['lm_id']
    order = np.argsort(lm_id)
    lm, lm_id = lm[order], lm_id[order]
    lrow = np.searchsorted(lm_id, g['obs_lm'])
    assert np.all(lm_id[lrow] == g['obs_lm'])
    n_obs = np.bincount(lrow, minlength=len(lm_id))
    n_states = np.array([len(s) for s in pd.Series(g['obs_state']).groupby(lrow).unique()])
    lmdf = pd.DataFrame(dict(lm_id=lm_id, x=lm[:, 1], y=lm[:, 2], z=lm[:, 3], quality=lm[:, 4],
                             n_obs=n_obs, n_states=n_states))
    lmdf.to_csv(out / 'landmarks.csv', index=False, float_format='%.9f')
    info['n_landmarks'] = len(lmdf)

    # observations
    srow = np.searchsorted(g['state_id'], g['obs_state'])
    assert np.all(g['state_id'][srow] == g['obs_state'])
    ob = pd.DataFrame(dict(lm_id=g['obs_lm'], state_id=g['obs_state'], t_ns=g['state_t'][srow],
                           cam=g['obs_cam'], u=g['obs_uv'][:, 0], v=g['obs_uv'][:, 1], kpt=g['obs_kpt'],
                           info_uu=g['obs_info'][:, 0, 0], info_uv=g['obs_info'][:, 0, 1],
                           info_vv=g['obs_info'][:, 1, 1]))
    ob.to_csv(out / 'observations.csv', index=False, float_format='%.4f')
    info['n_observations'] = len(ob)

    # covariance v1: conditional on the final poses and extrinsics
    fr = g['frame']   # state, cam, px py pz qx qy qz qw
    T_SC = {}
    for row in fr:
        T = np.eye(4)
        T[:3, :3] = quat_to_R(row[5:9][None])[0]
        T[:3, 3] = row[2:5]
        T_SC[(int(row[0]), int(row[1]))] = T
    R_WS = quat_to_R(g['state_pq'][:, 3:7])
    t_WS = g['state_pq'][:, :3]
    p_W = lm[lrow, 1:4]
    R_CW = np.empty((len(srow), 3, 3))
    t_CW = np.empty((len(srow), 3))
    for k in range(len(srow)):
        Tsc = T_SC[(int(g['obs_state'][k]), int(g['obs_cam'][k]))]
        R_WC = R_WS[srow[k]] @ Tsc[:3, :3]
        t_WC = R_WS[srow[k]] @ Tsc[:3, 3] + t_WS[srow[k]]
        R_CW[k] = R_WC.T
        t_CW[k] = -R_WC.T @ t_WC
    p_C = np.einsum('kij,kj->ki', R_CW, p_W) + t_CW
    J = np.zeros((len(srow), 2, 3))
    res = np.full((len(srow), 2), np.nan)
    for c, cc in enumerate(cam['cameras']):
        m = g['obs_cam'] == c
        uv, Jc = project(cc, p_C[m], jac=True)
        J[m] = Jc @ R_CW[m]
        res[m] = uv - g['obs_uv'][m]
    H = np.zeros((len(lm_id), 3, 3))
    np.add.at(H, lrow, np.swapaxes(J, 1, 2) @ g['obs_info'] @ J)
    eig = np.linalg.eigvalsh(H)
    ok = (eig[:, 0] > 1e-9 * np.maximum(eig[:, 2], 1e-30)) & (eig[:, 0] > 0)
    cov = np.full((len(lm_id), 3, 3), np.nan)
    cov[ok] = np.linalg.inv(H[ok])
    rn = np.linalg.norm(res, axis=1)
    info['reproj_px_median'] = float(np.nanmedian(rn))
    info['reproj_px_p90'] = float(np.nanpercentile(rn, 90))
    info['frac_behind_camera'] = float(np.mean(p_C[:, 2] <= 0))
    info['cov_ok'] = int(ok.sum())
    sd = np.sqrt(np.clip(np.linalg.eigvalsh(cov[ok])[:, 2], 0, None))
    info['cov_max_sd_m_median'] = float(np.median(sd)) if len(sd) else None
    for name, (i, j) in dict(cxx=(0, 0), cxy=(0, 1), cxz=(0, 2), cyy=(1, 1), cyz=(1, 2), czz=(2, 2)).items():
        lmdf[name] = cov[:, i, j]
    lmdf.to_csv(out / 'landmarks.csv', index=False, float_format='%.9g')
    np.savez_compressed(out / 'covariance.npz', ids=lm_id, cov=cov, info=H, valid=ok,
                        kind=np.array('conditional_on_poses_v1'),
                        note=np.array('cov = inv(sum_obs J^T W J): J = d(pixel)/d(p_W) at the final (after final BA) '
                                      'estimate, W = OKVIS observation information matrix (no robust-loss weight); '
                                      'poses and extrinsics held fixed. Frame W of the run. NaN where H is singular.'))
    ob_res = pd.DataFrame(dict(lm_id=g['obs_lm'], state_id=g['obs_state'], cam=g['obs_cam'],
                               du=res[:, 0], dv=res[:, 1], depth=p_C[:, 2]))
    ob_res.to_csv(raw / 'observation_residuals.csv', index=False, float_format='%.4f')

    # causal snapshots
    if (raw / 'causal_snapshots_index.csv').exists():
        si = pd.read_csv(raw / 'causal_snapshots_index.csv')
        data = np.fromfile(raw / 'causal_snapshots.bin', dtype=SNAP_DTYPE)
        assert len(data) == int(si['count'].sum()), (len(data), si['count'].sum())
        ptr = np.concatenate([[0], np.cumsum(si['count'].to_numpy())]).astype(np.int64)
        scov, sn = snapshot_covariance(cam, ct, g, data['id'].astype(np.int64), data['x'],
                                       np.repeat(si.t_ns.to_numpy(np.int64), si['count'].to_numpy()))
        info['snapshot_cov_valid_share'] = float(np.mean(np.isfinite(scov[:, 0, 0])))
        np.savez_compressed(
            out / 'snapshots.npz',
            kf_state_id=si.kf_state_id.to_numpy(np.int64), t_ns=si.t_ns.to_numpy(np.int64),
            T_WS=si[['px', 'py', 'pz', 'qx', 'qy', 'qz', 'qw']].to_numpy(np.float64), ptr=ptr,
            lm_id=data['id'].astype(np.int64), x=data['x'], quality=data['quality'],
            last_obs_state_id=data['last_obs_state'].astype(np.int64),
            last_obs_t_ns=data['last_obs_t'].astype(np.int64), in_estimator=data['in_estimator'].astype(bool),
            n_frames=data['n_frames'].astype(np.int32), n_keyframes=data['n_keyframes'].astype(np.int32),
            cov=scov.astype(np.float32), cov_n_obs=sn.astype(np.int32),
            cov_note=np.array('cov: conditional on the poses, inv(sum J^T W J) over the observations of the landmark '
                              'by states with time <= t_k that are in the final graph (keyframes), J at the snapshot '
                              'position and the causal poses of those states (trajectory.csv), W = OKVIS information. '
                              'NaN where singular or no such observation. Not strictly causal: the set of '
                              'observations is the one that survived to the final graph.'),
            window_s=np.float64(10.0))
        info['n_snapshots'] = len(si)
        info['snapshot_landmarks_median'] = float(np.median(si['count']))
    (out / 'export_info.json').write_text(json.dumps(info, indent=1))
    (out / 'README.md').write_text((Path(__file__).parent / 'README_export.md').read_text())
    return info


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('seq')
    ap.add_argument('--config', type=Path, default=CONFIG)
    a = ap.parse_args()
    print(json.dumps(convert(a.seq, a.config), indent=1))
