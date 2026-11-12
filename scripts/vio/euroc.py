"""EuRoC + OKVIS export helpers for the visual-inertial demo (agent ``vio``).

Frames: G = ground-truth frame of a room (Vicon / Leica), W = world frame of one OKVIS run (gravity aligned),
S = body (IMU) frame, C = camera. ``T_AB`` maps B coordinates into A (``p_A = R_AB p_B + t_AB``).

An export (stand-in or OKVIS2-X) is loaded into one dict of numpy arrays (``load_export``):
- ``state_id`` (K,), ``state_t`` (K,) ns, ``state_T`` (K, 4, 4) T_WS of the states in the final graph;
- ``traj_t`` (F,) ns, ``traj_T`` (F, 4, 4): final trajectory of every frame;
- ``lm_id`` (L,), ``lm_x`` (L, 3) final positions in W, ``lm_q`` (L,) quality, ``lm_cov`` (L, 3, 3);
- ``obs_lm`` (O,) row index into lm arrays, ``obs_state`` (O,) row index into state arrays, ``obs_t`` (O,) ns,
  ``obs_cam`` (O,), ``obs_uv`` (O, 2);
- optional causal data: ``snap_t`` (S,) ns, ``snap_ptr`` (S+1,), ``snap_lm`` (P,) row index, ``snap_x`` (P, 3),
  ``snap_T`` (S, 4, 4) causal T_WS at the snapshot time, ``snap_cov`` (P, 3, 3) optional.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / 'data' / 'datasets' / 'euroc'
WORK = REPO / 'data' / 'work' / 'demos' / 'euroc'
SEQS = ['MH_01_easy', 'MH_02_easy', 'MH_03_medium', 'MH_04_difficult', 'MH_05_difficult',
        'V1_01_easy', 'V1_02_medium', 'V1_03_difficult', 'V2_01_easy', 'V2_02_medium', 'V2_03_difficult']


def room(seq: str) -> str:
    """Recording session group: 'MH', 'V1', 'V2'."""
    return seq[:2]


def place(seq: str) -> str:
    """Physical place: V1 and V2 are the same room (Leica scans and landmarks align, ``rooms.py``)."""
    return 'MH' if seq.startswith('MH') else 'V'


def se3(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def inv(T: np.ndarray) -> np.ndarray:
    R, t = T[..., :3, :3], T[..., :3, 3]
    out = np.zeros_like(T)
    out[..., :3, :3] = np.swapaxes(R, -1, -2)
    out[..., :3, 3] = -np.einsum('...ji,...j->...i', R, t)
    out[..., 3, 3] = 1
    return out


def apply(T: np.ndarray, x: np.ndarray) -> np.ndarray:
    return x @ T[:3, :3].T + T[:3, 3]


def rot_angle_deg(R: np.ndarray) -> float:
    c = (np.trace(R) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


# --------------------------------------------------------------------------------------------- ground truth

def load_gt(seq: str) -> tuple[np.ndarray, np.ndarray]:
    """(t ns, T_GS (N, 4, 4)) of ``state_groundtruth_estimate0``."""
    a = np.loadtxt(DATA / seq / 'mav0' / 'state_groundtruth_estimate0' / 'data.csv', delimiter=',', comments='#')
    t = a[:, 0].astype(np.int64)
    T = np.tile(np.eye(4), (len(a), 1, 1))
    T[:, :3, 3] = a[:, 1:4]
    T[:, :3, :3] = Rotation.from_quat(a[:, [5, 6, 7, 4]]).as_matrix()   # w x y z -> x y z w
    return t, T


def interp_poses(t_src: np.ndarray, T_src: np.ndarray, t: np.ndarray, max_gap_ns: float = 2e7):
    """Poses at times ``t`` (linear position, slerp rotation); NaN outside or across gaps > max_gap_ns."""
    t = np.asarray(t, dtype=np.int64)
    out = np.full((len(t), 4, 4), np.nan)
    i = np.searchsorted(t_src, t)
    ok = (i > 0) & (i < len(t_src))
    i0, i1 = np.clip(i - 1, 0, len(t_src) - 1), np.clip(i, 0, len(t_src) - 1)
    ok &= (t_src[i1] - t_src[i0]) <= max_gap_ns
    exact = (i < len(t_src)) & (t_src[np.clip(i, 0, len(t_src) - 1)] == t)
    ok |= exact
    if not ok.any():
        return out
    tt = t[ok].astype(np.float64)
    a, b = i0[ok], i1[ok]
    a = np.where(exact[ok], b, a)
    span = (t_src[b] - t_src[a]).astype(np.float64)
    w = np.where(span > 0, (tt - t_src[a]) / np.where(span > 0, span, 1), 0.0)
    pos = (1 - w)[:, None] * T_src[a, :3, 3] + w[:, None] * T_src[b, :3, 3]
    ra, rb = Rotation.from_matrix(T_src[a, :3, :3]), Rotation.from_matrix(T_src[b, :3, :3])
    rel = (ra.inv() * rb).as_rotvec()
    rot = ra * Rotation.from_rotvec(rel * w[:, None])
    o = np.tile(np.eye(4), (ok.sum(), 1, 1))
    o[:, :3, :3], o[:, :3, 3] = rot.as_matrix(), pos
    out[ok] = o
    return out


def rigid_fit(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """T with dst ~ R src + t (least squares, no scale; Umeyama / Kabsch)."""
    ms, md = src.mean(0), dst.mean(0)
    H = (src - ms).T @ (dst - md)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return se3(R, md - R @ ms)


# --------------------------------------------------------------------------------------------- camera

def camera(seq: str, cam: int = 0) -> dict:
    """Intrinsics, radtan distortion and T_SC of a camera (from the dataset's sensor.yaml)."""
    txt = (DATA / seq / 'mav0' / f'cam{cam}' / 'sensor.yaml').read_text()
    nums = lambda key: [float(v) for v in re.findall(r'[-+0-9.eE]+', re.search(key + r':\s*\[([^\]]*)\]', txt, re.S).group(1))]
    T = np.array(nums(r'data')).reshape(4, 4)
    fu, fv, cu, cv = nums('intrinsics')
    res = [int(v) for v in nums('resolution')]
    return dict(K=np.array([[fu, 0, cu], [0, fv, cv], [0, 0, 1.0]]), dist=np.array(nums('distortion_coefficients')),
                T_SC=T, size=res)


def project(cam: dict, T_WS: np.ndarray, x_W: np.ndarray) -> np.ndarray:
    """Pixel positions (N, 2) of world points in the camera; NaN behind the camera or outside the image."""
    T_CW = inv(T_WS @ cam['T_SC'])
    p = apply(T_CW, x_W)
    z = p[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        x, y = p[:, 0] / z, p[:, 1] / z
    k1, k2, p1, p2 = cam['dist']
    r2 = x * x + y * y
    rad = 1 + k1 * r2 + k2 * r2 * r2
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    K = cam['K']
    uv = np.stack([K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]], 1)
    w, h = cam['size']
    bad = (z <= 0.05) | (uv[:, 0] < 0) | (uv[:, 0] > w - 1) | (uv[:, 1] < 0) | (uv[:, 1] > h - 1) | (r2 > 2.0)
    uv[bad] = np.nan
    return uv


def image_path(seq: str, t_ns: int, cam: int = 0) -> str:
    """Path of the camera image closest in time to t_ns."""
    d = DATA / seq / 'mav0' / f'cam{cam}'
    ts = _cam_times(str(d))
    k = int(np.argmin(np.abs(ts - t_ns)))
    return str(d / 'data' / f'{ts[k]}.png')


_CT: dict[str, np.ndarray] = {}


def _cam_times(d: str) -> np.ndarray:
    if d not in _CT:
        _CT[d] = np.loadtxt(Path(d) / 'data.csv', delimiter=',', comments='#', usecols=0, dtype=np.int64)
    return _CT[d]


# --------------------------------------------------------------------------------------------- exports

def standin_dir(seq: str) -> Path:
    return WORK / 'standin' / seq / 'mav0'


def okvis_dir(seq: str) -> Path:
    return WORK / 'okvis' / seq


def _read_traj_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    a = np.loadtxt(path, delimiter=',', skiprows=1, usecols=range(8))
    t = a[:, 0].astype(np.int64)
    T = np.tile(np.eye(4), (len(a), 1, 1))
    T[:, :3, 3] = a[:, 1:4]
    T[:, :3, :3] = Rotation.from_quat(a[:, 4:8]).as_matrix()   # x y z w
    return t, T


def load_standin(seq: str) -> dict:
    """Parse the g2o graph and the final trajectory written by the old okvis2 binary (stand-in export).

    The stand-in has no landmark covariance: ``lm_cov`` is the triangulation covariance with the state poses
    held fixed, from the pixel information matrices of the observations (pinhole Jacobian, distortion ignored).
    No causal snapshots.
    """
    d = standin_dir(seq)
    g2o = sorted(d.glob('*final_map.g2o'))[0]
    sid, st, sT, frames = [], [], [], {}
    lid, lx, lq = [], [], []
    ob = []
    with open(g2o) as f:
        for line in f:
            if line.startswith('VERTEX_SE3:QUAT_TIME'):
                v = line.split()
                sid.append(int(v[1]))
                T = se3(Rotation.from_quat([float(x) for x in v[5:9]]).as_matrix(), [float(x) for x in v[2:5]])
                sT.append(T)
                st.append(int(v[9]))
            elif line.startswith('FRAME '):
                v = line.split()
                frames[(int(v[1]), int(v[2]))] = se3(Rotation.from_quat([float(x) for x in v[7:11]]).as_matrix(),
                                                     [float(x) for x in v[4:7]])
            elif line.startswith('VERTEX_TRACKXYZ'):
                v = line.split()
                lid.append(int(v[1]))
                lx.append([float(x) for x in v[2:5]])
                lq.append(float(v[5]))
            elif line.startswith('EDGE_OBS'):
                v = line.split()
                ob.append([int(v[1]), int(v[2]), int(v[4]), float(v[5]), float(v[6]), float(v[7]), float(v[8]),
                           float(v[10])])
    sid, st, sT = np.array(sid), np.array(st, dtype=np.int64), np.array(sT)
    lid, lx, lq = np.array(lid), np.array(lx), np.array(lq)
    ob = np.array(ob)
    srow = {s: i for i, s in enumerate(sid)}
    lrow = {s: i for i, s in enumerate(lid)}
    obs_state = np.array([srow[int(s)] for s in ob[:, 0]])
    obs_lm = np.array([lrow[int(s)] for s in ob[:, 2]])
    obs_cam = ob[:, 1].astype(int)
    out = dict(state_id=sid, state_t=st, state_T=sT, lm_id=lid, lm_x=lx, lm_q=lq,
               obs_lm=obs_lm, obs_state=obs_state, obs_t=st[obs_state], obs_cam=obs_cam, obs_uv=ob[:, 3:5])
    # triangulation covariance with fixed poses
    cams = [camera(seq, c) for c in (0, 1)]
    T_SC = {c: frames.get((int(sid[0]), c), cams[c]['T_SC']) for c in (0, 1)}
    info = np.zeros((len(lid), 3, 3))
    T_CW = {}
    for c in (0, 1):
        T_CW[c] = inv(sT @ T_SC[c])
    Rcw = np.stack([T_CW[c][:, :3, :3] for c in (0, 1)])[obs_cam, obs_state]
    tcw = np.stack([T_CW[c][:, :3, 3] for c in (0, 1)])[obs_cam, obs_state]
    p = np.einsum('kij,kj->ki', Rcw, lx[obs_lm]) + tcw
    f = np.stack([[cams[c]['K'][0, 0], cams[c]['K'][1, 1]] for c in (0, 1)])[obs_cam]
    z = np.maximum(p[:, 2], 1e-3)
    Jp = np.zeros((len(p), 2, 3))
    Jp[:, 0, 0], Jp[:, 0, 2] = f[:, 0] / z, -f[:, 0] * p[:, 0] / z ** 2
    Jp[:, 1, 1], Jp[:, 1, 2] = f[:, 1] / z, -f[:, 1] * p[:, 1] / z ** 2
    J = Jp @ Rcw
    I2 = np.zeros((len(p), 2, 2))
    I2[:, 0, 0], I2[:, 1, 1] = ob[:, 5], ob[:, 7]
    I2[:, 0, 1] = I2[:, 1, 0] = ob[:, 6]
    np.add.at(info, obs_lm, np.swapaxes(J, 1, 2) @ I2 @ J)
    info += np.eye(3) * 1e-6
    out['lm_cov'] = np.linalg.inv(info)
    tr = sorted(d.glob('*final_trajectory.csv'))
    if tr:
        out['traj_t'], out['traj_T'] = _read_traj_csv(tr[0])
    else:
        out['traj_t'], out['traj_T'] = st, sT
    out['source'] = 'standin'
    return out


def load_export(seq: str, source: str = 'auto') -> dict:
    """Cached export of one sequence. ``source``: 'okvis' (OKVIS2-X export), 'standin', or 'auto'."""
    if source == 'auto':
        source = 'okvis' if (okvis_dir(seq) / 'landmarks.csv').exists() else 'standin'
    cache = WORK / 'cache' / f'{source}_{seq}.npz'
    src_file = (okvis_dir(seq) / 'landmarks.csv') if source == 'okvis' else next(iter(standin_dir(seq).glob('*final_map.g2o')), None)
    if cache.exists() and src_file is not None and src_file.exists() and src_file.stat().st_mtime > cache.stat().st_mtime:
        cache.unlink()
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        out = {k: z[k] for k in z.files}
        out['source'] = source
        return out
    if source == 'standin':
        out = load_standin(seq)
    else:
        import sys
        sys.path.insert(0, str(REPO / 'scripts' / 'okvis'))
        from okvis_export import load_okvis   # loader of the agent `okvis`
        out = load_okvis(seq)
        sn = okvis_dir(seq) / 'snapshots.npz'
        if sn.exists() and 'snap_t' in out:
            z = np.load(sn)
            if 'cov' in z.files:              # conditional covariance at the snapshot (NaN where none)
                out['snap_cov'] = z['cov'].astype(np.float64)
    cache.parent.mkdir(parents=True, exist_ok=True)
    import os
    tmp = cache.with_name(f'{cache.stem}.{os.getpid()}.tmp.npz')
    np.savez(tmp, **{k: v for k, v in out.items() if isinstance(v, np.ndarray)})
    tmp.replace(cache)
    out['source'] = source
    return out


def largest_sd(cov: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(np.linalg.eigvalsh(cov)[:, -1], 0))


def obs_count(ex: dict) -> np.ndarray:
    return np.bincount(ex['obs_lm'], minlength=len(ex['lm_id']))
