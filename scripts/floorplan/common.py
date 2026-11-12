"""Shared helpers of the floor-plan demo (Hilti-Trimble 2026): paths, calibration, lens model, IMU gravity,
ground truth, levelled panorama.

Frames
- IMU frame ``i``; camera frames ``c0`` (front lens), ``c1`` (rear lens); ``T_cam_imu`` from Kalibr maps
  IMU coordinates to camera coordinates.
- Levelled frame ``L`` of one query: origin at cam0, ``z`` up (opposite to gravity from the IMU), ``x`` the
  horizontal part of the cam0 optical axis, ``y = z x x`` (to the left). Query landmarks are 2D points in the
  (x, y) plane of ``L``.
- Map frame: the floor-plan frame (metres; origin at the bottom-left pixel of the plan image, 0.01 m per pixel).
  The ground truth is the pose of cam0 in this frame. A 2D query pose maps ``L`` to the map:
  ``p_map = s * R(heading) @ p_L + t``.
Panorama: equirectangular in ``L``; column c has azimuth ``phi = pi - (c + 0.5) * res`` (azimuth counted
anticlockwise from x, so the image reads left to right like a view that turns to the right); row r has
elevation ``eps = eps_top - (r + 0.5) * res``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/datasets/hilti_trimble'
WORK = ROOT / 'data/work/demos/floorplan'
FRAMES = WORK / 'frames'
PLAN_RES = 0.01   # m per plan pixel

# floor name in the sequence id -> plan file stem of the masks
MASK_NAME = {'1': '1OG', '2': '2OG', '3': '3OG', '4': '4OG', '5': '5OG', '6': '6OG', '7': '7OG', 'EG': 'EG',
             'UG1': '1UG'}


def floor_of(seq: str) -> str:
    return re.match(r'floor_([^_]+)_', seq).group(1)


# ---------------------------------------------------------------- calibration and lens model

@dataclass
class Lens:
    K: np.ndarray        # fx, fy, cx, cy
    k: np.ndarray        # k1..k4 of the equidistant (Kannala-Brandt) model
    T_cam_imu: np.ndarray
    size: tuple          # (W, H)

    def project(self, X: np.ndarray):
        """Rays (..., 3) in the camera frame -> pixels (..., 2) and angle from the optical axis theta (...)."""
        x, y, z = X[..., 0], X[..., 1], X[..., 2]
        r = np.hypot(x, y)
        th = np.arctan2(r, z)
        t2 = th * th
        thd = th * (1 + t2 * (self.k[0] + t2 * (self.k[1] + t2 * (self.k[2] + t2 * self.k[3]))))
        sc = np.where(r > 1e-12, thd / np.maximum(r, 1e-12), 1.0)
        u = self.K[0] * x * sc + self.K[2]
        v = self.K[1] * y * sc + self.K[3]
        return np.stack([u, v], -1), th

    def unproject(self, uv: np.ndarray) -> np.ndarray:
        """Pixels (..., 2) -> unit rays (..., 3) in the camera frame (Newton on the distortion polynomial)."""
        x = (uv[..., 0] - self.K[2]) / self.K[0]
        y = (uv[..., 1] - self.K[3]) / self.K[1]
        thd = np.hypot(x, y)
        th = thd.copy()
        for _ in range(10):
            t2 = th * th
            f = th * (1 + t2 * (self.k[0] + t2 * (self.k[1] + t2 * (self.k[2] + t2 * self.k[3])))) - thd
            df = 1 + t2 * (3 * self.k[0] + t2 * (5 * self.k[1] + t2 * (7 * self.k[2] + t2 * 9 * self.k[3])))
            th = th - f / df
        s = np.where(thd > 1e-12, np.sin(th) / np.maximum(thd, 1e-12), 1.0)
        return np.stack([x * s, y * s, np.cos(th)], -1)


def _parse_chain(path: Path) -> dict:
    """Parse the active (uncommented) part of a Kalibr chain file without a YAML parser (the file header
    ``%YAML:1.0 # ...`` is not standard YAML)."""
    cams, cur, key = {}, None, None
    for line in path.read_text().splitlines():
        if line.lstrip().startswith('#') or not line.strip() or line.startswith('%'):
            continue
        m = re.match(r'^(cam\d):', line)
        if m:
            cur = cams.setdefault(m.group(1), {'T_cam_imu': []})
            continue
        if cur is None:
            continue
        s = line.strip()
        if s.startswith('T_cam_imu:'):
            key = 'T'
            continue
        if key == 'T' and s.startswith('- ['):
            cur['T_cam_imu'].append([float(v) for v in s[3:-1].split(',')])
            continue
        key = None
        for name in ('distortion_coeffs', 'intrinsics', 'resolution'):
            if s.startswith(name + ':'):
                cur[name] = [float(v) for v in s.split('[')[1].split(']')[0].split(',')]
    return cams


def load_lenses() -> dict[str, Lens]:
    cams = _parse_chain(DATA / 'camera_calibration/kalibr_imucam_chain.yaml')
    return {c: Lens(np.array(v['intrinsics']), np.array(v['distortion_coeffs']), np.array(v['T_cam_imu']),
                    tuple(int(x) for x in v['resolution'])) for c, v in cams.items()}


# ---------------------------------------------------------------- IMU gravity

def imu_up(imu: dict, t: float, window: float = 1.0, mode: str = 'gyro') -> np.ndarray:
    """Unit 'up' vector in the IMU frame at time t from the IMU alone (no position, no odometry).

    mode 'mean': mean of the accelerometer over [t - window, t].
    mode 'gyro': the accelerometer samples of [t - window, t] are first turned into the IMU frame at t with
    the gyroscope (attitude only, integrated over the window), then averaged. This removes the blur from
    turning during the window; the linear acceleration of walking averages out.
    """
    ts, acc, gyr = imu['t'], imu['acc'], imu['gyr']
    i1 = int(np.searchsorted(ts, t))
    i0 = int(np.searchsorted(ts, t - window))
    a, g, tt = acc[i0:i1 + 1], gyr[i0:i1 + 1], ts[i0:i1 + 1]
    if mode == 'mean' or len(a) < 3:
        v = a.mean(0)
        return v / np.linalg.norm(v)
    # rotation R_k from frame at sample k to frame at t: integrate backwards from t
    n = len(a)
    Rk = np.empty((n, 3, 3))
    Rk[-1] = np.eye(3)
    for k in range(n - 2, -1, -1):
        dt = tt[k + 1] - tt[k]
        w = 0.5 * (g[k] + g[k + 1]) * dt
        Rk[k] = Rk[k + 1] @ _expso3(-w)
    v = np.einsum('kab,kb->a', Rk, a) / n
    return v / np.linalg.norm(v)


def _expso3(w):
    th = np.linalg.norm(w)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if th < 1e-12:
        return np.eye(3) + K
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th ** 2 * K @ K


def levelled_frame(up_c0: np.ndarray) -> np.ndarray:
    """R_c0_L (columns: x_L, y_L, z_L in cam0 coordinates) from the up vector in cam0 coordinates."""
    z = up_c0 / np.linalg.norm(up_c0)
    a = np.array([0.0, 0.0, 1.0])
    x = a - (a @ z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)


# ---------------------------------------------------------------- ground truth

def quat_to_R(q):   # qx qy qz qw
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def load_gt(seq: str) -> np.ndarray:
    return np.loadtxt(DATA / 'groundtruth' / f'{seq}.txt')


def gt_pose(gt: np.ndarray, t: float):
    """(R_map_c0, p_map_c0) at time t: nearest pose (ground truth is at about 30 Hz, the image stamps are on it)."""
    k = int(np.abs(gt[:, 0] - t).argmin())
    return quat_to_R(gt[k, 4:8]), gt[k, 1:4].copy(), float(abs(gt[k, 0] - t))


def true_pose2d(R_map_c0: np.ndarray, p_map_c0: np.ndarray, R_c0_L: np.ndarray):
    """2D pose (R 2x2, t 2, heading rad) of the levelled frame L in the map, and the tilt error of L (deg)."""
    R_map_L = R_map_c0 @ R_c0_L
    xL = R_map_L[:, 0]
    h = np.arctan2(xL[1], xL[0])
    tilt = np.degrees(np.arccos(np.clip(R_map_L[2, 2], -1, 1)))
    R2 = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])
    return R2, p_map_c0[:2].copy(), h, tilt


# ---------------------------------------------------------------- panorama

def pano_grid(res_deg: float = 0.15, eps_top: float = 75.0, eps_bot: float = -75.0):
    res = np.radians(res_deg)
    W = int(round(2 * np.pi / res))
    H = int(round(np.radians(eps_top - eps_bot) / res))
    phi = np.pi - (np.arange(W) + 0.5) * res
    eps = np.radians(eps_top) - (np.arange(H) + 0.5) * res
    return phi, eps, res


def pano_rays(phi, eps):
    P, E = np.meshgrid(phi, eps)
    return np.stack([np.cos(E) * np.cos(P), np.cos(E) * np.sin(P), np.sin(E)], -1)


def pano_maps(lenses: dict[str, Lens], R_c0_L: np.ndarray, phi, eps):
    """Per panorama pixel: which lens (0/1), its pixel (u, v). The lens with the smaller angle to its optical
    axis is used. The two lens centres (a few cm apart) are treated as one point."""
    d = pano_rays(phi, eps)                                     # (H, W, 3) in L
    R_c0_i = lenses['cam0'].T_cam_imu[:3, :3]
    R_c1_i = lenses['cam1'].T_cam_imu[:3, :3]
    R_c1_c0 = R_c1_i @ R_c0_i.T
    d0 = d @ R_c0_L.T                                           # rays in cam0
    d1 = d0 @ R_c1_c0.T
    uv0, th0 = lenses['cam0'].project(d0)
    uv1, th1 = lenses['cam1'].project(d1)
    use1 = th1 < th0
    uv = np.where(use1[..., None], uv1, uv0)
    return use1, uv.astype(np.float32)


def render_pano(img0: np.ndarray, img1: np.ndarray, use1: np.ndarray, uv: np.ndarray) -> np.ndarray:
    import cv2
    p0 = cv2.remap(img0, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    p1 = cv2.remap(img1, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return np.where(use1[..., None] if p0.ndim == 3 else use1, p1, p0)


def seq_list(floor: str | None = None) -> list[str]:
    seqs = sorted(p.stem for p in (DATA / 'groundtruth').glob('floor_*.txt'))
    return [s for s in seqs if floor is None or floor_of(s) == floor]


# elevation error of the levelled panorama, delta(phi) = a cos(phi) + b sin(phi) (deg). Default: the median of
# height_ratio.tilt_from_ratio over the IMAGES of the tuning run (floor_1_2025-05-05_run_1; the plan-based
# diagnosis shows the same a, about +0.4 deg). frontend.relandmark stores a per-run value in every query
# ('tilt_corr_deg_run', median over the run's own images, no pose), which corrected() prefers.
TILT_CORR_DEG = (0.438, 0.114)


def corrected(Q: dict, corr=None) -> dict:
    """Copy of a query dict with the floor and ceiling edges corrected for the constant elevation error."""
    if corr is None:
        corr = tuple(Q['tilt_corr_deg_run']) if 'tilt_corr_deg_run' in Q else TILT_CORR_DEG
    if not corr or 'dep' not in Q:
        return Q
    Q = dict(Q)
    dl = np.radians(corr[0]) * np.cos(Q['phi']) + np.radians(corr[1]) * np.sin(Q['phi'])
    Q['dep'] = (Q['dep'].astype(float) - dl).astype(np.float32)
    Q['ele'] = (Q['ele'].astype(float) + dl).astype(np.float32)
    Q['tilt_corr_deg'] = np.array(corr)
    return Q
