"""Read access to Oxford Spires sequences (investigation of docs/extractor_planes.md).

Layout under ``data/datasets/oxford_spires/`` (downloaded from the Hugging Face repository
``ori-drs/oxford_spires_dataset``; licence CC BY-NC-SA 4.0):

- ``sequences/<seq>/raw/lidar-clouds.zip``: one binary PCD per Hesai QT64 sweep, named by its stamp in seconds;
  fields x, y, z (float32, LiDAR frame), intensity, per-point ``timestamp`` (float64, seconds) and ``ring``.
  The clouds are not motion-compensated.
- ``sequences/<seq>/raw/imu.csv``: the Alphasense IMU at 400 Hz (secs, nsecs, acc_x..z in m/s^2, ang_vel_x..z
  in rad/s, IMU frame).
- ``sequences/<seq>/processed/trajectory/gt-tum.txt``: ground truth (registration of the LiDAR clouds to the
  TLS map of the site), pose of the *base* frame in the site frame, TUM format (t, x, y, z, qx, qy, qz, qw).
- ``calibration/cam-lidar-imu.yaml``: T_cam0_lidar and T_cam0_imu; the base frame is fixed as
  ``T_base_lidar`` = translation (0, 0, 0.124), rotation 180 deg about z (calibration/README.md).

De-skew (no ground truth): every point is rotated to the middle of its sweep (``times``) with the mean gyro rate
of the sweep (constant rotation rate over 0.1 s). Translation within the sweep is not compensated (at walking
speed up to about 5 cm at the ends of the sweep, zero on average). Gravity (for the reference extractor that
needs a level cloud): mean accelerometer over one second around the reference time, in the LiDAR frame.
"""
from __future__ import annotations

import functools
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .boreas.paths import REPO

SPIRES_ROOT = REPO / 'data' / 'datasets' / 'oxford_spires'
PCD_DTYPE = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('_a', 'V4'), ('intensity', '<f4'), ('_b', 'V4'),
                      ('t', '<f8'), ('ring', '<u2'), ('_c', 'V14')])
SWEEP_S = 0.1                       # Hesai QT64 at 10 Hz
T_BASE_LIDAR = np.eye(4)
T_BASE_LIDAR[:3, :3] = Rotation.from_quat([0.0, 0.0, 1.0, 0.0]).as_matrix()
T_BASE_LIDAR[:3, 3] = [0.0, 0.0, 0.124]


def spires_root() -> Path:
    import os
    return Path(os.environ.get('SPIRES_ROOT', SPIRES_ROOT))


def read_pcd(data: bytes) -> np.ndarray:
    """Structured array of a binary PCD with the Spires field layout (checked against the header)."""
    end = data.index(b'DATA binary\n') + len(b'DATA binary\n')
    head = data[:end].decode()
    fields = next(line for line in head.splitlines() if line.startswith('FIELDS')).split()[1:]
    if fields != ['x', 'y', 'z', '_', 'intensity', '_', 'timestamp', 'ring', '_']:
        raise ValueError(f'unexpected PCD fields {fields}')
    n = int(next(line for line in head.splitlines() if line.startswith('POINTS')).split()[1])
    return np.frombuffer(data, PCD_DTYPE, count=n, offset=end)


def _tum_poses(path: Path):
    a = np.loadtxt(path, comments='#')
    return a[:, 0], a[:, 1:4], Rotation.from_quat(a[:, 4:8])


class SpiresSequence:
    def __init__(self, name: str, root: Path | None = None):
        self.name = name
        self.root = root or spires_root()
        self.path = self.root / 'sequences' / name

    # ---- calibration ---------------------------------------------------------------------------------
    @functools.cached_property
    def T_lidar_imu(self) -> np.ndarray:
        import yaml
        c = yaml.safe_load((self.root / 'calibration' / 'cam-lidar-imu.yaml').read_text())['cam0']
        T_cl = np.array(c['T_cam_lidar'])
        T_ci = np.eye(4)
        T_ci[:3, :3] = Rotation.from_quat(c['C_q_CI']).as_matrix()
        T_ci[:3, 3] = c['C_r_CI']
        return np.linalg.inv(T_cl) @ T_ci

    # ---- scans ---------------------------------------------------------------------------------------
    @functools.cached_property
    def _zip(self) -> zipfile.ZipFile:
        return zipfile.ZipFile(self.path / 'raw' / 'lidar-clouds.zip')

    @functools.cached_property
    def scans(self) -> tuple[np.ndarray, list[str]]:
        """Stamps (seconds, sorted) and zip member names."""
        names = [n for n in self._zip.namelist() if n.endswith('.pcd')]
        stamps = np.array([float(Path(n).stem) for n in names])
        order = np.argsort(stamps)
        return stamps[order], [names[i] for i in order]

    @property
    def stamps(self) -> np.ndarray:
        """File stamps: the start of each sweep (per-point times run from 0 to 0.1 s after it)."""
        return self.scans[0]

    @property
    def times(self) -> np.ndarray:
        """Reference time of each scan: the middle of the sweep. Points are de-skewed to it and the ground truth
        is read at it. (With the sweep start, the translation of the ground truth disagrees by about 0.1 m with
        the scans: the translation within the sweep is not compensated; docs/extractor_planes.md.)"""
        return self.scans[0] + SWEEP_S / 2

    def raw(self, k: int) -> np.ndarray:
        a = read_pcd(self._zip.read(self.scans[1][k]))
        ok = np.isfinite(a['x']) & np.isfinite(a['y']) & np.isfinite(a['z'])
        ok &= (a['x'] != 0) | (a['y'] != 0) | (a['z'] != 0)
        return a[ok]

    def points(self, k: int, deskew: bool = True) -> np.ndarray:
        """(N, 3) float32 points of scan ``k`` in the LiDAR frame at its reference time (``times[k]``)."""
        a = self.raw(k)
        p = np.c_[a['x'], a['y'], a['z']].astype(np.float64)
        if deskew and len(p):
            dt = a['t'] - self.times[k]
            w = self.gyro_lidar(a['t'].min(), a['t'].max())
            p = Rotation.from_rotvec(dt[:, None] * w[None]).apply(p)
        return p.astype(np.float32)

    # ---- IMU -----------------------------------------------------------------------------------------
    @functools.cached_property
    def imu(self) -> np.ndarray:
        a = np.loadtxt(self.path / 'raw' / 'imu.csv', delimiter=',', skiprows=1)
        t = a[:, 0] + a[:, 1] * 1e-9
        return np.c_[t, a[:, 2:8]]

    def _window(self, t0: float, t1: float) -> np.ndarray:
        t = self.imu[:, 0]
        i, j = np.searchsorted(t, [t0, t1])
        if j <= i:
            i, j = max(i - 1, 0), min(i + 1, len(t))
        return self.imu[i:j]

    def gyro_lidar(self, t0: float, t1: float) -> np.ndarray:
        """Mean angular rate (rad/s) in the LiDAR frame over [t0, t1]."""
        return self.T_lidar_imu[:3, :3] @ self._window(t0, t1)[:, 4:7].mean(0)

    def up_lidar(self, t: float, half_window: float = 0.5) -> np.ndarray:
        """Unit 'up' direction in the LiDAR frame: mean specific force over t +- half_window."""
        f = self.T_lidar_imu[:3, :3] @ self._window(t - half_window, t + half_window)[:, 1:4].mean(0)
        return f / np.linalg.norm(f)

    # ---- ground truth (evaluation only) ----------------------------------------------------------------
    @functools.cached_property
    def _gt(self):
        t, p, r = _tum_poses(self.path / 'processed' / 'trajectory' / 'gt-tum.txt')
        return t, p, r, Slerp(t, r)

    def gt_T_world_lidar(self, t: np.ndarray) -> np.ndarray:
        """(K, 4, 4) ground-truth LiDAR poses at times ``t`` (interpolated); NaN outside the trajectory."""
        gt, gp, _, slerp = self._gt
        t = np.atleast_1d(np.asarray(t, np.float64))
        ok = (t >= gt[0]) & (t <= gt[-1])
        out = np.full((len(t), 4, 4), np.nan)
        if ok.any():
            T = np.tile(np.eye(4), (int(ok.sum()), 1, 1))
            T[:, :3, :3] = slerp(t[ok]).as_matrix()
            T[:, :3, 3] = np.stack([np.interp(t[ok], gt, gp[:, i]) for i in range(3)], 1)
            out[ok] = T @ T_BASE_LIDAR
        return out
