"""One Boreas sequence: poses, calibration, scan-image pairing, de-skewing, frames.

Conventions (plan section 5):

- map frame = the Boreas ENU frame shared by all sequences;
- a frame is one LiDAR scan paired with the nearest camera image (at most
  60 ms apart); its reference time is the image's time stamp;
- the query frame is the LiDAR frame at the reference time: the scan is
  de-skewed to it with the body-frame velocity of the scan's pose row;
- ground truth ``T_map_lidar = T_enu_camera(t_image) @ T_camera_lidar``; ``T_camera_lidar`` is the calibration
  file unless it disagrees with the two Applanix pose files (see ``Sequence.T_cam_lidar``).

Ground truth lives in :class:`FrameRecord`, never in :class:`~ellipse_recog.api.Frame`.
"""
from __future__ import annotations

import functools
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..api import Frame
from .paths import allow_incomplete, boreas_root

MAX_PAIR_GAP_US = 60_000
CALIB_CHECK_DEG = 0.2


def frame_uid(sequence: str, lidar_stamp: int) -> str:
    return hashlib.sha1(f'{sequence}/{int(lidar_stamp)}'.encode()).hexdigest()[:16]


def ypr_to_rot(yaw: np.ndarray, pitch: np.ndarray, roll: np.ndarray) -> np.ndarray:
    """Vectorised ``pyboreas.utils.utils.yawPitchRollToRot`` (C_enu_sensor).

    Checked against the devkit in the tests.
    """
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    n = np.shape(yaw)
    one, zero = np.ones(n), np.zeros(n)
    Rz = np.stack([np.stack([cy, sy, zero], -1), np.stack([-sy, cy, zero], -1), np.stack([zero, zero, one], -1)], -2)
    Ry = np.stack([np.stack([cp, zero, -sp], -1), np.stack([zero, one, zero], -1), np.stack([sp, zero, cp], -1)], -2)
    Rx = np.stack([np.stack([one, zero, zero], -1), np.stack([zero, cr, sr], -1), np.stack([zero, -sr, cr], -1)], -2)
    return Rx @ Ry @ Rz       # devkit: roll(r) @ pitch(p) @ yaw(y), used as C_enu_sensor as is


@dataclass(frozen=True)
class PoseTable:
    """Rows of an ``applanix/<sensor>_poses.csv`` file."""

    stamps: np.ndarray        # (N,) int64 microseconds
    T: np.ndarray             # (N, 4, 4) T_enu_sensor
    vel_enu: np.ndarray       # (N, 3) m/s in ENU
    angvel: np.ndarray        # (N, 3) rad/s about sensor x, y, z

    @classmethod
    def load(cls, path: Path) -> 'PoseTable':
        m = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
        stamps = np.round(m[:, 0]).astype(np.int64)      # microseconds; exact in float64
        T = np.tile(np.eye(4), (len(m), 1, 1))
        T[:, :3, :3] = ypr_to_rot(m[:, 9], m[:, 8], m[:, 7])
        T[:, :3, 3] = m[:, 1:4]
        return cls(stamps, T, m[:, 4:7].copy(), m[:, [12, 11, 10]].copy())

    def body_rate(self, i: int) -> np.ndarray:
        """[v_x, v_y, v_z, w_x, w_y, w_z] in the sensor frame, as ``pyboreas`` computes it."""
        v = self.T[i, :3, :3].T @ self.vel_enu[i]
        return np.concatenate([v, self.angvel[i]])

    @property
    def speed(self) -> np.ndarray:
        return np.linalg.norm(self.vel_enu, axis=1)


def deskew(xyz: np.ndarray, t: np.ndarray, body_rate: np.ndarray, tref: float) -> np.ndarray:
    """Move every point to the sensor frame at time ``tref`` (seconds, same clock as ``t``).

    Exact constant-velocity version of ``pyboreas`` ``PointCloud.remove_motion``:
    ``p_ref = exp((t_i - tref) * xi) p_i`` with ``xi = [rho, phi]`` the body rate.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    dt = (np.asarray(t, dtype=np.float64) - tref)[:, None]
    v, w = np.asarray(body_rate[:3], float), np.asarray(body_rate[3:], float)
    wn = float(np.linalg.norm(w))
    if wn < 1e-12:
        return xyz + dt * v
    a = w / wn
    th = dt * wn                                   # (N, 1)
    c, s = np.cos(th), np.sin(th)
    axp = np.cross(a, xyz)
    rot = xyz * c + axp * s + np.outer(xyz @ a, a) * (1 - c)
    small = np.abs(th) < 1e-6
    f1 = np.where(small, th / 2, (1 - c) / np.where(small, 1, th))
    f2 = np.where(small, th**2 / 6, (th - s) / np.where(small, 1, th))
    axv = np.cross(a, v)
    trans = dt * (v + f1 * axv + f2 * np.cross(a, axv))
    return rot + trans


@dataclass(frozen=True)
class FrameRecord:
    """A frame plus everything the evaluator may know about it."""

    frame: Frame
    sequence: str
    lidar_stamp: int
    camera_stamp: int
    T_map_lidar: np.ndarray       # ground truth, never passed to a method's localize


class Sequence:
    """Read access to one sequence under ``BOREAS_ROOT``."""

    def __init__(self, name: str, root: Path | None = None, *, require_complete: bool | None = None):
        self.name = name
        self.root = root or boreas_root()
        self.path = self.root / name
        if not (self.path / 'applanix' / 'lidar_poses.csv').exists():
            raise FileNotFoundError(f'{self.path}: no applanix/lidar_poses.csv')
        if require_complete is None:
            require_complete = not allow_incomplete()
        self.complete = (self.path / '.complete').exists()
        if require_complete and not self.complete:
            raise RuntimeError(f'{name}: download not complete (set BOREAS_ALLOW_INCOMPLETE=1 for development)')

    # ---- metadata -------------------------------------------------------------------
    @functools.cached_property
    def lidar(self) -> PoseTable:
        return PoseTable.load(self.path / 'applanix' / 'lidar_poses.csv')

    @functools.cached_property
    def camera(self) -> PoseTable:
        return PoseTable.load(self.path / 'applanix' / 'camera_poses.csv')

    @functools.cached_property
    def P(self) -> np.ndarray:
        return np.loadtxt(self.path / 'calib' / 'P_camera.txt')

    @property
    def K(self) -> np.ndarray:
        return self.P[:3, :3].copy()

    @functools.cached_property
    def T_cam_lidar_file(self) -> np.ndarray:
        return np.loadtxt(self.path / 'calib' / 'T_camera_lidar.txt')

    @functools.cached_property
    def T_cam_lidar_poses(self) -> np.ndarray:
        """``T_camera_lidar`` implied by the two Applanix pose files: the camera pose interpolated to LiDAR row
        times (rows with a camera row on each side within 0.2 s), rotation = chordal mean, translation = median."""
        from scipy.spatial.transform import Rotation
        cs, ls = self.camera.stamps, self.lidar.stamps
        idx = np.where((ls > cs[0]) & (ls < cs[-1]))[0]
        k = np.searchsorted(cs, ls[idx])
        idx, k = idx[cs[k] - cs[k - 1] < 200_000], k[cs[k] - cs[k - 1] < 200_000]
        idx, k = idx[::max(1, len(idx) // 5000)], k[::max(1, len(idx) // 5000)]
        a = (ls[idx] - cs[k - 1]) / (cs[k] - cs[k - 1])
        Ta, Tb = self.camera.T[k - 1], self.camera.T[k]
        Ra, Rb = Rotation.from_matrix(Ta[:, :3, :3]), Rotation.from_matrix(Tb[:, :3, :3])
        Rc = Ra * Rotation.from_rotvec(a[:, None] * (Ra.inv() * Rb).as_rotvec())
        tc = (1 - a)[:, None] * Ta[:, :3, 3] + a[:, None] * Tb[:, :3, 3]
        Tl = self.lidar.T[idx]
        X = np.eye(4)
        X[:3, :3] = (Rc.inv() * Rotation.from_matrix(Tl[:, :3, :3])).mean().as_matrix()
        X[:3, 3] = np.median(Rc.inv().apply(Tl[:, :3, 3] - tc), axis=0)
        return X

    @functools.cached_property
    def calib_disagreement_deg(self) -> float:
        """Rotation angle between ``calib/T_camera_lidar.txt`` and the extrinsic implied by the pose files."""
        D = self.T_cam_lidar_file[:3, :3].T @ self.T_cam_lidar_poses[:3, :3]
        return float(np.degrees(np.arccos(np.clip((np.trace(D) - 1) / 2, -1, 1))))

    @functools.cached_property
    def T_cam_lidar(self) -> np.ndarray:
        """The calibration file, unless it disagrees with the pose files by more than CALIB_CHECK_DEG: then the
        extrinsic implied by the pose files. Original Boreas: 0.04 deg, file kept. Boreas Road Trip 2025: the file
        is off by about 0.93 deg in pitch (scan pairs of one drive registered by ICP need a 0.92 deg correction of
        the camera-based truth and none of ``lidar_poses.csv``; docs/boreas_log.md, 2026-11-16)."""
        if self.calib_disagreement_deg > CALIB_CHECK_DEG:
            return self.T_cam_lidar_poses
        return self.T_cam_lidar_file

    @functools.cached_property
    def pairing(self) -> np.ndarray:
        """Index into ``camera`` for every LiDAR row, or -1 if no image within 60 ms."""
        cs, ls = self.camera.stamps, self.lidar.stamps
        if len(cs) == 0:
            return np.full(len(ls), -1)
        j = np.clip(np.searchsorted(cs, ls), 1, max(len(cs) - 1, 1))
        j = np.where(np.abs(cs[j - 1] - ls) <= np.abs(cs[np.minimum(j, len(cs) - 1)] - ls), j - 1, j)
        j = np.minimum(j, len(cs) - 1)
        return np.where(np.abs(cs[j] - ls) <= MAX_PAIR_GAP_US, j, -1)

    def lidar_index(self, stamp: int) -> int:
        i = int(np.searchsorted(self.lidar.stamps, stamp))
        if i >= len(self.lidar.stamps) or self.lidar.stamps[i] != stamp:
            raise KeyError(f'{self.name}: no LiDAR scan at {stamp}')
        return i

    def scan_path(self, stamp: int) -> Path:
        return self.path / 'lidar' / f'{int(stamp)}.bin'

    def image_path(self, stamp: int) -> Path:
        return self.path / 'camera' / f'{int(stamp)}.png'

    def has_frame(self, lidar_stamp: int, image: bool = True) -> bool:
        """Scan (and, if ``image``, the paired image) on disk. The pairing is needed either way: the
        ground-truth pose is the camera pose at the paired image time."""
        i = self.lidar_index(lidar_stamp)
        j = self.pairing[i]
        return j >= 0 and self.scan_path(lidar_stamp).exists() and (
            not image or self.image_path(self.camera.stamps[j]).exists())

    def gt_T_map_lidar(self, lidar_stamp: int) -> np.ndarray:
        """Ground-truth pose of the frame (query frame at the paired image time)."""
        j = self.pairing[self.lidar_index(lidar_stamp)]
        if j < 0:
            raise KeyError(f'{self.name}: scan {lidar_stamp} has no paired image')
        return self.camera.T[j] @ self.T_cam_lidar

    # ---- data -----------------------------------------------------------------------
    def load_scan_raw(self, lidar_stamp: int) -> np.ndarray:
        return np.fromfile(self.scan_path(lidar_stamp), dtype=np.float32).reshape(-1, 6)

    def load_image(self, camera_stamp: int) -> np.ndarray:
        import cv2
        img = cv2.imread(str(self.image_path(camera_stamp)), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(self.image_path(camera_stamp))
        return np.ascontiguousarray(img[:, :, ::-1])

    def deskewed_scan(self, lidar_stamp: int, raw: np.ndarray | None = None) -> np.ndarray:
        """(N, 6) scan with xyz moved to the frame's reference time."""
        i = self.lidar_index(lidar_stamp)
        j = self.pairing[i]
        if j < 0:
            raise KeyError(f'{self.name}: scan {lidar_stamp} has no paired image')
        raw = self.load_scan_raw(lidar_stamp) if raw is None else raw
        tref = (self.camera.stamps[j] - lidar_stamp) * 1e-6
        out = raw.copy()
        out[:, :3] = deskew(raw[:, :3], raw[:, 5], self.lidar.body_rate(i), tref)
        return out

    def record(self, lidar_stamp: int, *, with_image: bool = True) -> FrameRecord:
        i = self.lidar_index(lidar_stamp)
        j = int(self.pairing[i])
        if j < 0:
            raise KeyError(f'{self.name}: scan {lidar_stamp} has no paired image')
        scan = self.deskewed_scan(lidar_stamp)
        cam_stamp = int(self.camera.stamps[j])
        image = self.load_image(cam_stamp) if with_image else np.zeros((0, 0, 3), np.uint8)
        frame = Frame(uid=frame_uid(self.name, lidar_stamp),
                      points=np.ascontiguousarray(scan[:, :3], dtype=np.float32),
                      intensity=np.ascontiguousarray(scan[:, 3], dtype=np.float32),
                      ring=scan[:, 4].astype(np.uint8),
                      image=image, K=self.K, T_cam_lidar=self.T_cam_lidar.copy())
        return FrameRecord(frame, self.name, int(lidar_stamp), cam_stamp, self.gt_T_map_lidar(lidar_stamp))
