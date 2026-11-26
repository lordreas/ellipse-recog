"""MCD (Multi-Campus Dataset, Nguyen et al. CVPR 2024) data layer for the Commerge comparison (task C3).

Only what the comparison needs: the Livox Mid-70 scans of the all-terrain vehicle (ntu_* sequences; bag topic
/livox/lidar, livox_ros_driver/CustomMsg, about 9,984 points per 0.1 s sweep, header stamp = start of the sweep, point
time = offset from it), the discrete ground truth pose_inW.csv (body = VN100 IMU in the world frame of the prior map,
0.1 s steps) and the extrinsic body <- Livox from the vehicle's calibration file.

Frames:
- body B: the VN100 frame of MCD (z points down: the ground-truth quaternions turn it by about 180 deg about a
  horizontal axis);
- query frame Q = B turned by 180 deg about its x axis (x forward, z up). A constant, no measured value. Both methods
  get the scan in Q; the truth of a keyframe is T_W_Q = T_W_B(t_ref) Rx(pi).
- t_ref = header stamp + 0.05 s (middle of the sweep). Each point is moved to t_ref with the ground-truth motion inside
  the sweep (de-skew by relative motion over 0.1 s; the Boreas data layer does the same with the body rate).

The bags are read with `rosbags` (bz2 chunks); the CustomMsg body is parsed with NumPy (19 bytes per point).
"""
from __future__ import annotations

import functools
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

MCD = Path(os.environ.get('MCD_ROOT', '/media/leonard/T9/ellipse-recog/datasets/mcd'))   # bags: external drive (exFAT)
RX_PI = np.diag([1.0, -1.0, -1.0, 1.0])     # B -> Q (turn by 180 deg about x)
PT = np.dtype([('t', '<u4'), ('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('refl', 'u1'), ('tag', 'u1'),
               ('line', 'u1')])            # livox_ros_driver/CustomPoint, packed (19 bytes)


def parse_custom_msg(raw: bytes) -> tuple[float, np.ndarray]:
    """(header stamp in s, structured points) of one serialized livox_ros_driver/CustomMsg (ROS1)."""
    o = 4                                                    # header.seq
    sec, nsec = np.frombuffer(raw, '<u4', 2, o)
    o += 8
    n = int(np.frombuffer(raw, '<u4', 1, o)[0])              # header.frame_id
    o += 4 + n
    o += 8                                                   # timebase (uint64)
    o += 4                                                   # point_num
    o += 1 + 3                                               # lidar_id, rsvd[3]
    m = int(np.frombuffer(raw, '<u4', 1, o)[0])
    o += 4
    pts = np.frombuffer(raw, PT, m, o)
    return float(sec) + float(nsec) * 1e-9, pts


def read_livox(bag: Path, topic: str = '/livox/lidar'):
    """Yield (header stamp s, points (N, 3) float32 in the Livox frame, point time offsets s) for every sweep."""
    from rosbags.rosbag1 import Reader
    with Reader(bag) as reader:
        conns = [c for c in reader.connections if c.topic == topic]
        for conn, _t, raw in reader.messages(connections=conns):
            t, p = parse_custom_msg(raw)
            xyz = np.stack([p['x'], p['y'], p['z']], 1).astype(np.float32)
            keep = np.isfinite(xyz).all(1) & (np.abs(xyz).sum(1) > 0)
            yield t, xyz[keep], p['t'][keep].astype(np.float64) * 1e-9


@dataclass
class GroundTruth:
    t: np.ndarray            # (N,) s
    T: np.ndarray            # (N, 4, 4) T_W_B

    @classmethod
    def load(cls, path: Path) -> 'GroundTruth':
        rows = []
        for line in Path(path).read_text().splitlines():
            f = re.split(r'[,\s]+', line.strip())
            try:
                rows.append([float(v) for v in f[:9]])
            except ValueError:
                continue                                     # header line
        a = np.array(rows)
        T = np.tile(np.eye(4), (len(a), 1, 1))
        T[:, :3, :3] = Rotation.from_quat(a[:, 5:9]).as_matrix()
        T[:, :3, 3] = a[:, 2:5]
        return cls(a[:, 1], T)

    @functools.cached_property
    def _slerp(self):
        return Slerp(self.t, Rotation.from_matrix(self.T[:, :3, :3]))

    def at(self, t) -> np.ndarray:
        """T_W_B at times t (s), linear in position, slerp in rotation; (k, 4, 4)."""
        t = np.clip(np.atleast_1d(np.asarray(t, np.float64)), self.t[0], self.t[-1])
        out = np.tile(np.eye(4), (len(t), 1, 1))
        out[:, :3, :3] = self._slerp(t).as_matrix()
        for k in range(3):
            out[:, k, 3] = np.interp(t, self.t, self.T[:, k, 3])
        return out

    def covers(self, t0: float, t1: float) -> bool:
        return self.t[0] <= t0 and t1 <= self.t[-1]


def deskew_to_query(xyz: np.ndarray, dt: np.ndarray, t0: float, gt: GroundTruth, T_B_L: np.ndarray,
                    steps: int = 21) -> tuple[np.ndarray, np.ndarray]:
    """Points of one sweep in the query frame Q at t_ref = t0 + 0.05 s, and T_W_Q(t_ref). Point i is moved with the
    ground-truth motion between its time t0 + dt_i and t_ref (poses at `steps` times across the sweep)."""
    t_ref = t0 + 0.05
    ts = t0 + np.linspace(0.0, 0.1, steps)
    Ts = gt.at(ts)                                            # T_W_B at the sub-times
    T_ref = gt.at(t_ref)[0]
    T_Q_W = np.linalg.inv(T_ref @ RX_PI)
    k = np.clip(np.rint(dt / 0.1 * (steps - 1)).astype(int), 0, steps - 1)
    p_b = xyz.astype(np.float64) @ T_B_L[:3, :3].T + T_B_L[:3, 3]
    out = np.empty_like(p_b)
    for j in np.unique(k):
        m = k == j
        M = T_Q_W @ Ts[j]
        out[m] = p_b[m] @ M[:3, :3].T + M[:3, 3]
    return out.astype(np.float32), T_ref @ RX_PI


def keyframes_by_distance(pos: np.ndarray, step: float) -> np.ndarray:
    """Indices of a trajectory such that consecutive keyframes are at least `step` m apart (first one kept)."""
    keep = [0]
    last = pos[0]
    for i in range(1, len(pos)):
        if np.linalg.norm(pos[i] - last) >= step:
            keep.append(i)
            last = pos[i]
    return np.array(keep)


def load_extrinsic(calib: Path, sensor_key: str = 'mid70') -> np.ndarray:
    """T_B_S of a sensor from the vehicle's calibration YAML (key containing `sensor_key`, a 4x4 matrix under
    `T` or `T_B_S` or as `data`)."""
    import yaml
    d = yaml.safe_load(Path(calib).read_text())

    def find(node, path=()):
        if isinstance(node, dict):
            for k, v in node.items():
                yield from find(v, path + (str(k),))
        else:
            yield path, node
    cands = [(p, v) for p, v in find(d) if any(sensor_key in s.lower() for s in p)]
    for p, v in cands:
        a = np.asarray(v, dtype=float) if isinstance(v, list) else None
        if a is not None and a.size == 16:
            return a.reshape(4, 4)
    raise KeyError(f'{calib}: no 4x4 extrinsic for {sensor_key}: {[p for p, _ in cands][:10]}')
