"""Motion sources for submaps: pose of every scan (sweep middle, point time 0) and its body rate.

A motion source has ``label``, ``stamps`` (all LiDAR rows of the sequence) and ``window(iq, length)``, which
returns an object with ``pose(i)`` (4 x 4, any fixed frame; only relative poses are used), ``rate(i)`` (body
rate [v, w] in the sensor frame, for the de-skew) and ``travelled`` (metres along the drive for every row; NaN
where it has no estimate) for the scans of the submap of query scan ``iq``.
"""
from __future__ import annotations

import numpy as np

from ..boreas.sequence import Sequence, deskew


def rate_transform(rate: np.ndarray, dt: float) -> np.ndarray:
    """4 x 4 rigid transform E with ``E p = exp(dt * xi) p``: the de-skew of a point of time ``t`` to the
    reference time ``tref`` with ``dt = t - tref`` (``boreas.sequence.deskew``)."""
    basis = np.vstack([np.zeros(3), np.eye(3)])
    img = deskew(basis, np.full(4, float(dt)), np.asarray(rate, float), 0.0)
    E = np.eye(4)
    E[:3, :3] = (img[1:] - img[0]).T
    E[:3, 3] = img[0]
    return E


def travelled(T: np.ndarray) -> np.ndarray:
    """Cumulative horizontal path length of the positions of ``T`` (N, 4, 4)."""
    p = T[:, :2, 3]
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


class OracleMotion:
    """Relative motion from ``applanix/lidar_poses.csv``: an upper bound for any odometry ("oracle
    odometry"). Ground truth is used only for the motion inside a submap, never for the place."""

    label = 'oracle'

    def __init__(self, seq: Sequence):
        self.seq = seq
        self.stamps = seq.lidar.stamps
        self.travelled = travelled(seq.lidar.T)

    def window(self, iq: int, length: float) -> 'OracleMotion':
        return self

    def pose(self, i: int) -> np.ndarray:
        return self.seq.lidar.T[i]

    def rate(self, i: int) -> np.ndarray:
        return self.seq.lidar.body_rate(i)
