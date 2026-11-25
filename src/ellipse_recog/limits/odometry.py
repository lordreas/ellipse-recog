"""Planar wheel odometry of a Boreas drive (agent "lseq", docs/lidar_seq.md M2): the motion a road vehicle has.

Distance from the wheel pulse counter (`applanix/dmi.csv`, a 24-bit counter at 200 Hz), heading from the integrated
yaw rate of the gyro (`imu_raw.csv` where the drive ships it, else `imu.csv`). No pose of the Applanix solution (the
truth) is read. The pulse wheel is not steered, so its contact point moves along the vehicle's forward axis; the
sensor pose follows from the mounting (lever arm and yaw of the sensor against the forward axis, from `calib/`).

Frames: a local planar frame per drive (origin and heading 0 at the first sample); ``psi`` = angle of the forward axis,
counter-clockwise; a sensor pose is (x, y, yaw) in this frame. Relative motions between two sensor poses of one drive
(`limits/scanpair.motion`) do not depend on the choice of the local frame.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

COUNTER_BITS = 24


def unwrap_counter(c, bits: int = COUNTER_BITS) -> np.ndarray:
    """Cumulative count of a wrapping counter (starts at 0)."""
    d = np.diff(np.asarray(c, np.int64))
    d[d < -(1 << (bits - 1))] += 1 << bits
    return np.r_[0, np.cumsum(d)]


def integrate(t, rate) -> np.ndarray:
    """Trapezoid integral of a rate over time (starts at 0)."""
    t = np.asarray(t, np.float64)
    rate = np.asarray(rate, np.float64)
    return np.r_[0.0, np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(t))]


def dead_reckon(t_dmi, pulses, pulses_per_m: float, t_gyro, yaw_rate) -> tuple[np.ndarray, ...]:
    """Path of the pulse wheel: (t, x, y, psi) at the pulse counter's samples; ``yaw_rate`` in rad/s about the up axis
    (counter-clockwise positive)."""
    t = np.asarray(t_dmi, np.float64)
    s = unwrap_counter(pulses) / float(pulses_per_m)
    psi = np.interp(t, np.asarray(t_gyro, np.float64), integrate(t_gyro, yaw_rate))
    ds = np.diff(s)
    pm = 0.5 * (psi[1:] + psi[:-1])
    x = np.r_[0.0, np.cumsum(ds * np.cos(pm))]
    y = np.r_[0.0, np.cumsum(ds * np.sin(pm))]
    return t, x, y, psi


def sensor_poses(t_query, t, x, y, psi, lever_fl=(0.0, 0.0), yaw_offset: float = 0.0) -> np.ndarray:
    """Planar sensor poses (n, 3) at the query times: the wheel path interpolated, plus the lever arm of the sensor
    against the wheel in (forward, left) metres and the yaw of the sensor's x axis against the forward axis."""
    tq = np.asarray(t_query, np.float64)
    xq, yq, pq = np.interp(tq, t, x), np.interp(tq, t, y), np.interp(tq, t, psi)
    c, s = np.cos(pq), np.sin(pq)
    lf, ll = float(lever_fl[0]), float(lever_fl[1])
    return np.c_[xq + c * lf - s * ll, yq + s * lf + c * ll, pq + yaw_offset]


def _read_T(p: Path) -> np.ndarray:
    return np.loadtxt(p).reshape(4, 4)


def mounting(calib_dir: Path, wheel_calib_dir: Path | None = None) -> tuple[tuple[float, float], float]:
    """Lever arm (forward, left) of the lidar against the pulse wheel and the lidar's yaw against the wheel's forward
    axis, from `T_applanix_lidar.txt` and `T_applanix_wheel.txt` (both frames: x right, y forward, z up; the wheel
    rolls along its own y axis, which the file turns by 1.7 deg against the Applanix y axis). A drive without the
    wheel file takes it from ``wheel_calib_dir``."""
    Tl = _read_T(calib_dir / 'T_applanix_lidar.txt')
    wf = calib_dir / 'T_applanix_wheel.txt'
    if not wf.exists() and wheel_calib_dir is not None:
        wf = wheel_calib_dir / 'T_applanix_wheel.txt'
    Tw = _read_T(wf)
    fwd, left = Tw[:2, 1], -Tw[:2, 0]                   # the wheel's forward and left axes in the Applanix plane
    rel = Tl[:2, 3] - Tw[:2, 3]                         # lidar minus wheel, Applanix plane
    lever = (float(rel @ fwd), float(rel @ left))
    alpha = math.atan2(Tl[1, 0], Tl[0, 0])              # lidar x axis in the Applanix frame
    return lever, alpha - math.atan2(fwd[1], fwd[0])


def read_drive(seq_dir: Path) -> dict:
    """Pulse counter and yaw rate (up axis, counter-clockwise) of one drive; raw gyro if shipped."""
    ap = seq_dir / 'applanix'
    dm = pd.read_csv(ap / 'dmi.csv')
    if (ap / 'imu_raw.csv').exists():                   # raw IMU frame: z axis down
        im = pd.read_csv(ap / 'imu_raw.csv', usecols=['GPSTime', 'angvel_z'])
        rate, src = -im['angvel_z'].to_numpy(np.float64), 'imu_raw.csv'
    else:                                               # vehicle frame: z axis up
        im = pd.read_csv(ap / 'imu.csv', usecols=['GPSTime', 'angvel_z'])
        rate, src = im['angvel_z'].to_numpy(np.float64), 'imu.csv'
    return dict(t_dmi=dm['GPSTime'].to_numpy(np.float64), pulses=dm['pulse_count'].to_numpy(np.int64),
                t_gyro=im['GPSTime'].to_numpy(np.float64), yaw_rate=rate, gyro=src)
