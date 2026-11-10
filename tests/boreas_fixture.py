"""Tiny generated dataset in the Boreas folder layout (plan section 4: tests use a fixture).

A 120 m street with poles, boxes and two walls. The map sequence drives out
along y = -2 and, 70 s later, back along y = +2; the same-season sequence
repeats this 0.5 m to the side; the off-route sequence drives 1 km away.
Scans are 5 Hz, images 10 Hz and tiny; the per-point time column is zero.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ellipse_recog.boreas.paths import MAP_SEQUENCE, OFF_ROUTE, SAME_SEASON

HEADER = 'GPSTime,easting,northing,altitude,vel_east,vel_north,vel_up,roll,pitch,heading,angvel_z,angvel_y,angvel_x'
T_CAM_LIDAR = np.array([[0, -1, 0, 0], [0, 0, -1, -0.2], [1, 0, 0, -0.3], [0, 0, 0, 1.0]])
K = np.array([[40.0, 0, 32], [0, 40, 24], [0, 0, 1]])


def world(seed=0, length=120.0):
    rng = np.random.default_rng(seed)
    pts = []
    for _ in range(40):                      # poles
        c = np.array([rng.uniform(0, length), rng.choice([-1, 1]) * rng.uniform(6, 15)])
        h = rng.uniform(3, 8)
        a = rng.uniform(0, 2 * np.pi, 300)
        z = rng.uniform(0, h, 300)
        pts.append(np.c_[c[0] + 0.15 * np.cos(a), c[1] + 0.15 * np.sin(a), z])
    for _ in range(25):                      # boxes
        c = np.array([rng.uniform(0, length), rng.choice([-1, 1]) * rng.uniform(7, 18)])
        sx, sy, sz = rng.uniform(1, 4, 3)
        p = rng.uniform(-.5, .5, (900, 3)) * [sx, sy, sz]
        face = rng.integers(0, 3, 900)
        p[np.arange(900), face] = np.sign(p[np.arange(900), face]) * np.array([sx, sy, sz])[face] / 2
        pts.append(p + [c[0], c[1], sz / 2])
    for y in (-20.0, 20.0):                  # walls
        x = rng.uniform(-10, length + 10, 6000)
        pts.append(np.c_[x, np.full_like(x, y), rng.uniform(0, 6, 6000)])
    g = rng.uniform([-10, -20], [length + 10, 20], (8000, 2))   # ground
    pts.append(np.c_[g, np.zeros(len(g))])
    return np.concatenate(pts)


def heading_of(dx, dy):
    """Devkit convention: C_enu_sensor = roll @ pitch @ yaw(h); sensor x axis = (cos h, -sin h)."""
    return np.arctan2(-dy, dx)


def drive(segments, t0, rate_hz):
    """segments: list of (start_xy, end_xy, speed, pause_s_before). Returns stamps (µs), xy, heading, vel."""
    stamps, xy, hd, vel = [], [], [], []
    t = t0
    for (a, b, speed, pause) in segments:
        t += pause
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a
        n = int(np.linalg.norm(d) / speed * rate_hz)
        for k in range(n):
            stamps.append(int(round((t + k / rate_hz) * 1e6)))
            xy.append(a + d * k / n)
            hd.append(heading_of(*d))
            vel.append(d / np.linalg.norm(d) * speed)
        t += n / rate_hz
    return np.array(stamps, np.int64), np.array(xy), np.array(hd), np.array(vel)


def T_of(x, y, h):
    from pyboreas.utils.utils import get_transform
    return get_transform([0, x, y, 0.0, 0, 0, 0, 0, 0, h, 0, 0, 0])


def rows_for(stamps, xy, hd, vel, T_extra=None):
    from pyboreas.utils.utils import get_transform, rotToYawPitchRoll
    out = []
    for s, p, h, v in zip(stamps, xy, hd, vel):
        T = get_transform([0, p[0], p[1], 0.0, 0, 0, 0, 0, 0, h, 0, 0, 0])
        if T_extra is not None:
            T = T @ T_extra
        y, pi, r = rotToYawPitchRoll(T[:3, :3])
        out.append([s, T[0, 3], T[1, 3], T[2, 3], v[0], v[1], 0, r, pi, y, 0, 0, 0])
    return np.array(out, dtype=float)


def write_sequence(root: Path, name: str, offset_y: float, offset_x: float, pts_world: np.ndarray, seed: int):
    import cv2
    rng = np.random.default_rng(seed)
    base = root / name
    for d in ('applanix', 'calib', 'lidar', 'camera'):
        (base / d).mkdir(parents=True, exist_ok=True)
    segs = [((offset_x, -2 + offset_y), (offset_x + 120, -2 + offset_y), 10.0, 0.0),
            ((offset_x + 120, 2 + offset_y), (offset_x, 2 + offset_y), 10.0, 70.0)]
    t0 = 1606417000.0 + seed * 10000
    ls, lxy, lhd, lvel = drive(segs, t0, 5)
    cs, cxy, chd, cvel = drive(segs, t0 + 0.004, 10)
    lrows = rows_for(ls, lxy, lhd, lvel)
    crows = rows_for(cs, cxy, chd, cvel, np.linalg.inv(T_CAM_LIDAR))
    fmt = ['%d'] + ['%.12f'] * 12
    np.savetxt(base / 'applanix' / 'lidar_poses.csv', lrows, delimiter=',', header=HEADER, comments='', fmt=fmt)
    np.savetxt(base / 'applanix' / 'camera_poses.csv', crows, delimiter=',', header=HEADER, comments='', fmt=fmt)
    P = np.eye(4)
    P[:3, :3] = K
    np.savetxt(base / 'calib' / 'P_camera.txt', P)
    np.savetxt(base / 'calib' / 'T_camera_lidar.txt', T_CAM_LIDAR)
    files = []
    for s, p, h in zip(ls, lxy, lhd):
        T = T_of(p[0], p[1], h)
        local = (pts_world - T[:3, 3]) @ T[:3, :3]
        keep = np.linalg.norm(local[:, :2], axis=1) < 50
        local = local[keep] + rng.normal(0, 0.01, (keep.sum(), 3))
        elev = np.degrees(np.arctan2(local[:, 2], np.linalg.norm(local[:, :2], axis=1)))
        ring = np.clip((elev + 25) / 40 * 127, 0, 127)
        scan = np.c_[local, rng.uniform(0, 100, len(local)), ring, np.zeros(len(local))].astype(np.float32)
        scan.tofile(base / 'lidar' / f'{s}.bin')
        files.append(f'{name}/lidar/{s}.bin')
    for s in cs:
        cv2.imwrite(str(base / 'camera' / f'{s}.png'), rng.integers(0, 255, (48, 64, 3), dtype=np.uint8))
        files.append(f'{name}/camera/{s}.png')
    (base / '.complete').write_text(json.dumps({'files': len(files), 'fixture': True}))


def make(root: Path) -> Path:
    pts = world()
    write_sequence(root, MAP_SEQUENCE, 0.0, 0.0, pts, 1)
    write_sequence(root, SAME_SEASON, 0.5, 0.0, pts, 2)
    write_sequence(root, OFF_ROUTE, 0.0, 1000.0, world(seed=5), 3)
    return root
