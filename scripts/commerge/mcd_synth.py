"""Smoke test of the MCD path (env MCD_ROOT = a scratch folder; then mcd_prep / mcd_run with --seq synth_a, synth_b): a synthetic bz2 ROS1 bag with livox CustomMsg sweeps, a pose_inW.csv and a calib YAML,
for two sessions driving the same synthetic street (poles and walls). Writes under $MCD_ROOT."""
import os
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

root = Path(os.environ['MCD_ROOT'])
sys.path.insert(0, 'scripts/commerge')
import mcd_lib as M  # noqa: E402

rng = np.random.default_rng(0)
# world: ground, poles every 7-13 m on both sides of a straight road along x, a wall
poles = np.c_[np.cumsum(rng.uniform(7, 13, 40)), np.where(rng.random(40) < 0.5, -6.0, 6.0) + rng.normal(0, 1, 40)]
world = []
for x, y in poles:
    z = np.linspace(0, rng.uniform(2, 5), 40)
    a = rng.uniform(0, 2 * np.pi, 40)
    world.append(np.c_[x + 0.15 * np.cos(a), y + 0.15 * np.sin(a), z])
gx, gy = np.meshgrid(np.arange(-5, 420, 0.5), np.arange(-10, 10, 0.5))
world.append(np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)])
world.append(np.c_[np.arange(0, 420, 0.2), np.full(2100, 12.0), np.full(2100, 1.5)])
W = np.concatenate(world)

T_B_L = np.eye(4)
T_B_L[:3, :3] = Rotation.from_euler('x', 180, degrees=True).as_matrix()   # Livox frame = Q (body is z down)
T_B_L[:3, 3] = [0.3, 0.0, -0.5]
(root / 'calib').mkdir(parents=True, exist_ok=True)
(root / 'calib' / 'calib_atv.yaml').write_text('body:\n  livox_mid70:\n    T: ' + str(T_B_L.ravel().tolist()) + '\n')

MSGDEF = '''Header header
uint64 timebase
uint32 point_num
uint8 lidar_id
uint8[3] rsvd
CustomPoint[] points
================================================================================
MSG: std_msgs/Header
uint32 seq
time stamp
string frame_id
================================================================================
MSG: livox_ros_driver/CustomPoint
uint32 offset_time
float32 x
float32 y
float32 z
uint8 reflectivity
uint8 tag
uint8 line
'''


def session(name, t0, y0, n=600, speed=3.0):
    from rosbags.rosbag1 import Writer
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    ts = t0 + np.arange(n) * 0.1
    rows = []
    bag = d / f'{name}_mid70.bag'
    if bag.exists():
        bag.unlink()
    w = Writer(bag)
    w.set_compression(Writer.CompressionFormat.BZ2)
    w.open()
    c = w.add_connection('/livox/lidar', 'livox_ros_driver/msg/CustomMsg', msgdef=MSGDEF, md5sum='e4d6829bdfe657cb6c21a746c86b21a6')
    for i, t in enumerate(ts):
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler('x', 180, degrees=True).as_matrix()      # body z down, x forward
        T[:3, 3] = [5 + speed * (t - t0), y0, 0.8]
        q = Rotation.from_matrix(T[:3, :3]).as_quat()
        rows.append(f'{i} {t:.6f} {T[0, 3]} {T[1, 3]} {T[2, 3]} {q[0]} {q[1]} {q[2]} {q[3]}')
        # sweep: points of the world within 60 m in front (+-35 deg), in the Livox frame, 9,984 at most
        T_W_L = T @ T_B_L
        p = (W - T_W_L[:3, 3]) @ T_W_L[:3, :3]
        r = np.linalg.norm(p, axis=1)
        ang = np.degrees(np.arccos(np.clip(p[:, 0] / np.maximum(r, 1e-9), -1, 1)))
        p = p[(r < 60) & (r > 1) & (ang < 35)]
        p = p[rng.choice(len(p), min(len(p), 9984), replace=False)]
        pts = np.zeros(len(p), M.PT)
        pts['t'] = np.sort(rng.integers(0, 100_000_000, len(p)))
        pts['x'], pts['y'], pts['z'] = p[:, 0], p[:, 1], p[:, 2]
        sec, nsec = int(t), int(round((t - int(t)) * 1e9))
        fid = b'livox_frame'
        raw = (struct.pack('<III', i, sec, nsec) + struct.pack('<I', len(fid)) + fid + struct.pack('<QI', 0, len(p))
               + bytes([0, 0, 0, 0]) + struct.pack('<I', len(p)) + pts.tobytes())
        w.write(c, int(t * 1e9), raw)
    w.close()
    (d / 'pose_inW.csv').write_text('num t x y z qx qy qz qw\n' + '\n'.join(rows) + '\n')


session('synth_a', 1644823132.0, 0.0)
session('synth_b', 1644900000.0, 1.0)
print('written', root)
