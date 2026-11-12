"""Extract one time instant per second from a Hilti-Trimble 2026 ROS 2 bag, without ROS.

Runs in the separate environment ``data/work/envs/hilti`` (packages ``rosbags``, ``numpy``):

    data/work/envs/hilti/bin/python -I scripts/floorplan/extract_frames.py floor_1/2025-05-05/run_1

Writes to ``data/work/demos/floorplan/frames/<seq>/``:
- ``<k>_cam0.jpg``, ``<k>_cam1.jpg``: the compressed images as stored in the bag (JPEG), k = query index;
- ``index.npz``: ``t`` (K,) query time (cam0 stamp, s, with the 1e4 s shift), ``t1`` (K,) cam1 stamp;
- ``imu.npz``: the full IMU stream, ``t`` (M,), ``acc`` (M, 3), ``gyr`` (M, 3) in the IMU frame.
Query times: the cam0 frame nearest to each whole second inside the ground-truth time range.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/datasets/hilti_trimble'
OUT = ROOT / 'data/work/demos/floorplan/frames'


def stamp(m) -> float:
    return m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec


def main(rel: str, step: float = 1.0):
    seq = rel.strip('/').replace('/', '_')
    gt = np.loadtxt(DATA / 'groundtruth' / f'{seq}.txt')
    t0, t1 = gt[0, 0], gt[-1, 0]
    out = OUT / seq
    out.mkdir(parents=True, exist_ok=True)
    bag = DATA / 'data' / rel / 'rosbag'
    with AnyReader([bag]) as r:
        cons = {c.topic: c for c in r.connections}
        # IMU
        ts, acc, gyr = [], [], []
        for c, _, raw in r.messages(connections=[cons['/imu/data_raw']]):
            m = r.deserialize(raw, c.msgtype)
            ts.append(stamp(m))
            a, g = m.linear_acceleration, m.angular_velocity
            acc.append((a.x, a.y, a.z))
            gyr.append((g.x, g.y, g.z))
        np.savez(out / 'imu.npz', t=np.array(ts), acc=np.array(acc), gyr=np.array(gyr))
        # image stamps first, then the chosen frames
        st = {}
        for topic in ('/cam0/image_raw/compressed', '/cam1/image_raw/compressed'):
            st[topic] = []
            for c, t, raw in r.messages(connections=[cons[topic]]):
                st[topic].append(t * 1e-9)
        s0 = np.array(st['/cam0/image_raw/compressed'])
        s1 = np.array(st['/cam1/image_raw/compressed'])
        want = np.arange(np.ceil(t0) + 1.0, t1 - 0.5, step)
        k0 = np.unique(np.abs(s0[None, :] - want[:, None]).argmin(1))
        k1 = np.abs(s1[None, :] - s0[k0][:, None]).argmin(1)
        pick = {'/cam0/image_raw/compressed': dict(zip(k0.tolist(), range(len(k0)))),
                '/cam1/image_raw/compressed': dict(zip(k1.tolist(), range(len(k1))))}
        tq = np.zeros(len(k0))
        tq1 = np.zeros(len(k0))
        for topic, cam in (('/cam0/image_raw/compressed', 'cam0'), ('/cam1/image_raw/compressed', 'cam1')):
            for i, (c, t, raw) in enumerate(r.messages(connections=[cons[topic]])):
                if i not in pick[topic]:
                    continue
                q = pick[topic][i]
                m = r.deserialize(raw, c.msgtype)
                (out / f'{q:04d}_{cam}.jpg').write_bytes(bytes(m.data))
                (tq if cam == 'cam0' else tq1)[q] = stamp(m)
        np.savez(out / 'index.npz', t=tq, t1=tq1)
    print(seq, len(k0), 'instants', f'{tq[0]:.3f}..{tq[-1]:.3f}', 'max |t1-t0| =', np.abs(tq1 - tq).max())


if __name__ == '__main__':
    main(sys.argv[1])
