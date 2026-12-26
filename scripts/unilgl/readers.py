"""Scans with intensity for UniLGL (docs/baseline_unilgl.md section 2): the points of ``data.py`` (``D.scan``: the same
files, the same point selection, the same frame) with the intensity column the readers of the stored baselines drop.

- KITTI: ``velodyne/<i>.bin`` float32 x, y, z, reflectance (0-0.99); every point (``kitti.scan``).
- MulRan: ``Ouster/<stamp>.bin`` float32 x, y, z, intensity (OS1-64 raw units, up to a few thousand); points within
  1 m removed (``Mulran.scan``).
- NCLT: ``velodyne_sync/<utime>.bin`` uint16 x, y, z, uint8 intensity, uint8 laser; invalid and near points removed,
  levelled with the IMU roll and pitch, z up (``Nclt.raw`` / ``Nclt.scan``).

``check`` compares the x, y, z of every reader with ``D.scan`` (bit for bit).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'lidar_benchmarks'))
sys.path.insert(0, str(HERE.parent / 'kitti_baselines'))
import data as Dm  # noqa: E402


def scan4(D, seq: str, i: int) -> np.ndarray:
    """(N, 4) float32: x, y, z as ``D.scan(seq, i)`` and the raw intensity of the sensor."""
    i = int(i)
    if D.name == 'kitti':
        import kitti as K
        return np.fromfile(K.ROOT / 'sequences' / seq / 'velodyne' / f'{i:06d}.bin', np.float32).reshape(-1, 4)
    if D.name == 'mulran':
        p = np.fromfile(D.ROOT / seq / 'Ouster' / f'{int(D.frames(seq)["stamp"][i])}.bin', np.float32).reshape(-1, 4)
        return np.ascontiguousarray(p[np.linalg.norm(p[:, :3], axis=1) > 1.0])
    if D.name == 'nclt':
        a = np.fromfile(D.ROOT / seq / 'velodyne_sync' / f'{int(D.frames(seq)["utime"][i])}.bin', D.DT)
        r = np.stack([a['x'], a['y'], a['z']], 1)
        p = r.astype(np.float64) * 0.005 - 100.0
        keep = ~(r == 0).all(1) & (np.linalg.norm(p, axis=1) > 1.0)
        xyz = (p[keep] @ (D.F @ D.frames(seq)['R_l_b'][i]).T).astype(np.float32)
        return np.ascontiguousarray(np.column_stack([xyz, a['i'][keep].astype(np.float32)]))
    if D.name == 'helipr':                       # Helipr.scan4: x, y, z as Helipr.scan, the intensity column
        return D.scan4(seq, i)
    raise ValueError(D.name)


def check(n: int = 3) -> dict:
    """x, y, z of scan4 against D.scan on n scans of a development sequence per data set."""
    out = {}
    for name, seq in (('kitti', '13'), ('mulran', 'Riverside03'), ('nclt', '2012-05-26')):
        D = Dm.dataset(name)
        same = 0
        for i in np.linspace(0, D.n(seq) - 1, n).astype(int):
            a, b = scan4(D, seq, i), D.scan(seq, i)
            same += int(a.shape[0] == b.shape[0] and np.array_equal(a[:, :3], b))
        out[name] = f'{same} of {n}'
    return out


if __name__ == '__main__':
    print(check())
