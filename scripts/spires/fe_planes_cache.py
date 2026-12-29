"""Front-end study, agent planes: cache of the 1 s submaps of the tuning queries as 0.1 m voxel centroids (scan
frame, float32) with the IMU levelling rotation (comparison only). No ground truth.

  fe_planes_cache.py <worker> <n_workers>
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'src'))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'scripts' / 'study'))
import tls_bench as B  # noqa: E402
import fe_repeat as FR  # noqa: E402
from ellipse_recog.landmarks.lidar_corners import voxel_downsample  # noqa: E402

OUT = Path('/media/leonard/T9/ellipse-recog/spires_frontend/planes/vox')
VOXEL = 0.1


def main():
    w, nw = int(sys.argv[1]), int(sys.argv[2])
    Q = FR.tuning_queries()
    it = B.items().drop_duplicates('uid').set_index('uid')
    for i, r in enumerate(Q.itertuples()):
        if i % nw != w:
            continue
        f = OUT / f'{r.uid}.npz'
        if f.exists():
            continue
        row = dict(it.loc[r.uid])
        row['uid'] = r.uid
        p, R = B.load_cloud(row, 'sub')
        d = np.linalg.norm(p, axis=1)
        p = p[(d > 0.5) & (d < 60)]
        v = voxel_downsample(p, VOXEL).astype(np.float32)
        np.savez(f, v=v, R=R)
        if i % 100 == w:
            print(i, len(v), flush=True)


if __name__ == '__main__':
    main()
