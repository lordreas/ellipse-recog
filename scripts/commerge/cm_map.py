"""Map of the Commerge front part: one SOLiD descriptor per map keyframe, the keyframe pose, and the size of the scan
that the registration needs (points after the 3 m cut, voxel 0.5 m, as KISS-Matcher samples it).

The keyframes are those of our maps (`configs/splits/<split>/map.csv`, one per 2 m of the map drive). The map
builder reads the keyframe poses (ground truth of the map drive), as for every method.

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/commerge/cm_map.py --split outbound
    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/commerge/cm_map.py --split freeway --procs 10
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import cm_lib as L  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
_ext = None
_seq = {}


def _work(row):
    global _ext
    from ellipse_recog.boreas.sequence import Sequence
    if _ext is None:
        _ext = L.solid_extractor('boreas')
    name, stamp = row
    if name not in _seq:
        _seq[name] = Sequence(name, L.BOREAS, require_complete=False)
    s = _seq[name]
    t = time.perf_counter()
    xyz = s.deskewed_scan(stamp)[:, :3]
    t_load = time.perf_counter() - t
    r, a, t_desc = L.describe(_ext, xyz)
    near = L.drop_near(xyz, L.REG['min_range'])
    n_reg = L.voxel_count(near, L.REG['voxel'])
    T = s.gt_T_map_lidar(stamp)   # map builder: keyframe pose of the map drive
    return r, a, T, len(xyz), n_reg, t_desc, t_load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True)
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    m = pd.read_csv(os.path.join(REPO, 'configs', 'splits', a.split, 'map.csv'))
    if a.limit:
        m = m.iloc[:a.limit]
    rows = list(zip(m.sequence, m.lidar_stamp.astype(np.int64)))
    out = L.WORK / 'maps' / f'{a.split}.npz'
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(a.procs) as p:
        res = []
        for k, r in enumerate(p.imap(_work, rows, chunksize=16)):
            res.append(r)
            if k % 2000 == 0:
                print(f'{k}/{len(rows)} {time.time() - t0:.0f} s', flush=True)
    R = np.stack([r[0] for r in res])
    A = np.stack([r[1] for r in res])
    T = np.stack([r[2] for r in res])
    np.savez(out, sequence=m.sequence.values.astype(str), lidar_stamp=m.lidar_stamp.values.astype(np.int64),
             rsolid=R, asolid=A, T=T, n_points=np.array([r[3] for r in res]),
             n_reg=np.array([r[4] for r in res]), t_desc=np.array([r[5] for r in res]),
             t_load=np.array([r[6] for r in res]), profile=L.SOLID_PROFILES['boreas'], reg=L.REG)
    print(f'{out}: {len(res)} keyframes in {time.time() - t0:.0f} s; descriptor median '
          f'{np.median([r[5] for r in res]) * 1e3:.1f} ms; registration points per keyframe median '
          f'{np.median([r[4] for r in res]):.0f}')


if __name__ == '__main__':
    main()
