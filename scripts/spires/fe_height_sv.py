"""Spires front-end study, agent "height", second task: the asym ground of the corners on the leading candidate
(3 m viewpoint grid, scene-vertical queries; fe_run.py candidate mb_g3o23sv). Tuning sequences only.

  fe_height_sv.py query [--workers 4]     query landmarks on the cloud levelled by the scene vertical
                                          (run/_in/ups_scene2.npz), _in format (xyz scan frame, score, size, R) under
                                          height/in_sv/<key>/ for keys c_asym, c_auto, c_grid, o_canonplane
  map side: fe_mapb.py render-detect --variant g3r --det fe_height_sv:det_all --out <height folder>/g3_all
            tags: 0 objects (stored), 1 corners grid (stored), 2 corners asym, 3 corners auto (plane under a roof,
            else asym), 4 objects grid with canonical z on the plane
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'src'))
sys.path.insert(0, str(HERE))
from ellipse_recog.landmarks import floor_frame as FF  # noqa: E402

OUT = Path('/media/leonard/T9/ellipse-recog/spires_frontend/height')
UPS = Path('/media/leonard/T9/ellipse-recog/spires_frontend/run/_in/ups_scene2.npz')
CEIL_MIN = 0.2          # roof test of fe_height (ceiling share of the 6 m disk)


def detect(pl: np.ndarray, sensor_h: float) -> dict:
    """Every key of one levelled cloud (sensor at the origin): key -> (xyz levelled, score, size)."""
    plane, _ = FF.fit_floor(pl, sensor_h)
    roof = FF.ceiling_share(pl) >= CEIL_MIN
    o, sal, size, ox = FF.objects(pl, 'grid', plane, ('centroid',), zextra=('plane',))
    out = {'o_grid': (o['centroid'], sal, size),
           'o_canonplane': (np.c_[o['centroid'][:, :2], ox['plane']], sal, size)}
    for m in ('grid', 'asym') + (('plane',) if roof else ()):
        x, s, _, _ = FF.topview(pl, m, plane)
        out[f'c_{m}'] = (x, s, np.zeros(len(x)))
    out['c_auto'] = out['c_plane' if roof else 'c_asym']
    return out


MAP_TAGS = ('o_grid', 'c_grid', 'c_asym', 'c_auto', 'o_canonplane')


def det_all(q: np.ndarray):
    """fe_mapb detector: levelled virtual submap relative to the viewpoint -> xyz, score, size, tag (MAP_TAGS)."""
    d = detect(np.asarray(q, np.float64), 1.6)
    xs, ss, zs, tg = [], [], [], []
    for t, k in enumerate(MAP_TAGS):
        x, s, sz = d[k]
        xs.append(np.asarray(x, np.float64).reshape(-1, 3)), ss.append(np.abs(s)), zs.append(sz)
        tg.append(np.full(len(x), t, np.int64))
    return np.concatenate(xs), np.concatenate(ss), np.concatenate(zs), np.concatenate(tg)


Q_KEYS = ('c_asym', 'c_auto', 'c_grid', 'o_canonplane', 'o_grid')
_UPS: dict = {}


def _job(row):
    import tls_bench as B
    uid = row['uid']
    if all((OUT / 'in_sv' / k / f'{uid}.npz').exists() for k in Q_KEYS):
        return 0
    p, _ = B.load_cloud(row, 'sub')
    R = B.level_rotation(np.asarray(_UPS[uid], float))
    t0 = time.perf_counter()
    d = detect(p @ R.T, 1.85)
    dt = time.perf_counter() - t0
    for k in Q_KEYS:
        x, s, sz = d[k]
        f = OUT / 'in_sv' / k / f'{uid}.npz'
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, xyz=np.asarray(x, np.float64).reshape(-1, 3) @ R, score=np.asarray(s, np.float32),
                 size=np.asarray(sz, np.float32), R=R, t=np.float64(dt))
    return 1


def cmd_query(a):
    import multiprocessing as mp
    import fe_repeat
    _UPS.update(dict(np.load(UPS)))
    Q = fe_repeat.tuning_queries()
    if a.limit:
        Q = Q.head(a.limit)
    t0 = time.time()
    n = 0
    with mp.get_context('fork').Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(_job, [dict(r) for _, r in Q.iterrows()], chunksize=2)):
            n += r
            if k % 200 == 0:
                print(f'{k}/{len(Q)} ({time.time() - t0:.0f} s)', flush=True)
    print(f'query: {n} new of {len(Q)} ({time.time() - t0:.0f} s)', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['query'])
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    cmd_query(a)


if __name__ == '__main__':
    main()
