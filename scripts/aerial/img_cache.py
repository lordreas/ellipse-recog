"""Image caches for the landmark study (part 3): every image at the same ground resolution (0.25 m per pixel).

- drone: each processed frame levelled with gravity and resampled with the MEASURED height above ground (the
  LiDAR range plays a downward rangefinder), so that one pixel is 0.25 m on the ground as on the satellite side;
  PNG + valid mask + metadata (nadir pixel, gsd, height);
- satellite: the chunks of ``sat_frontend.py`` (160 m windows, 120 m cores) from the tiles at zoom 20 and zoom 19,
  resampled north up to 0.25 m (tiles stay on this machine).

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/aerial/img_cache.py [drone] [sat]
Output: data/work/demos/aerial/cache/img025/drone/<frame>.png|.npz, cache/img025/sat_z{19,20}/<chunk>.png|.npz
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sat_frontend import chunks  # noqa: E402

from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial import satellite as S  # noqa: E402
from ellipse_recog.aerial.data import OUT, Frames, Mount  # noqa: E402

DIR = f'{OUT}/cache/img025'
G = 0.25


def drone():
    F, M = Frames(), Mount.load()
    d = f'{DIR}/drone'
    os.makedirs(d, exist_ok=True)
    for i in Q.cached_frames():
        p = f'{d}/{i:06d}.png'
        if os.path.exists(p):
            continue
        h = float(F.agl[i])
        img, valid, nad = F.query_image(int(i), M, G, h)
        cv2.imwrite(p, img)
        np.savez(f'{d}/{i:06d}.npz', valid=valid, nadir=nad, gsd=G, height=h)


def sat(z: int, root=None, src=None):
    d = f'{DIR}/sat_z{z}'
    os.makedirs(d, exist_ok=True)
    cache = S.student_cache(z) if src is None else S.TileCache(src, z, root)
    cl, box = chunks()
    for cid, ce0, cn0, ce1, cn1 in cl:
        p = f'{d}/{cid:06d}.png'
        if os.path.exists(p):
            continue
        we0, wn0 = max(ce0 - 20, box['e0']), max(cn0 - 20, box['n0'])
        we1, wn1 = min(ce1 + 20, box['e1']), min(cn1 + 20, box['n1'])
        img, valid = S.raster(cache, we0, wn0, we1, wn1, G)
        cv2.imwrite(p, img)
        np.savez(f'{d}/{cid:06d}.npz', valid=valid, window=np.array([we0, wn0, we1, wn1]),
                 core=np.array([ce0, cn0, ce1, cn1]), gsd=G)


if __name__ == '__main__':
    what = sys.argv[1:] or ['drone', 'sat']
    if 'drone' in what:
        drone()
    if 'sat' in what:
        sat(20)
        sat(19)
