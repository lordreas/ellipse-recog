"""RoMa v2 as an ORACLE at the true place (diagnosis only; it needs both images, so it cannot build a map).

Step 1 (main env): for each query frame write the drone image levelled, scaled with the true height and turned
north-up with the true heading (oracle), and the satellite raster of the same box, both at ``--gsd``.
Step 2 (RoMa env, scripts/aerial/roma_pairs.py): dense matches.
Step 3 (main env): matches that agree with the truth within ``--tol`` m and have certainty >= ``--cert`` are the
"confident correct" ones. Reported: how many, where they are (on segments / on ground), and for each detector
variant the share of these matches with a detector landmark within ``--radius`` (drone side and satellite side),
next to the same share for random points (chance).

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/roma_oracle.py prepare --part tune
    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH \
        /home/leonard/git/ellipse-recog/data/work/envs/romav2/.venv/bin/python -I scripts/aerial/roma_pairs.py \
        data/work/demos/aerial/roma/pairs.txt data/work/demos/aerial/roma/out
    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/roma_oracle.py analyse --part tune
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import tomllib

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import part_frames  # noqa: E402

from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial import satellite as S  # noqa: E402
from ellipse_recog.aerial.camera import nadir_image  # noqa: E402
from ellipse_recog.aerial.data import OUT, Frames, Mount  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DIR = f'{OUT}/roma'
HALF = 80.0                         # half size of the north-up box around the nadir point (m)


def north_up_drone(F, M, i, gsd):
    """Drone image levelled, true scale, turned north-up around the nadir point; box of 2 HALF."""
    img = F.image(i)
    Rc = F.R_enu_cam(i, M)
    out, valid, _, nad = nadir_image(img, Rc, float(F.agl[i]), gsd)   # truth height: oracle
    R, t, s = F.true_similarity(i, M, float(F.agl[i]))
    th = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    n = int(round(2 * HALF / gsd))
    # map pixel (u, v) of the output box -> query metres -> drone pixels
    A = np.array([[math.cos(math.radians(th)), -math.sin(math.radians(th))],
                  [math.sin(math.radians(th)), math.cos(math.radians(th))]])
    uu, vv = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5)
    en = np.stack([(uu - n / 2) * gsd, (n / 2 - vv) * gsd], -1).reshape(-1, 2)   # relative ENU
    q = en @ A                                                                     # R^T en (s = 1)
    px = np.c_[q[:, 0], -q[:, 1]] / gsd + nad
    mx = px[:, 0].reshape(n, n).astype(np.float32) - 0.5
    my = px[:, 1].reshape(n, n).astype(np.float32) - 0.5
    rot = cv2.remap(out, mx, my, cv2.INTER_LINEAR, borderValue=0)
    rv = cv2.remap(valid.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderValue=0) > 0
    return rot, rv, t


def prepare(a):
    F, M = Frames(), Mount.load()
    frames = part_frames(F, a.part, Q.cached_frames())[::a.every][:a.n]
    os.makedirs(f'{DIR}/img', exist_ok=True)
    cache = S.TileCache(S.SOURCE if hasattr(S, 'SOURCE') else 'esri_world_imagery', a.zoom)
    lines = []
    for i in frames:
        d, dv, t = north_up_drone(F, M, int(i), a.gsd)
        e0, n0, e1, n1 = t[0] - HALF, t[1] - HALF, t[0] + HALF, t[1] + HALF
        sat, sv = S.raster(cache, e0, n0, e1, n1, a.gsd)
        if sv.mean() < 0.9:
            continue
        pa, pb = f'{DIR}/img/{i:06d}_drone.png', f'{DIR}/img/{i:06d}_sat.png'
        cv2.imwrite(pa, d)
        cv2.imwrite(pb, sat)
        np.savez(f'{DIR}/img/{i:06d}_box.npz', e0=e0, n1=n1, gsd=a.gsd, valid=dv)
        lines.append(f'{i:06d} {pa} {pb}')
    open(f'{DIR}/pairs.txt', 'w').write('\n'.join(lines) + '\n')
    print(f'{len(lines)} pairs written')


def analyse(a):
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    rows = []
    for line in open(f'{DIR}/pairs.txt'):
        name = line.split()[0]
        p = f'{DIR}/out/{name}.npz'
        if not os.path.exists(p):
            continue
        z = np.load(p)
        ka, kb, c = z['kpts_a'], z['kpts_b'], z['certainty']
        err = np.linalg.norm(ka - kb, axis=1) * a.gsd        # same north-up box: identity at the truth
        good = (c >= a.cert) & (err <= a.tol)
        rows.append(dict(frame=int(name), matches=len(ka), confident=int((c >= a.cert).sum()), good=int(good.sum()),
                         good_share_of_confident=float(good.sum() / max((c >= a.cert).sum(), 1)),
                         err_median_confident=float(np.median(err[c >= a.cert])) if (c >= a.cert).any() else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(f'{DIR}/oracle_{a.part}.csv', index=False)
    print(df.describe().T[['mean', '50%']])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['prepare', 'analyse'])
    ap.add_argument('--part', default='tune')
    ap.add_argument('--every', type=int, default=4)
    ap.add_argument('--n', type=int, default=60)
    ap.add_argument('--gsd', type=float, default=0.5)
    ap.add_argument('--zoom', type=int, default=18)
    ap.add_argument('--cert', type=float, default=0.9)
    ap.add_argument('--tol', type=float, default=3.0)
    ap.add_argument('--radius', type=float, default=3.0)
    a = ap.parse_args()
    prepare(a) if a.step == 'prepare' else analyse(a)


if __name__ == '__main__':
    main()
