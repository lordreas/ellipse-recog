"""Wild-Places Venman sessions (WildScenes clouds) in the keyframe format of the C3 scripts (mcd_run.py): the
fallback "their data" while the MCD files are refused by Google Drive (docs/lidar_commerge.md).

Venman is one of the paper's datasets (Table 2, "Submap" input; merged qualitatively in Fig. 17 for V02-V03, V03-V04,
V02-V04, no numbers). Sessions on disk: V-01, V-02, V-03. Every WildScenes cloud is one keyframe. Query frame Q = the
cloud levelled from the scan alone (the forest pipeline's ground plane and axis levelling Lc, read from its caches;
docs/cross_dataset.md); truth T_W_Q = T Lc^-1. Objects: today's extractor with the frozen Boreas values, from
data/work/demos/cross/forest/venman_<s>_common.npz (V-01, V-02) or extracted here the same way (V-03).

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/commerge/venman_prep.py --session V-03
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import cm_lib as L  # noqa: E402

WS = L.DATA / 'datasets' / 'wildscenes' / 'WildScenes3d'
FD = L.DATA / 'work' / 'demos' / 'forest' / 'd2'
CF = L.DATA / 'work' / 'demos' / 'cross' / 'forest'
FROZEN = dict(max_footprint=4.0, min_extent_z=0.25, min_points=6, max_range=100.0)


def main():
    from ellipse_recog.api import Frame
    from ellipse_recog.landmarks.objects import Objects
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    a = ap.parse_args()
    z = np.load(FD / f'venman_{a.session}_trunks.npz')
    l2 = np.load(FD / f'venman_{a.session}_level2.npz')
    assert (l2['files'] == z['files']).all()
    Lc = np.einsum('kij,kjl->kil', l2['L2'], z['L'])
    cache = CF / f'venman_{a.session}_common.npz'
    c = np.load(cache) if cache.exists() else None
    if c is not None:
        assert (c['files'] == z['files']).all() and np.allclose(c['Lc'], Lc)
    xs, objs, ts = [], [], []
    t0 = time.time()
    for k, f in enumerate(z['files']):
        p = np.fromfile(WS / a.session / 'Clouds' / str(f), np.float32).reshape(-1, 3).astype(np.float64)
        q = p @ Lc[k][:3, :3].T
        xs.append(q.astype(np.float32))
        if c is not None:
            objs.append(c['obj'][c['obj_off'][k]:c['obj_off'][k + 1]].astype(np.float32))
            ts.append(float(c['extract_s'][k]))
        else:                     # as scripts/cross/forest_extract.py: extract on the L-levelled cloud, turn by L2
            pl = p @ z['L'][k][:3, :3].T
            n = len(pl)
            fr = Frame('x', pl.astype(np.float32), np.zeros(n, np.float32), np.zeros(n, np.uint8),
                       np.zeros((1, 1, 3), np.uint8), np.eye(3), np.eye(4))
            t = time.perf_counter()
            lm = Objects(**FROZEN).extract(fr)
            ts.append(time.perf_counter() - t)
            objs.append((np.asarray(lm.xyz, np.float64) @ l2['L2'][k][:3, :3].T).astype(np.float32))
    T = np.einsum('kij,kjl->kil', z['T'], np.linalg.inv(Lc))
    name = f'venman_{a.session}'
    out = L.WORK / 'mcd' / name
    out.mkdir(parents=True, exist_ok=True)
    n = np.array([len(x) for x in xs])
    np.savez(out / 'keyframes.npz', stamp=np.arange(len(xs), dtype=float), T=T, off=np.r_[0, np.cumsum(n)],
             xyz=np.concatenate(xs), T_B_L=np.eye(4), step=0.0, n_sweeps=len(xs), files=z['files'])
    m = np.array([len(o) for o in objs])
    np.savez(out / 'objects.npz', off=np.r_[0, np.cumsum(m)], xyz=np.concatenate(objs), extract_s=np.array(ts),
             values=json.dumps(FROZEN))
    print(f'{name}: {len(xs)} clouds, points median {np.median(n):.0f}, objects median {np.median(m):.0f}; '
          f'{time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
