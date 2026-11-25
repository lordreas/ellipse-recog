"""Uniqueness of the best hypotheses after the second geometric check (agent geo2; no truth, no image): the soft count
both ways at the refined pose against a ring of shifted (8, 12, 16 m) and turned (+-6 deg) poses
(``check2.ring_lsd``), for the K best hypotheses of each query by that soft count.

    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/aerial/g2_ring.py --name tk2460-t12-s0-rts \
        --strip 0 [--K 10] [--workers 5]

Output: results/g2-ring-<name>.npz (per query: the hypothesis indices, the value at the pose, ring mean, standard
deviation and maximum).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g2_check import RES, load_queries  # noqa: E402
from g2_mapcache import path_for  # noqa: E402

from ellipse_recog.aerial import check2 as C2  # noqa: E402

_G = {}


def work(qi):
    z, Qs, cmap, K = _G['z'], _G['Qs'], _G['cmap'], _G['K']
    q, qd, qs = Qs[qi]
    lsd = z['llr_dd'][qi] + z['llr_rev_dd'][qi]
    lsd = np.where(np.isfinite(lsd), lsd, -np.inf)
    idx = np.argsort(-lsd, kind='stable')[:K]
    out = np.full((K, 5), np.nan)
    t0 = time.perf_counter()
    for r, k in enumerate(idx):
        if not np.isfinite(lsd[k]):
            continue
        v0, ring = C2.ring_lsd(q, qd, qs, cmap, float(z['head'][qi, k]), (z['tx'][qi, k], z['ty'][qi, k]),
                               float(z['scale'][qi, k]))
        out[r] = (k, v0, ring.mean(), ring.std(), ring.max())
    return qi, out, (time.perf_counter() - t0) / max(len(idx), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True, help='statistics results/g2-stats-<name>.npz')
    ap.add_argument('--strip', type=int, default=0)
    ap.add_argument('--K', type=int, default=10)
    ap.add_argument('--workers', type=int, default=5)
    a = ap.parse_args()
    z = dict(np.load(f'{RES}/g2-stats-{a.name}.npz'))
    cmap = C2.CornerMap.load(path_for('harris05_d12k_ow4', 24800.0))
    Qs = load_queries(z['frame'], a.strip)
    _G.update(z=z, Qs=Qs, cmap=cmap, K=a.K)
    nq = len(z['frame'])
    R = np.full((nq, a.K, 5), np.nan)
    ms = []
    t0 = time.time()
    import multiprocessing as mp
    with mp.get_context('fork').Pool(a.workers) as pool:
        for qi, out, dt in pool.imap_unordered(work, range(nq)):
            R[qi] = out
            ms.append(dt * 1e3)
    path = f'{RES}/g2-ring-{a.name}.npz'
    np.savez(path, frame=z['frame'], index=R[:, :, 0], v0=R[:, :, 1], ring_mean=R[:, :, 2], ring_std=R[:, :, 3],
             ring_max=R[:, :, 4])
    print(f'wrote {path}: {np.median(ms):.1f} ms per hypothesis (one worker, 38 poses), wall {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
