"""Verified groups of every piece with their tail score (agent "scaling", docs/sat_scaling.md; TUNE PART ONLY; CPU).

The groups are those of the stored tune run of the current best variant (``ky_h24800_p5o200_dircd12k_h25_kbL_t12q4k
_b512``, 512 bins per piece; ``sc_run.py`` reproduced them in every piece-query). Per group the chance rate at its
place and the tail score of ``scripts/aerial/pc_order.py`` (p = (1 - exp(-rho pi r^2)) f, rho = the density of the
piece's count points within 40 m of the group; tail = -log10 P(Binomial(n, p) >= count)). The time of this per-group
step is recorded per piece (it is part of the cost of the list). No truth is read here.

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/sc_groups.py
Output: data/work/demos/aerial/scaling/sc-groups/<piece>.npz
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import bdtrc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sc_run import REF  # noqa: E402

from ellipse_recog.aerial import pieces as PC  # noqa: E402
from ellipse_recog.aerial.data import OUT  # noqa: E402

REACH = 40.0


def main():
    rdir = f'{OUT}/pieces_runs/{REF}'
    meta = json.load(open(f'{rdir}/meta.json'))
    qz = np.load(f'{rdir}/s0/queries.npz')
    ncnt = qz['n_count']
    r, f = 2.0, 2 * 10.0 / 90.0                       # count radius, direction share of the count (c64 config)
    odir = f'{OUT}/scaling/sc-groups'
    os.makedirs(odir, exist_ok=True)
    for p in range(100):
        path = f'{odir}/{p:04d}.npz'
        if os.path.exists(path):
            continue
        t0 = time.perf_counter()
        z0 = np.load(f'{meta["map_dir_pieces"]}/{p:04d}.npz')
        cx, _ = PC.piece_count_set(z0['c0'], z0['c1'], meta['margin'], meta['half'], meta['count_variant'])
        t_read = time.perf_counter() - t0
        z = np.load(f'{rdir}/s0/{p:04d}.npz')
        t1 = time.perf_counter()
        tree = cKDTree(cx[:, :2])
        t_tree = time.perf_counter() - t1
        c = z['g_count'].astype(np.int64)
        ok = c >= 0
        t2 = time.perf_counter()
        pos = z['g_t'][:, :, :2][ok]
        dens = tree.query_ball_point(pos, REACH, return_length=True) / (math.pi * REACH ** 2)
        pp = np.clip((1 - np.exp(-dens * math.pi * r * r)) * f, 1e-4, 1 - 1e-9)
        P = np.full(c.shape, np.nan)
        P[ok] = pp
        n = np.broadcast_to(ncnt[:, None], c.shape)
        tail = np.zeros(c.shape)
        tail[ok] = -np.log10(np.maximum(bdtrc(np.maximum(c[ok] - 1, 0), n[ok], pp), 1e-300))
        tail[ok & (c <= 0)] = 0.0
        t_score = time.perf_counter() - t2
        np.savez(path + '.tmp.npz', count=z['g_count'], votes=z['g_votes'], bvotes=z['g_bvotes'],
                 t=z['g_t'][:, :, :2], head=z['g_head'], p=P, tail=tail, frame=z['frame'], n_groups=ok.sum(1),
                 times=np.array([t_read, t_tree, t_score]), n_count_points=len(cx))
        os.replace(path + '.tmp.npz', path)
        print(f'piece {p}: {int(ok.sum())} groups, read {t_read:.1f} s, tree {t_tree:.2f} s, scores {t_score:.2f} s',
              flush=True)


if __name__ == '__main__':
    main()
