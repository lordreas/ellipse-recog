"""Lookup volume of the covariance gate on Boreas validation: map tuples inside the reach ball
(``lookup_reach``), inside the axis-aligned box (``lookup_box``) and inside the gate, per probe (sigma x1.25,
candidates from a hash grid of radius 1.6 m, as prob_vote.py). Ground truth is not used.

Usage: env -u PYTHONPATH uv run python scripts/core/prob_box.py --limit 10
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from prob_common import load_method, load_queries, query_objects, sigma_model
from prob_calib import map_tuple_cov
from ellipse_recog.core import uncertainty as U
from ellipse_recog.core.types import EngineConfig
from ellipse_recog.gpu.torch_ops import DEV, ORD, HashGrid, variants


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=10)
    ap.add_argument('--inflate', type=float, default=1.25)
    ap.add_argument('--grid', type=float, default=1.6)
    a = ap.parse_args()
    m = load_method(vote={'gpu_memory_gb': 2.5})
    sa, sb, sig_map = sigma_model()
    Sm, lam = map_tuple_cov(m, sig_map * a.inflate)
    cfg = EngineConfig(gate='covariance', extra={'map_var_max': float(lam.quantile(0.999)), 'reach_max': a.grid})
    hashes = torch.as_tensor(m.index.hashes, device=DEV, dtype=torch.float64)
    grid = HashGrid(m.index.hashes, a.grid)
    q6 = U.chi2_quantile(0.95, 6)
    tot = np.zeros(4)
    for r in load_queries(limit=a.limit).itertuples():
        x = query_objects(m, r.uid)
        pool = m.pool(x, None, m.desc, m.cfg, 'geometry')
        if x is None or not len(pool):
            continue
        xq, pl = torch.as_tensor(x, device=DEV), torch.as_tensor(pool, device=DEV)
        h, ti, oi = variants(xq[pl], m.cfg.noise)
        qv = pl[ti].gather(1, ORD[oi])
        sq = torch.as_tensor(U.lidar_sigma(np.linalg.norm(x, axis=1), sa, sb) * a.inflate, device=DEV)
        Sq = U.tuple_covariance(xq[qv], (sq ** 2)[qv], 0.0, 'frame')
        reach, box = U.lookup_reach(Sq, cfg), U.lookup_box(Sq, cfg)
        for c in range(0, len(h), 32):
            qr, mr = grid.query(h[c:c + 32].float())
            qr = qr + c
            diff = hashes[mr] - h[qr]
            inball = diff.norm(dim=1) <= reach[qr]
            inbox = (diff.abs() <= box[qr]).all(1)
            d2, _ = U.mahalanobis(diff, Sq[qr] + Sm[mr].double())
            tot += [len(qr), int(inball.sum()), int(inbox.sum()), int((d2 <= q6).sum())]
    print(f'map tuples per query: grid ball {a.grid} m {tot[0]:.0f}, reach ball {tot[1]:.0f}, axis box {tot[2]:.0f}, '
          f'gate {tot[3]:.0f}; box / ball {tot[2] / tot[1]:.3f}, gate / box {tot[3] / tot[2]:.3f}')


if __name__ == '__main__':
    main()
