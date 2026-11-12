"""Tuple repeatability on the tune part (no lookup, no GPU): at the true pose, which share of the query tuples has
all four landmarks found again (nearest map landmark within 0.1 m), and which share of those four-sets is also a
map tuple (formed inside one map view). The second share bounds the correct candidates of the hash.

Usage: env -u PYTHONPATH uv run python scripts/vio/repeat.py --source okvis [--map-T 3 --view-min-obs 2 --max-range 0]
"""
from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import euroc as E  # noqa: E402
from sets import Seq  # noqa: E402
from ellipse_recog.core.engine import config_from_dict  # noqa: E402
from ellipse_recog.core.tuples import map_tuples, query_pool  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default='configs/euroc/radius.toml')
    ap.add_argument('--source', default='okvis')
    ap.add_argument('--map-T', type=float, default=None)
    ap.add_argument('--view-min-obs', type=int, default=None)
    ap.add_argument('--min-obs', type=int, default=None)
    ap.add_argument('--max-range', type=float, default=0.0)
    ap.add_argument('--take', type=int, default=None)
    ap.add_argument('--every', type=int, default=3)
    ap.add_argument('--no-views', action='store_true')
    args = ap.parse_args()
    d = tomllib.loads(Path(args.cfg).read_text())
    eng, sd = d['engine'], d['sets']
    if args.take:
        eng['take'] = args.take
    cfg = config_from_dict(eng)
    T = float(sd['T'])
    mo = args.min_obs or int(sd['min_obs'])
    S = {s: Seq(s, args.source) for s in ['V1_01_easy', 'V1_02_medium', 'V1_03_difficult']}
    a = 'V1_01_easy'
    m = S[a].map_set(int(sd['map_min_obs']), args.map_T or T, args.view_min_obs or int(sd['view_min_obs']),
                     max_sd=float(sd['max_sd']), max_range=args.max_range)
    if args.no_views:
        m.views = None
    mt, _ = map_tuples(m.x, m.views, cfg)
    mset = set(map(tuple, np.sort(mt, axis=1).tolist()))
    tree = cKDTree(m.x)
    full, rep, nq = [], [], []
    for b in ['V1_02_medium', 'V1_03_difficult']:
        for t_end in S[b].window_ends(T, 2.0)[::args.every]:
            q = S[b].query(t_end, T, mo, 'final', map_seq=S[a], max_sd=float(sd['max_sd']), max_range=args.max_range)
            if q is None or len(q.set) < 8:
                continue
            dd, jj = tree.query(E.apply(q.true_T, q.set.x))
            pool = query_pool(q.set.x, cfg)
            if not len(pool):
                continue
            hit = (dd[pool] < 0.1).all(1)
            mapped = np.sort(jj[pool[hit]], axis=1)
            r = np.array([tuple(t) in mset for t in mapped.tolist()]) if len(mapped) else np.zeros(0, bool)
            nq.append(len(pool))
            full.append(hit.mean())
            rep.append(r.sum())
    print(f'map tuples {len(mt)}, views {len(m.views) if m.views else 0}; queries {len(nq)}: query tuples median '
          f'{np.median(nq):.0f}; all four found again {np.mean(full):.3f}; repeated map tuples per query median '
          f'{np.median(rep):.0f} (mean {np.mean(rep):.1f}, zero in {np.mean(np.array(rep) == 0):.2f})')


if __name__ == '__main__':
    main()
