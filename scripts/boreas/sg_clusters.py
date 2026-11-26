"""Where the voxels of a SegMatch local cloud go: clusters below 100 points, kept segments (100-15,000), clusters
above 15,000 points; Glen Shields validation against the freeway subsample (same queries as the given runs).

  env -u PYTHONPATH uv run python scripts/boreas/sg_clusters.py --runs sg-gs-val-sub sg-fw-sub-FA sg-fw-sub-NB --limit 100
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sg_lib import SEG_ROOT, Seqs, query_cloud  # noqa: E402

from ellipse_recog.api import make_method  # noqa: E402

G: dict = {}


def _one(q):
    m = G['m']
    V, _, _ = query_cloud(m, G['seqs'], q['sequence'], int(q['lidar_stamp']), G['form'])
    n = len(V)
    if not n:
        return dict(voxels=0, small=0, kept=0, big=0, n_big=0, n_kept=0)
    pairs = cKDTree(V).query_pairs(m.p.tolerance, output_type='ndarray')
    _, lab = connected_components(coo_matrix((np.ones(len(pairs), np.int8), (pairs[:, 0], pairs[:, 1])),
                                             shape=(n, n)), directed=False)
    sz = np.bincount(lab)
    per = sz[lab]
    return dict(voxels=n, small=int((per < m.p.min_size).sum()),
                kept=int(((per >= m.p.min_size) & (per <= m.p.max_size)).sum()), big=int((per > m.p.max_size).sum()),
                n_big=int((sz > m.p.max_size).sum()), n_kept=int(((sz >= m.p.min_size) & (sz <= m.p.max_size)).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--limit', type=int, default=100)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    out = {}
    for run in a.runs:
        man = json.loads((SEG_ROOT / 'runs' / run / 'manifest.json').read_text())
        q = pd.read_csv(SEG_ROOT / 'runs' / run / 'queries.csv')
        q = q[q['set'] != 'E']
        q = q.iloc[np.unique(np.linspace(0, len(q) - 1, min(a.limit, len(q))).round().astype(int))]
        args = man['args']
        G.update(m=make_method('segmatch', {'params': {**json.loads(args['map_params']), **json.loads(args['params'])}}),
                 seqs=Seqs(), form=args['form'])
        with get_context('fork').Pool(a.workers) as pool:
            rows = pd.DataFrame(pool.map(_one, q.to_dict('records')))
        tot = rows.sum()
        out[run] = dict(queries=len(rows), voxels_median=float(rows['voxels'].median()),
                        share_small=float(tot['small'] / tot['voxels']), share_kept=float(tot['kept'] / tot['voxels']),
                        share_big=float(tot['big'] / tot['voxels']), big_clusters_median=float(rows['n_big'].median()),
                        kept_clusters_median=float(rows['n_kept'].median()))
        print(run, out[run], flush=True)
    (SEG_ROOT / 'sg-clusters.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
