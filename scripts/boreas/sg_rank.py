"""ORACLE: where the true map segment of a query segment ranks in the feature space, Glen Shields against freeway.

For every query segment with a map segment within 1 m of its centroid at the true pose (sg_lib.TRUE_M), the rank
of that map segment among all map segments by feature distance (1 = nearest; the method keeps ranks 1-200). Uses
the truth: diagnosis only, never a step of the method.

  env -u PYTHONPATH uv run python scripts/boreas/sg_rank.py --run sg-fw-sub-FA --map-split freeway --tag fw-sub
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sg_lib  # noqa: E402
from sg_lib import SEG_ROOT, TABLES, TRUE_M, Seqs, query_cloud  # noqa: E402

from ellipse_recog.api import make_method  # noqa: E402
from ellipse_recog.methods.segmatch import segment_cloud  # noqa: E402

G: dict = {}


def _one(q):
    m, seqs = G['m'], G['seqs']
    V, rec, _ = query_cloud(m, seqs, q['sequence'], int(q['lidar_stamp']), G['form'])
    seg, _ = segment_cloud(V, m.p, center=np.zeros(3))
    if not len(seg):
        return []
    T = rec.T_map_lidar
    cw = seg.centroids @ T[:3, :3].T + T[:3, 3]
    d, j = G['ctree'].query(cw, 1)
    out = []
    F = m.smap.features
    for i in np.flatnonzero(d <= TRUE_M):
        dist = np.linalg.norm(F - seg.features[i], axis=1)
        rank = int((dist < dist[j[i]]).sum()) + 1
        out.append(dict(uid=q['uid'], set=q['set'], seg=int(i), rank=rank, npts=int(seg.npts[i])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='sg_run.py run id: its queries, form and parameters')
    ap.add_argument('--map-split', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    man = json.loads((SEG_ROOT / 'runs' / a.run / 'manifest.json').read_text())
    q = pd.read_csv(SEG_ROOT / 'runs' / a.run / 'queries.csv')
    if a.limit and len(q) > a.limit:
        q = q.iloc[np.unique(np.linspace(0, len(q) - 1, a.limit).round().astype(int))]
    args = man['args']
    m = make_method('segmatch', {'params': {**json.loads(args['map_params']), **json.loads(args['params'])}})
    from ellipse_recog.eval.runner import map_workdir  # noqa: E402
    m.load_map(map_workdir(make_method('segmatch', {'params': json.loads(args['map_params'])}), a.map_split,
                           sg_lib.work_root()))
    G.update(m=m, seqs=Seqs(), form=args['form'], ctree=cKDTree(m.smap.centroids))
    rows = []
    with get_context('fork').Pool(a.workers) as pool:
        for r in pool.imap_unordered(_one, q.to_dict('records')):
            rows += r
    df = pd.DataFrame(rows)
    M = len(m.smap.centroids)
    df['map_segments'] = M
    df.to_csv(TABLES / f'sg-rank-{a.tag}.csv', index=False)
    r = df['rank'].values
    info = dict(tag=a.tag, run=a.run, queries=len(q), true_segments=len(df), map_segments=M,
                rank_median=float(np.median(r)), rank_p25=float(np.percentile(r, 25)),
                share_rank_le_200=float((r <= 200).mean()), share_rank_le_1pct=float((r <= 0.01 * M).mean()),
                share_rank_le_5pct=float((r <= 0.05 * M).mean()), rank_over_M_median=float(np.median(r) / M))
    (SEG_ROOT / f'sg-rank-{a.tag}.json').write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == '__main__':
    main()
