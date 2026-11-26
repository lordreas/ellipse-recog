"""Run the Commerge front part (SOLiD retrieval + KISS-Matcher / GICP registration) on a query pack.

The method part (`localize`) gets the query scan points only (de-skewed by the data layer, as for every method) and
the map (descriptors, keyframe poses, keyframe scans). It returns, per query, the top 5 map keyframes with their SOLiD
similarity and the registration with the top 1. Acceptance is decided later by the evaluator on the stored similarity
and inlier count (`cm_eval.py`). Rows are appended to a JSON-lines file per part, so runs resume.

Packs (Boreas):  gs-val   Glen Shields validation (523: A, B, B2, C, D in map, E not in map), map `outbound`
                 fw-same  freeway, second southbound drive (set FA, 5,679), map `freeway`
                 fw-opp   freeway, northbound drive (sets FB, FC, FE, 5,790), map `freeway`
                 fw-gse   Glen Shields set E test (615 scans of boreas-2022-08-05-15-01), map `freeway`

    for k in 0 1 2; do scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/commerge/cm_query.py \
        --pack fw-same --part $k/3 & done
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import cm_lib as L  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
PACK_MAP = {'gs-val': 'outbound', 'fw-same': 'freeway', 'fw-opp': 'freeway', 'fw-gse': 'freeway'}


def pack_queries(pack: str) -> pd.DataFrame:
    """Query list of a pack: uid, set, sequence, lidar_stamp (no pose is used by the method)."""
    from ellipse_recog.boreas.sequence import frame_uid
    if pack == 'gs-val':
        q = pd.read_csv(os.path.join(REPO, 'configs/splits/outbound/queries.csv'))
        q = q[(q.split == 'validation') & q.set.isin(['A', 'B', 'B2', 'C', 'D', 'E'])]
    elif pack == 'fw-gse':
        q = pd.read_csv(os.path.join(REPO, 'configs/splits/outbound/queries.csv'))
        q = q[(q.split == 'test') & (q.set == 'E')]
    else:
        q = pd.read_csv(os.path.join(REPO, 'configs/splits/freeway/queries.csv'))
        q = q[q.set.isin(['FA'] if pack == 'fw-same' else ['FB', 'FC', 'FE'])]
    q = q.sort_values(['sequence', 'lidar_stamp']).reset_index(drop=True)
    q['uid'] = [frame_uid(s, int(t)) for s, t in zip(q.sequence, q.lidar_stamp)]
    return q[['uid', 'set', 'sequence', 'lidar_stamp']]


class CommergeFront:
    """SOLiD retrieval over all map keyframes, then KISS-Matcher + GICP against the best one."""

    def __init__(self, split: str, top: int = 5):
        from ellipse_recog.boreas.sequence import Sequence
        z = np.load(L.WORK / 'maps' / f'{split}.npz', allow_pickle=True)
        self.R = L.normalise_rows(z['rsolid'].astype(np.float32))
        self.T = z['T']
        self.seq = z['sequence']
        self.stamp = z['lidar_stamp']
        self.ext = L.solid_extractor('boreas')
        self.top = top
        self._S = {}
        self._Seq = Sequence

    def map_scan(self, j: int) -> np.ndarray:
        name = str(self.seq[j])
        if name not in self._S:
            self._S[name] = self._Seq(name, L.BOREAS, require_complete=False)
        return self._S[name].deskewed_scan(int(self.stamp[j]))[:, :3]

    def localize(self, xyz: np.ndarray) -> dict:
        r, a, t_desc = L.describe(self.ext, xyz)
        t = time.perf_counter()
        q = r / max(np.linalg.norm(r), 1e-12)
        s = self.R @ q
        k = np.argpartition(-s, self.top)[:self.top]
        k = k[np.argsort(-s[k])]
        t_ret = time.perf_counter() - t
        j = int(k[0])
        reg = L.register(L.drop_near(xyz, L.REG['min_range']), L.drop_near(self.map_scan(j), L.REG['min_range']))
        return {'top': k.tolist(), 'sim': s[k].astype(float).round(6).tolist(),
                'reg_ok': reg.ok, 'inliers': reg.inliers, 'gicp_ok': reg.gicp_ok,
                'gicp_err': reg.gicp_err, 'gicp_inliers': reg.extra.get('gicp_inliers', 0),
                'T_kiss': (self.T[j] @ reg.T_kiss).ravel().tolist(),
                'T_gicp': (self.T[j] @ reg.T_gicp).ravel().tolist(),
                't_desc': t_desc, 't_ret': t_ret, 't_kiss': reg.t_kiss, 't_gicp': reg.t_gicp,
                'n_points': int(len(xyz))}


def main():
    from ellipse_recog.boreas.sequence import Sequence
    ap = argparse.ArgumentParser()
    ap.add_argument('--pack', required=True, choices=sorted(PACK_MAP))
    ap.add_argument('--part', default='0/1')
    ap.add_argument('--every', type=int, default=1, help='every k-th query of the pack (in drive order)')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    i, n = map(int, a.part.split('/'))
    q = pack_queries(a.pack).iloc[::a.every]
    if a.limit:
        q = q.iloc[:a.limit]
    q = q.iloc[i::n]
    tag = a.tag or a.pack
    out = L.WORK / 'raw' / tag / f'part{i}of{n}.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()                                   # queries already in any part file of this tag (resume)
    for p in out.parent.glob('*.jsonl'):
        for line in p.read_text().splitlines():
            try:
                done.add(json.loads(line)['uid'])
            except (json.JSONDecodeError, KeyError):
                pass                                # a line cut by a killed run: that query runs again
    method = CommergeFront(PACK_MAP[a.pack])
    seqs = {}
    t0 = time.time()
    with open(out, 'a') as f:
        for k, row in enumerate(q.itertuples()):
            if row.uid in done:
                continue
            if row.sequence not in seqs:
                seqs[row.sequence] = Sequence(row.sequence, L.BOREAS, require_complete=False)
            t = time.perf_counter()
            xyz = seqs[row.sequence].deskewed_scan(int(row.lidar_stamp))[:, :3]   # data layer
            t_load = time.perf_counter() - t
            t = time.perf_counter()
            res = method.localize(xyz)
            res['t_total'] = time.perf_counter() - t
            res.update(uid=row.uid, set=row.set, sequence=row.sequence, lidar_stamp=int(row.lidar_stamp),
                       t_load=t_load)
            f.write(json.dumps(res) + '\n')
            f.flush()
            if k % 100 == 0:
                print(f'{tag} part {i}/{n}: {k}/{len(q)} {time.time() - t0:.0f} s', flush=True)
    print(f'{tag} part {i}/{n}: done, {len(q)} queries, {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
