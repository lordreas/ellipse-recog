"""ORACLE diagnosis of the Commerge front part (uses the truth; never part of the method): is a loss the retrieval or
the registration?

For a sample of queries: (1) the rank of the best true keyframe (nearest map keyframe to the true position) and of
the first keyframe within 5 m / 15 m in the SOLiD similarity order over the whole map; (2) KISS-Matcher + GICP
against the nearest map keyframe, as if the retrieval were perfect. Writes data/work/demos/commerge/raw/oracle-<pack>/.

    bash scripts/commerge/cm_run.sh ...   (not used here)
    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/commerge/cm_oracle.py --pack fw-opp --every 10 --part 0/2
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
from cm_query import PACK_MAP, CommergeFront, pack_queries  # noqa: E402


def main():
    from ellipse_recog.boreas.sequence import Sequence
    ap = argparse.ArgumentParser()
    ap.add_argument('--pack', required=True)
    ap.add_argument('--every', type=int, default=10)
    ap.add_argument('--part', default='0/1')
    a = ap.parse_args()
    i, n = map(int, a.part.split('/'))
    q = pack_queries(a.pack).iloc[::a.every].iloc[i::n]
    out = L.WORK / 'raw' / f'oracle-{a.pack}' / f'part{i}of{n}.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    for p in out.parent.glob('*.jsonl'):
        for s in p.read_text().splitlines():
            try:
                done.add(json.loads(s)['uid'])
            except (json.JSONDecodeError, KeyError):
                pass
    F = CommergeFront(PACK_MAP[a.pack])
    kf = F.T[:, :3, 3]
    seqs = {}
    with open(out, 'a') as f:
        for row in q.itertuples():
            if row.uid in done:
                continue
            if row.sequence not in seqs:
                seqs[row.sequence] = Sequence(row.sequence, L.BOREAS, require_complete=False)
            S = seqs[row.sequence]
            xyz = S.deskewed_scan(int(row.lidar_stamp))[:, :3]
            Tg = S.gt_T_map_lidar(int(row.lidar_stamp))                     # ORACLE: the truth
            d = np.linalg.norm(kf - Tg[:3, 3], axis=1)
            r, _, _ = L.describe(F.ext, xyz)
            s = F.R @ (r / max(np.linalg.norm(r), 1e-12))
            order = np.argsort(-s)
            rank = np.empty(len(s), np.int64)
            rank[order] = np.arange(len(s))
            j = int(np.argmin(d))
            near5 = np.flatnonzero(d <= 5.0)
            near15 = np.flatnonzero(d <= 15.0)
            t = time.perf_counter()
            reg = L.register(L.drop_near(xyz, L.REG['min_range']), L.drop_near(F.map_scan(j), L.REG['min_range']))
            te_k, re_k = L.pose_error(F.T[j] @ reg.T_kiss, Tg) if reg.ok else (float('nan'), float('nan'))
            te_g, re_g = L.pose_error(F.T[j] @ reg.T_gicp, Tg) if reg.ok else (float('nan'), float('nan'))
            f.write(json.dumps(dict(uid=row.uid, set=row.set, kf=j, kf_dist=float(d[j]), sim_kf=float(s[j]),
                                    rank_kf=int(rank[j]),
                                    rank5=int(rank[near5].min()) if len(near5) else -1,
                                    rank15=int(rank[near15].min()) if len(near15) else -1,
                                    sim1=float(s[order[0]]), reg_ok=reg.ok, inliers=reg.inliers,
                                    te_kiss=te_k, re_kiss=re_k, te_gicp=te_g, re_gicp=re_g,
                                    t_reg=time.perf_counter() - t)) + '\n')
            f.flush()
    print(f'oracle {a.pack} part {a.part}: done')


if __name__ == '__main__':
    main()
