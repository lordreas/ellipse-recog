"""Retrieval recall@1 without a threshold (the papers' metric: the first candidate within R of the query, over the
queries with a map entry within R; R = 5 m, MulRan loop closure 3 m) per test set, from the stored rows of ImLPR and
BEVPlace++ (column cand of the rows; ours has no ranked list). Evaluation only; KITTI_POSES=semantic.

  recall.py            -> data/work/demos/imlpr/recall_at1.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault('KITTI_POSES', 'semantic')
HERE = Path(__file__).resolve().parent
for p in ('lidar_benchmarks', 'kitti_baselines', 'spires_baselines', 'baseline_scale'):
    sys.path.insert(0, str(HERE.parent / p))
import numpy as np  # noqa: E402

import data as Dm  # noqa: E402

OUT = Dm.MAIN / 'data' / 'work' / 'demos' / 'imlpr'


def r1(rows_by_seq, pose_fn, cand_pose_fn, R):
    pos = hit = 0
    for seq, d in rows_by_seq:
        P = pose_fn(seq)
        for r in d.itertuples():
            if not r.pos:
                continue
            pos += 1
            c = list(r.cand) if isinstance(r.cand, list) else []
            if c and np.linalg.norm(cand_pose_fn(seq, r, c[0]) - P[r.frame][:3, 3]) <= R:
                hit += 1
    return dict(positives=pos, hits=hit, r1=round(100 * hit / max(pos, 1), 1))


def main():
    import kitti as K
    import eval_kitti as EK
    import lc as L
    import lc_eval as LE
    import xs as X
    import xs_eval as XE
    res = {}
    for m in ('imlpr', 'bevplace'):
        rows = [(s, EK.score_rows(EK.load(m, s, 'own'))) for s in K.TEST]
        res[f'kgl/{m}'] = r1(rows, lambda s: K.poses(s), lambda s, r, c: K.poses(s)[c][:3, 3], 5.0)
        for name, bench in (('kitti', 'klc'), ('mulran', 'mlc')):
            D = Dm.dataset(name)
            rows = [(s, LE.score_rows(D, LE.load(L.out_root(name), m, s, 'lc', 'main'))) for s in LE.test_seqs(D)]
            res[f'{bench}/{m}'] = r1(rows, D.poses, lambda s, r, c, D=D: D.poses(s)[c][:3, 3],
                                     3.0 if name == 'mulran' else 5.0)
        for name, bench, pairs in (('mulran', 'mxs', Dm.dataset('mulran').XS_TEST), ('nclt', 'nclt', None),
                                   ('mulran', 'sejong', (('Sejong01', 'Sejong02'),))):
            D = Dm.dataset(name)
            pairs = pairs or XE.test_pairs(D)
            rows = []
            for ms, s in pairs:
                d = XE.load(X.out_root(name), m, s, 'own')
                if d is None:                 # BEVPlace++ Sejong rows are stored in chunks
                    import sejong_eval as SE
                    import pandas as pd
                    d = pd.DataFrame(SE.rows(m, f'{s}_own'))
                d = XE.score_rows(D, d)
                d['pos'] = d['pos5']
                rows.append((s, d.assign(map_seq=ms)))
            mp = dict(pairs)
            inv = {q: mm for mm, q in pairs}
            res[f'{bench}/{m}'] = r1(rows, D.poses, lambda s, r, c, D=D, inv=inv: D.poses(inv[s])[c][:3, 3], 5.0)
            _ = mp
        for k in [k for k in res if k.endswith('/' + m)]:
            print(k, res[k], flush=True)
    (OUT / 'recall_at1.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
