"""Ground truth corrected by registration for a fixed-seed sample of 500 queries per pair (docs/outram_protocol.md).

Evaluation only, as scripts/paper_tables/truth_check.py (its function ``one``: GICP of the query scan against the map
scan nearest to the answered position, coarse-to-fine, two starts: (a) the relative pose of the two ground-truth
poses, (b) the relative pose of our single-scan answer; counted when both starts end at the same pose). Queries whose
single-scan answer lies more than 15 m from the truth: one start only, from the truth, against the map scan nearest to
the truth (start (b) = start (a)); reported apart.

  truth.py   -> OP/truth/samples.parquet
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'scripts' / 'paper_tables'))
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location('outram_run', HERE / 'run.py')
RN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RN)
import truth_check as TC  # noqa: E402

N, SEED = 500, 20261223


def main():
    D = RN.Dm.dataset('mulran')
    TC.MAPS = dict(RN.PAIRS)
    trees = TC._trees(D)
    out = RN.OP / 'truth' / 'samples.parquet'
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    jobs, need = [], []
    for qseq, mseq in RN.PAIRS.items():
        rows = {json.loads(x)['frame']: json.loads(x) for x in open(RN.OP / 'runs' / 'ours_uf' / f'{qseq}_{mseq}.jsonl')}
        frames = np.sort(rng.choice(np.array(sorted(rows)), N, replace=False))
        P = D.poses(qseq)
        for f in frames:
            Ta = np.asarray(rows[int(f)]['est']).reshape(4, 4)
            Tq = P[int(f)]
            te = float(np.linalg.norm(Ta[:3, 3] - Tq[:3, 3]))
            re = TC.rot_deg(Ta[:3, :3].T @ Tq[:3, :3])
            far = te > 15.0
            start = Tq if far else Ta
            j = int(trees[mseq].query(start[:3, 3])[1])            # the map scan that TC.one takes
            jobs.append((qseq, int(f), far, start, te, re))
            need += [(qseq, int(f)), (mseq, j)]
    todo = []
    for s, i in set(need):                                          # copies of the scans on the T9 (parallel)
        st = int(D.frames(s)['stamp'][i])
        g = RN.MIRROR / s / 'Ouster' / f'{st}.bin'
        if not g.exists():
            todo.append((D.ROOT / s / 'Ouster' / f'{st}.bin', g))
    RN.copy_list(todo)
    recs = []
    for k, (qseq, f, far, start, te, re) in enumerate(jobs):
        rec = TC.one(D, trees, qseq, f, 'far' if far else 'answer', '', start, te, re, threads=3)
        rec['start_b'] = 'truth' if far else 'ours_uf'
        recs.append(rec)
        if k % 100 == 0:
            print(qseq, k, f, f"te {te:.1f} same {rec['same']} off {np.hypot(rec['off_x'], rec['off_y']):.2f}", flush=True)
            pd.DataFrame(recs).to_parquet(out)
    pd.DataFrame(recs).to_parquet(out)
    print('done', len(recs), flush=True)


if __name__ == '__main__':
    main()
