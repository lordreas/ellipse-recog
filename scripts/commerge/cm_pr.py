"""Their place-recognition metrics (paper Table 10) for the SOLiD retrieval of the front part: Recall@1, AUC of
precision over recall and F1 max, with the 5 m true-match rule. A query's top 1 is a true positive if it lies within
5 m of the true position; queries are ranked by their top-1 SOLiD similarity; recall = TP / N_GT (queries with a map
keyframe within 5 m), precision = TP / (TP + FP) among the queries above the similarity threshold.

    env -u PYTHONPATH uv run python scripts/commerge/cm_pr.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import cm_lib as L  # noqa: E402

T = L.WORK / 'tables'


def pr(t: pd.DataFrame) -> tuple[float, float, float, int]:
    t = t[t.top1.notna()] if 'top1' in t else t
    n_gt = int(t.gt_5.sum())
    o = t.sort_values('sim1', ascending=False)
    tp = np.cumsum((o.r1_5 == 1).values)
    fp = np.cumsum((o.r1_5 == 0).values)
    prec = tp / (tp + fp)
    rec = tp / max(n_gt, 1)
    auc = float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
    f1 = float(np.max(np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)))
    r1 = float(((t.r1_5 == 1) & (t.gt_5 == 1)).sum() / max(n_gt, 1))
    return r1, auc, f1, n_gt


def main():
    rows = []
    for name, f in [('freeway, same direction', 'cm-fw-same.csv'), ('freeway, opposite direction', 'cm-fw-opp.csv'),
                    ('Glen Shields validation (in map)', 'cm-gs-val.csv'),
                    ('Venman V-01 -> V-02', 'cm-mcd-venman_V-01-venman_V-02.csv'),
                    ('Venman V-02 -> V-03', 'cm-mcd-venman_V-02-venman_V-03.csv'),
                    ('MCD NTU 01-02, single sweep', 'cm-mcd-ntu_day_01-ntu_day_02.csv'),
                    ('MCD NTU 01-10, single sweep', 'cm-mcd-ntu_day_01-ntu_day_10.csv'),
                    ('MCD NTU 01-02, 5 sweeps (ORACLE odometry)', 'cm-mcd-ntu_day_01-ntu_day_02_acc5.csv'),
                    ('MCD NTU 01-10, 5 sweeps (ORACLE odometry)', 'cm-mcd-ntu_day_01-ntu_day_10_acc5.csv')]:
        p = T / f
        if not p.exists():
            continue
        t = pd.read_csv(p, dtype={'uid': str})
        if 'set' in t:
            t = t[t.set != 'E']
        r1, auc, f1, n = pr(t)
        rows.append(f'| {name} | {n} | {r1:.3f} | {auc:.3f} | {f1:.3f} |')
    txt = '\n'.join(['| Queries | N_GT (a map keyframe within 5 m) | Recall@1 | AUC | F1 max |', '|---|---|---|---|---|']
                    + rows)
    (T / 'cm-pr.md').write_text(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
