"""Choose the two free values of the Commerge front part on Glen Shields validation (not on the freeway).

Values: the SOLiD similarity of the top-1 keyframe (`sim`) and the KISS-Matcher inlier count (`inliers`); a query is
answered if both pass. Rule (written before the first look at the sweep): among all pairs of thresholds (every
observed value of each), keep those with no wrong-place answer (beyond 15 m) among the 414 in-map validation queries
(sets A, B, B2, C, D) and no answer among the 109 not-in-map validation queries (set E); take the pair with the most
found (2 m, 5 deg, pose after KISS-Matcher); ties: the larger inlier threshold, then the larger similarity threshold.
Writes data/work/demos/commerge/thresholds.json and tables/cm-thresholds-sweep.csv.

    env -u PYTHONPATH uv run python scripts/commerge/cm_thresholds.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import cm_eval as E  # noqa: E402
import cm_lib as L  # noqa: E402


def main():
    t = E.evaluate('gs-val', 'gs-val', {'sim': -1.0, 'inliers': 0})
    inmap = t.set.isin(['A', 'B', 'B2', 'C', 'D']).values
    absent = (t.set == 'E').values
    ok = (t.reg_ok == 1).values
    found = ok & (t.te_kiss <= 2).values & (t.re_kiss <= 5).values
    wrong = ok & ~(t.te_kiss <= 15).values
    sim = t.sim1.values
    inl = t.inliers.values
    S = np.unique(np.r_[sim[ok], 1.01])
    I = np.unique(np.r_[inl[ok], 10 ** 9])
    rows = []
    for ti in I:
        a_i = ok & (inl >= ti)
        A = a_i[None, :] & (sim[None, :] >= S[:, None])          # (n_sim, n_query)
        rows.append(pd.DataFrame({
            'inliers': ti, 'sim': S,
            'found': (A & found & inmap).sum(1), 'near': (A & ~found & ~wrong & inmap).sum(1),
            'wrong': (A & wrong & inmap).sum(1), 'absent_answered': (A & absent).sum(1),
            'answered_inmap': (A & inmap).sum(1)}))
    sw = pd.concat(rows, ignore_index=True)
    safe = sw[(sw.wrong == 0) & (sw.absent_answered == 0)]
    best = safe.sort_values(['found', 'inliers', 'sim'], ascending=False).iloc[0]
    thr = {'sim': float(best.sim), 'inliers': int(best.inliers), 'rule': __doc__.split('\n')[3:8],
           'validation': {k: int(best[k]) for k in ['found', 'near', 'wrong', 'absent_answered']},
           'in_map': int(inmap.sum()), 'not_in_map': int(absent.sum()),
           'found_any_threshold': int((found & inmap).sum())}
    (L.WORK / 'thresholds.json').write_text(json.dumps(thr, indent=1))
    out = L.WORK / 'tables' / 'cm-thresholds-sweep.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    # keep the Pareto front (most found for each number of false answers) to keep the file small
    sw['false'] = sw.wrong + sw.absent_answered
    front = sw.sort_values(['false', 'found'], ascending=[True, False]).groupby('false').head(1)
    front.to_csv(out, index=False)
    print(json.dumps(thr, indent=1))
    print(front.head(15).to_string(index=False))


if __name__ == '__main__':
    main()
