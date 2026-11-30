"""Round 8, part B2 (agent "desc"): the second geometric check (``aerial/check2.py``, defaults) on the first and the
best 10 hypotheses of the round-6 single-corner lists (every 5th query, in-map and control), 30,000 map corners per
km2 (strength not stored: 1). Score = the binomial tail of the check's count at 1 m (``t1``). The
threshold is fitted on the control lists only (tail rule 1e-3, ``ds_decide.tail_thr``); best 10: the hypothesis with
the highest score. Labels (evaluation only) on the refined pose: found 10 m and 5 deg, wrong place beyond 50 m.

    DS_EVERY=5 scripts/tools/mem_run.sh 10 env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_r8_check2.py
Output: results/ds-r8-check2.csv (per hypothesis) and results/ds-r8-check2-summary.csv.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_r3_reg  # noqa: E402

ds_r3_reg.register()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import ds_devio as DV  # noqa: E402
import ds_lib as D  # noqa: E402
from ds_decide import tail_thr  # noqa: E402
from ellipse_recog.aerial import check2 as C2  # noqa: E402
from ellipse_recog.aerial import pieces as PC  # noqa: E402

det, mp, half, K = 'harris05_d30k_ow4', 'big_d_harris05_d30k_ow4_z19', 12500.0, 10
mx = np.asarray(PC.box_landmarks(mp, half))[:, :2]
md = np.asarray(PC.box_dirs(mp, half, det), np.float64)
cmap = C2.CornerMap(mx, md, np.ones(len(mx)))
rows, key = [], None
CSV = f'{D.RES}/ds-r8-check2.csv'
for s in (() if os.path.exists(CSV) else ('AMvalley01', 'AMtown02', 'AMtown01-tune')):
    seq = DV.make_seq(s)
    for suf in ('', '-nim'):
        z = np.load(f'{D.RES}/ds-dev-ord-r6s-{s}{suf}-rts.npz')
        for k, f in enumerate(z['frame']):
            q80, qd = seq.points(int(f), det)
            q = q80 * seq.agl(int(f)) / 80.0
            for r in range(K):
                h = float(z['head'][k, r])
                if not np.isfinite(h):
                    continue
                o = C2.check2(q, qd, np.ones(len(q)), cmap, h, z['t'][k, r, :2])
                if key is None:
                    key = 't1'                     # binomial tail of the count at 1 m (check2 names it t<radius>)
                    print('check2 keys:', sorted(o), '-> score', key, flush=True)
                rows.append(dict(seq=s, list=suf or 'in-map', frame=int(f), rank=r, score=float(o[key]), head=o['head'],
                                 tx=o['tx'], ty=o['ty']))
    print(s, 'done', flush=True)
df = pd.read_csv(CSV) if not rows else pd.DataFrame(rows)
if rows:
    df.to_csv(CSV, index=False)
out = []
for s in ('AMvalley01', 'AMtown02', 'AMtown01-tune'):
    seq = DV.make_seq(s)
    for N in (1, 10):
        sc = {}
        for lst in ('in-map', '-nim'):
            g = df[(df.seq == s) & (df.list == lst) & (df['rank'] < N)]
            sc[lst] = g.loc[g.groupby('frame').score.idxmax()].set_index('frame')
        c = df[(df.seq == s) & (df.list == '-nim') & (df['rank'] < N)].pivot(index='frame', columns='rank', values='score')
        S = c.to_numpy()
        thr = tail_thr(np.nan_to_num(S, nan=-np.inf), np.isfinite(S), np.arange(len(S)), N)
        best = sc['in-map']
        acc = best.score > thr
        te = np.array([np.hypot(*(np.array([r['tx'], r['ty']]) - np.asarray(seq.truth(int(fr))[1])[:2])) for fr, r in best.iterrows()])
        dh = np.array([np.degrees(abs((r['head'] - DV.heading(np.asarray(seq.truth(int(fr))[0])) + np.pi) % (2 * np.pi) - np.pi))
                       for fr, r in best.iterrows()])
        tf = (te <= 10.0) & (dh <= 5.0)
        out.append(dict(flight=s, best=N, queries=len(seq.frames), threshold=thr, found=int((acc & tf).sum()),
                        near=int((acc & ~tf & (te <= 50.0)).sum()), wrong=int((acc & (te > 50.0)).sum()),
                        control=int((sc['-nim'].score > thr).sum())))
o = pd.DataFrame(out)
o.to_csv(f'{D.RES}/ds-r8-check2-summary.csv', index=False)
print(o.to_string(index=False))
