"""Vote test of two constructions on the SAME sample blocks (brief "dims"): the predicted verified queries of each
(true tag, chance tag, variant) restricted to the blocks both chance runs hold. ORACLE true side.

    env -u PYTHONPATH uv run python scripts/aerial/dm_compare.py --runs tl_k3:tl_k3 tk_q12m12c0:v_q12c0 --variant k3_d3
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dm_vote as V  # noqa: E402

from ellipse_recog.aerial.data import OUT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True, help='true_tag:chance_tag')
    ap.add_argument('--variant', default='k3_d3')
    a = ap.parse_args()
    blocks = None
    for r in a.runs:
        b = {os.path.basename(f) for f in glob.glob(f'{OUT}/diag/dm_chance_{r.split(":")[1]}/b*.npz')}
        blocks = b if blocks is None else blocks & b
    blocks = sorted(blocks)
    frames = pd.read_csv(f'{OUT}/results/{V.REF}.csv').frame.astype(int).to_numpy()
    rows = []
    for r in a.runs:
        tt_tag, ch_tag = r.split(':')
        T = pd.read_csv(f'{OUT}/diag/dm_true_{tt_tag}.csv')
        R = [np.load(f'{OUT}/diag/dm_chance_{ch_tag}/{b}', allow_pickle=True)['res'][0] for b in blocks]
        qids = sorted({k[-1] for res in R for k in res if k[0] == 'cand'})
        for (r_, an), tt in T[T.variant == a.variant].groupby(['r', 'a']):
            if not any(('chosen', a.variant, r_, an, qids[0]) in res for res in R):
                continue
            tt = tt.set_index('frame')
            ver = {512: 0, 2048: 0}
            thr = []
            for qi, fr in enumerate(frames):
                qs = qids[int(np.argmin(np.abs(np.array(qids) - qi)))]
                nb, vmin, allv = V.tail_counts(R, a.variant, r_, an, qs)
                for B in ver:
                    ver[B] += int(V.verified(int(tt.loc[fr, 'votes_true']), nb, vmin, allv, B)[0])
                thr.append(V.threshold(nb, vmin, allv))
            cand = np.mean([[res.get(('cand', a.variant, r_, an, q), np.nan) for res in R] for q in qids])
            rows.append(dict(run=r, r=r_, a=an, blocks=len(R), queries=len(qids), cand_km2=cand,
                             cand_2460_M=cand * 2460 / 1e6, bin512=float(np.nanmedian(thr)),
                             votes_found=float(tt[tt.in300].votes_true.median()),
                             votes_lost=float(tt[~tt.in300].votes_true.median()),
                             verified_512=ver[512], verified_2048=ver[2048]))
    df = pd.DataFrame(rows)
    pd.set_option('display.width', 200)
    print('blocks:', blocks)
    print(df.round(1).to_string(index=False))
    df.to_csv(f'{OUT}/diag/dm_compare_{"_".join(x.replace(":", "-") for x in a.runs)}.csv', index=False)


if __name__ == '__main__':
    main()
