"""Check of the vote model against the engine's pairs (brief "dims", the lead's question of 2026-11-25 01:10): the
measured true-bin votes and 512th-bin votes of the engine (``results/tk-votes-<tag>.csv``, agent "tuples", form
k2-rel01-key) against the model (true pass ``--true``, chance pass ``--chance``), crossed: model votes against the
measured threshold and measured votes against the modelled threshold. ORACLE true side.

    env -u PYTHONPATH uv run python scripts/aerial/dm_pairs_check.py --true tk_q8m8 --chance a_own --variant k2_d2 \
        --engine tk-votes-tk_h12500_p5_k2-rel01-key
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dm_vote as V  # noqa: E402

from ellipse_recog.aerial.data import OUT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--true', required=True)
    ap.add_argument('--chance', required=True)
    ap.add_argument('--variant', default='k2_d2')
    ap.add_argument('--r', type=float, default=2.5)
    ap.add_argument('--a', type=float, default=10.0)
    ap.add_argument('--engine', required=True)
    a = ap.parse_args()
    E = pd.read_csv(f'{OUT}/results/{a.engine}.csv').set_index('frame')
    T = pd.read_csv(f'{OUT}/diag/dm_true_{a.true}.csv')
    T = T[(T.variant == a.variant) & (T.r == a.r) & (T.a == a.a)].set_index('frame')
    R, _ = V.load_chance(a.chance)
    qids = sorted({k[-1] for res in R for k in res if k[0] == 'cand'})
    frames = pd.read_csv(f'{OUT}/results/{V.REF}.csv').frame.astype(int).to_numpy()
    rows = []
    for qi, fr in enumerate(frames):
        if fr not in E.index or fr not in T.index:
            continue
        qs = qids[int(np.argmin(np.abs(np.array(qids) - qi)))]
        nb, vmin, allv = V.tail_counts(R, a.variant, a.r, a.a, qs)
        mv, ev = int(T.loc[fr, 'votes_true']), int(E.loc[fr, 'votes_true'])
        rows.append(dict(frame=fr, m_votes=mv, e_votes=ev, m_last=V.threshold(nb, vmin, allv),
                         e_last=int(E.loc[fr, 'votes_last']), e_verified=bool(E.loc[fr, 'verified']),
                         m_verified=bool(V.verified(mv, nb, vmin, allv)[0]),
                         ev_mthr=bool(V.verified(ev, nb, vmin, allv)[0])))
    d = pd.DataFrame(rows)
    print(f'{a.variant} {a.r} m {a.a} deg, {len(d)} queries, {len(R)} blocks')
    print(f'true-bin votes: model median {d.m_votes.median()}, engine {d.e_votes.median()}; '
          f'512th bin: model median {d.m_last.median()}, engine {d.e_last.median()}')
    print(f'verified: engine {int(d.e_verified.sum())}; model {int(d.m_verified.sum())}; '
          f'model votes > engine 512th bin: {int((d.m_votes > d.e_last).sum())}; '
          f'engine votes with the model threshold: {int(d.ev_mthr.sum())}')
    print('512th bin model - engine: quantiles', np.percentile(d.m_last - d.e_last, [10, 25, 50, 75, 90]))
    d.to_csv(f'{OUT}/diag/dm_pairs_check_{a.engine}.csv', index=False)


if __name__ == '__main__':
    main()
