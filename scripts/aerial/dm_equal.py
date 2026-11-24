"""True tuples at EQUAL chance candidates per query (brief "dims", the lead's question of 2026-11-24 23:00): for every
construction (query take q, map take m; tags tk_q<q>m<m> of ``dm_takes.sh``) and key variant, the oracle true tuples
(median per query, all 204 tune queries) and the votes of the true bin against the chance candidates per query and km2
(51 queries x 3 sample blocks), over the tolerances; then the true count interpolated (log-linear in the candidates,
along the metric tolerance at 10 and at 15 deg) at the candidates of the reference (3 points + 3 directions, take
8/8, 2.5 m, 10 deg).

    env -u PYTHONPATH uv run python scripts/aerial/dm_equal.py
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dm_study import VARIANTS  # noqa: E402

from ellipse_recog.aerial.data import OUT  # noqa: E402

D = f'{OUT}/diag'


def chance_table(tag):
    rows = []
    for f in sorted(glob.glob(f'{D}/dm_chance_{tag}/b*.npz')):
        res = np.load(f, allow_pickle=True)['res'][0]
        for k, v in res.items():
            if k[0] == 'cand':
                rows.append(dict(variant=k[1], r=k[2], a=k[3], q=k[4], block=os.path.basename(f), cand=v))
    if not rows:
        return None
    c = pd.DataFrame(rows)
    return c.groupby(['variant', 'r', 'a']).cand.mean().rename('cand_km2').reset_index()


def main():
    out = []
    for tdir in sorted(glob.glob(f'{D}/dm_chance_tk_q*m*')):
        tag = os.path.basename(tdir)[len('dm_chance_'):]
        tf = f'{D}/dm_true_{tag}.csv'
        if not os.path.exists(tf) and tag.endswith('k4'):    # a chance run of one family (tag suffix)
            tf = f'{D}/dm_true_{tag[:-2]}.csv'
        c = chance_table(tag)
        if c is None or not os.path.exists(tf):
            continue
        T = pd.read_csv(tf)
        t = T.groupby(['variant', 'r', 'a']).agg(true_med=('in_tol', 'median'), votes_med=('votes_true', 'median'),
                                                 votes_found=('votes_true', lambda s: s[T.loc[s.index, 'in300']].median()),
                                                 formed=('formed', 'median'), capped=('capped', 'median'),
                                                 q_with_true=('in_tol', lambda s: int((s > 0).sum()))).reset_index()
        x = t.merge(c, on=['variant', 'r', 'a'])
        x['tag'] = tag
        out.append(x)
    if not out:
        print('no data yet')
        return
    df = pd.concat(out)
    df['numbers'] = df.variant.map(lambda v: VARIANTS[v][2])
    df.to_csv(f'{D}/dm_equal_all.csv', index=False)
    ref = df[(df.tag == 'tk_q8m8') & (df.variant == 'k3_d3') & (df.r == 2.5) & (df.a == 10.0)]
    if not len(ref):
        print('reference not there yet')
        return
    cref = float(ref.cand_km2.iloc[0])
    print(f'reference k3_d3 q8 m8 2.5 m 10 deg: {cref:.0f} candidates per query and km2 '
          f'({cref * 2460 / 1e6:.1f} M at 2,460 km2), true median {float(ref.true_med.iloc[0]):.1f}, '
          f'true-bin votes median {float(ref.votes_med.iloc[0]):.1f}')
    rows = []
    for (tag, v, a), g in df.groupby(['tag', 'variant', 'a']):
        g = g.sort_values('cand_km2')
        g = g[g.cand_km2 > 0]
        if len(g) < 2:
            continue
        lc = np.log(g.cand_km2.to_numpy())
        if not (lc.min() <= np.log(cref) <= lc.max()):
            inside = False
            # outside the measured range: nearest end (marked)
            j = 0 if np.log(cref) < lc.min() else len(g) - 1
            tr, vt, rr = g.true_med.iloc[j], g.votes_med.iloc[j], g.r.iloc[j]
        else:
            inside = True
            tr = float(np.interp(np.log(cref), lc, g.true_med.to_numpy()))
            vt = float(np.interp(np.log(cref), lc, g.votes_med.to_numpy()))
            rr = float(np.interp(np.log(cref), lc, g.r.to_numpy()))
        rows.append(dict(tag=tag, variant=v, numbers=VARIANTS[v][2], a=a, r_at_ref=rr, true_at_ref=tr,
                         votes_at_ref=vt, in_range=inside))
    e = pd.DataFrame(rows).sort_values('true_at_ref', ascending=False)
    e.to_csv(f'{D}/dm_equal_at_ref.csv', index=False)
    pd.set_option('display.width', 200)
    print(e.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
