"""Round 4, part A report (agent "desc", docs/sat_desc.md section 11): the frozen round-3 variant on HKisland01,
HKisland_GNSS01 and the even VPAIR segments, beside the old variant and the learned baseline of the devrun agent
(``data/work/demos/aerial_dev/results/dv-<flight>-perquery.csv``, read only).

    env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_r4_report.py
Labels: found = within 10 m and 5 deg (``sq_eval``); wrong place = beyond 50 m; near between.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_lib as D  # noqa: E402

DEVRES = '/home/leonard/git/ellipse-recog/data/work/demos/aerial_dev/results'
FLIGHTS = [('HKisland01', 'causal'), ('HKisland_GNSS01', 'causal'), ('VPAIR-even', 'one_view')]


def outcome(d, acc):
    f = acc & d.true_first
    w = acc & ~d.true_first & (d.te > 50.0)
    n = acc & ~f & ~w
    return f'{int(f.sum())} / {int(n.sum())} / {int(w.sum())} / {int((~acc).sum())}'


def main():
    rows, bands = [], []
    for seq, main_rule in FLIGHTS:
        d = pd.read_csv(f'{D.RES}/ds-r4-{seq}-queries.csv')
        v = pd.read_csv(f'{D.RES}/ds-dev-r4-{seq}-vote.csv')
        b = pd.read_csv(f'{DEVRES}/dv-{seq}-perquery.csv').set_index('frame').loc[d.frame]
        ours = (d[main_rule] & d.true_first).to_numpy()
        base = b.lr100_found.astype(bool).to_numpy()
        r = dict(flight=seq, queries=len(d), main=main_rule, in_list=int((v.rank_tail >= 0).sum()),
                 in_300=int(d.true_in_300.sum()), first=int(d.true_first.sum()),
                 one_view=outcome(d, d.one_view), causal=outcome(d, d.causal),
                 control_one_view=int((d.control_p_first < 1e-7).sum()), control_causal=int(d.control_causal.sum()),
                 overlap=f'{int((ours & base).sum())} / {int((~ours & base).sum())} / {int((ours & ~base).sum())} / '
                         f'{int((~ours & ~base).sum())}',
                 lookup_G=float(v.candidates.median()) / 1e9, voting_M=float(v.cand_desc.median()) / 1e6,
                 s_per_query=float(v.ms.median()) / 1e3, corners=float(np.median(v.get('n_q', pd.Series([np.nan])))))
        rows.append(r)
        if 'segment' in b:
            key = b.segment.to_numpy()
            names = [(f'segment {s}', key == s) for s in sorted(set(key))]
        else:
            ls = b.land_share.to_numpy()
            edges = [(0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01)]
            names = [(f'land {lo:.2f}-{min(hi, 1):.2f}', (ls >= lo) & (ls < hi)) for lo, hi in edges]
        for nm, m in names:
            bands.append(dict(flight=seq, band=nm, queries=int(m.sum()), ours=int(ours[m].sum()), baseline=int(base[m].sum()),
                              in_300=int(d.true_in_300.to_numpy()[m].sum())))
    df = pd.DataFrame(rows)
    df.to_csv(f'{D.RES}/ds-r4-summary.csv', index=False)
    pd.DataFrame(bands).to_csv(f'{D.RES}/ds-r4-bands.csv', index=False)
    print(df.drop(columns=['corners']).to_string(index=False))
    print(pd.DataFrame(bands).to_string(index=False))


if __name__ == '__main__':
    main()
