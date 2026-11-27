"""Code-size ablation, table and plot (agent "desc", docs/sat_desc.md section 9).

    env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_size_report.py
Output: results/ds-size-summary.csv, fig/desc/size_first_causal.png, a markdown table on stdout.
"""
from __future__ import annotations

import json
import os
import re
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_lib as D  # noqa: E402
import ds_size as SZ  # noqa: E402

N_DENSE = 28_594_731
CORNERS_GB = 0.69                                       # dense corners with directions (count-set file)


def found(cell):
    return int(re.match(r'\s*(\d+)', str(cell)).group(1))


def main():
    sel = pd.read_csv(f'{D.RES}/ds-size-select.csv').set_index('code')
    summ = pd.read_csv(f'{D.RES}/ds-dev-summary.csv')
    rows = []
    for code, nb in SZ.CODES.items():
        r = summ[(summ.run == f'size-{code}') & (summ.part == 'all')]
        if not len(r):
            continue
        r = r.iloc[0]
        v = pd.read_csv(f'{D.RES}/ds-dev-size-{code}-vote.csv')
        thr = json.load(open(f'{D.RES}/ds-size-thr-{code}.json'))['thr']
        s = sel.loc[code]
        gb = CORNERS_GB + N_DENSE * nb / 1e9
        rows.append(dict(code=code, bytes=nb, true_kept8=s.true_kept8, true_kept64=s.true_kept64,
                         bits_at_80=s.bits_at_80, voting_M=v.cand_voting.median() / 1e6, true_in_list=r.true_in_list,
                         first_tail=r.first_tail, first_desc=r.first_desc, one_view=r.one_view, causal=r.causal,
                         later=r.later, control=f'{r.control_one_view} / {r.control_causal} / {r.control_later}',
                         thr=thr, map_gb_2460=gb, map_mb_km2=gb * 1e3 / 2460.0))
    df = pd.DataFrame(rows)
    df.to_csv(f'{D.RES}/ds-size-summary.csv', index=False)
    print('| Code | Bytes per corner | True kept at 1/8 / 1/64 | Bits at 80% | Voting candidates (M) | True place in the list '
          '| First (tail / code count) | One view | Causal | Later view | Control (one / causal / later) | Threshold | '
          'Map 2,460 km2 (GB) | MB per km2 |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for _, r in df.iterrows():
        print(f'| {r.code} | {r.bytes} | {r.true_kept8:.3f} / {r.true_kept64:.3f} | {r.bits_at_80:.1f} | {r.voting_M:.2f} | '
              f'{r.true_in_list} | {r.first_tail} / {r.first_desc} | {r.one_view} | {r.causal} | {r.later} | {r.control} | '
              f'{r.thr:.1f} | {r.map_gb_2460:.2f} | {r.map_mb_km2:.2f} |')
    C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for kind, mk, col in (('pca', 'o', C[0]), ('bin', 's', C[1]), ('other', '^', C[2])):
        m = df.code.str.startswith(kind) if kind != 'other' else ~df.code.str.match(r'(pca|bin)')
        g = df[m].sort_values('bytes')
        ax.plot(g.bytes, g.first_desc, marker=mk, color=col, lw=2 if kind != 'other' else 0, ms=7,
                label=f'true place first, {kind} codes' if kind != 'other' else 'true place first, raw / 4-bit / PQ')
        ax.plot(g.bytes, [found(c) for c in g.causal], marker=mk, color=col, lw=2 if kind != 'other' else 0, ms=7,
                ls='--', mfc='white', label=f'causal found, {kind} codes' if kind != 'other' else 'causal found, raw / 4-bit / PQ')
    ax.set_xscale('log', base=2)
    ax.set_xlabel('bytes per corner')
    ax.set_ylabel('tune queries (of 204)')
    ax.set_title('Code size against the result at 625 km2')
    ax.grid(True, color='#e6e5e0', lw=0.8)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    os.makedirs(D.FIG, exist_ok=True)
    fig.savefig(f'{D.FIG}/size_first_causal.png', dpi=150)


if __name__ == '__main__':
    main()
