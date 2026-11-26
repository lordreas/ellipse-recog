"""Markdown tables of the new-flight round (agent "desc", docs/sat_desc.md section 8) from the stored result files:
this variant (``results/ds-dev-summary.csv``), the reference variant and the learned baseline of the agent "devrun"
(``data/work/demos/aerial_dev/results/dv-summary.csv``, read only) and the transfer check
(``results/ds-dev-transfer-summary.csv``).

    env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_dev_report.py
"""
from __future__ import annotations

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_devio as DV  # noqa: E402
import ds_lib as D  # noqa: E402


def main():
    s = pd.read_csv(f'{D.RES}/ds-dev-summary.csv')
    print('| Flight (queries) | Variant | True place in the list | First (tail order) | First (code count) | One view | '
          'Causal | A later view allowed | Control answers (one view / causal / later) |')
    print('|---|---|---|---|---|---|---|---|---|')
    names = {'chk-tune-d12f8': 'AMtown01 tune', 'AMtown02-d12f8': 'AMtown02', 'AMvalley01-d12f8': 'AMvalley01'}
    for run, fl in names.items():
        r = s[(s.run == run) & (s.part == 'all')]
        if not len(r):
            continue
        r = r.iloc[0]
        print(f'| {fl} ({r.queries}) | dense vote + code test + code count (frozen) | {r.true_in_list} | {r.first_tail} | '
              f'{r.first_desc} | {r.one_view} | {r.causal} | {r.later} | {r.control_one_view} / {r.control_causal} / '
              f'{r.control_later} |')
    p = f'{DV.DEV}/results/dv-summary.csv'
    if os.path.exists(p):
        d = pd.read_csv(p)
        for fl, g in d.groupby('flight'):
            for meth, gg in g.groupby('method'):
                lst = gg[gg.rule == 'lists']
                cells = {}
                for _, r in gg.iterrows():
                    if r.rule != 'lists':
                        cells[r.rule] = f'{int(r.found)} / {int(r.near)} / {int(r.wrong)} / {int(r.none)}' + \
                            (f' (control {int(r.control)})' if pd.notna(r.control) else '')
                tl = lst.iloc[0] if len(lst) else None
                print(f'| {fl} ({int(gg.queries.iloc[0])}) | devrun: {meth} | '
                      f'{"" if tl is None else int(tl.true_in_300)} (best 300) | {"" if tl is None else int(tl.first_count)} | '
                      f'{"" if tl is None else int(tl.first_check)} (after the second check) | {cells.get("one", "")} | '
                      f'{cells.get("causal", "")} | {cells.get("later", "")} | |')
    print()
    b = s[s.part != 'all']
    if len(b):
        print('| Part | Queries | True place in the list | First (code count) | One view | Causal | Later view | Control (one view) |')
        print('|---|---|---|---|---|---|---|---|')
        for _, r in b.iterrows():
            print(f'| {r.run} {r.part} | {r.queries} | {r.true_in_list} | {r.first_desc} | {r.one_view} | {r.causal} | '
                  f'{r.later} | {r.control_one_view} |')
    p = f'{D.RES}/ds-dev-transfer-summary.csv'
    if os.path.exists(p):
        t = pd.read_csv(p)
        print()
        print(t.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
