"""ORACLE, post hoc (agent "devrun", docs/aerial_dev.md): how the counts of our method depend on the evaluation
offset. The answers stay; only the truth moves: by the 30% template offset instead of the 60% one, and without any
offset (the raw UAVScenes truth against the map frame). Reads results/dv-<seq>-perquery.csv (dx, dy = answer minus
truth with the offset used).

    env -u PYTHONPATH uv run python scripts/aerial/dv_offset_sens.py AMtown02 AMvalley01
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dv_common as DC  # noqa: E402


def main():
    for s in sys.argv[1:]:
        d = pd.read_csv(f'{DC.RES}/dv-{s}-perquery.csv')
        o = json.load(open(DC.offset_path(s)))
        alt = {'60% template (used)': np.zeros(2),
               '30% template': np.array(o['template_30']['offset_en']) - np.array(o['template_60']['offset_en']),
               'no offset (raw truth)': -np.array(o['shift_eval'])}
        for k, dl in alt.items():
            te = np.hypot(d.dx - dl[0], d.dy - dl[1])
            ok = (te <= 10) & (d.re <= 5)
            f = lambda c: int((d[c].astype(bool) & ok).sum())  # noqa: E731
            print(f'{s} {k} (truth moved by {dl.round(2).tolist()} m): first after the check {int(ok.sum())}; found: '
                  f'one view {f("one_view")}, causal {f("causal")}, later view {f("later")}')
        fo = d.causal.astype(bool) & d.true_first.astype(bool)
        print(f'  position error of the found answers (causal): median {d.te[fo].median():.2f} m, 90% '
              f'{d.te[fo].quantile(0.9):.2f} m, largest {d.te[fo].max():.2f} m')


if __name__ == '__main__':
    main()
