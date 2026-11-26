"""Tables of the agent "desc" (docs/sat_desc.md) from the stored result files; no truth is read except through the
labels already in the result files.

    env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_table.py
Output: results/ds-decide-summary.csv (one row per decision run and threshold kind) and a table on stdout.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_lib as D  # noqa: E402


def main():
    rows = []
    for f in sorted(glob.glob(f'{D.RES}/ds-decide-*.json')):
        tag = os.path.basename(f)[len('ds-decide-'):-5]
        info = json.load(open(f))
        rs = pd.read_csv(f'{D.RES}/ds-rs-{info["list"]}-k{info["keep"]}.csv') if os.path.exists(
            f'{D.RES}/ds-rs-{info["list"]}-k{info["keep"]}.csv') else None
        base = dict(tag=tag, list=info['list'], keep=info['keep'], thr=info['thr'])
        if rs is not None:
            for o in ('stored', 'tail_desc'):
                rk = rs[f'rank_{o}']
                base[f'{o}_first'] = int((rk == 0).sum())
                base[f'{o}_in20'] = int(((rk >= 0) & (rk < 20)).sum())
                base[f'{o}_in300'] = int(((rk >= 0) & (rk < 300)).sum())
        for kind in ('all', 'halves'):
            r = dict(base, thr_kind=kind)
            if kind == 'all':
                ok = True
                for direction in ('past', 'both'):
                    p = f'{D.RES}/ni-{tag}-all.json'
                    if not os.path.exists(p):
                        ok = False
                        break
                    j = json.load(open(p))[direction]
                    for rule, key in (('one_view', 'one'), ('union', direction)):
                        c = j[rule]
                        r[key] = f"{c['found']} / {c['near']} / {c['wrong']} / {c['control']}"
                if not ok:
                    continue
            else:
                if 'halves_counts' not in info:
                    continue
                h = info['halves_counts']
                for rule, key in (('past/one_view', 'one'), ('past/accepted', 'past'), ('both/accepted', 'both')):
                    c = h[rule]
                    r[key] = f"{c['found']} / {c['near']} / {c['wrong']} / {c['control']}"
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(f'{D.RES}/ds-decide-summary.csv', index=False)
    pd.set_option('display.width', 250)
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
