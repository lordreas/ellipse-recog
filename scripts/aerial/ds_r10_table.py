"""Round 10: summary of the runs (docs/sat_corner_cost.md), recounted from the stored files.

    env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_r10_table.py r10-ex:AMvalley01 r10-q400:AMvalley01 ...
Writes results/ds-r10-summary.csv and prints a Markdown table.
"""
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_lib as D  # noqa: E402


def outcome(s):
    c = s.value_counts()
    return ' / '.join(str(int(c.get(k, 0))) for k in ('found', 'near', 'wrong', 'no answer'))


def row(run, seq):
    q = pd.read_csv(f'{D.RES}/ds-r3-{run}-{seq}-queries.csv')
    v = pd.read_csv(f'{D.RES}/ds-dev-{run}-{seq}-vote.csv')
    log = open(f'{D.DESC}/logs/{run}-{seq}-chain.log').read()
    wall = float(re.findall(rf'{run}-{seq}: code count ([0-9.]+) s', log)[-1])   # code count of the main list only
    return dict(run=run, seq=seq, queries=len(q), true_300=int(q.true_in_300.sum()), true_first=int(q.true_first.sum()),
                one_view=outcome(q.one_view_outcome), causal=outcome(q.causal_outcome),
                control=int(q.control_causal.sum()), ms_vote_stage=round(v.ms.median()),
                ms_match=round(v.ms_match.median()), ms_vote=round(v.ms_vote.median()),
                ms_verify=round(wall / len(q) * 1e3), m_matches=round(v.n_match.median() / 1e6, 1))


def main():
    rows = [row(*x.split(':')) for x in sys.argv[1:]]
    df = pd.DataFrame(rows)
    p = f'{D.RES}/ds-r10-summary.csv'
    if os.path.exists(p):
        old = pd.read_csv(p)
        old = old[~old.set_index(['run', 'seq']).index.isin(df.set_index(['run', 'seq']).index)]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(p, index=False)
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
