"""The timing rows of one or more sets, one process per row, inside one exclusive GPU lock (called by timing.sh).

  timing_inner.py <tag> <set[,set...]> <row> [<row> ...]      rows: ours, ours_acc, bev, sc; a trailing '+' adds OPTS;
                                                             ':gpuh' sets the front-end of a row
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    tag, sets, rows = sys.argv[1], sys.argv[2].split(','), sys.argv[3:]
    opts = os.environ.get('OPTS', '')
    n, reps = os.environ.get('N', '400'), os.environ.get('REPS', '3')
    for s, r in ((s, r) for s in sets for r in rows):
        r, _, rfe = r.partition(':')                        # 'ours+:gpuh': the front-end of this row
        base = r.rstrip('+')
        o = ['--opts', opts] if r.endswith('+') and opts else []
        fe = rfe or os.environ.get('FE', 'gpu')
        a = {'ours': ['ours', '--fe', fe, '--engine', 'subf', *o],
             'ours_acc': ['ours', '--fe', fe, '--engine', 'subf', '--acc', *o],
             'bev': ['bev'], 'sc': ['sc']}[base]
        print(f'== {s} {r} {time.strftime("%T")}', flush=True)
        subprocess.run([sys.executable, str(HERE / 'chain.py'), *a, '--set', s, '--n', n, '--reps', reps, '--tag', tag],
                       check=False)


if __name__ == '__main__':
    main()
