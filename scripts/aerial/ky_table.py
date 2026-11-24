"""Table of piece runs (agent "key"; tune part only): found / near / wrong place by today's rule at 8 bins per piece and
the answers on the not-in-map control (the flight pieces left out), from the per-query CSVs of pc_eval; ORACLE: the
true group among the first 1 / 5 / 20 / 100 / 300 / 1,000 merged hypotheses in count order and in tail order (pc_order,
recomputed here from the stored groups); costs per query (medians, sums over the pieces) from the piece files.

    env -u PYTHONPATH uv run python scripts/aerial/ky_table.py <tag>:<run id> ...
"""
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

WORK = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
RES = f'{WORK}/demos/aerial/results'
RUNS = f'{WORK}/demos/aerial/pieces_runs'
LOGS = f'{WORK}/demos/aerial/pieces_logs'


def counts(path):
    d = pd.read_csv(path)
    return {k: int(d[k].astype(bool).sum()) if k in d else -1 for k in ('found', 'near', 'wrong_place', 'answered')}


def coverage_from_log(tag):
    """The last 'B=512: count ... | tail ...' line of the evaluation log of the tag (pc_order)."""
    f = f'{LOGS}/eval_{tag}.log'
    if not os.path.exists(f):
        return None
    lines = [ln for ln in open(f) if 'B=512: count' in ln and ln.startswith(tag)]
    if not lines:
        return None
    ln = lines[-1]
    out = {}
    for name in ('count', 'tail'):
        m = re.search(rf'{name} ([0-9/]+)', ln)
        out[name] = m.group(1) if m else ''
    return out


def costs(tag, st):
    fs = sorted(glob.glob(f'{RUNS}/{tag}/s{st}/[0-9][0-9][0-9][0-9].npz'))
    acc = {k: [] for k in ('candidates', 'candidates_dir', 'ms', 'ms_vote', 'ms_choose', 'ms_verify')}
    peak, loads = [], []
    for f in fs:
        z = np.load(f)
        for k in acc:
            acc[k].append(np.asarray(z[k], np.float64))
        peak.append(np.asarray(z['gpu_peak'], np.float64))
        loads.append(float(json.loads(str(z['info'])).get('load_s', np.nan)))
    out = {k: float(np.median(np.sum(v, 0))) for k, v in acc.items()}
    out['gpu_peak_mb'] = float(np.max(peak)) if peak else np.nan
    out['load_s_sum'] = float(np.nansum(loads))
    out['pieces'] = len(fs)
    return out


def main():
    rows = []
    for arg in sys.argv[1:]:
        tag, run = arg.split(':')
        st = sorted(int(d[1:]) for d in os.listdir(f'{RUNS}/{tag}') if d.startswith('s'))[0]
        r = dict(tag=tag)
        f8 = f'{RES}/{run}-g8-s{st}.csv'
        if os.path.exists(f8):
            c = counts(f8)
            r.update(found=c['found'], near=c['near'], wrong=c['wrong_place'])
        nim = sorted(glob.glob(f'{RES}/{run}-g8-s{st}-nim.csv')) + sorted(glob.glob(f'{RES}/{run}-nim-g8-s{st}.csv'))
        if nim:
            r['control_answers'] = counts(nim[0])['answered']
        cov = coverage_from_log(tag)
        if cov:
            r['count_order_1/5/20/100/300/1000'] = cov['count']
            r['tail_order_1/5/20/100/300/1000'] = cov['tail']
        r.update({k: (round(v, 3) if isinstance(v, float) else v) for k, v in costs(tag, st).items()})
        rows.append(r)
    df = pd.DataFrame(rows)
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(df.to_string(index=False))


if __name__ == '__main__':
    main()
