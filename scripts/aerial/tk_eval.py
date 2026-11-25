"""Global step and per-query files of a k-tuple run (brief "tuples"): ``pc_eval.evaluate`` unchanged, run ids tk-...

    env -u PYTHONPATH uv run python scripts/aerial/tk_eval.py --tag <tag> --run tk-tune-<map>-<form> [--B 8 512]
        [--drop-flight] [--nhyp 1000 --only-hyp]

Writes results/<run>-g<B>-s<strip>[-nim].csv and .json (B = 8: today's rule), pc-hyp-<run>... (100) or
pc-hyp1000-<run>... (1,000, count order) as ``pc_eval.py`` does.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pc_eval import evaluate, flight_pieces  # noqa: E402
from run import load_config  # noqa: E402

from ellipse_recog.aerial.data import OUT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--B', type=int, nargs='+', default=[8, 512])
    ap.add_argument('--strips', type=int, nargs='+', default=None)
    ap.add_argument('--drop-flight', action='store_true')
    ap.add_argument('--nhyp', type=int, default=100)
    ap.add_argument('--only-hyp', action='store_true')
    a = ap.parse_args()
    if not a.run.startswith(('tk-', 'r3-')):          # r3-: the held-out runs of 2026-11-25 (brief report3)
        raise SystemExit('run ids start with tk- or r3-')
    rdir = f'{OUT}/pieces_runs/{a.tag}'
    meta = json.load(open(f'{rdir}/meta.json'))
    part = meta.get('part', 'tune')
    if part not in ('tune', 'report') or (part == 'report') != ('-report-' in a.run) or \
            (part == 'report') != a.run.startswith('r3-'):
        raise SystemExit(f'part {part} of the run against the run id {a.run}: report-part runs only as r3-report-...')
    cfg, run = load_config(meta['config'])
    drop = flight_pieces(meta) if a.drop_flight else set()
    for st in a.strips if a.strips is not None else meta['strips']:
        for B in a.B:
            if B > meta['B']:
                continue
            rid = f'{a.run}-g{B}-s{st}' + ('-nim' if a.drop_flight else '')
            df, s = evaluate(rdir, st, B, cfg, run, rid, drop, nhyp=a.nhyp, only_hyp=a.only_hyp)
            print(f"{rid}: found {s['found']} near {s['near']} wrong {s['wrong_place']} answered {s['answered']} "
                  f"true top {s['true_group_top']} any {s['true_group_any']} cand med {s['candidates_median']:.3g} "
                  f"ms med {s['engine_ms_median']:.0f}", flush=True)


if __name__ == '__main__':
    main()
