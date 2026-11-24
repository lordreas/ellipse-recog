"""Per-query CSVs and hypothesis lists of a level-2 run (``lv_run.py``) with the global step of ``pc_eval.py``.

    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/aerial/lv_eval.py --tag lv_h5000_c3t8z \
        --run lv-tune-B5km-single-c3t8z [--B 8 32 128 512] [--nhyp 100 1000] [--drop-flight]

Writes results/<run>-g<B>-s0[-nim].csv and .json, pc-hyp-<run>-g<B>-s0.npz (100) and pc-hyp1000-<run>-g<B>-s0.npz
(1,000) in the format of ``pc_eval.py``. Ground truth only in the evaluation columns.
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
    ap.add_argument('--run', required=True, help='run-id prefix (lv-...)')
    ap.add_argument('--B', type=int, nargs='+', default=[8, 32, 128, 512])
    ap.add_argument('--nhyp', type=int, nargs='+', default=[100])
    ap.add_argument('--drop-flight', action='store_true')
    a = ap.parse_args()
    if not a.run.startswith('lv-'):
        raise SystemExit('run ids of this work start with lv-')
    rdir = f'{OUT}/pieces_runs/{a.tag}'
    meta = json.load(open(f'{rdir}/meta.json'))
    cfg, run = load_config(meta['config'])
    drop = flight_pieces(meta) if a.drop_flight else set()
    for B in a.B:
        if B > meta['B']:
            continue
        rid = f'{a.run}-g{B}-s0' + ('-nim' if a.drop_flight else '')
        for k, nh in enumerate(a.nhyp):
            df, s = evaluate(rdir, 0, B, cfg, run, rid, drop, nhyp=nh, only_hyp=k > 0)
        print(f"{rid}: found {s['found']} near {s['near']} wrong {s['wrong_place']} answered {s['answered']} "
              f"true top {s['true_group_top']} any {s['true_group_any']} cand med {s['candidates_median']:.3g} "
              f"ms med {s['engine_ms_median']:.0f}", flush=True)


if __name__ == '__main__':
    main()
