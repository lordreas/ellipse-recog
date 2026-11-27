"""Lists, second geometric check and decision without images on a development flight (agent "devrun",
docs/aerial_dev.md). Every step is the stored script of the AMtown01 run, called unchanged; only its file paths, its
query reader, its flight box (control pieces), its motion chain and its truth come from ``dv_common``:

- ``lists``   ``tk_eval.sh``: ``pc_eval.evaluate`` at 8 and 512 bins (CSV), lists of 1,000 in count order, in-map and
              not-in-map control (the pieces that hold the flight area left out), then ``pc_order.py --write`` (lists
              of 1,000 in tail order, ``-ordnfa``);
- ``check``   ``g2_check.py --N 300`` on the tail-ordered list and its control (``check2.DEFAULTS``);
- ``rescore`` ``g2_eval.py --write-list lsd --no-truth`` (re-scored lists, no truth read);
- ``decide``  ``ni_decide.py decide --thr <frozen 88.574>`` (one view; two views with the image motion chain, earlier
              views only and a later view allowed; the control with the same partners); labels at the end;
- ``idcheck`` the per-piece arrays of a check run against a stored AMtown01 tune run (``r3_check.py``).

    M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"
    $M scripts/aerial/dv_chain.py all --seq AMtown02 --tag dv_AMtown02_t12 --run dv-AMtown02-t12

Outputs in data/work/demos/aerial_dev/results/: <run>-g{8,512}-s0[-nim].csv|.json, pc-hyp1000-<run>-g512-s0[-nim]
[-ordnfa].npz, g2-stats-<run>-s0[-nim]-rts.npz, pc-hyp1000-g2-<run>-s0[-nim]-rts.npz, ni-<run>-s0-{past,both}[-nim].csv.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dv_common as DC  # noqa: E402

W_CHECK = 5


def patch(seq):
    import g2_check
    import g2_eval
    import ni_decide
    import pc_eval
    import pc_order
    import sq_eval
    os.makedirs(DC.RES, exist_ok=True)
    pc_eval.OUT = DC.DEV
    pc_order.OUT = DC.DEV
    pc_order.flight_pieces = lambda meta: DC.flight_pieces(seq, meta)
    g2_check.RES = DC.RES
    g2_check.load_queries = DC.check_queries(seq)
    g2_eval.RES = DC.RES
    ni_decide.RES = DC.RES
    sq_eval.RES = DC.RES
    ni_decide.Flight = DC.flight(seq)
    ni_decide.label = DC.labeller(seq)
    if hasattr(seq, 'blocks'):                         # VPAIR: one flight block per even segment
        ni_decide.blocks_of = lambda frames, cached: seq.blocks(frames)


def run_main(module, argv):
    old = sys.argv
    sys.argv = [module.__name__ + '.py'] + argv
    try:
        module.main()
    finally:
        sys.argv = old


def stage_lists(seq, a):
    import pc_eval
    import pc_order
    from run import load_config
    rdir = f'{DC.DEV}/pieces_runs/{a.tag}'
    meta = json.load(open(f'{rdir}/meta.json'))
    cfg, run = load_config(meta['config'])
    drop = DC.flight_pieces(seq, meta)
    if isinstance(drop, dict):                         # per query: the control lists only (pc_order below)
        n = [len(v) for v in drop.values()]
        print(f'{seq.name}: control per query, {min(n)}-{max(n)} pieces left out (median {sorted(n)[len(n) // 2]})',
              flush=True)
    else:
        print(f'{seq.name}: control = pieces {sorted(drop)} left out', flush=True)
    for control in ((False,) if isinstance(drop, dict) else (False, True)):
        d = drop if control else set()
        for B in (8, 512):
            rid = f'{a.run}-g{B}-s0' + ('-nim' if control else '')
            df, s = pc_eval.evaluate(rdir, 0, B, cfg, run, rid, d)
            print(f"{rid}: found {s['found']} near {s['near']} wrong {s['wrong_place']} answered {s['answered']} "
                  f"true top {s['true_group_top']} any {s['true_group_any']} cand med {s['candidates_median']:.3g} "
                  f"ms med {s['engine_ms_median']:.0f}", flush=True)
        rid = f'{a.run}-g512-s0' + ('-nim' if control else '')
        pc_eval.evaluate(rdir, 0, 512, cfg, run, rid, d, nhyp=1000, only_hyp=True)
    run_main(pc_order, ['--tags', a.tag, '--B', '512', '--strip', '0', '--write', f'{a.tag}:ordnfa:{a.run}'])


def stage_check(seq, a):
    import g2_check
    for c in ('', '-nim'):
        run_main(g2_check, ['--list', f'pc-hyp1000-{a.run}-g512-s0{c}-ordnfa', '--strip', '0', '--N', '300',
                            '--name', f'{a.run}-s0{c}-rts', '--workers', str(a.workers),
                            '--area', getattr(seq, 'area', 'amtown'), '--half', str(getattr(seq, 'half', 24800.0) or 0)])


def stage_rescore(seq, a):
    import g2_eval
    run_main(g2_eval, ['--name', f'{a.run}-s0-rts', '--N', '300', '--write-list', 'lsd', '--no-truth'])


def stage_decide(seq, a):
    import ni_decide
    thr = DC.frozen_threshold()
    ns = argparse.Namespace(list=f'pc-hyp1000-g2-{a.run}-s0-rts.npz', nim=None, strip=0,
                            source=f'pc-hyp1000-{a.run}-g512-s0-ordnfa.npz', thr=thr, thr_halves=None,
                            tag=f'{a.run}-s0')
    ni_decide.cmd_decide(ns)


def stage_idcheck(seq, a):
    import r3_check
    r3_check.OUT = DC.DEV
    run_main(r3_check, [a.tag, a.stored, '--strip', '0'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['lists', 'check', 'rescore', 'decide', 'all', 'idcheck'])
    ap.add_argument('--seq', required=True)
    ap.add_argument('--tag', required=True, help='engine run (demos/aerial_dev/pieces_runs/<tag>)')
    ap.add_argument('--run', default='', help='run id of the result files')
    ap.add_argument('--workers', type=int, default=W_CHECK)
    ap.add_argument('--stored', default='', help='idcheck: the stored run (a link under demos/aerial_dev/pieces_runs)')
    a = ap.parse_args()
    seq = DC.make_seq(a.seq)
    patch(seq)
    t0 = time.time()
    stages = ['lists', 'check', 'rescore', 'decide'] if a.stage == 'all' else [a.stage]
    for s in stages:
        print(f'== {s} {seq.name} {a.tag} {a.run} ({time.time() - t0:.0f} s)', flush=True)
        globals()[f'stage_{s}'](seq, a)
    print(f'== done ({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    main()
