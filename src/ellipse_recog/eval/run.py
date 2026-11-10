"""Command line: ``python -m ellipse_recog.eval.run --config <toml> [...]``."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .runner import RunConfig, Runner, finalize, refine_only


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Run place-recognition methods on Boreas query sets.')
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--methods', nargs='*', help='subset of the methods in the config')
    ap.add_argument('--sets', nargs='*')
    ap.add_argument('--split', choices=['all', 'validation', 'test'])
    ap.add_argument('--sequence')
    ap.add_argument('--stride-m', type=float)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--budget', type=float)
    ap.add_argument('--no-refine', action='store_true')
    ap.add_argument('--run-id')
    ap.add_argument('--resume', action='store_true', help='continue an existing run directory')
    ap.add_argument('--report-only', action='store_true')
    ap.add_argument('--refine-only', action='store_true', help='recompute the after-ICP columns of --run-id')
    args = ap.parse_args(argv)
    cfg = RunConfig.load(args.config)
    if args.methods:
        cfg.methods = {k: v for k, v in cfg.methods.items() if k in args.methods}
    for k in ('sets', 'split', 'sequence', 'limit'):
        if getattr(args, k) is not None:
            setattr(cfg, k, getattr(args, k))
    if args.stride_m is not None:
        cfg.stride_m = args.stride_m
    if args.budget is not None:
        cfg.budget_s = args.budget
    if args.no_refine:
        cfg.refine = False
    _, wroot, _ = cfg.roots()
    run_id = args.run_id or f"{time.strftime('%Y%m%d-%H%M%S')}-{cfg.name}"
    run_dir = wroot / 'runs' / run_id
    if args.report_only:
        finalize(run_dir)
        return 0
    if args.refine_only:
        refine_only(run_dir, cfg)
        return 0
    if run_dir.exists() and not args.resume and any((run_dir / 'results').glob('*.jsonl')):
        print(f'{run_dir} exists; pass --resume to continue it', file=sys.stderr)
        return 2
    run_dir.mkdir(parents=True, exist_ok=True)
    logf = open(run_dir / 'run.log', 'a')

    def log(msg):
        line = time.strftime('%H:%M:%S ') + str(msg)
        print(line, flush=True)
        logf.write(line + '\n')
        logf.flush()

    log(f'run dir {run_dir}')
    Runner(cfg, run_dir, log=log).run(resume=True)
    log('done')
    return 0


if __name__ == '__main__':
    sys.exit(main())
