"""Engine run of the frozen main variant on a development flight (agent "devrun", docs/aerial_dev.md):
``pc_run.main`` unchanged, with the query reader of ``dv_common`` (the flight's front-end caches; truth only for the
oracle columns) and the output under ``demos/aerial_dev/pieces_runs/<tag>``.

    G=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
    $G shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/aerial/dv_run.py --seq AMtown02 \
        --tag dv_AMtown02_t12 [--pieces 0,2,4] [--limit 3]

The variant (single images; ``r3_runs.sh`` list B): 2,460 km2, 100 pieces of 5 km with 200 m overlap, 512 bins per
piece, stable order, map directions per piece, dense count set; config ``configs/aerial/ky/c64_h25_f10n10_kbL_t12q4k.toml``
(triples with 12 query neighbours, lookup 2.5 m, direction filter and count 10 deg). ``--seq AMtown01-tune``: the
AMtown01 tune part through the same reader (identity check against the stored tune run).
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dv_common as DC  # noqa: E402
import pc_run  # noqa: E402

VARIANT = ['--size', '5000', '--overlap', '200', '--B', '512', '--order', 'stable', '--piece-dirs',
           '--map-dir', 'harris05_d5k_ow4', '--qvariant', 'd_harris05_d5k_ow4_z19',
           '--count-variant', 'd_harris05_d12k_ow4_z19', '--config', 'configs/aerial/ky/c64_h25_f10n10_kbL_t12q4k.toml',
           '--strips', '0']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--pieces', default='')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--gpu-gb', default='3.5')
    a = ap.parse_args()
    seq = DC.make_seq(a.seq)
    pc_run.queries = DC.engine_queries(seq)            # the flight's queries
    pc_run.EXTERNAL_QUERIES = True
    area, half = getattr(seq, 'area', 'amtown'), getattr(seq, 'half', 24800.0)
    pc_run.OUT = DC.DEV                                # pieces_runs/<tag> under demos/aerial_dev
    argv = ['pc_run.py', '--tag', a.tag, '--gpu-gb', a.gpu_gb, '--area', area] + \
        (['--half', str(half)] if half else []) + VARIANT
    if a.pieces:
        argv += ['--pieces', a.pieces]
    if a.limit:
        argv += ['--limit', str(a.limit)]
    sys.argv = argv
    print(f'dv_run {a.seq}: {len(seq.frames)} queries; pc_run {" ".join(argv[1:])}', flush=True)
    pc_run.main()


if __name__ == '__main__':
    main()
