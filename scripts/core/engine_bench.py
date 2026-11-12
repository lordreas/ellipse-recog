"""All engine variants of the multi-modal phase on the Boreas validation split, one command (for the idle
machine), then one table from the summary files.

    env -u PYTHONPATH uv run python scripts/core/engine_bench.py            # every variant + timing steps
    env -u PYTHONPATH uv run python scripts/core/engine_bench.py --table    # only the table of existing results
    env -u PYTHONPATH uv run python scripts/core/engine_bench.py --only planar full gravity

Each variant is one call of ``scripts/core/engine_eval.py`` (results in ``data/work/demos/boreas/results``;
the variant name gets the suffix ``--suffix``, default ``_idle``, so the runs under load are kept). Then
two timing steps: ``engine_compare.py`` (``ours_vote`` and ``ours_engine`` interleaved in one process,
same queries) and ``engine_scale_test.py`` (synthetic 2D map of one million landmarks). Times are wall
times per query of ``Engine.localize`` (processor tuple pool + GPU stages + transfer).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from ellipse_recog.boreas.paths import work_root

SCALES = ['0.8', '0.9', '0.95', '1.05', '1.1', '1.25']
Q20 = '{"quad_unit": 20.0}'
VARIANTS = {
    # M1 / M2: vote spaces (3D)
    'planar': [],
    'full': ['--cfg', 'vote_dof="full"'],
    'gravity': ['--cfg', 'vote_dof="gravity"'],
    'full_rg3': ['--cfg', 'vote_dof="full"', '--cfg', 'extra={"regroup": 3.0}'],
    'full_soft2_rg3': ['--cfg', 'vote_dof="full"', '--cfg', 'extra={"regroup": 3.0, "soft": 2.0}'],
    'gravity_rg15': ['--cfg', 'vote_dof="gravity"', '--cfg', 'extra={"regroup": 1.5}'],
    'planar_rg3': ['--cfg', 'extra={"regroup": 3.0}'],
    # L8: the frozen triples variant (configs/boreas/engine.toml, ours_engine_tri)
    'tri_frozen': ['--method', 'ours_engine_tri'],
    # L7: triples with the known vertical (scans as recorded); quads of the same vote space for comparison
    'l7_quad_t5': ['--recall', '--cfg', 'vote_dof="gravity"', '--cfg', 'extra={"regroup": 1.5, "max_tilt_deg": 10.0}'],
    'l7_tri_t5': ['--recall', '--cfg', 'vote_dof="gravity"', '--cfg', 'extra={"tuple": "triple_gravity", "regroup": 1.5}'],
    'l7_tri_t8': ['--recall', '--cfg', 'vote_dof="gravity"', '--cfg', 'take=8', '--cfg',
                  'extra={"tuple": "triple_gravity", "regroup": 1.5}'],
    # M3: 2D (objects without z)
    '2d_q20': ['--dim', '2', '--cfg', f'extra={Q20}'],
    '2d_q20_r05': ['--dim', '2', '--cfg', f'extra={Q20}', '--cfg', 'count_radius=0.5', '--cfg', 'pool_radii=[4.0, 0.5, 0.5]',
                   '--cfg', 'final_radius=0.3'],
    # M4: scale (query objects multiplied by each factor)
    'm4_3d_metric': ['--scale', *SCALES],
    'm4_3d_norm': ['--scale', *SCALES, '--cfg', 'scale="normalised"'],
    'm4_3d_vs': ['--scale', *SCALES, '--cfg', 'scale="normalised"', '--cfg', 'vote_scale=true'],
    'm4_2d_metric': ['--dim', '2', '--scale', *SCALES, '--cfg', f'extra={Q20}'],
    'm4_2d_norm': ['--dim', '2', '--scale', *SCALES, '--cfg', 'scale="normalised"'],
    'm4_2d_vs': ['--dim', '2', '--scale', *SCALES, '--cfg', 'scale="normalised"', '--cfg', 'vote_scale=true'],
}


def table(names) -> str:
    out = work_root() / 'demos' / 'boreas' / 'results'
    rows = ['| variant | found (place) | 2m5d | wrong | not-in-map answered | candidates / probe | median ms | p90 ms |',
            '|---|---|---|---|---|---|---|---|']
    for p in sorted(out.glob('*.summary.json')):
        if names and not any(p.name.startswith(n) for n in names):
            continue
        s = json.loads(p.read_text())
        a = s['sets']['all']
        rows.append(f"| {s['name']} | {a['found_place']}/{a['in_map']} | {a['found_2m5d']} | {a['wrong']} | "
                    f"{a['not_in_map_answered']}/{a['n'] - a['in_map']} | {a['candidates_per_probe']:.1f} | "
                    f"{a['time_ms_median']:.1f} | {a['time_ms_p90']:.1f} |")
    return '\n'.join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='*', default=None)
    ap.add_argument('--table', action='store_true')
    ap.add_argument('--suffix', default='_idle')
    ap.add_argument('--no-timing', action='store_true')
    a = ap.parse_args()
    names = a.only or list(VARIANTS)
    here = Path(__file__).parent
    if not a.table:
        for n in names:
            cmd = [sys.executable, str(here / 'engine_eval.py'), '--name', n + a.suffix, *VARIANTS[n]]
            print(' '.join(cmd), flush=True)
            subprocess.run(cmd, check=True)
        if not a.no_timing and not a.only:
            out = work_root() / 'demos' / 'boreas' / 'compare' / f'vote_vs_engine{a.suffix}.csv'
            for cmd in ([sys.executable, str(here / 'engine_compare.py'), '--out', str(out)],
                        [sys.executable, str(here / 'engine_scale_test.py'), '--n', '1000000', '--size', '5000']):
                print(' '.join(cmd), flush=True)
                subprocess.run(cmd, check=True)
    print(table([n + a.suffix for n in names] if not a.table else names))


if __name__ == '__main__':
    main()
