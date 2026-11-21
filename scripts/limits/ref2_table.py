"""The table of the reference runs of 2026-11-21 (docs/scale_limits.md section 10.2): per method and set, found / near /
wrong place among the queries in the map, and the answers to the not-in-map queries (sets E, FE, FN), by the counting of
``scripts/study/cpu3d_report.py``.

    env -u PYTHONPATH uv run python scripts/limits/ref2_table.py
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts' / 'study'))
from cpu3d_report import counts, results  # noqa: E402

SETS = (('Glen Shields validation', 'gs-val'), ('Glen Shields test', 'gs-test'), ('Freeway', 'fw'))
METHODS = (('ours_gpu_tri_comb', 'gpu'), ('v3_quat_nb_q8', 'gpu'), ('v3_quat_nb_q', 'gpu'), ('ours_cpu_v3_8', 'cpu'),
           ('ours_cpu_v3', 'cpu'))


def main():
    lines = ['| Set | Method | Run | Queries (in map / not in map) | Found | Near | Wrong place | Not in map answered |',
             '|---|---|---|---|---|---|---|---|']
    for label, tag in SETS:
        for meth, kind in METHODS:
            run = f'ref2-{kind}-{tag}'
            try:
                c = counts(results(f'{run}:{meth}'))
            except Exception as e:  # noqa: BLE001
                lines.append(f'| {label} | `{meth}` | `{run}` | missing ({type(e).__name__}) | | | | |')
                continue
            lines.append(f"| {label} | `{meth}` | `{run}` | {c['in_map']:,} / {c['nim']:,} | {c['found']:,} | "
                         f"{c['near']} | {c['wrong']} | {c['nim_answered']} ({c['nim_found']} found) |")
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
