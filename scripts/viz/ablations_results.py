"""Notion page "LiDAR place recognition ablations": false answers per method (bar figure) and the false-answer table.

Numbers: docs/map_null.md sections 13.1 (final design, single scan; baselines) and 15.1 (accumulation row), count
form (b): found / near / wrong / control answers per test set; MulRan Sejong: docs/baseline_scale.md section 5 (STD did
not run there: its map does not fit the 10 GB rule). No method is run.

  env -u PYTHONPATH uv run python scripts/viz/ablations_results.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / 'data' / 'work' / 'demos' / '_viz' / 'ablations'
SETS = ('KITTI global localisation', 'KITTI loop closure', 'MulRan loop closure', 'MulRan across sessions', 'NCLT',
        'MulRan Sejong')
# method: (label, colour, [(found, near, wrong, control) per test set])
ROWS = {
    'ours_ua': ('Ours, accumulation', 'dimgray',
                [(2709, 14, 0, 0), (3282, 15, 1, 0), (10057, 121, 0, 0), (2861, 3488, 0, 0), (22105, 1567, 0, 0),
                 (10413, 2107, 0, 0)]),
    'ours': ('Ours, single scan', 'black',
             [(2466, 0, 0, 0), (2958, 0, 0, 0), (9890, 27, 1, 0), (2886, 3422, 0, 0), (20858, 268, 0, 0),
              (9579, 1942, 0, 0)]),
    'bevplace': ('BEVPlace++', 'tab:blue',
                 [(2102, 13, 0, 0), (2242, 16, 2, 0), (6963, 4, 0, 0), (2823, 2586, 47, 0), (19872, 355, 9, 0),
                  (9561, 2124, 464, 0)]),
    'egonn': ('EgoNN', 'tab:orange',
              [(1831, 14, 18, 0), (1755, 15, 20, 0), (6973, 0, 0, 0), (593, 644, 0, 0), (5202, 79, 2, 0),
               (2014, 655, 4, 0)]),
    'sc': ('Scan Context', 'tab:green',
           [(1343, 33, 0, 0), (1380, 33, 13, 0), (3988, 3, 0, 0), (1457, 1869, 137, 0), (0, 0, 0, 0),
            (7085, 1538, 157, 0)]),
    'std': ('STD', 'tab:red',
            [(1338, 42, 39, 9), (112, 4, 21, 0), (3, 0, 0, 0), (41, 18, 21, 0), (64, 2, 0, 0), None]),          # None: not run
    'btc': ('BTC', 'tab:purple',
            [(1013, 2, 13, 2), (95, 2, 11, 1), (32, 0, 0, 0), (202, 162, 12, 0), (228, 5, 0, 0),
             (1929, 821, 31, 0)]),
    # docs/baseline_imlpr.md section 7 (data/work/demos/imlpr/tables.json, form (b))
    'imlpr': ('ImLPR', 'tab:brown',
              [(1367, 139, 55, 0), (1420, 146, 56, 0), (4908, 23, 0, 0), (1458, 1995, 60, 0), (913, 489, 5, 0),
               (6471, 1855, 189, 0)]),
}


_UNILGL = Path('/home/leonard/git/ellipse-recog/data/work/demos/unilgl/counts_b.json')    # docs/baseline_unilgl.md
if _UNILGL.exists():                 # UniLGL: (found, near, wrong, control) per set, written by scripts/unilgl/eval_unilgl.py
    import json
    ROWS['unilgl'] = ('UniLGL', 'tab:cyan', [None if x is None else tuple(x) for x in json.loads(_UNILGL.read_text())])


def table():
    """Rows of the false-answer table: false answers per set, total, given answers, share (%)."""
    out = []
    for lab, _, cells in ROWS.values():
        false = [None if x is None else x[2] + x[3] for x in cells]
        given = sum(sum(x) for x in cells if x is not None)
        tot = sum(x for x in false if x is not None)
        out.append((lab, false, tot, given, 100.0 * tot / given))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    T = table()
    print('| Method | ' + ' | '.join(SETS) + ' | Total | Given answers | False share (%) |')
    for lab, false, tot, given, share in T:
        print(f'| {lab} | ' + ' | '.join('not run' if x is None else str(x) for x in false) + f' | {tot} | {given:,} | {share:.3f} |')
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    labs = [r[0] for r in T][::-1]
    vals = [r[2] for r in T][::-1]
    cols = [v[1] for v in ROWS.values()][::-1]
    ax.barh(labs, vals, color=cols, height=0.62)
    ax.set_xlabel('False answers (six test sets, sum; STD: five sets)')
    ax.set_title('False answers per method')
    ax.xaxis.grid(True, color='0.88', lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'false_answers.{ext}', dpi=200)
    print('written', OUT / 'false_answers.png')


if __name__ == '__main__':
    main()
