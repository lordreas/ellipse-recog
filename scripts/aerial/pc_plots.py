"""Plots of the piece night (brief "pieces", step 7; tune part only). Plain matplotlib, PNG 150 dpi in
data/work/demos/aerial/fig/night/.

    env -u PYTHONPATH uv run python scripts/aerial/pc_plots.py

(a) found against map area: frozen cap (4 M), cap 64 M, all candidates in pieces (today's rule, 8 bins), with the
    direction (today's rule, 8 bins), with the direction and the gap rule (128 bins, threshold of the 100 km2 control);
    and the ORACLE ceiling of an image check (true group among the 100 merged hypotheses, 512 bins per piece);
(b) ORACLE count of the true place and best count of a wrong group (median, quartile band) against map area;
(c) engine time per query and candidates per query against map area.
Single images solid, strips of 7 dashed. A run that does not exist is left out.
"""
import json
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from ellipse_recog.aerial.data import OUT  # noqa: E402

R = f'{OUT}/results'
FIG = f'{OUT}/fig/night'
AREAS = [1.27, 25, 100, 625, 2460]


def csv(run):
    p = f'{R}/{run}.csv'
    return pd.read_csv(p) if os.path.exists(p) else None


def series(names, col='found', agg='sum'):
    xs, ys = [], []
    for a, n in zip(AREAS, names):
        d = csv(n) if n else None
        if d is None:
            continue
        xs.append(a)
        ys.append(getattr(d[col], agg)() if agg != 'q' else np.percentile(d[col], [25, 50, 75]))
    return np.array(xs), ys


def gap_found(score_file, calib_file, st, B):
    """found with the gap rule at the threshold of the 100 km2 control (0 control answers)."""
    for f in (score_file, calib_file):
        if not os.path.exists(f'{R}/{f}.csv'):
            return None
    c = pd.read_csv(f'{R}/{calib_file}.csv')
    c = c[(c.strip == st) & (c.B == B) & (c.run == 'control')]
    thr = np.sort(c.gap1.fillna(-np.inf).to_numpy())[::-1][0]
    d = pd.read_csv(f'{R}/{score_file}.csv')
    d = d[(d.strip == st) & (d.B == B) & (d.run == 'map')]
    return int(((d.gap1 > thr) & d.true).sum())


def main():
    os.makedirs(FIG, exist_ok=True)
    rows = dict(
        frozen=lambda s: [f'aerial-tune-H-tri-s{s}', f'aerial-tune-B2.5km-tri-s{s}', f'aerial-tune-B5km-tri-s{s}',
                          f'aerial-tune-B12.5km-tri-s{s}', None],
        cap64m=lambda s: [f'aerial-tune-H-tri-s{s}', f'aerial-tune-B2.5km-tri-cap64m-s{s}',
                          f'aerial-tune-B5km-tri-cap64m-s{s}', f'aerial-tune-B12.5km-tri-cap64m-s{s}', None],
        pieces=lambda s: [f'aerial-tune-H-tri-s{s}', f'aerial-tune-B2.5km-tri-cap64m-s{s}',
                          f'pc-tune-B5km-single-g8-s{s}', f'pc-tune-B12.5km-P5-h15-g8gc-s{s}',
                          f'pc-tune-B24.8km-P5o200-h15-g8gc-s{s}'],
        pieces_dir=lambda s: [f'ft-tune-F-c64_f10n10-s{s}', f'ft-tune-B2.5km-c64_f10n10-s{s}',
                              f'pc-tune-B5km-P5o200-dir-g8gc-s{s}', f'pc-tune-B12.5km-P5-dir-g8gc-s{s}',
                              f'pc-tune-B24.8km-P5o200-dir-g8gc-s{s}'],
    )
    labels = dict(frozen='frozen cap 4 M', cap64m='cap 64 M', pieces='all candidates in pieces (1.5 m from 625 km2)',
                  pieces_dir='pieces, direction')
    # (a)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for k, (name, f) in enumerate(rows.items()):
        for s, ls in ((0, '-'), (3, '--')):
            x, y = series(f(s))
            if len(x):
                ax.plot(x, y, ls, marker='o', color=f'C{k}', label=f'{labels[name]}, {"images" if not s else "strips"}')
    for s, ls in ((0, '-'), (3, '--')):
        pts = [(1.27, None), (100, gap_found('pc-decide-h5000_single_dir_b512', 'pc-decide-h5000_single_dir_b512', s, 128)),
               (625, gap_found('pc-decide-h12500_p5_dir_b512', 'pc-decide-h5000_single_dir_b512', s, 128)),
               (2460, gap_found('pc-decide-h24800_p5o200_dir_b512', 'pc-decide-h5000_single_dir_b512', s, 128))]
        pts = [p for p in pts if p[1] is not None]
        if pts:
            ax.plot(*zip(*pts), ls, marker='s', color='C4',
                    label=f'pieces, direction, gap rule (128 bins), {"images" if not s else "strips"}')
        # ORACLE ceiling of an image check: the true group among the 100 merged hypotheses (512 bins per piece)
        names = [None, None, f'pc-tune-B5km-single-dir-g512-s{s}', f'pc-tune-B12.5km-P5-dir-g512-s{s}',
                 f'pc-tune-B24.8km-P5o200-dir-g512-s{s}']
        pts = []
        for a, n in zip(AREAS, names):
            d = csv(n) if n else None
            if d is not None:
                pts.append((a, int(((d.true_rank_merged >= 0) & (d.true_rank_merged < 100)).sum())))
        if pts:
            ax.plot(*zip(*pts), ls.replace('-', ':') if ls == '-' else '-.', marker='^', color='C5',
                    label=f'ORACLE: true group in 100 hypotheses, {"images" if not s else "strips"}')
    ax.set_xscale('log')
    ax.set_xlabel('map area (km2)')
    ax.set_ylabel('found of 204 tune queries')
    ax.set_title('Found against map area')
    ax.legend(fontsize=7, loc='center left', bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(f'{FIG}/pc_found_area.png', dpi=150)
    plt.close(fig)
    # (b) oracle count and best wrong count (direction runs, 8 bins, today's rule)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for s, ls in ((0, '-'), (3, '--')):
        for col, color, lab in (('oc_count', 'C2', 'true place (ORACLE)'), ('best_wrong', 'C3', 'best wrong group')):
            names = [None, None, f'pc-tune-B5km-single-dir-g512-s{s}', f'pc-tune-B12.5km-P5-dir-g512-s{s}',
                     f'pc-tune-B24.8km-P5o200-dir-g512-s{s}']
            x, q = series(names, col, 'q')
            if len(x):
                q = np.array(q)
                ax.plot(x, q[:, 1], ls, marker='o', color=color, label=f'{lab}, {"images" if not s else "strips"}')
                ax.fill_between(x, q[:, 0], q[:, 2], color=color, alpha=0.15)
    ax.set_xscale('log')
    ax.set_xlabel('map area (km2)')
    ax.set_ylabel('count (median, quartiles)')
    ax.set_title('Count of the true place and of the best wrong group')
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f'{FIG}/pc_counts_area.png', dpi=150)
    plt.close(fig)
    # (c) time and candidates
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for name, color in (('pieces', 'C2'), ('pieces_dir', 'C3')):
        for s, ls in ((0, '-'), (3, '--')):
            names = rows[name](s)
            x, t = series(names, 'engine_ms', 'median')
            if len(x):
                ax[0].plot(x, np.array(t) / 1e3, ls, marker='o', color=color,
                           label=f'{labels[name]}, {"images" if not s else "strips"}')
            x, c = series(names, 'candidates', 'median')
            if len(x):
                ax[1].plot(x, np.array(c) / 1e6, ls, marker='o', color=color,
                           label=f'{labels[name]}, {"images" if not s else "strips"}')
    ax[0].set_xscale('log')
    ax[0].set_yscale('log')
    ax[0].set_xlabel('map area (km2)')
    ax[0].set_ylabel('engine time per query (s, median, under load)')
    ax[0].legend(fontsize=7)
    ax[1].set_xscale('log')
    ax[1].set_yscale('log')
    ax[1].set_xlabel('map area (km2)')
    ax[1].set_ylabel('candidates per query (millions, median)')
    fig.suptitle('Time and candidates per query')
    fig.tight_layout()
    fig.savefig(f'{FIG}/pc_time_area.png', dpi=150)
    plt.close(fig)
    print(json.dumps(sorted(os.listdir(FIG))))


if __name__ == '__main__':
    main()
