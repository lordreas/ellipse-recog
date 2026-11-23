"""Plots of the piece night (brief "pieces", step 7; tune part only). Plain matplotlib, PNG 150 dpi in
data/work/demos/aerial/fig/night/.

    env -u PYTHONPATH uv run python scripts/aerial/pc_plots.py

(a) found against map area (two panels: single images, strips): frozen cap (4 M), cap 64 M, all candidates in pieces
    (today's rule, 8 bins), with the direction (today's rule, 8 bins), the bound with the scaled local term (128 bins,
    threshold of the 100 km2 control) for the first pass (direction) and the second pass (dense count), and the ORACLE
    ceiling of an image check (true group among the 100 merged hypotheses, 512 bins per piece);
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


def scaled_found(score_file, calib_file, st, B):
    """found with the bound whose local term is scaled by H / H_ref, threshold of the 100 km2 control (0 answers)."""
    for f in (score_file, calib_file):
        if not os.path.exists(f'{R}/{f}.csv'):
            return None

    def sc(d, href):
        lnfa, lbin = d.log10_nfa.to_numpy(), d.log10_nfa_nolocal.to_numpy()
        with np.errstate(divide='ignore', invalid='ignore'):
            loc = np.log10(np.maximum(10.0 ** lnfa - 10.0 ** lbin, 0.0))
            return -np.log10(10.0 ** lbin + 10.0 ** (loc + np.log10(d.fits.to_numpy().astype(float)) - np.log10(href)))
    c = pd.read_csv(f'{R}/{calib_file}.csv')
    c = c[(c.strip == st) & (c.B == B) & (c.run == 'control')]
    if not len(c):
        return None
    href = float(c.fits.median())
    thr = np.sort(sc(c, href))[::-1][0]
    d = pd.read_csv(f'{R}/{score_file}.csv')
    d = d[(d.strip == st) & (d.B == B) & (d.run == 'map')]
    if not len(d):
        return None
    return int(((sc(d, href) > thr) & d.true.to_numpy()).sum())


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
    labels = dict(frozen='frozen cap 4 M', cap64m='cap 64 M', pieces='all candidates, no direction (one-piece runs; larger maps not run)',
                  pieces_dir='pieces, direction')
    # (a) two panels: single images, strips
    TAGS = {0: ('h5000_single_dir_b512', 'h12500_p5_dir_b512', 'h24800_p5o200_dir_b512',
                'h5000_single_dircd12k_b512', 'h12500_p5_dircd12k_b512', 'h24800_p5o200_dircd12k_b512'),
            3: ('h5000_single_dir_b512', 'h12500_p5_dir_b512', 'h24800_p5o200_dir_b512',
                'h5000_single_dircd12kq4k_b512', 'h12500_p5_dircd12kq4k_b512', 'h24800_p5o200_dircd12kq4k_b512')}
    LISTS = {0: ('pc-tune-B5km-single-dir-g512-s0', 'pc-tune-B12.5km-P5-dir-g512-s0', 'pc-tune-B24.8km-P5o200-dir-g512-s0',
                 'pc-tune-B5km-single-dircd12k-g512-s0', 'pc-tune-B12.5km-P5-dircd12k-g512-s0',
                 'pc-tune-B24.8km-P5o200-dircd12k-g512-s0'),
             3: ('pc-tune-B5km-single-dir-g512-s3', 'pc-tune-B12.5km-P5-dir-g512-s3', 'pc-tune-B24.8km-P5o200-dir-g512-s3',
                 'pc-tune-B5km-single-dircd12kq4k-g512-s3', 'pc-tune-B12.5km-P5-dircd12kq4k-g512-s3',
                 'pc-tune-B24.8km-P5o200-dircd12kq4k-g512-s3')}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, s in zip(axes, (0, 3)):
        for k, (name, f) in enumerate(rows.items()):
            x, y = series(f(s))
            if len(x):
                ax.plot(x, y, '-', marker='o', color=f'C{k}', label=labels[name])
        for passno, (ls, mk) in enumerate((('-', 's'), ('--', 'D'))):
            t = TAGS[s][3 * passno:3 * passno + 3]
            pts = [(a, scaled_found(f'pc-decide-{tag}', f'pc-decide-{t[0]}', s, 128)) for a, tag in zip((100, 625, 2460), t)]
            pts = [q for q in pts if q[1] is not None]
            if pts:
                ax.plot(*zip(*pts), ls, marker=mk, color='C4',
                        label=f'{"direction" if passno == 0 else "dense count"}, scaled bound (128 bins)')
            pts = []
            for a, n in zip((100, 625, 2460), LISTS[s][3 * passno:3 * passno + 3]):
                d = csv(n)
                if d is not None:
                    pts.append((a, int(((d.true_rank_merged >= 0) & (d.true_rank_merged < 100)).sum())))
            if pts:
                ax.plot(*zip(*pts), ':' if passno == 0 else '-.', marker='^', color='C5',
                        label=f'ORACLE: true group in 100 hypotheses ({"direction" if passno == 0 else "dense count"})')
        ax.set_xscale('log')
        ax.set_xlabel('map area (km2)')
        ax.set_title('single images' if s == 0 else 'strips of 7')
    axes[0].set_ylabel('found of 204 tune queries')
    axes[1].legend(fontsize=7, loc='center left', bbox_to_anchor=(1.01, 0.5))
    fig.suptitle('Found against map area')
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
