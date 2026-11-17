"""Figure: found share per band of the distance to the map drive, Boreas Road Trip freeway (2026-11-17).

Reads ``data/work/demos/freeway/bands.csv`` (written by ``freeway_bands.py``) and draws two panels on one band
axis: (top) found = within 2 m and 5 deg before ICP, in % of all queries of the band, triples and quads, with
the number of queries per band; (bottom) found answers still within 2 m and 5 deg after the common ICP, in % of
the found answers. Colours: the first two slots of the reference categorical palette of the dataviz skill
(blue, orange), validated for adjacent pairs on the light surface (CVD dE 24.7, normal-vision dE 33.6, contrast
4.3 and 3.1:1).

  env -u PYTHONPATH uv run python scripts/boreas/freeway_bands_plot.py
Output: data/work/demos/freeway/bands_recall.png (200 dpi, 2x of a 100 dpi layout)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402

DIR = work_root() / 'demos' / 'freeway'
BANDS = ['(0.0, 15.0]', '(15.0, 20.0]', '(20.0, 25.0]', '(25.0, 30.0]', '(30.0, 35.0]', '(35.0, 40.0]',
         '(40.0, 45.0]', '(45.0, 50.0]', '(50.0, inf]']
LABELS = ['0–15 m', '15–20 m', '20–25 m', '25–30 m', '30–35 m', '35–40 m', '40–45 m', '45–50 m', 'over 50 m']
METHODS = [('ours_engine_tri', 'Triples (main method)'), ('ours_engine', 'Quads')]

# palette (dataviz reference instance, light mode)
SURFACE, INK, INK2, MUTED = '#fcfcfb', '#0b0b0b', '#52514e', '#898781'
GRID, AXIS = '#e1e0d9', '#c3c2b7'
SERIES = ['#2a78d6', '#eb6834']

DPI = 200            # output resolution; the layout is in 1x pixels of 1/100 in
PX = 1 / 100         # one 1x pixel in inches
BAR_PX, GAP_PX, R_PX = 24, 2, 4
HAIR = 0.75          # 1 px at 1x, in points


def rounded_column(ax, x0, w, h, color):
    """Column from 0 to h, 4 px rounded data end, square at the baseline (radii in data units per axis)."""
    if h <= 0:
        return
    fig = ax.figure
    bb = ax.get_position()
    ax_w_in, ax_h_in = bb.width * fig.get_figwidth(), bb.height * fig.get_figheight()
    (xa, xb), (ya, yb) = ax.get_xlim(), ax.get_ylim()
    rx = R_PX * PX / ax_w_in * (xb - xa)
    ry = min(R_PX * PX / ax_h_in * (yb - ya), h)
    k = 0.5523
    x1 = x0 + w
    verts = [(x0, 0), (x0, h - ry), (x0, h - ry + k * ry), (x0 + rx - k * rx, h), (x0 + rx, h), (x1 - rx, h),
             (x1 - rx + k * rx, h), (x1, h - ry + k * ry), (x1, h - ry), (x1, 0), (x0, 0)]
    codes = [MPath.MOVETO, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO,
             MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor='none', zorder=3))


def style_axis(ax, ymax, ticks):
    ax.set_facecolor(SURFACE)
    ax.set_xlim(-0.6, len(BANDS) - 0.4)
    ax.set_ylim(0, ymax)
    ax.set_yticks(ticks)
    ax.set_yticklabels([f'{t}%' for t in ticks])
    ax.yaxis.grid(True, color=GRID, linewidth=HAIR, linestyle='-')
    ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(AXIS)
    ax.spines['bottom'].set_linewidth(HAIR)
    ax.tick_params(axis='y', length=0, colors=MUTED, labelsize=9, pad=6)
    ax.tick_params(axis='x', length=0)
    ax.set_xticks([])


def columns(ax, values: dict[str, np.ndarray]):
    """Two columns per band, 24 px wide, 2 px surface gap between them, centred on the band."""
    bb = ax.get_position()
    ax_w_in = bb.width * ax.figure.get_figwidth()
    xa, xb = ax.get_xlim()
    w = BAR_PX * PX / ax_w_in * (xb - xa)
    gap = GAP_PX * PX / ax_w_in * (xb - xa)
    lefts = {}
    for i, (meth, _) in enumerate(METHODS):
        off = -w - gap / 2 if i == 0 else gap / 2
        lefts[meth] = np.arange(len(BANDS)) + off
        for x0, h in zip(lefts[meth], values[meth]):
            rounded_column(ax, x0, w, h, SERIES[i])
    return lefts, w


def value_label(ax, x, y, text, size=8.5, weight='normal'):
    ax.text(x, y + 1.5, text, ha='center', va='bottom', fontsize=size, color=INK2, weight=weight, zorder=4)


def main():
    t = pd.read_csv(DIR / 'bands.csv')
    t = t.set_index(['method', 'band_m'])
    found = {m: np.array([t.loc[(m, b), 'found_pct'] for b in BANDS]) for m, _ in METHODS}
    kept = {m: np.array([100 * t.loc[(m, b), 'found_icp'] / t.loc[(m, b), 'found'] for b in BANDS]) for m, _ in METHODS}
    n = [int(t.loc[('ours_engine_tri', b), 'n']) for b in BANDS]
    assert n == [int(t.loc[('ours_engine', b), 'n']) for b in BANDS]
    wrong = int(t['wrong_place'].sum() + t['near'].sum())
    assert wrong == 0, 'the figure states that no answer is wrong'
    tri = t.loc['ours_engine_tri']
    moved, moved_far = int(tri['lost_icp'].iloc[1:8].sum()), int(tri['wrong_place_icp'].iloc[1:8].sum())
    found_fc = int(tri['found'].iloc[1:8].sum())

    plt.rcParams.update({'font.family': 'Inter', 'font.size': 9.5,
                         'figure.facecolor': SURFACE, 'savefig.facecolor': SURFACE})
    W, H = 10.0, 8.6
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    left, right = 0.075, 0.975
    top_ax = fig.add_axes([left, 0.445, right - left, 0.36])
    bot_ax = fig.add_axes([left, 0.08, right - left, 0.155])

    # title, subtitle, legend
    fig.text(left, 0.972, 'Recall falls with the distance between the query and the map drive', fontsize=15,
             weight='semibold', color=INK, va='top')
    fig.text(left, 0.934, 'Boreas Road Trip freeway. Map: the southbound drive (57 km). Queries: the northbound drive, '
             'one every 10 m.\nThe two directions are separated by a wide median, so most northbound queries are '
             '15–50 m from the map drive.', fontsize=9.5, color=INK2, va='top', linespacing=1.45)
    lx = left
    for i, (_, name) in enumerate(METHODS):
        fig.patches.append(matplotlib.patches.FancyBboxPatch(
            (lx, 0.8545), 0.011, 0.0128, boxstyle='round,pad=0,rounding_size=0.002', transform=fig.transFigure,
            facecolor=SERIES[i], edgecolor='none'))
        fig.text(lx + 0.017, 0.8609, name, fontsize=9.5, color=INK, va='center')
        lx += 0.2

    # top panel: found before ICP
    style_axis(top_ax, 100, [0, 25, 50, 75, 100])
    top_ax.set_title('Found: within 2 m and 5° of the true pose, before ICP, in % of all queries in the band',
                     loc='left', fontsize=10, color=INK, pad=8)
    lefts, w = columns(top_ax, found)
    for b in (0, 3, 7, 8):
        for m, _ in METHODS:
            value_label(top_ax, lefts[m][b] + w / 2, found[m][b], f'{found[m][b]:.0f}')
    # wrong-answer statement, in the empty upper right
    top_ax.text(8.4, 96, 'Wrong answers: 0 in every band, both methods', ha='right', va='top', fontsize=10,
                weight='semibold', color=INK, zorder=5)
    top_ax.text(8.4, 88, 'No answer is more than 2 m or 5° off.\nA query that is not found gets no answer.',
                ha='right', va='top', fontsize=8.5, color=INK2, zorder=5, linespacing=1.4)
    # band labels with the number of queries, and the query sets
    for i, (lab, k) in enumerate(zip(LABELS, n)):
        top_ax.text(i, -4, lab, ha='center', va='top', fontsize=9.5, color=INK, transform=top_ax.transData)
        small = k < 100
        top_ax.text(i, -11, f'only {k} queries' if small else f'{k:,} queries', ha='center', va='top',
                    fontsize=8.5, color=INK if small else MUTED, weight='semibold' if small else 'normal')
    yb = -21
    for x0, x1, text in ((-0.4, 0.4, 'set FB'), (0.6, 7.4, 'set FC: 15–50 m from the map drive'),
                         (7.6, 8.4, 'set FE')):
        top_ax.plot([x0, x1], [yb, yb], color=AXIS, linewidth=HAIR, clip_on=False, solid_capstyle='butt')
        top_ax.text((x0 + x1) / 2, yb - 2.5, text, ha='center', va='top', fontsize=8.5, color=MUTED)
    top_ax.text(8.0, yb - 8.5, 'labelled not in map', ha='center', va='top', fontsize=8, color=MUTED)

    # bottom panel: kept by the common ICP
    style_axis(bot_ax, 100, [0, 50, 100])
    bot_ax.set_title('Found answers still within 2 m and 5° after the common ICP, in % of the found answers',
                     loc='left', fontsize=10, color=INK, pad=22)
    bot_ax.text(0, 1.06, f'Triples, 15–50 m: the ICP moves {moved} of {found_fc:,} found answers away, all beyond 30 m; '
                f'{moved_far} of them end more than 15 m off. Up to 30 m it keeps every answer.',
                transform=bot_ax.transAxes, fontsize=8.5, color=INK2, va='bottom')
    lefts, w = columns(bot_ax, kept)
    for b in (7, 8):
        for m, _ in METHODS:
            value_label(bot_ax, lefts[m][b] + w / 2, kept[m][b], f'{kept[m][b]:.0f}')
    for i, lab in enumerate(LABELS):
        bot_ax.text(i, -8, lab, ha='center', va='top', fontsize=8.5, color=INK2)
    fig.text(left, 0.012, 'Distance: from the true query position to the nearest map keyframe (every 2 m along the '
             'map drive). Over 50 m: 10 and 11 found answers only. Data: bands.csv, 2026-11-17.',
             fontsize=8, color=MUTED, va='bottom')
    out = DIR / 'bands_recall.png'
    fig.savefig(out, dpi=DPI)
    print(out)


if __name__ == '__main__':
    main()
