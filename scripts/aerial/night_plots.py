"""Plain summary plots of the night 2026-11-23/24 (satellite place recognition), from the per-query result files.

Every count is recomputed here from the CSVs (found = accepted or answered, within 10 m and 5 deg of the truth).

    env -u PYTHONPATH uv run python scripts/aerial/night_plots.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path('/home/leonard/git/ellipse-recog/data/work/demos/aerial')
RES, OUT = ROOT / 'results', ROOT / 'fig' / 'night'
AREA = {'H': 1.27, 'F': 1.27, 'B2.5km': 25.0, 'B5km': 100.0, 'B12.5km': 625.0, 'B24.8km': 2460.0}


def rows(name):
    f = RES / f'{name}.csv'
    return list(csv.DictReader(f.open())) if f.exists() else None


def found(name, key='answered'):
    """Queries with an answer within 10 m and 5 deg of the truth; None if the run does not exist."""
    r = rows(name)
    if r is None:
        return None
    n = 0
    for q in r:
        if q[key] in ('True', '1') and q['te'] not in ('', 'nan'):
            n += float(q['te']) <= 10.0 and float(q['re']) <= 5.0
    return n


def med(name, col):
    r = rows(name)
    v = [float(q[col]) for q in r if q.get(col) not in (None, '', 'nan')] if r else []
    return float(np.median(v)) if v else None


def line(ax, pts, label, **kw):
    pts = [(a, v) for a, v in pts if v is not None]
    if pts:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], label=label, **kw)


def finish(fig, ax, title, xl, yl, name, logy=False):
    ax.set_xscale('log')
    if logy:
        ax.set_yscale('log')
    ax.set_title(title)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)
    print('wrote', OUT / name)


IC = 'gpu05-mean_z-thrall100'


def tune_plot(strip, name, title):
    s = f's{strip}'
    q = 'q4k' if strip else ''
    fig, ax = plt.subplots(figsize=(7.5, 5))
    old = [(AREA[k], found(f'aerial-tune-{k}-tri-{s}')) for k in ('H', 'B2.5km', 'B5km', 'B12.5km')]
    c64 = [(1.27, found(f'aerial-tune-H-tri-{s}'))] + [(AREA[k], found(f'aerial-tune-{k}-tri-cap64m-{s}'))
                                                         for k in ('B2.5km', 'B5km', 'B12.5km')]
    dire = [(AREA[k], found(f'ft-tune-{k}-c64_f10n10-{s}')) for k in ('F', 'B2.5km', 'B5km', 'B12.5km')]
    dire.append((2460.0, found(f'pc-tune-B24.8km-P5o200-dir-g8-{s}')))
    dense = [(1.27, found(f'ft-tune-F-c64_f10n10_cd12k-{s}'))]
    for k in ('B2.5km', 'B5km', 'B12.5km'):
        dense.append((AREA[k], found(f'ft-tune-{k}-c64_{"q4k_" if strip else ""}f10n10_cd12k-{s}')))
    dense.append((2460.0, found(f'pc-tune-B24.8km-P5o200-dircd12k{q}-g8-{s}')))
    img = [(100.0, found(f'ic-tune-B5km-single-dir-g512-{s}-grad05-mean_z-tail0.001-n100', 'accepted')),
           (625.0, found(f'ic-h1000-tune-B12.5km-P5-dircd12k{q}-g512-{s}-{IC}-n300', 'accepted')),
           (2460.0, found(f'ic-h1000-tune-B24.8km-P5o200-dircd12k{q}-g512-{s}-{IC}-n300', 'accepted'))]
    line(ax, old, 'Harris corners, 4 M candidates (21 Nov)', marker='o', color='0.5')
    line(ax, c64, '64 M candidates', marker='o', color='tab:blue')
    line(ax, dire, '+ edge direction', marker='s', color='tab:orange')
    line(ax, dense, '+ dense count set' + (' and 4,096 query triples' if strip else ''), marker='^', color='tab:green')
    line(ax, img, '+ image check of the best hypotheses', marker='D', color='tab:red')
    ax.set_ylim(0, 204)
    finish(fig, ax, title, 'map area (km2)', 'queries found (of 204)', name)


def report_plot(strip):
    """Report part: geometry only and the image check of the best 300 hypotheses, both declared variants."""
    fig, ax = plt.subplots(figsize=(7.5, 5))
    runs = {100.0: 'B5km-single', 625.0: 'B12.5km-P5', 2460.0: 'B24.8km-P5o200'}
    if strip:
        c1, c2, s, what, name = 'dircd12kq4k', 'dircd12kq4k', 's3', 'strips of 7 images', 'night_found_report_strips.png'
        v2 = 'list ordered by the count tail'
    else:
        c1, c2, s, what, name = 'dircd12k', 'dircd12k-h25', 's0', 'single images', 'night_found_report_single.png'
        v2 = 'list ordered by the count tail, tolerance 2.5 m'
        old = [(AREA[k], found(f'aerial-report-{k}-tri-s0')) for k in ('H', 'B2.5km', 'B5km', 'B12.5km')]
        line(ax, old, 'method of 21 Nov', marker='o', color='0.5')
    geo = [(a, found(f'pc-report-{r}-{c1}-g8-{s}')) for a, r in runs.items()]
    img1 = [(a, found(f'ic-h1000-report-{r}-{c1}-g512-{s}-{IC}-n300', 'accepted')) for a, r in runs.items()]
    img2 = [(a, found(f'ic-h1000-report-{r}-{c2}-g512-{s}-ordnfa-{IC}-n300', 'accepted')) for a, r in runs.items()]
    line(ax, geo, 'geometry only', marker='s', color='tab:orange')
    line(ax, img1, 'image check, list ordered by the count', marker='D', color='tab:red')
    line(ax, img2, 'image check, ' + v2, marker='^', color='tab:blue')
    ax.set_ylim(0, 203)
    finish(fig, ax, f'Found on the report part against map area, {what}', 'map area (km2)',
           'queries found (of 203)', name)


def candidates_plot():
    fig, ax = plt.subplots(figsize=(7.5, 5))
    b, a = [], []
    for k in ('F', 'B2.5km', 'B5km', 'B12.5km'):
        b.append((AREA[k], med(f'ft-tune-{k}-c64_f10n10-s0', 'candidates')))
        a.append((AREA[k], med(f'ft-tune-{k}-c64_f10n10-s0', 'candidates_dir')))
    b.append((2460.0, med('pc-tune-B24.8km-P5o200-dir-g8-s0', 'candidates')))
    a.append((2460.0, med('pc-tune-B24.8km-P5o200-dir-g8-s0', 'candidates_dir')))
    line(ax, b, 'looked up', marker='o', color='tab:blue')
    line(ax, a, 'after the direction test (fitted and voted)', marker='s', color='tab:orange')
    finish(fig, ax, 'Candidates per query against map area', 'map area (km2)',
           'candidates per query (median, single images)', 'night_candidates.png', logy=True)


def funnel_plot():
    f = ROOT / 'diag' / 'ft_funnel_ft-tune-B12.5km-c64_f10n10_cd12k-s0.csv'
    if not f.exists():
        return
    r = list(csv.DictReader(f.open()))
    steps = [('capped', 'kept by the\nquery cap'), ('found', 'all 3 corners\nfound again'), ('in_pool', 'map triple\nexists'),
             ('stop_list', 'survives the\nstop list'), ('lookup', 'passes the\nlookup'), ('direction', 'passes the\ndirection test')]
    win = [np.median([float(q[c]) for q in r if q['wins'] == 'True']) for c, _ in steps]
    lose = [np.median([float(q[c]) for q in r if q['wins'] != 'True']) for c, _ in steps]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    x = np.arange(len(steps))
    ax.bar(x - 0.2, win, 0.4, label='true place verified', color='tab:blue')
    ax.bar(x + 0.2, lose, 0.4, label='vote loses', color='tab:orange')
    ax.set_xticks(x)
    ax.set_xticklabels([s for _, s in steps], fontsize=9)
    ax.set_yscale('log')
    ax.set_title('True query triples left after each step (625 km2, tune)')
    ax.set_xlabel('step')
    ax.set_ylabel('query triples per query (median)')
    ax.grid(True, axis='y', alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / 'night_funnel.png', dpi=150)
    plt.close(fig)
    print('wrote', OUT / 'night_funnel.png')


def time_plot():
    fig, ax = plt.subplots(figsize=(7.5, 5))
    t = [(100.0, med('pc-report-B5km-single-dircd12k-g512-s0', 'engine_ms')),
         (625.0, med('pc-report-B12.5km-P5-dircd12k-g512-s0', 'engine_ms')),
         (2460.0, med('pc-report-B24.8km-P5o200-dircd12k-g512-s0', 'engine_ms'))]
    line(ax, [(a, v / 1000.0) for a, v in t if v], 'lookup, vote and count (GPU)', marker='o', color='tab:blue')
    line(ax, [(a, 0.0036 * 300) for a, _ in t], 'image check of 300 hypotheses (GPU)', marker='s', color='tab:red')
    finish(fig, ax, 'Time per query against map area (single images)', 'map area (km2)', 'seconds per query (median)',
           'night_time.png', logy=True)


def method_plot():
    steps = ['Harris corners\nwith edge direction', 'triples\n(8 neighbours)', 'lookup in map pieces\n+ direction test',
             'fit and vote\nper piece', 'count with direction\n(dense corner set)', 'image check of the\nbest hypotheses']
    fig, ax = plt.subplots(figsize=(14, 2.0))
    w, gap = 1.9, 0.45
    for i, s in enumerate(steps):
        x0 = i * (w + gap)
        ax.add_patch(plt.Rectangle((x0, -0.45), w, 0.9, fc='white', ec='black'))
        ax.text(x0 + w / 2, 0, s, ha='center', va='center', fontsize=10)
        if i:
            ax.annotate('', xy=(x0, 0), xytext=(x0 - gap, 0), arrowprops=dict(arrowstyle='->'))
    ax.set_xlim(-0.1, len(steps) * (w + gap) - gap + 0.1)
    ax.set_ylim(-0.8, 0.8)
    ax.axis('off')
    ax.set_title('Method for the 2,460 km2 satellite map')
    fig.tight_layout()
    fig.savefig(OUT / 'night_method.png', dpi=150)
    plt.close(fig)
    print('wrote', OUT / 'night_method.png')


if __name__ == '__main__':
    tune_plot(0, 'night_found_tune_single.png', 'Found on the tune part against map area (single images)')
    tune_plot(3, 'night_found_tune_strips.png', 'Found on the tune part against map area (strips of 7 images)')
    report_plot(False)
    report_plot(True)
    candidates_plot()
    funnel_plot()
    time_plot()
    method_plot()


def coverage_plot():
    """True place among the first N hypotheses (truth used for this evaluation only), 2,460 km2, tune."""
    import math
    from ellipse_recog.aerial.data import Frames, Mount
    F, M = Frames(), Mount.load()
    ns = [1, 5, 20, 100, 300, 1000]
    runs = [('pc-hyp1000-pc-tune-B24.8km-P5o200-dircd12k-g512-s0', 'order by count, tolerance 2 m', 'tab:blue', '-'),
            ('pc-hyp1000-pc-tune-B24.8km-P5o200-dircd12k-h25-g512-s0', 'order by count, tolerance 2.5 m', 'tab:blue', '--'),
            ('pc-hyp1000-pc-tune-B24.8km-P5o200-dircd12k-g512-s0-ordnfa', 'order by chance probability, 2 m', 'tab:red', '-'),
            ('pc-hyp1000-pc-tune-B24.8km-P5o200-dircd12k-h25-g512-s0-ordnfa', 'order by chance probability, 2.5 m', 'tab:red', '--')]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for name, label, color, ls in runs:
        f = RES / f'{name}.npz'
        if not f.exists():
            continue
        z = np.load(f)
        first = []
        for k, fr in enumerate(z['frame']):
            R2, t2, _ = F.true_similarity(int(fr), M, 80.0)
            ang = math.atan2(R2[1, 0], R2[0, 0])
            ok = z['count'][k] > 0
            dt = np.linalg.norm(z['t'][k][:, :2] - t2, axis=1)
            dh = np.abs((z['head'][k] - ang + np.pi) % (2 * np.pi) - np.pi)
            hit = np.flatnonzero(ok & (dt <= 10.0) & (dh <= math.radians(5.0)))
            first.append(int(hit[0]) if len(hit) else 10 ** 9)
        first = np.array(first)
        cov = [int((first < n).sum()) for n in ns]
        print(label, cov)
        ax.plot(ns, cov, marker='o', color=color, linestyle=ls, label=label)
    ax.set_ylim(0, 204)
    finish(fig, ax, 'True place among the first N hypotheses (2,460 km2, tune, single images)',
           'N (hypotheses passed to the image check)', 'queries (of 204)', 'night_list_order.png')


if __name__ == '__main__':
    coverage_plot()
