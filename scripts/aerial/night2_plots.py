"""Plain plots of the night 2026-11-24/25 (hash dimensionality) from the per-variant table of the statistics study.

    env -u PYTHONPATH uv run python scripts/aerial/night2_plots.py [table.csv]
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2] / 'data' / 'work' / 'demos' / 'aerial'
OUT = ROOT / 'fig' / 'night2'
COLOR = {2: 'tab:green', 3: 'tab:red', 4: 'tab:blue', 5: 'tab:purple'}
# variant -> (points, directions in the hash); the forms at today's tolerances (2.5 m, 10 deg)
FORMS = {'k2_d2': (2, 2), 'k3': (3, 0), 'k3_dd1': (3, 1), 'k3_dd2': (3, 2), 'k3_d3': (3, 3), 'k4': (4, 0),
         'k4_dd1': (4, 1), 'k4_dd3': (4, 3), 'k4_d4': (4, 4), 'k5': (5, 0), 'k5_dd4': (5, 4)}
MARK = {0: 'o', 1: 'v', 2: '^', 3: 's', 4: 'D'}


def load(path):
    rows = {}
    for r in csv.DictReader(open(path)):
        if float(r['r']) == 2.5 and float(r['a']) == 10.0 and r['variant'] in FORMS:
            rows[r['variant']] = r
    return rows


def scatter(rows, col, title, ylabel, name, logy=False, ylim=None):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for v, r in rows.items():
        if r[col] in ('', 'nan'):
            continue
        k, d = FORMS[v]
        ax.plot(float(r['bits']), float(r[col]), marker=MARK[d], color=COLOR[k], markersize=9, linestyle='none')
    h = [Line2D([], [], marker='o', color=COLOR[k], linestyle='none', markersize=9, label=f'{k} points') for k in COLOR]
    h += [Line2D([], [], marker=MARK[d], color='0.4', linestyle='none', markersize=9,
                 label=f'{d} direction{"s" if d != 1 else ""} in the hash') for d in MARK]
    if logy:
        ax.set_yscale('log')
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_title(title)
    ax.set_xlabel('selectivity of the hash (bits)')
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend(handles=h, fontsize=8, ncol=2)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)
    print('wrote', OUT / name)


RES = ROOT / 'results'
IC = 'gpu05-mean_z-thrall100'


def ic_found(run, n=300):
    """Queries accepted by the image check within 10 m and 5 deg, and the number of queries (recomputed)."""
    f = RES / f'ic-h1000-{run}-g512-s0-ordnfa-{IC}-n{n}.csv'
    if not f.exists():
        return None
    r = list(csv.DictReader(f.open()))
    ok = [q for q in r if float(q['score']) > float(q['thr'])]
    return sum(float(q['te']) <= 10.0 and float(q['re']) <= 5.0 for q in ok), len(r)


def first_true(name):
    """frame -> index of the first true hypothesis of a list (truth used for this evaluation only)."""
    import math
    import numpy as np
    from ellipse_recog.aerial.data import Frames, Mount
    f = RES / f'pc-hyp1000-{name}-g512-s0-ordnfa.npz'
    if not f.exists():
        return None
    F, M = Frames(), Mount.load()
    z, out = np.load(f), {}
    for k, fr in enumerate(z['frame']):
        R2, t2, _ = F.true_similarity(int(fr), M, 80.0)
        ang = math.atan2(R2[1, 0], R2[0, 0])
        dt = np.linalg.norm(z['t'][k][:, :2] - t2, axis=1)
        dh = np.abs((z['head'][k] - ang + np.pi) % (2 * np.pi) - np.pi)
        hit = np.flatnonzero((z['count'][k] > 0) & (dt <= 10.0) & (dh <= math.radians(5.0)))
        out[int(fr)] = int(hit[0]) if len(hit) else 10 ** 9
    return out


def final_plot():
    """Found with the image check (best 300 hypotheses, frozen threshold), tune, 625 and 2,460 km2."""
    import numpy as np
    rows = [('triples, setting of 24 Nov', 'tk625-ref', 'tune-B24.8km-P5o200-dircd12k-h25', '0.6'),
            ('triples, 12 query neighbours, 4,096 triples', 'tk625-t12', 'tk2460-t12', 'tab:red'),
            ('pairs with 2 directions', 'tk625-k2', 'tk-tune-B24.8km-P5o200-k2-rel01-key-all', 'tab:green'),
            ('pairs + triples of 24 Nov, merged', 'tk625-mk2ref', 'tk2460-mrrk2k3', 'tab:olive'),
            ('pairs + larger triple set, merged', 'tk625-mk2t12', 'tk2460-mrrk2t12', 'tab:blue')]
    fig, ax = plt.subplots(figsize=(8, 5))
    w = 0.16
    for i, (label, a, b, color) in enumerate(rows):
        v = [ic_found(a), ic_found(b)]
        x = [k + (i - 2) * w for k, q in enumerate(v) if q]
        y = [q[0] for q in v if q]
        ax.bar(x, y, w, label=label, color=color)
        print(label, v)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['625 km2', '2,460 km2'])
    ax.set_ylim(0, 204)
    ax.set_title('Found on the tune part with the image check (single images)')
    ax.set_xlabel('map area')
    ax.set_ylabel('queries found (of 204)')
    ax.grid(True, axis='y', alpha=0.3)
    ax.legend(fontsize=8, loc='lower right')
    fig.tight_layout()
    fig.savefig(OUT / 'night2_found_tune.png', dpi=150)
    plt.close(fig)
    print('wrote', OUT / 'night2_found_tune.png')


def strips_plot():
    """Strips of 7 images at 2,460 km2: found with the image check (best 300, frozen strip threshold), tune."""
    rows = [('triples, setting of 24 Nov', 'tk2460s-ref', '0.6'),
            ('triples, 12 query neighbours', 'tk2460s-t12', 'tab:red'),
            ('pairs with 2 directions', 'tk2460s-k2', 'tab:green'),
            ('pairs + triples of 24 Nov, merged', 'tk2460s-mrrk2k3', 'tab:olive'),
            ('pairs + 12-neighbour triples, merged', 'tk2460s-mrrk2t12', 'tab:blue')]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for i, (label, run, color) in enumerate(rows):
        f = RES / f'ic-h1000-{run}-g512-s3-ordnfa-{IC}-n300.csv'
        if not f.exists():
            continue
        r = list(csv.DictReader(f.open()))
        ok = [q for q in r if float(q['score']) > float(q['thr'])]
        v = sum(float(q['te']) <= 10.0 and float(q['re']) <= 5.0 for q in ok)
        ax.bar(i, v, 0.7, label=label, color=color)
        print(label, v, len(r))
    ax.set_xticks([])
    ax.set_ylim(0, 204)
    ax.set_title('Found on the tune part with the image check (strips of 7, 2,460 km2)')
    ax.set_xlabel('hypothesis list')
    ax.set_ylabel('queries found (of 204)')
    ax.grid(True, axis='y', alpha=0.3)
    ax.legend(fontsize=8, loc='lower right')
    fig.tight_layout()
    fig.savefig(OUT / 'night2_found_tune_strips.png', dpi=150)
    plt.close(fig)
    print('wrote', OUT / 'night2_found_tune_strips.png')


def order_plot():
    """True place among the best 300 hypotheses against map area for 2, 3 and 4 points (share of the common queries)."""
    forms = [('2 points + 2 directions', 'tab:green', 'o', {100: 'tk-tune-B5km-single-k2-rel01-key',
              625: 'tk-tune-B12.5km-P5-k2-rel01-key', 2460: 'tk-tune-B24.8km-P5o200-k2-rel01-key-all'}),
             ('3 points + 3 directions', 'tab:red', 's', {100: 'tk-tune-B5km-single-k3-fit',
              625: 'tk-ref-B12.5km-P5-dircd12k-h25', 2460: 'pc-tune-B24.8km-P5o200-dircd12k-h25'}),
             ('4 points + 4 directions', 'tab:blue', 'D', {100: 'tk-tune-B5km-single-k4-rel0123-q99999',
              2460: 'tk-tune-B24.8km-P5o200-k4-rel0123-q99999'})]
    lists = {(lab, a): first_true(n) for lab, _, _, d in forms for a, n in d.items()}
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for lab, color, mark, d in forms:
        pts = []
        for a in sorted(d):
            here = [v for (l2, a2), v in lists.items() if a2 == a and v is not None]
            mine = lists[(lab, a)]
            if mine is None:
                continue
            common = set.intersection(*[set(v) for v in here])
            pts.append((a, 100.0 * sum(mine[k] < 300 for k in common) / len(common)))
            print(lab, a, len(common), sum(mine[k] < 300 for k in common))
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=mark, color=color, label=lab)
    ax.set_xscale('log')
    ax.set_ylim(50, 100)
    ax.set_title('True place among the best 300 hypotheses (tune, single images)')
    ax.set_xlabel('map area (km2)')
    ax.set_ylabel('queries (%)')
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / 'night2_tuple_order.png', dpi=150)
    plt.close(fig)
    print('wrote', OUT / 'night2_tuple_order.png')


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'final':
        final_plot()
        strips_plot()
        order_plot()
        return
    path = sys.argv[1] if len(sys.argv) > 1 else ROOT / 'diag' / 'dm_table_a_own_a_own.csv'
    rows = load(path)
    scatter(rows, 'verified_B512', 'Predicted queries with the true place verified (2,460 km2, tune)',
            'queries (of 204)', 'night2_dims_verified.png', ylim=(0, 204))
    scatter(rows, 'votes_found_med', 'True votes per query against the selectivity of the hash',
            'true votes in the true bin (median)', 'night2_dims_true_votes.png')
    scatter(rows, 'cand_2460', 'Chance candidates per query against the selectivity of the hash (2,460 km2)',
            'candidates per query', 'night2_dims_candidates.png', logy=True)


if __name__ == '__main__':
    main()
