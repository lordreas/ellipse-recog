"""Plain plots: share of found freeway queries against the distance between the query and the map drive, one figure
per direction of travel.

    env -u PYTHONPATH uv run python scripts/boreas/freeway_distance_plot.py [--combined]

Reads the per-query table of the held-out run of the object check (data/work/demos/limits/tables/lv-ho-fw-perquery.csv:
reference triples and triples with the object check) and the quad reference of the run ref2-gpu-fw, through
`freeway_direction.load()`. Found = within 2 m and 5 deg. Direction per scan from the heading against the nearest map
keyframe (`freeway_direction.py`: same direction under 90 deg, opposite 90 deg or more). The 5,178 Glen Shields frames
of the set FN (not on the freeway, "other drives") are left out. Bands of the distance to the nearest map keyframe
(`near_map_m`): 1 m up to 5 m, then 5 m up to 50 m, then all beyond 50 m; a band with fewer than 20 scans of the
direction is left out, and the line is broken where a band between two drawn bands is left out.
Output: data/work/demos/limits/fig/freeway_found_by_distance_{same,opposite}.png
``--combined``: also the earlier figure of both directions together, freeway_found_by_distance.png (not written by
default).
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from freeway_direction import W, load  # noqa: E402

FIG = W / 'demos' / 'limits' / 'fig'
BANDS = [0, 5, 15, 20, 25, 30, 35, 40, 45, 50, 150]                # combined figure (earlier bands)
BANDS_DIR = [0, 1, 2, 3, 4, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, np.inf]
MIN_SCANS = 20
LINES = (('obj', 'o-', '#009E73', 'triples with the object check'), ('ref', 's-', '#0072B2', 'triples'),
         ('quad', '^-', '#E69F00', 'quads'))
TITLE = {'same': 'same direction as the map drive', 'opposite': 'opposite direction to the map drive'}


def combined(d: pd.DataFrame):
    """The earlier figure: both directions together (FN left out), legend inside the axes."""
    d = d[d['set'] != 'FN'].copy()
    d['band'] = pd.cut(d['near_map_m'], BANDS, right=False)
    g = d.groupby('band', observed=True)
    rows = pd.DataFrame({'queries': g.size(), 'triples': g['ref'].apply(lambda s: (s == 'found').mean()),
                         'check': g['obj'].apply(lambda s: (s == 'found').mean()),
                         'quads': g['quad'].apply(lambda s: (s == 'found').mean())})
    print(rows.round(3).to_string())
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.plot(x, 100 * rows['check'], 'o-', c='#009E73', label='triples with the object check')
    ax.plot(x, 100 * rows['triples'], 's-', c='#0072B2', label='triples')
    ax.plot(x, 100 * rows['quads'], '^-', c='#E69F00', label='quads')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{int(b.left)}-{int(b.right)}\n({k:,})' for b, k in zip(rows.index, rows['queries'])], fontsize=8)
    ax.set_xlabel('distance between the query and the map drive (m), with the number of queries')
    ax.set_ylabel('found queries (%)')
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=9)
    fig.suptitle('Freeway (57 km map): found queries against the distance to the map drive')
    fig.tight_layout()
    out = FIG / 'freeway_found_by_distance.png'
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print('wrote', out)


def band_name(lo: float, hi: float) -> str:
    return f'over {lo:g}' if np.isinf(hi) else f'{lo:g}-{hi:g}'


def per_direction(d: pd.DataFrame, dn: str):
    g = d[d['direction'] == dn]
    b = pd.cut(g['near_map_m'], BANDS_DIR, right=False, labels=False)
    rows = []
    for i in range(len(BANDS_DIR) - 1):
        h = g[b == i]
        if len(h) >= MIN_SCANS:
            rows.append({'band': i, 'name': band_name(BANDS_DIR[i], BANDS_DIR[i + 1]), 'scans': len(h),
                         **{k: int((h[k] == 'found').sum()) for k, *_ in LINES}})
    t = pd.DataFrame(rows)
    left_out = len(g) - int(t['scans'].sum())
    print(f'{dn}: {len(g)} scans, {left_out} in bands with fewer than {MIN_SCANS} scans (left out)')
    print(t.to_string(index=False))
    # x positions of the drawn bands; NaN between two bands that are not neighbours breaks the line
    x = np.arange(len(t), dtype=float)
    gap = np.flatnonzero(np.diff(t['band'].to_numpy()) > 1) + 1
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    n = int(t['scans'].sum())
    for k, style, colour, name in LINES:
        y = 100.0 * t[k].to_numpy() / t['scans'].to_numpy()
        ax.plot(np.insert(x, gap, np.nan), np.insert(y, gap, np.nan), style, c=colour,
                label=f'{name} (found {int(t[k].sum()):,} of {n:,})')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{s}\n({k:,})' for s, k in zip(t['name'], t['scans'])], fontsize=8)
    ax.set_xlim(-0.5, len(t) - 0.5)
    ax.set_xlabel('distance between the scan and the map drive (m), with the number of scans')
    ax.set_ylabel('found scans (%)')
    ax.set_ylim(-3, 103)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=9, frameon=False)
    fig.suptitle(f'Boreas RT freeway split, {TITLE[dn]}: found scans against the distance to the map drive')
    fig.tight_layout()
    out = FIG / f'freeway_found_by_distance_{dn}.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('wrote', out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--combined', action='store_true', help='also write the earlier figure of both directions')
    a = ap.parse_args()
    d = load()
    FIG.mkdir(parents=True, exist_ok=True)
    for dn in TITLE:
        per_direction(d, dn)
    if a.combined:
        combined(d)


if __name__ == '__main__':
    main()
