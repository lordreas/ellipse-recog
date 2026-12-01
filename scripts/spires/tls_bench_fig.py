"""Plain plots of the TLS bench (docs/spires_tls_bench.md), from the stored per-query tables and ellipsoid pairs.

  env -u PYTHONPATH uv run python scripts/spires/tls_bench_fig.py --split tune --dets objects,corners16,...

Figures in WORK_ROOT/demos/spires_tls/figures/: ratio_<split>.png (found / chance at 1 m per detector, 1 s
submaps, TLS map and mobile map, queries within 2 m of the mobile map path); ellerr_<split>.png (centre error
along the axes of the map ellipsoid against the axis standard deviation, 1 s submaps against the TLS map);
sweep_<split>.png (round 2: ratio against the landmarks per query of the selective scale space).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tls_bench as B  # noqa: E402

COL = ('#2a78d6', '#eb6834', '#1baf7a')       # categorical slots 1-3 of the plot palette


def _plain(axis, ticks):
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(ScalarFormatter())
    axis.set_minor_formatter(NullFormatter())


def ratio_plot(split, dets, out):
    vals = {m: [] for m in ('tls', 'mobile')}
    for det in dets:
        for m in vals:
            f = B.OUT / 'eval' / f'{split}_{det}_sub_{m}.csv'
            r = pd.read_csv(f) if f.exists() else None
            if r is None:
                vals[m].append(np.nan)
                continue
            r = r[r['view_m'] <= 2.0]
            vals[m].append(B.pooled(r)['ratio'] if len(r) else np.nan)
    x = np.arange(len(dets))
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (m, lab) in enumerate((('tls', 'TLS map'), ('mobile', 'mobile map'))):
        ax.bar(x + (i - 0.5) * 0.38, vals[m], 0.36, color=COL[i], label=lab)
    ax.set_xticks(x, dets)
    ax.set_yscale('log')
    _plain(ax.yaxis, [2, 4, 6, 10, 20, 40, 60])
    ax.set_ylabel('found / chance at 1 m')
    ax.set_xlabel('detector')
    ax.set_title('Found-again fraction over chance, 1 s submaps')
    ax.legend(frameon=False)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def ellerr_plot(split, out):
    z = np.load(B.OUT / 'ell' / f'{split}_sub_tls.npz')
    ea = np.abs(np.einsum('nij,ni->nj', z['Um'], z['e']))
    sm = z['sm']
    bins = np.geomspace(0.02, 2.0, 12)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for c, name in enumerate(B.ELL_CLASSES):
        s = z['mk'] == c
        xs, es = sm[s].ravel(), ea[s].ravel()
        k = np.digitize(xs, bins)
        cx, cy = [], []
        for b in range(1, len(bins)):
            sel = k == b
            if sel.sum() >= 30:
                cx.append(np.sqrt(bins[b - 1] * bins[b]))
                cy.append(np.sqrt(np.mean(es[sel] ** 2)))
        ax.plot(cx, cy, '-o', color=COL[c], lw=2, ms=5, label=name)
    ax.set_xscale('log')
    ax.set_yscale('log')
    _plain(ax.xaxis, [0.03, 0.1, 0.3, 1.0])
    _plain(ax.yaxis, [0.2, 0.3, 0.4, 0.5])
    ax.set_xlabel('axis standard deviation of the map ellipsoid (m)')
    ax.set_ylabel('RMS centre error along the axis (m)')
    ax.set_title('Centre error against ellipsoid axis size')
    ax.legend(frameon=False)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def sweep_plot(split, out):
    """Round 2: ratio at 1 m against the landmarks per query for the selective scale space (submaps)."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    i = 0
    for field, lab in (('ss_tsdf', 'distance'), ('ss_occ', 'occupancy')):
        names = [k for k in B.SWEEP2 if k.startswith(field + '@') and not k.endswith('all')]
        for m, mlab, ls in (('tls', 'TLS tiles', '-'), ('v5sub', 'TLS virtual submaps', '--')):
            xs, ys = [], []
            for det in names:
                f = B.OUT / 'eval' / f'{split}_{det}_sub_{m}.csv'
                if f.exists():
                    r = pd.read_csv(f)
                    xs.append(r['n'].median())
                    ys.append(B.pooled(r)['ratio'])
            if xs:
                o = np.argsort(xs)
                ax.plot(np.array(xs)[o], np.array(ys)[o], ls, marker='o', color=COL[i // 2], lw=2, ms=5,
                        label=f'{lab}, {mlab}')
            i += 1
    ax.set_xlabel('landmarks per query (median)')
    ax.set_ylabel('found / chance at 1 m')
    ax.set_title('Selective scale space: ratio against count')
    ax.legend(frameon=False)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='tune')
    ap.add_argument('--dets', default='objects,corners16,topview,ss_tsdf,ss_occ,ell,ellplane')
    a = ap.parse_args()
    fd = B.OUT / 'figures'
    fd.mkdir(exist_ok=True)
    ratio_plot(a.split, a.dets.split(','), fd / f'ratio_{a.split}.png')
    if (B.OUT / 'ell' / f'{a.split}_sub_tls.npz').exists():
        ellerr_plot(a.split, fd / f'ellerr_{a.split}.png')
    sweep_plot(a.split, fd / f'sweep_{a.split}.png')


if __name__ == '__main__':
    main()
