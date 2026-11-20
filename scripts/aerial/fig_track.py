"""Figure: the flight track on the map with the query results (found / near / wrong place / refused) and the
tune / report split. Background: the building footprints (and the satellite raster if it is on disk).

    scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/fig_track.py [--run RUN_ID ...]
Output: data/work/demos/aerial/fig/track[_<run>].png
"""
from __future__ import annotations

import argparse
import os
import tomllib

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

from ellipse_recog.aerial import buildings  # noqa: E402
from ellipse_recog.aerial.data import OUT, Frames  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COL = dict(found='#1a9850', near='#fdae61', wrong='#d73027', refused='#878787')


def footprint_polys(b, box):
    st, P, c = b['outline_start'], b['outline'], b['centroid']
    sel = np.flatnonzero((c[:, 0] > box[0]) & (c[:, 0] < box[2]) & (c[:, 1] > box[1]) & (c[:, 1] < box[3]))
    return [P[st[k]:st[k + 1]] for k in sel]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', nargs='*', default=[])
    ap.add_argument('--margin', type=float, default=150.0)
    ap.add_argument('--combine', default=None, help='draw all --run files in one figure with this name')
    ap.add_argument('--title', default=None)
    a = ap.parse_args()
    F = Frames()
    b = buildings.load()
    ok = F.ok
    tr = F.enu[ok, :2]
    box = (*(tr.min(0) - a.margin), *(tr.max(0) + a.margin))
    sp = tomllib.load(open(f'{REPO}/configs/aerial/split.toml', 'rb'))['split'] if os.path.exists(
        f'{REPO}/configs/aerial/split.toml') else None
    runs = a.run or [None]
    if a.combine:
        runs = [a.combine]
    for run in runs:
        fig, ax = plt.subplots(figsize=(10, 9))
        ax.add_collection(PolyCollection(footprint_polys(b, box), facecolor='#d9d9d9', edgecolor='#737373', lw=0.5,
                                         label='building footprints (Microsoft, ODbL)'))
        ax.plot(tr[:, 0], tr[:, 1], '-', color='#4575b4', lw=0.8, label='flight track (RTK)')
        if sp is not None:
            # split line ax * e + ay * n = line, with the margin band
            e = np.linspace(box[0], box[2], 2)
            for off, ls in ((0, '-'), (-sp['margin'], ':'), (sp['margin'], ':')):
                if abs(sp['ay']) > 1e-9:
                    ax.plot(e, (sp['line'] + off - sp['ax'] * e) / sp['ay'], ls, color='k', lw=1)
                else:
                    ax.axvline(sp['line'] + off, ls=ls, color='k', lw=1)
            ax.text(0.02, 0.02, 'tune part: left of the line, report part: right (dotted: margin)',
                    transform=ax.transAxes, fontsize=9)
        title = 'MARS-LVIG AMtown01: flight track over the building map'
        if run:
            files = a.run if a.combine else [run]
            df = pd.concat([pd.read_csv(f'{OUT}/results/{r}.csv') for r in files])
            st = np.where(df.found, 'found', np.where(df.wrong_place, 'wrong', np.where(df.answered, 'near', 'refused')))
            for k, c in COL.items():
                s = st == k
                ax.scatter(df.e[s], df.n_[s], s=28, c=c, edgecolors='k', linewidths=0.4, zorder=5,
                           label=f'{k}: {int(s.sum())}')
            title = a.title or f'{run}: {len(df)} queries'
        # scale bar and north arrow
        x0, y0 = box[0] + 30, box[1] + 60
        ax.plot([x0, x0 + 200], [y0, y0], 'k-', lw=3)
        ax.text(x0 + 100, y0 + 12, '200 m', ha='center', fontsize=10)
        ax.annotate('N', xy=(box[2] - 40, box[3] - 30), xytext=(box[2] - 40, box[3] - 110),
                    arrowprops=dict(arrowstyle='->', lw=2), ha='center', fontsize=12)
        ax.set_xlim(box[0], box[2])
        ax.set_ylim(box[1], box[3])
        ax.set_aspect('equal')
        ax.set_xlabel('east (m)')
        ax.set_ylabel('north (m)')
        ax.set_title(title)
        ax.legend(loc='upper left', fontsize=9)
        os.makedirs(f'{OUT}/fig', exist_ok=True)
        fig.tight_layout()
        fig.savefig(f'{OUT}/fig/track' + (f'_{run}' if run else '') + '.png', dpi=110)
        plt.close(fig)


if __name__ == '__main__':
    main()
