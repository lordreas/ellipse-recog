"""Plots of the hash dimensionality study (brief "dims"; docs/sat_dims.md): one point per variant at one tolerance,
x = bits of the key. (a) share of the true tuples kept (ORACLE: of the tuples with all corners found again, the share
the map built and the lookup keeps), (b) predicted candidates per query at 2,460 km2, (c) predicted tune queries
whose true bin is verified (512 per piece).

    env -u PYTHONPATH uv run python scripts/aerial/dm_plots.py --table dm_table_a_own_a_own [--r 2.5 --a 10]
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from ellipse_recog.aerial.data import OUT  # noqa: E402

FIG = f'{OUT}/fig/night2'
GROUPS = {'2 points': ['k2_d2'], '3 points': ['k3', 'k3_dd1', 'k3_dd2', 'k3_d3', 'k3_fit'],
          '3 points, no scale': ['k3s', 'k3s_d3'], '4 points': ['k4', 'k4_dd1', 'k4_dd3', 'k4_d4', 'k4drop'],
          '4 points, no scale': ['k4s', 'k4s_d4'], '5 points': ['k5', 'k5_dd4'],
          'level 2': ['l2s5', 'l2s6', 'l2d5', 'l2d6', 'l2s3', 'l2s5_dd', 'l2s6_dd', 'l2d5_dd', 'l2d6_dd', 'l2s3_dd']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--table', nargs='+', required=True, help='diag/<name>.csv of dm_vote.py (several are joined)')
    ap.add_argument('--r', type=float, default=2.5)
    ap.add_argument('--a', type=float, default=10.0)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    parts = []
    for t in a.table:                                    # name[:suffix]: the suffix marks the variants of a table
        name, _, suf = t.partition(':')
        x = pd.read_csv(f'{OUT}/diag/{name}.csv')
        x['base'] = x.variant
        x['variant'] = x.variant + suf
        parts.append(x)
    df = pd.concat(parts).drop_duplicates(['variant', 'r', 'a'])
    df = df[(df.r == a.r) & (df.a == a.a)]
    os.makedirs(FIG, exist_ok=True)
    panels = [('kept_share', 'share of true tuples kept (oracle)', False, 'kept'),
              ('cand_2460', 'candidates per query at 2,460 km2', True, 'candidates'),
              ('verified_B512', 'tune queries with the true bin verified (predicted)', False, 'verified')]
    for col, ylab, logy, name in panels:
        if col not in df:
            continue
        fig, ax = plt.subplots(figsize=(8.0, 4.8))
        markers = dict(zip(GROUPS, 'os^vDPX'))
        cmap = plt.get_cmap('tab20')
        n = 0
        for lab, vs in GROUPS.items():
            for v in vs:
                x = df[df.base == v].dropna(subset=[col])
                if not len(x):
                    continue
                for vv, xx in x.groupby('variant'):
                    ax.scatter(xx.bits, xx[col], label=f'{vv} ({int(xx.numbers.iloc[0])} numbers)', s=40,
                               marker=markers[lab], color=cmap(n % 20))
                    n += 1
        if logy:
            ax.set_yscale('log')
        ax.set_xlabel('bits of the key (chance match of two unrelated tuples)')
        ax.set_ylabel(ylab)
        ax.set_title(ylab.capitalize())
        ax.legend(fontsize=7, loc='center left', bbox_to_anchor=(1.01, 0.5))
        fig.tight_layout()
        out = f'{FIG}/dims_{name}{a.tag}.png'
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(out)


if __name__ == '__main__':
    main()
