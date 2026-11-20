"""How far the satellite roof landmarks and the Microsoft building footprints agree inside the tile box.

    scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/source_agreement.py
"""
from __future__ import annotations

import tomllib
import os

import numpy as np
from matplotlib.path import Path
from scipy.spatial import cKDTree

from ellipse_recog.aerial import buildings, satmap
from ellipse_recog.aerial import maps as MP

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    for v, mname in (('seg_roof30', 'msb'), ('cor_roofc', 'msbc')):
        s = satmap.sat_map(v)
        b = s.meta['box']
        m = MP.build_map(mname, 2500)
        inb = (m.x[:, 0] >= b['e0']) & (m.x[:, 0] <= b['e1']) & (m.x[:, 1] >= b['n0']) & (m.x[:, 1] <= b['n1'])
        mx = m.x[inb]
        ts, tm = cKDTree(s.x), cKDTree(mx)
        line = f'{v} ({len(s)} in the tile box, {len(s) / b["km2"]:.0f}/km2) against {mname} ({len(mx)}, ' \
               f'{len(mx) / b["km2"]:.0f}/km2):'
        for r in (3.0, 5.0):
            a1 = np.isfinite(tm.query(s.x, distance_upper_bound=r)[0]).mean()
            a2 = np.isfinite(ts.query(mx, distance_upper_bound=r)[0]).mean()
            line += f' within {r:g} m: satellite with a footprint partner {a1:.2f}, footprint with a satellite partner {a2:.2f};'
        if v == 'seg_roof30':
            bb = buildings.load()
            st, P, c = bb['outline_start'], bb['outline'], bb['centroid']
            sel = np.flatnonzero((c[:, 0] >= b['e0'] - 50) & (c[:, 0] <= b['e1'] + 50) & (c[:, 1] >= b['n0'] - 50) &
                               (c[:, 1] <= b['n1'] + 50))
            on = np.zeros(len(s), bool)
            for k in sel:
                on |= Path(P[st[k]:st[k + 1]]).contains_points(s.x, radius=2.0) | \
                    Path(P[st[k]:st[k + 1]]).contains_points(s.x, radius=-2.0)
            line += f' satellite roof centroids on a footprint polygon (2 m) {on.mean():.2f}'
        print(line)


if __name__ == '__main__':
    main()
