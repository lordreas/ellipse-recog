"""Tables of the G4 results (found, wrong, not-in-map answered, n) per part from the results CSVs.

    env -u PYTHONPATH uv run python scripts/vigor/g4_summary.py [tag ...]
"""
from __future__ import annotations

import sys

import pandas as pd

import data as D

DEFAULT = ['mk2__e2d_rigid_tile__tile', 'mk2__e2d_rigid_area__area', 'mk2__e2d_rigid_open__tile',
           'mk2__e2d_rigid_open__area', 'mk2__e2d_tile2__tile', 'mk2__e2d_area__area']


def main():
    tags = sys.argv[1:] or DEFAULT
    rows = []
    for tag in tags:
        for part in ('tune', 'report'):
            p = D.OUT / 'results' / f'{tag}__{part}.csv'
            if not p.exists():
                continue
            d = pd.read_csv(p)
            i, o = d[d.in_map], d[~d.in_map]
            f = i[i.found]
            rows.append(dict(variant=tag, part=part, n_in=len(i), found=int(i.found.sum()), wrong=int(i.wrong.sum()),
                             n_out=len(o), out_answered=int(o.answered.sum()) if len(o) else None,
                             te_median=round(float(f.te.median()), 2) if len(f) else None,
                             re_median=round(float(f.re.median()), 2) if len(f) else None,
                             landmarks_median=float(i.n.median())))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
