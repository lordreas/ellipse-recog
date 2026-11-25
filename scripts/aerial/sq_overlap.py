"""False agreements against the footprint overlap of the two queries (brief "seq"; ORACLE overlap from the truth).

    env -u PYTHONPATH uv run python scripts/aerial/sq_overlap.py --runs sq-s0-2460-oracle-pair sq-s0-2460-oracle-pair-long \
        --N 300 --tol 10

Per overlap bin: query pairs, pairs with at least one false agreeing hypothesis pair (list; control), the number of
false agreeing hypothesis pairs per query pair, and the same rate per hypothesis pair against the uniform model
(pi tol^2 / map area x 2 tol_deg / 360 for independent places).
"""
import argparse
import math

import numpy as np
import pandas as pd

from ellipse_recog.aerial.data import OUT

BINS = [-0.01, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--N', type=int, default=300)
    ap.add_argument('--tol', type=float, default=10.0)
    ap.add_argument('--tol-deg', type=float, default=5.0)
    ap.add_argument('--km2', type=float, default=2460.0)
    a = ap.parse_args()
    d = pd.concat([pd.read_csv(f'{OUT}/results/{r}.csv') for r in a.runs])
    c = pd.concat([pd.read_csv(f'{OUT}/results/{r}-nim.csv') for r in a.runs])

    def sel(x):
        return x[(x.N == a.N) & (x.tol_m == a.tol) & (x.tol_deg == a.tol_deg) & (x.tol_rel == 0)]
    d, c = sel(d), sel(c)
    c = c.assign(overlap_oracle=d.overlap_oracle.to_numpy())    # same rows in the same order
    assert (d.frame.to_numpy() == c.frame.to_numpy()).all()
    p_uniform = math.pi * a.tol ** 2 / (a.km2 * 1e6) * 2 * a.tol_deg / 360.0
    rows = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (d.overlap_oracle > lo) & (d.overlap_oracle <= hi)
        dd, cc = d[m.to_numpy()], c[m.to_numpy()]
        npairs = len(dd) * a.N * a.N
        rows.append(dict(overlap=f'{max(lo, 0):.1f}-{hi:.1f}' if lo >= 0 else '0', query_pairs=len(dd),
                         gaps=f'{dd.gap.min()}-{dd.gap.max()}' if len(dd) else '',
                         with_false_agreement=int((dd.n_agree_false > 0).sum()),
                         control_with_agreement=int((cc.n_agree > 0).sum()),
                         false_pairs_per_query_pair=dd.n_agree_false.sum() / max(len(dd), 1),
                         rate_per_hypothesis_pair=dd.n_agree_false.sum() / max(npairs, 1),
                         control_rate=cc.n_agree.sum() / max(npairs, 1)))
    out = pd.DataFrame(rows)
    print(f'N {a.N}, {a.tol:g} m, {a.tol_deg:g} deg; uniform model for independent places: {p_uniform:.2e} per '
          f'hypothesis pair ({p_uniform * a.N * a.N:.2e} per query pair)')
    print(out.to_string(index=False, float_format=lambda v: f'{v:.3g}'))


if __name__ == '__main__':
    main()
