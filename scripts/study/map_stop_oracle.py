"""Stop list (scale plan S4) against the map oracle: do the true hits lie in the crowded lookup cells? Offline, CPU.

Reads the true hits of ``map_oracle.py`` (``<tag>_hits.npz``: map triple row of every true hit that passes the
fit bound, its probe and whether its probe starts before the candidate cap) and the map triples of the same
engine cache. For every stop list (``core.tuples.select_map_tuples``: rule x share removed) it reports the
share of the true hits whose map triple stays, overall and per set, and the share of the expected candidates
that stays (probes distributed like the map triples: a cell with n triples, of which k stay, gives n x k of
n x n; the measure of ``scripts/boreas/map_statistics.py``). It also compares the cell occupancy of the hit
triples with that of all triples. Further variant (after the list): ``min_views`` 2 and 3, map triples formed in at
least that many map views (``core.tuples.map_tuple_views``). Ground truth enters only through the oracle
(evaluation).

  env -u PYTHONPATH uv run python scripts/study/map_stop_oracle.py --tag gs_val
  scripts/tools/mem_run.sh 12 env -u PYTHONPATH uv run python scripts/study/map_stop_oracle.py --tag fw
Output: data/work/demos/scale/map/<tag>_stop_oracle.csv (and printed).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.core.engine import config_from_dict  # noqa: E402
from ellipse_recog.core.tuples import cell_occupancy, map_tuple_views, select_map_tuples  # noqa: E402
from ellipse_recog.landmarks.map import LandmarkMap  # noqa: E402
from ellipse_recog.methods.ours_engine import boreas_views  # noqa: E402

OUT = work_root() / 'demos' / 'scale' / 'map'
RULES = ('cap_span', 'cap_random', 'drop_cells')
DROPS = (0.05, 0.10, 0.20, 0.30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    a = ap.parse_args()
    H = np.load(OUT / f'{a.tag}_hits.npz')
    info = json.loads(str(H['info']))
    Q = pd.read_csv(OUT / f'{a.tag}_queries.csv')
    z = np.load(info['cache'])
    tuples, hashes = z['tuples'], z['hashes']
    assert len(tuples) == int(H['n_map_tuples'])
    qset = Q['set'].to_numpy()[H['query']]
    found = Q['found'].to_numpy()[H['query']]
    reached = H['reached'].astype(bool)
    rows = []
    inv, n = cell_occupancy(hashes, 1.6)
    seen = n[inv]
    occ_hit = seen[H['map_row']]
    lines = [f'cell occupancy seen by a triple: all triples p10/50/90 {np.quantile(seen, [.1, .5, .9]).round(0)}, '
             f'hit triples {np.quantile(occ_hit, [.1, .5, .9]).round(0)}' if len(occ_hit) else 'no hits']
    for q in (0.5, 0.7, 0.8, 0.9, 0.95):
        thr = np.quantile(seen, q)
        lines.append(f'  triples in cells above the {q:.2f} quantile of the occupancy ({thr:.0f}): '
                     f'{100 * (seen > thr).mean():.1f}% of all triples, {100 * (occ_hit > thr).mean():.1f}% of the hits')
    lm = LandmarkMap.load(Path(info['map']) / 'landmarks.npz')
    cfg = config_from_dict(dict(take=8, vote_dof='gravity', extra=dict(tuple='triple_gravity')))
    nv = map_tuple_views(lm.xyz, boreas_views(lm), cfg, tuples)
    hv = nv[H['map_row']]
    lines.append(f'views per map triple: p50/p90 {np.quantile(nv, [.5, .9])}, of the hit triples {np.quantile(hv, [.5, .9])}')
    specs = [dict(rule=r, drop=d) for r in RULES for d in DROPS] + [dict(rule='min_views', views=v) for v in (2, 3)]
    for spec in specs:
        rule, d = spec['rule'], spec.get('drop', np.nan)
        keep_rows, sel = select_map_tuples(tuples, hashes, spec, 0.8, nv)
        keep = np.zeros(len(tuples), bool)
        keep[keep_rows] = True
        k = np.bincount(inv[keep_rows], minlength=len(n))
        kh = keep[H['map_row']]
        r = dict(rule=rule, drop=d, limit=sel['limit'], limit_over_median=sel.get('limit_over_median', np.nan),
                 removed_pct=100 * sel['removed_share'],
                 exp_cand_kept_pct=100 * float((n.astype(float) * k).sum() / (n.astype(float) ** 2).sum()),
                 hits_kept_pct=100 * kh.mean() if len(kh) else np.nan,
                 hits_reached_kept_pct=100 * kh[reached].mean() if reached.any() else np.nan)
        for s in np.unique(qset):
            m = qset == s
            r[f'{s}_hits_kept_pct'] = 100 * kh[m].mean()
            r[f'{s}_found_hits_kept_pct'] = 100 * kh[m & found].mean() if (m & found).any() else np.nan
        # queries that keep at least 10 hits (enough for a group)
        per_q = np.bincount(H['query'][kh], minlength=len(Q))
        before = np.bincount(H['query'], minlength=len(Q))
        r['queries_with_10_hits_before'] = int((before >= 10).sum())
        r['queries_with_10_hits_after'] = int((per_q >= 10).sum())
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f'{a.tag}_stop_oracle.csv', index=False)
    with pd.option_context('display.width', 300, 'display.max_columns', 40, 'display.float_format', '{:.2f}'.format):
        text = '\n'.join(lines) + '\n' + t.to_string(index=False)
    (OUT / f'{a.tag}_stop_oracle.txt').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
