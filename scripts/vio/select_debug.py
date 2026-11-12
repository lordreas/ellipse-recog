"""Pick 20-50 (query, map) pairs of a result file for debug files: found, wrong pose, unanswered in-map, the
not-in-map pairs with the highest counts, and cross-session pairs; writes debug/<variant>_pairs.json for
``run_engine.py --debug``.

Usage: env -u PYTHONPATH uv run python scripts/vio/select_debug.py radius_full
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import euroc as E  # noqa: E402


def main():
    variant = sys.argv[1]
    d = pd.read_csv(E.WORK / 'results' / f'{variant}.csv')
    picks = []
    rs = 0
    inm = d[d['category'] == 'in_map']
    for part in ('tune', 'report'):
        p = inm[inm['part'] == part]
        picks.append(p[p['found']].sample(min(6, int(p['found'].sum())), random_state=rs))
        picks.append(p[p['wrong']].head(4))
        nf = p[~p['answered']]
        picks.append(nf.sort_values('count', ascending=False).head(5))
    picks.append(d[d['category'] == 'not_in_map'].sort_values('count', ascending=False).head(5))
    cr = d[d['category'] == 'cross']
    picks.append(cr[cr['found']].head(3))
    picks.append(cr[~cr['found']].sort_values('count', ascending=False).head(3))
    sel = pd.concat(picks).drop_duplicates(['query', 'map'])
    out = {}
    for _, r in sel.iterrows():
        out.setdefault(r['map'], []).append(r['query'])
    dst = E.WORK / 'debug' / f'{variant}_pairs.json'
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print(len(sel), 'pairs ->', dst)


if __name__ == '__main__':
    main()
