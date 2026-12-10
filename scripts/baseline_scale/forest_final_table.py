"""Forest tables of the final design (docs/map_null.md section 13): the final design (forest_final) beside row A of
docs/forest_map_rule.md and the stored baseline rows, both count forms (forest_mapnull_table.forms), from the stored
per-query files. Time: median engine and decision per query (the trees are given; their detection is not included)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import forest_mapnull as F  # noqa: E402
import forest_mapnull_table as T  # noqa: E402

FINAL = F.OUT.parent / 'forest_final'
A_DIR = F.OUT


def ours(pair, folder):
    F.OUT = folder
    try:
        return T.ours_a(pair)
    finally:
        F.OUT = A_DIR


def ms(pairs, folder):
    v = []
    for p in pairs:
        f = folder / f'{p.replace(":", "_")}.jsonl'
        v += [json.loads(x).get('ms') for x in f.read_text().splitlines()]
    v = [x for x in v if x is not None]
    return round(float(np.median(v)), 1) if v else None


def row_if(name, pairs, m):
    """A baseline row that may not exist yet (the BEVPlace++ rows trained on forest data): all pairs or none."""
    try:
        return T.row(name, [T.baseline(p, m) for p in pairs])
    except (FileNotFoundError, StopIteration):
        return None


def main():
    res = {}
    for name, pairs in (('Wild-Places Venman, 11 test pairs', T.WP_TEST), ('DigiForests, 5 test sessions', T.DF_TEST),
                        ('Venman development q04_m03', ['wp:q04_m03']), ('DigiForests development C1 2023-10',
                                                                          ['df:c1_2023-10'])):
        rows = [T.row('Ours, final design (map rule, own-map statistics of the finer index)', [ours(p, FINAL) for p in pairs]),
                T.row('Ours, row A: U engine + map rule (2026-12-07)', [ours(p, A_DIR) for p in pairs]),
                T.row('BEVPlace++ (development threshold)', [T.baseline(p, 'bevplace') for p in pairs]),
                row_if('BEVPlace++ retrained on other forest places (development threshold)', pairs, 'bevplace_rt'),
                row_if('BEVPlace++ trained on the map session (development threshold)', pairs, 'bevplace_map'),
                T.row('Scan Context (development threshold)', [T.baseline(p, 'sc') for p in pairs]),
                T.row('TreeLoc++ first answer', [T.treeloc(p) for p in pairs])]
        rows = [r for r in rows if r]
        res[name] = dict(rows={n: c for n, c in rows}, ms_final=ms(pairs, FINAL), ms_A=ms(pairs, A_DIR))
        print(name, json.dumps(res[name], default=float))
    (FINAL / 'final_forest.json').write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
