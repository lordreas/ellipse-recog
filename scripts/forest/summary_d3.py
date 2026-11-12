"""One table: the engine and TreeLoc++ on the same TreeLoc++ tree observations and query sets.

Counts per pair: queries (in map / not in map by TreeLoc++'s 5 m frame rule), answered, correct (te <= 1 m and
<= 5 deg against the offset-corrected truth), wrong, answers to not-in-map queries; R@50 2D/3D on the in-map
queries against the offset-corrected truth (TreeLoc++'s own definition, its thresholds 0.5 m / 5 deg).

Usage: env -u PYTHONPATH uv run python scripts/forest/summary_d3.py [--prefix tuned_]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from treeloc_data import FOREST  # noqa: E402

R = FOREST / 'results'


def ours(name: str) -> dict | None:
    p = R / f'{name}.csv'
    if not p.exists():
        return None
    d = pd.read_csv(p)
    im = d.in_map
    return dict(n=len(d), in_map=int(im.sum()), answered=int(d.answered.sum()), correct=int(d.found.sum()),
                wrong=int(d.wrong.sum()), ans_nim=int((d.answered & ~im).sum()),
                wrong_nim=int((d.wrong & ~im).sum()),
                r50_2d=float(d.ok2d_off[im].mean()), r50_3d=float(d.ok3d_off[im].mean()),
                ms=float(d.time_ms.median()))


def main(a):
    import json
    rows = []
    s = json.loads((R / 'treelocpp_inter.summary.json').read_text())
    thr = s['offset_corrected']['tune']['threshold']
    pairs = [('inter q V04 / m V03', 'tune', f'{a.prefix}inter_q04_m03', ('treelocpp_inter_offset_corrected.csv', 'tune')),
             ('inter q V03 / m V04', 'report', f'{a.prefix}inter_q03_m04', ('treelocpp_inter_offset_corrected.csv', 'report')),
             ('intra V03', 'report', f'{a.prefix}intra_v03', ('treelocpp_intra_V03.csv', None)),
             ('intra V04', 'report', f'{a.prefix}intra_v04', ('treelocpp_intra_V04.csv', None))]
    for label, part, name, (tf, tp) in pairs:
        o = ours(name)
        if o:
            rows.append(dict(pair=label, part=part, method='engine', **o))
        if (R / tf).exists():
            d = pd.read_csv(R / tf)
            if 'top1_ok' not in d:
                continue
            raw = d if tp is None else d[d.part == tp]
            raw = raw.copy()
            # TreeLoc++ top-1 (always answers) and with the zero-wrong threshold of the tune pair
            for tag, th in (('TreeLoc++ top-1', None), (f'TreeLoc++ score>={thr:.4f}', thr)):
                ans = raw.score > -1e300 if th is None else raw.score >= th
                ok, im = raw.top1_ok, raw.in_map
                rows.append(dict(pair=label, part=part, method=tag, n=len(raw), in_map=int(im.sum()),
                                 answered=int(ans.sum()), correct=int((ans & ok).sum()), wrong=int((ans & ~ok).sum()),
                                 ans_nim=int((ans & ~im).sum()), wrong_nim=int((ans & ~ok & ~im).sum()),
                                 r50_2d=float(raw.ok2d[im].mean()), r50_3d=float(raw.ok3d[im].mean()), ms=float('nan')))
    df = pd.DataFrame(rows)
    pd.set_option('display.width', 200)
    print(df.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    df.to_csv(R / f'summary_d3{("_" + a.prefix.rstrip("_")) if a.prefix else ""}.csv', index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', default='tuned_')
    main(ap.parse_args())
