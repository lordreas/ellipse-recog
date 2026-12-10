"""Tables of docs/baseline_forest_retrain.md, from the stored per-query files: the BEVPlace++ rows trained on forest
data (bevplace_rt: stage 1, trained on other forest places; bevplace_map: stage 2, trained on the map session) beside
the stored rows (ours, TreeLoc++ first answer, BEVPlace++ public weights, Scan Context).

Columns. Stored limits of the forest rows (docs/baseline_scale.md section 2): found = answered within 1 m and 5 deg
in 3D; Wild-Places: wrong = answered and not found (all queries); DigiForests: found / wrong over the in-map queries,
also found in 2D (1 m, 5 deg yaw). R@1 = first candidate within 5 m (horizontal), before the threshold, over the
in-map queries (retrieval methods only). Count forms of forest_mapnull_table.forms: (a) papers' rule (place 5 m /
pose 2 m, 5 deg over the positives; A answers, W answers beyond 5 m), (b) all queries (found 2 m, 5 deg / near /
wrong beyond 15 m), recall at 100% precision by a full sweep of the score ((a) and (b)). Threshold of every baseline:
its development pair (the stored rule: the lowest score with no wrong answer).

  bev_forest_table.py            -> data/work/demos/baseline_scale/bevforest/tables.md and tables.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import forest as FB  # noqa: E402
import forest_final_table as FF  # noqa: E402
import forest_mapnull_table as T  # noqa: E402

OUT = FB.OUT.parent / 'bevforest'
BASE = {'bevplace': 'BEVPlace++, public KITTI weights', 'bevplace_rt': 'BEVPlace++, retrained on other forest places',
        'bevplace_map': 'BEVPlace++, trained on the map session', 'sc': 'Scan Context'}
SETS = (('Wild-Places Venman, 11 report pairs', T.WP_TEST), ('DigiForests, 5 test sessions', T.DF_TEST),
        ('Wild-Places Venman, development pair q04_m03', ['wp:q04_m03']),
        ('DigiForests, development session C1 2023-10', ['df:c1_2023-10']))


def jsonl(pair, m):
    kind, p = pair.split(':')
    if kind == 'wp':
        return FB.OUT / f'wp_{p}_{m}.jsonl'
    s = next(x for x in FB.Pa.source('digiforests').SEQS if x.startswith(p))
    return FB.OUT / f'df_{s}_{m}.jsonl'


def threshold(kind, m):
    """The stored rule on the development file; for the forest-trained rows it must equal the committed value."""
    t = FB.dev_threshold(FB.load(jsonl('wp:q04_m03' if kind == 'wp' else 'df:c1_2023-10', m)))
    if m in FB.RT_METHODS:
        fz = json.loads(FB.FROZEN.read_text()).get('thresholds', {}).get(m, {}).get(kind)
        assert fz is not None and fz['value'] == t, (m, kind, t, fz)
    return t


def have(pairs, m):
    return all(jsonl(p, m).exists() for p in pairs) and jsonl(('wp:q04_m03' if pairs[0][:2] == 'wp' else
                                                               'df:c1_2023-10'), m).exists()


def stored_limits(d, kind):
    a = d['answered'].to_numpy(bool)
    im = d['in_map'].to_numpy(bool)
    with np.errstate(invalid='ignore'):
        f1 = a & (d['te'].to_numpy(float) <= 1.0) & (d['re'].to_numpy(float) <= 5.0)
    if kind == 'wp':
        return dict(found1=int(f1.sum()), wrong1=int((a & ~f1).sum()))
    return dict(found1=int((f1 & im).sum()), wrong1=int((a & ~f1 & im).sum()))


def rows_of(pairs):
    kind = pairs[0][:2]
    out = []
    cand = [('Ours, final design', lambda p: FF.ours(p, FF.FINAL)), ('Ours, stored row', T.ours_stored)]
    if kind == 'wp':
        cand.append(('TreeLoc++ first answer', T.treeloc))
    for name, fn in cand:
        ds = [fn(p) for p in pairs]
        if any(d is None for d in ds):
            continue
        import pandas as pd
        d = pd.concat(ds, ignore_index=True)
        out.append(dict(row=name, **T.forms(d), **stored_limits(d, kind)))
    for m, name in BASE.items():
        if not have(pairs, m):
            continue
        import pandas as pd
        d = pd.concat([T.baseline(p, m) for p in pairs], ignore_index=True)
        t = threshold(kind, m)
        raw = sum((FB.load(jsonl(p, m)) for p in pairs), [])
        c = FB.counts(raw, t)
        out.append(dict(row=name, threshold=t, **T.forms(d), **stored_limits(d, kind), found2d_im=c['found2d_im'],
                        r1=100.0 * c['r1_im'] / max(c['in_map'], 1), r1_n=c['r1_im'],
                        ms=float(np.median([r['t_ms'] for r in raw]))))
    return out


def per_pair(m):
    """Per pair / session at the frozen threshold (stored limits), R@1 and ms."""
    L = []
    for kind, pairs in (('wp', T.WP_TEST + ['wp:q04_m03']), ('df', T.DF_TEST + ['df:c1_2023-10'])):
        if not have(pairs, m):
            continue
        t = threshold(kind, m)
        L += [f'#### {BASE[m]}, {"Wild-Places Venman" if kind == "wp" else "DigiForests"} (threshold {t:g})', '',
              '| Pair | queries | in map | answered | found 1 m (in map) | answered outside 1 m, 5 deg (in map) | '
              'wrong place, beyond 15 m | found 2D (in map) | R@1 5 m % | ms |',
              '|---|---|---|---|---|---|---|---|---|---|']
        for p in pairs:
            raw = FB.load(jsonl(p, m))
            c = FB.counts(raw, t)
            w15 = sum(r['score'] is not None and r['score'] > t and 'te' in r and r['te'] > 15.0 for r in raw)
            L.append(f"| {p[3:]}{' (dev)' if p in T.F.DEV else ''} | {c['n']} | {c['in_map']} | {c['answered']} | "
                     f"{c['found']} ({c['found_im']}) | {c['wrong']} ({c['wrong_im']}) | {w15} | {c['found2d_im']} | "
                     f"{100 * c['r1_im'] / max(c['in_map'], 1):.1f} | {c['ms']:.0f} |")
        L.append('')
    return L


def main():
    L = ['# BEVPlace++ trained on forest data: tables (written by scripts/baseline_scale/bev_forest_table.py)', '']
    res = {}
    for title, pairs in SETS:
        rows = rows_of(pairs)
        res[title] = rows
        kind = pairs[0][:2]
        lim = ('found 1 m / answered outside 1 m, 5 deg (all queries)' if kind == 'wp' else
               'found 1 m / answered outside 1 m, 5 deg (in-map queries; found in 2D)')
        L += [f'### {title} ({rows[0]["n"]:,} queries, {rows[0]["pos"]:,} in map)', '',
              f'| Row | threshold | {lim} | R@1 5 m % | (a) place / pose (A, W) | (b) found / near / wrong | '
              'R100 (a) / (b) % | ms |', '|---|---|---|---|---|---|---|---|']
        for r in rows:
            fw = f"{r['found1']:,} / {r['wrong1']:,}" + (f" ({r['found2d_im']:,})" if kind == 'df' and 'found2d_im' in r
                                                        else '')
            thr = f"{r['threshold']:.3g}" if 'threshold' in r else '-'
            r1 = f"{r['r1']:.1f} ({r['r1_n']:,})" if 'r1' in r else '-'
            ms = f"{r['ms']:.0f}" if 'ms' in r else '-'
            L.append(f"| {r['row']} | {thr} | {fw} | {r1} | {r['pa']:,} / {r['pp']:,} ({r['A']:,}, {r['W']:,}) | "
                     f"{r['found']:,} / {r['near']:,} / {r['wrong']:,} | {r['ra']:.1f} / {r['rb']:.1f} | {ms} |")
        L.append('')
    L += ['### Per pair and session', '']
    for m in ('bevplace', 'bevplace_rt', 'bevplace_map'):
        L += per_pair(m)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'tables.md').write_text('\n'.join(L) + '\n')
    (OUT / 'tables.json').write_text(json.dumps(res, indent=1, default=float))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
