"""Tables of docs/forest_map_rule.md: every row in both count forms, from the stored per-query files (copied by code).

Form (a), the papers' rule: positives = queries with a map frame within 5 m (the in-map flag of our rows); true by
place = answer within 5 m (horizontal) / by pose = within 2 m and 5 deg; A = answers on positives, W = answers on
positives beyond 5 m. Form (b), all queries: found (2 m, 5 deg) / near / wrong (beyond 15 m); also "found 1 m" (the
limit of our stored forest rows: 1 m and 5 deg in 3D). Recall at 100% precision: the row's score swept; (a) right =
within 5 m, false = beyond, over the positives; (b) right = found, false = wrong, over all queries.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import forest_mapnull as F  # noqa: E402
import forest as FB  # noqa: E402

WP_TEST = [p for p in F.WP_PAIRS if p not in F.DEV]
DF_TEST = [p for p in F.DF_PAIRS if p not in F.DEV]


def frame(rows):
    """Uniform columns: in_map, answered, te, txy, re, score."""
    d = pd.DataFrame(rows)
    for c in ('te', 'txy', 're', 'score'):
        if c not in d:
            d[c] = np.nan
    d['answered'] = d['answered'].astype(bool)
    return d[['in_map', 'answered', 'te', 'txy', 're', 'score']]


def ours_a(pair):
    f = F.OUT / f'{pair.replace(":", "_")}.jsonl'
    if not f.exists():
        return None
    r = [json.loads(x) for x in f.read_text().splitlines()]
    return frame([dict(in_map=x['in_map'], answered=bool(x.get('answer', False)), te=x.get('te'), txy=x.get('txy'),
                       re=x.get('re'), score=min(x['S'], x['G']) if 'S' in x else np.nan) for x in r])


def ours_stored(pair):
    kind, p = pair.split(':')
    if kind == 'wp':
        d = pd.read_csv(F.FOREST / 'results' / f'rel_tuned_{p}.csv')
        return frame([dict(in_map=r.in_map, answered=r.answered, te=r.txyz_off, txy=r.txy_off, re=r.re, score=r.score)
                      for r in d.itertuples()])
    plot, sess = p.split('_')
    d = pd.read_csv(F.FOREST / 'results' / f'dfa_{plot}_x_frozen.csv')
    d = d[d.session.str.startswith(sess)]
    return frame([dict(in_map=r.in_map, answered=r.answered, te=r.te, txy=r.txy, re=r.re, score=r.count)
                  for r in d.itertuples()])


def treeloc(pair):
    kind, p = pair.split(':')
    if kind != 'wp':
        return None
    d = pd.read_csv(F.FOREST / 'runs' / 'venman' / f'tlpp_{p}.csv')
    return frame([dict(in_map=r.in_map, answered=True, te=r.te, txy=r.txy, re=r.re, score=r.score)
                  for r in d.itertuples()])


THR = {}


def baseline(pair, m):
    kind, p = pair.split(':')
    if kind == 'wp':
        f = FB.OUT / f'wp_{p}_{m}.jsonl'
        dev = FB.OUT / f'wp_{FB.WP_DEV}_{m}.jsonl'
    else:
        plot, sess = p.split('_')
        D = FB.Pa.source('digiforests')
        s = next(x for x in D.SEQS if x.startswith(f'{plot}_{sess}'))
        f = FB.OUT / f'df_{s}_{m}.jsonl'
        sd = next(x for x in D.SEQS if x.startswith(f'{FB.DF_DEV[0]}_{FB.DF_DEV[1]}'))
        dev = FB.OUT / f'df_{sd}_{m}.jsonl'
    key = (kind, m)
    if key not in THR:
        THR[key] = FB.dev_threshold(FB.load(dev))
    t = THR[key]
    return frame([dict(in_map=x['in_map'], answered=x['score'] is not None and x['score'] > t and 'te' in x,
                       te=x.get('te'), txy=x.get('txy'), re=x.get('re'), score=x['score'] if 'te' in x else np.nan)
                  for x in FB.load(f)])


def r100(d, right, false, denom):
    s = d['score'].to_numpy(float)
    ok = np.isfinite(s)
    o = np.argsort(-s[ok], kind='stable')
    r, fa = right[ok][o], false[ok][o]
    first = np.flatnonzero(fa)
    k = first[0] if len(first) else len(r)
    return 100.0 * r[:k].sum() / max(denom, 1)


def forms(d):
    a = d['answered'].to_numpy(bool)
    im = d['in_map'].to_numpy(bool)
    te, txy, re = (d[c].to_numpy(float) for c in ('te', 'txy', 're'))
    with np.errstate(invalid='ignore'):
        place = txy <= 5.0
        pose = (te <= 2.0) & (re <= 5.0)
        f1 = (te <= 1.0) & (re <= 5.0)
        wrong = te > 15.0
    pa, pp, A, W = (a & im & place).sum(), (a & im & pose).sum(), (a & im).sum(), (a & im & ~place).sum()
    fb, wb = (a & pose).sum(), (a & wrong).sum()
    nb = a.sum() - fb - wb
    ra = r100(d[im], place[im], ~place[im] & np.isfinite(txy[im]), im.sum())
    rb = r100(d, pose, wrong, len(d))
    return dict(n=len(d), pos=int(im.sum()), pa=int(pa), pp=int(pp), A=int(A), W=int(W), found=int(fb), near=int(nb),
                wrong=int(wb), f1=int((a & f1).sum()), ra=ra, rb=rb)


def row(name, ds):
    ds = [d for d in ds if d is not None]
    if not ds:
        return None
    return name, forms(pd.concat(ds, ignore_index=True))


def table(pairs, title):
    rows = [row('Ours, stored row', [ours_stored(p) for p in pairs]),
            row('Ours, row A: U engine + map-null rule', [ours_a(p) for p in pairs]),
            row('Ours, row B: U extractor (car values) on raw submaps + U + map-null rule',
                [ours_a(p.replace('wp:', 'wpb-car:')) for p in pairs if p.startswith('wp:')]),
            row('BEVPlace++ (development threshold)', [baseline(p, 'bevplace') for p in pairs]),
            row('Scan Context (development threshold)', [baseline(p, 'sc') for p in pairs]),
            row('TreeLoc++ first answer', [treeloc(p) for p in pairs])]
    rows = [r for r in rows if r]
    n = rows[0][1]['n']
    L = [f'### {title} ({n} queries; {rows[0][1]["pos"]} positives)', '',
         '| Row | (a) place / pose (A, W) | (b) found / near / wrong | found 1 m | R100 (a) / (b) % |',
         '|---|---|---|---|---|']
    for name, c in rows:
        L.append(f"| {name} | {c['pa']} / {c['pp']} ({c['A']}, {c['W']}) | {c['found']} / {c['near']} / {c['wrong']} | "
                 f"{c['f1']} | {c['ra']:.1f} / {c['rb']:.1f} |")
    return L + ['']


def main():
    L = ['# Forest rows under the map-null rule (written by scripts/baseline_scale/forest_mapnull_table.py)', '']
    L += table(WP_TEST, 'Wild-Places Venman, 11 test pairs')
    L += table(['wp:q04_m03'], 'Wild-Places Venman, development pair q04_m03')
    L += table(DF_TEST, 'DigiForests across sessions, 5 test sessions')
    L += table(['df:c1_2023-10'], 'DigiForests, development session C1 2023-10')
    L += ['### Per pair, row A', '', '| Pair | views | theta / delta | answers | found / near / wrong | found 1 m |',
          '|---|---|---|---|---|---|']
    for p in F.WP_PAIRS + F.DF_PAIRS + [x.replace('wp:', 'wpb-car:') for x in F.WP_PAIRS] + \
            ['wpb-trunks:q04_m03', 'wpb-stems:q04_m03']:
        d = ours_a(p)
        mf = F.OUT / f'{p.replace(":", "_")}.meta.json'
        if d is None:
            continue
        mt = json.loads(mf.read_text())
        c = forms(d)
        th = f"{mt['theta']:.1f} / {mt['delta']:.1f}" if mt['theta'] else 'no answer (< 20 views)'
        L.append(f"| {p}{' (dev)' if p in F.DEV or p.endswith(':q04_m03') else ''} | {mt['views']} | {th} | {int(d['answered'].sum())} | "
                 f"{c['found']} / {c['near']} / {c['wrong']} | {c['f1']} |")
    out = F.OUT / 'forest_map_rule.md'
    out.write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
