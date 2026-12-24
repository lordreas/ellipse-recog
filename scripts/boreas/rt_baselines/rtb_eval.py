"""Evaluator of the Road Trip baselines (docs/boreas_rt_baselines.md); the only part that reads the truth.

  rtb_eval.py            labels, thresholds A / B / C, tables -> data/work/demos/boreas_rt_baselines/{eval.json,tables.md}

Truth, distance to the map drive and direction: the stored rows of our run (same queries, joined on drive and stamp).
Labels as our run: found = within 2 m and 5 deg, near = within 15 m, wrong = beyond 15 m, none = no answer. Place =
the retrieved map keyframe (first candidate) within 5 m of the truth (horizontal); for ours the answer within 5 m.
Thresholds (accept if the score is above the value):
  A  development: the Glen Shields drives of the first chain (GLEN_DEV); the value = the highest score of a wrong
     answer there (the lowest threshold with no false answer on the development drives)
  B  oracle per route (map): the highest score of a wrong answer of that route; the farm control uses the freeway value
  C  frozen MulRan across-session values (lidar_benchmarks.md B.2; the values used on Sejong)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import rtb

BANDS = [0, 5, 15, 30, 50, 200, np.inf]
BAND_LABELS = ['0-5', '5-15', '15-30', '30-50', '50-200', '>200']
import os  # noqa: E402
EVAL = tuple(m for m in ('bevplace', 'egonn', 'sc', 'btc') if m in os.environ.get('RTB_EVAL', 'bevplace egonn sc btc').split())
ROWS = [('ours', '-')] + [(m, r) for m in EVAL for r in 'ABC']
NAME = {'ours': 'Ours (frozen)', 'bevplace': 'BEVPlace++', 'sc': 'Scan Context', 'egonn': 'EgoNN', 'btc': 'BTC'}
GROUP_ORDER = ['Short road', 'Glen Shields, dev (4 drives)', 'Glen Shields, other (29 drives)', 'Loop of 2025-08-06',
               'Loop of 2024-12-04', 'Farm loop', 'Loop of 2025-07-18', 'Freeway', 'Farm control (freeway map)']


def key_route(key):
    return next(r for r, R in rtb.ROUTES.items() if key in R['ours'])


def group(key, seq):
    if key == 'rt_farm_control_full':
        return 'Farm control (freeway map)'
    if key == 'rt_glen_map':
        return 'Glen Shields, dev (4 drives)' if seq in rtb.GLEN_DEV else 'Glen Shields, other (29 drives)'
    return rtb.ROUTES[key_route(key)]['name']


def rot_err(Tg, T):
    return float(np.degrees(np.arccos(np.clip((np.trace(Tg[:3, :3].T @ T[:3, :3]) - 1) / 2, -1, 1))))


def load():
    poses = {r: np.load(rtb.map_dir('bevplace', r) / 'poses.npy') for r in rtb.ROUTES
             if (rtb.map_dir('bevplace', r) / 'poses.npy').exists()}
    out = []
    for key, folder in rtb.OURS_FILES.items():
        r = key_route(key)
        for f in sorted(folder.glob(f'{key}__*.jsonl')):
            seq = f.stem.split('__')[1]
            B = {}
            for ms in (rtb.PAIR, ('egonn',), ('btc',)):
                bf = rtb.run_file(key, seq, ms)
                if bf.exists():
                    for x in map(json.loads, bf.read_text().splitlines()):
                        B.setdefault(x['stamp'], {}).update({m: x[m] for m in ms})
            for x in map(json.loads, f.read_text().splitlines()):
                Tg = np.asarray(x['truth']).reshape(4, 4)
                row = dict(key=key, route=r, group=group(key, seq), seq=seq, stamp=x['stamp'], d_map=x['d_map'],
                           direction=x['direction'], ours_label=x['label'],
                           ours_place=bool(x['label'] != 'none' and np.hypot(*(np.asarray(x['est']).reshape(4, 4)[:2, 3]
                                                                               - Tg[:2, 3])) <= 5.0) if x.get('est') else False,
                           has_base=x['stamp'] in B and all(m in B[x['stamp']] for m in rtb.PAIR),
                           **{f'{m}_have': x['stamp'] in B and m in B[x['stamp']] for m in EVAL})
                b = B.get(x['stamp'])
                for m in EVAL:
                    e = None if b is None else b.get(m)
                    if e is None or e['est'] is None or e['score'] is None:
                        row.update({f'{m}_score': np.nan, f'{m}_raw': 'none', f'{m}_place': False})
                        continue
                    T = np.asarray(e['est']).reshape(4, 4)
                    te = float(np.linalg.norm(T[:3, 3] - Tg[:3, 3]))
                    re = rot_err(Tg, T)
                    raw = 'found' if te <= 2 and re <= 5 else ('near' if te <= 15 else 'wrong')
                    c = e['cand'][0] if e['cand'] else None
                    place = c is not None and r in poses and np.hypot(*(poses[r][c][:2, 3] - Tg[:2, 3])) <= 5.0
                    row.update({f'{m}_score': e['score'], f'{m}_raw': raw, f'{m}_place': bool(place),
                                f'{m}_te': te, f'{m}_ms': 1e3 * e['wall_s']})
                out.append(row)
    return pd.DataFrame(out)


def thresholds(f):
    t = {}
    dev = f[(f['key'] == 'rt_glen_map') & f['seq'].isin(rtb.GLEN_DEV) & f['has_base']]
    for m in EVAL:
        w = dev.loc[dev[f'{m}_raw'] == 'wrong', f'{m}_score']
        t[(m, 'A')] = float(w.max()) if len(w) else (float(np.nanmin(dev[f'{m}_score'])) - 1e-9 if len(dev) else np.nan)
        t[(m, 'C')] = rtb.FROZEN_C[m]
        t[(m, 'K')] = rtb.FROZEN_KITTI[m]
        for r in rtb.ROUTES:
            g = f[(f['route'] == r) & (f['key'] != 'rt_farm_control_full') & f['has_base']]
            w = g.loc[g[f'{m}_raw'] == 'wrong', f'{m}_score']
            t[(m, 'B', r)] = float(w.max()) if len(w) else (float(np.nanmin(g[f'{m}_score'])) - 1e-9 if len(g) else np.nan)
    return t


def labels(f, m, row, t):
    if m == 'ours':
        return f['ours_label'], f['ours_place']
    if row == 'B':
        thr = f['route'].map(lambda r: t[(m, 'B', r)])
    else:
        thr = t[(m, row)]
    acc = f[f'{m}_score'] > thr
    lab = f[f'{m}_raw'].where(acc, 'none')
    return lab, f[f'{m}_place'] & acc


def counts(g, lab, place):
    pos = g['d_map'] <= 5.0
    c = lab.value_counts()
    return dict(queries=len(g), positives=int(pos.sum()), found=int(c.get('found', 0)), near=int(c.get('near', 0)),
                wrong=int(c.get('wrong', 0)), none=int(c.get('none', 0)),
                recall=float(((lab == 'found') & pos).sum() / max(pos.sum(), 1)),
                place_recall=float((place & pos).sum() / max(pos.sum(), 1)))


def main():
    f = load()
    miss = int((~f['has_base']).sum())
    f = f[f['has_base']].copy()
    t = thresholds(f)
    L = {(m, row): labels(f, m, row, t) for m, row in ROWS}
    res, fall, far = [], [], []
    for (gname, dr), g in f.groupby(['group', 'direction']):
        for m, row in ROWS:
            lab, pl = L[(m, row)]
            nr = m != 'ours' and not g[f'{m}_have'].all()            # method not run on this group
            res.append(dict(group=gname, direction=dr, method=m, row=row, not_run=nr,
                            **counts(g, lab[g.index], pl[g.index])))
    f['band'] = pd.cut(f['d_map'], BANDS, right=False, labels=BAND_LABELS)
    for (gname, dr, b), g in f.groupby(['group', 'direction', 'band'], observed=True):
        d = dict(group=gname, direction=dr, band=b, queries=len(g))
        for m, row in ROWS:
            lab = L[(m, row)][0][g.index]
            d[f'{m}_{row}_found'] = int((lab == 'found').sum())
            d[f'{m}_{row}_nr'] = m != 'ours' and not g[f'{m}_have'].all()
            d[f'{m}_{row}_wrong'] = int((lab == 'wrong').sum())
        fall.append(d)
    gl = f[(f['key'] == 'rt_glen_map') & (f['d_map'] > 200)]
    ct = f[f['key'] == 'rt_farm_control_full']
    for m, row in ROWS:
        lab = L[(m, row)][0]
        for name, g in (('Glen Shields, more than 200 m from the map route', gl), ('Farm control (freeway map)', ct)):
            for dr, h in g.groupby('direction'):
                x = lab[h.index]
                if m != 'ours' and not h[f'{m}_have'].all():
                    continue
                far.append(dict(set=name, direction=dr, method=m, row=row, queries=len(h),
                                answers=int((x != 'none').sum()), found=int((x == 'found').sum()),
                                wrong=int((x == 'wrong').sum())))
    own = f[f['key'] != 'rt_farm_control_full']
    per_dir = []
    for m, row in ROWS + [(m, 'K') for m in EVAL]:
        lab, pl = L[(m, row)] if (m, row) in L else labels(f, m, row, t)
        for dr, g in own.groupby('direction'):
            if m != 'ours':
                g = g[g[f'{m}_have']]                                # BTC: without the freeway (not run)
            per_dir.append(dict(direction=dr, method=m, row=row, **counts(g, lab[g.index], pl[g.index])))
    timing = {m: dict(median_ms=float(np.nanmedian(f[f'{m}_ms'])), p90_ms=float(np.nanpercentile(f[f'{m}_ms'], 90)))
              for m in EVAL}
    tj = {'|'.join(map(str, k)): v for k, v in t.items()}
    out = dict(thresholds=tj, missing_baseline_rows=miss, per_direction_all_routes=per_dir, rows=len(f), result=res, falloff=fall, false_sets=far,
               timing_shared_machine=timing)
    (rtb.OUT / 'eval.json').write_text(json.dumps(out, indent=1, default=float))
    write_tables(pd.DataFrame(res), pd.DataFrame(fall), pd.DataFrame(far), tj, miss, len(f))


def _rowname(m, row):
    return NAME[m] if m == 'ours' else f'{NAME[m]} {row}'


def write_tables(R, F, X, tj, miss, n):
    o = rtb.OUT
    lines = [f'Rows: {n:,} queries with baseline rows; {miss} without. Thresholds: '
             + ', '.join(f'{k} {v:.4g}' for k, v in tj.items()), '',
             '## Per route and direction', '',
             '| Route | Direction | Method | Queries | Found | Near | Wrong | None | Recall (map within 5 m) | Place recall |',
             '|---|---|---|---|---|---|---|---|---|---|']
    R['go'] = R['group'].map(GROUP_ORDER.index)
    R['ro'] = [ROWS.index((m, r)) for m, r in zip(R['method'], R['row'])]
    for x in R.sort_values(['go', 'direction', 'ro']).itertuples():
        if x.not_run:
            lines.append(f'| {x.group} | {x.direction} | {_rowname(x.method, x.row)} | {x.queries:,} | not run | | | | | |')
            continue
        lines.append(f'| {x.group} | {x.direction} | {_rowname(x.method, x.row)} | {x.queries:,} | {x.found:,} | '
                     f'{x.near:,} | {x.wrong:,} | {x.none:,} | {100 * x.recall:.1f}% of {x.positives:,} | '
                     f'{100 * x.place_recall:.1f}% |')
    lines += ['', '## Compact: recall (map within 5 m) / wrong answers', '',
              '| Route | Direction | Positives | ' + ' | '.join(_rowname(m, r) for m, r in ROWS) + ' |',
              '|---|---|---|' + '---|' * len(ROWS)]
    for (gname, dr), g in sorted(R.groupby(['group', 'direction']), key=lambda kv: (GROUP_ORDER.index(kv[0][0]), kv[0][1])):
        g = g.set_index(['method', 'row'])
        cells = ['not run' if g.loc[(m, r), 'not_run'] else
                 f'{100 * g.loc[(m, r), "recall"]:.1f} / {g.loc[(m, r), "wrong"]}' for m, r in ROWS]
        lines.append(f'| {gname} | {dr} | {g["positives"].iloc[0]:,} | ' + ' | '.join(cells) + ' |')
    lines += ['', '## Fall-off: found % by distance to the map drive (wrong answers in brackets)', '',
              '| Route | Direction | Distance (m) | Queries | ' + ' | '.join(_rowname(m, r) for m, r in ROWS) + ' |',
              '|---|---|---|---|' + '---|' * len(ROWS)]
    F['go'] = F['group'].map(GROUP_ORDER.index)
    F['bo'] = F['band'].astype(str).map(BAND_LABELS.index)
    for x in F[F['band'].isin(['0-5', '5-15', '15-30', '30-50'])].sort_values(['go', 'direction', 'bo']).to_dict('records'):
        cells = ['not run' if x.get(f'{m}_{r}_nr') else
                 f'{100 * x[f"{m}_{r}_found"] / x["queries"]:.1f} ({x[f"{m}_{r}_wrong"]})' for m, r in ROWS]
        lines.append(f'| {x["group"]} | {x["direction"]} | {x["band"]} | {x["queries"]:,} | ' + ' | '.join(cells) + ' |')
    lines += ['', '## False answers where the place is not in the map', '',
              '| Set | Direction | Method | Queries | Answers | Found | Wrong |', '|---|---|---|---|---|---|---|']
    X['ro'] = [ROWS.index((m, r)) for m, r in zip(X['method'], X['row'])] if len(X) else []
    for x in (X.sort_values(['set', 'direction', 'ro']) if len(X) else X).itertuples():
        lines.append(f'| {x.set} | {x.direction} | {_rowname(x.method, x.row)} | {x.queries:,} | {x.answers:,} | '
                     f'{x.found:,} | {x.wrong:,} |')
    (o / 'tables.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[:3]))


if __name__ == '__main__':
    main()
