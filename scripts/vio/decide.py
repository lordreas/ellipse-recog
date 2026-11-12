"""Acceptance line on the tune part, applied to both parts; results in the common format of the demos.

Reads data/work/demos/euroc/raw/<variant>.csv (accept-all runs of ``run_engine.py``). Categories per
(query, map): 'in_map' (same recording group, e.g. V1_02 query in the V1_01 map), 'cross' (V1 <-> V2: same room,
other session, changed scene; in the map), 'not_in_map' (V room <-> Machine Hall). Part: 'tune' if the query is
from V1, else 'report'.

Line: answer if count >= c0 + c1 * n. Chosen on the tune part: zero wrong answers (a wrong answer is an answer
that is not found: wrong pose in the map, or any answer to a not-in-map query), then most found; ties: the
higher line. Found: te <= 0.25 m and re <= 5 deg; strict: 0.1 m and 2 deg.

Usage: env -u PYTHONPATH uv run python scripts/vio/decide.py radius [--line c0 c1]
Output: data/work/demos/euroc/results/<variant>.csv and <variant>.summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import euroc as E  # noqa: E402

TE, RE, TE_S, RE_S = 0.25, 5.0, 0.1, 2.0


def categorise(df: pd.DataFrame) -> pd.DataFrame:
    qr, mr = df['qseq'].str[:2], df['map'].str[:2]
    qp = np.where(qr == 'MH', 'MH', 'V')
    mp = np.where(mr == 'MH', 'MH', 'V')
    df['category'] = np.where(qr == mr, 'in_map', np.where(qp == mp, 'cross', 'not_in_map'))
    df['in_map'] = df['category'] != 'not_in_map'
    df['part'] = np.where(qr == 'V1', 'tune', 'report')
    df['pose_ok'] = df['in_map'] & (df['te'] <= TE) & (df['re'] <= RE)
    df['pose_ok_strict'] = df['in_map'] & (df['te'] <= TE_S) & (df['re'] <= RE_S)
    return df


def apply_line(df: pd.DataFrame, c0: float, c1: float, ratio: float = 0.0) -> pd.DataFrame:
    """Answer if count >= c0 + c1 n and (ratio > 0) count >= ratio * count_other (the engine's ``min_ratio``)."""
    d = df.copy()
    d['answered'] = d['has_pose'] & (d['count'] >= c0 + c1 * d['n']) & (d['count'] > 0)
    if ratio > 0:
        d['answered'] &= d['count'] >= ratio * d['count_other'].fillna(0)
    d['found'] = d['answered'] & d['pose_ok']
    d['found_strict'] = d['answered'] & d['pose_ok_strict']
    d['wrong'] = d['answered'] & ~d['found']
    return d


def choose_line(df: pd.DataFrame, cats=('in_map', 'not_in_map'), ratios=(0.0,)) -> tuple[float, float, float]:
    t = df[(df['part'] == 'tune') & df['category'].isin(cats) & df['has_pose']]
    best = None
    for r in ratios:
        tr = t if r <= 0 else t[t['count'] >= r * t['count_other'].fillna(0)]
        for c1 in [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7]:
            need = tr['count'] - c1 * tr['n']
            bad = tr[~tr['pose_ok']]
            c0 = (bad['count'] - c1 * bad['n']).max() + 1e-6 if len(bad) else 0.0
            c0 = max(c0, 4.0)
            found = int(((need >= c0) & tr['pose_ok']).sum())
            key = (found, c0 + c1 * 100, r)
            if best is None or key > best[0]:
                best = (key, float(c0), c1, r)
    return best[1], best[2], best[3]


def false_counts(t: pd.DataFrame) -> pd.Series:
    """Count of the strongest group that is NOT at the true pose, per tune query: the best group's count if it is
    wrong (or the query is not in the map), else ``count_other`` (best group > 0.5 m / 15 deg from the top group)."""
    other = t['count_other'].fillna(0) if 'count_other' in t else t.get('count2', pd.Series(0, index=t.index)).fillna(0)
    return pd.Series(np.where(t['pose_ok'], other, t['count']), index=t.index)


def choose_margin_line(df: pd.DataFrame, margin: float, cats=('in_map', 'not_in_map')) -> tuple[float, float]:
    """Line c0 + c1 n that lies a factor ``margin`` above every false group of the tune part (as on Boreas), with
    the slope that finds most on tune."""
    t = df[(df['part'] == 'tune') & df['category'].isin(cats) & df['has_pose']]
    f = false_counts(t)
    best = None
    for c1 in [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7]:
        c0 = max(float((margin * f - c1 * t['n']).max()) + 1e-6, 4.0)
        found = int(((t['count'] >= c0 + c1 * t['n']) & t['pose_ok']).sum())
        key = (found, c0 + c1 * 100)
        if best is None or key > best[0]:
            best = (key, c0, c1)
    return best[1], best[2]


def summary(d: pd.DataFrame) -> dict:
    out = {}
    for part in ('tune', 'report'):
        p = d[d['part'] == part]
        row = {}
        for cat in ('in_map', 'cross', 'not_in_map'):
            c = p[p['category'] == cat]
            row[cat] = dict(n=int(len(c)), answered=int(c['answered'].sum()), found=int(c['found'].sum()),
                            found_strict=int(c['found_strict'].sum()), wrong=int(c['wrong'].sum()),
                            pose_ok_any=int(c['pose_ok'].sum()))
            if cat != 'not_in_map' and c['found'].any():
                f = c[c['found']]
                row[cat].update(te_median=float(f['te'].median()), re_median=float(f['re'].median()))
        row['time_ms_median'] = float(p['time_ms'].median()) if len(p) else np.nan
        row['n_median'] = float(p['n'].median()) if len(p) else np.nan
        out[part] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('variant')
    ap.add_argument('--line', type=float, nargs=2, default=None)
    ap.add_argument('--ratios', type=float, nargs='*', default=[0.0],
                    help='also choose the engine min_ratio on tune (needs the count_other column)')
    ap.add_argument('--by-room', action='store_true')
    ap.add_argument('--margin', type=float, default=None,
                    help='line a factor above every false group of the tune part (needs count_other or count2)')
    ap.add_argument('--out', default=None, help='result name (default: the variant)')
    ap.add_argument('--ratio', type=float, default=0.0, help='with --margin: also require count >= ratio x count_other')
    args = ap.parse_args()
    raw = E.WORK / 'raw' / f'{args.variant}.csv'
    df = categorise(pd.read_csv(raw))
    meta = json.loads(raw.with_suffix('.json').read_text()) if raw.with_suffix('.json').exists() else {}
    if meta.get('engine_decision'):  # the engine decided (e.g. llr with thresholds fixed on tune): keep its answer
        c0 = c1 = ratio = float('nan')
        d = df.copy()
        d['answered'] = d['has_pose'] & d['accepted'].fillna(False).astype(bool)
        d['found'] = d['answered'] & d['pose_ok']
        d['found_strict'] = d['answered'] & d['pose_ok_strict']
        d['wrong'] = d['answered'] & ~d['found']
    elif args.line:
        (c0, c1), ratio = args.line, 0.0
    elif args.margin is not None:
        (c0, c1), ratio = choose_margin_line(df, args.margin), args.ratio
    else:
        ratios = args.ratios if 'count_other' in df else [0.0]
        c0, c1, ratio = choose_line(df, ratios=ratios)
    if not meta.get('engine_decision'):
        d = apply_line(df, c0, c1, ratio)
    cols = ['query', 'map', 'part', 'category', 'in_map', 'answered', 'found', 'found_strict', 'wrong', 'te', 're',
            'n', 'count', 'count2', 'votes', 'score', 'time_ms', 'T', 'min_obs', 'version', 'source', 'est_s', 's_true']
    cols = [c for c in cols if c in d.columns]
    name = args.out or args.variant
    out = E.WORK / 'results' / f'{name}.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    d[cols].to_csv(out, index=False)
    s = dict(variant=name, raw=args.variant, margin=args.margin, line=dict(accept_count=c0, accept_slope=c1, min_ratio=ratio), found_limits=dict(te=TE, re=RE),
             strict_limits=dict(te=TE_S, re=RE_S), source=str(d['source'].iloc[0]), version=str(d['version'].iloc[0]),
             T=float(d['T'].iloc[0]), min_obs=int(d['min_obs'].iloc[0]), **summary(d))
    if args.by_room:
        s['report_by_room'] = {r: summary(d[d['qseq'].str[:2] == r].assign(part='report'))['report']
                               for r in ('V2', 'MH')}
    out.with_suffix('.summary.json').write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == '__main__':
    main()
