"""Decision rows from one accept-all engine run (``results/<open>.csv``), thresholds chosen for zero wrong
answers on the tuning rows only.

The engine's top group does not depend on the threshold, so applying a rule afterwards equals running the
engine with that rule:
- line: answer if ``count >= a + b * N`` (``decision = 'line'``, ``accept_count = a``, ``accept_slope = b``);
- ratio: answer if ``count >= r * count_other`` (``extra.min_ratio = r``; ``count_other`` = best count of a
  group more than ``ratio_dist`` m or ``ratio_angle`` deg from the top group, ``Result.stats``);
- lineratio: the line AND ``count >= 1.5 * count_other`` (fixed margin, not tuned; the engine applies
  ``min_ratio`` after the line decision).
Writes ``results/<open>_<rule>.csv`` and ``_summary.json`` and copies the debug files to
``debug/<open>_<rule>/`` with ``accepted`` and ``accept_line`` of that rule.

    env -u PYTHONPATH uv run python scripts/floorplan/decide.py C4_open [C4_picks ...]
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from common import WORK

FIXED_RATIO = 1.5      # margin over the best group at another pose, fixed (as on Boreas), not tuned


def choose_line(t: pd.DataFrame):
    best = None
    for b in np.arange(0.0, 0.8, 0.01):
        wr = t[~t['best_found']]
        a = float((wr['count'] - b * wr['n']).max()) + 1e-6 if len(wr) else 0.0
        f = int(((t['count'] >= a + b * t['n']) & t['best_found']).sum())
        if best is None or f > best[0]:
            best = (f, a, b)
    return best[1], best[2]


def choose_ratio(t: pd.DataFrame):
    r = t['count'] / np.maximum(t['count_other_engine'].fillna(0), 1)
    wr = r[~t['best_found']]
    return float(wr.max()) + 1e-6 if len(wr) else 1.0


def apply(df: pd.DataFrame, accept: np.ndarray) -> pd.DataFrame:
    d = df.copy()
    d['answered'] = accept
    d['found'] = accept & d['in_map'] & d['best_found']
    d['wrong'] = accept & ~d['found']
    d['same_place'] = accept & ~d['in_map'] & (d['best_te'] < 0.5) & (d['best_re'] < 5.0)
    return d


def summary(d: pd.DataFrame) -> dict:
    out = {}
    for part, g in d.groupby('part'):
        im, nim = g[g['in_map']], g[~g['in_map']]
        out[part] = dict(n=int(len(im)), found=int(im['found'].sum()), wrong=int(im['wrong'].sum()),
                         best_group_correct=int(im['best_found'].sum()), not_in_map_n=int(len(nim)),
                         not_in_map_answered=int(nim['answered'].sum()),
                         not_in_map_same_place=int(nim['same_place'].sum()))
    return out


def patch_debug(open_variant: str, rule: str, d: pd.DataFrame, line=None, ratio=None):
    src = WORK / 'debug' / open_variant
    dst = WORK / 'debug' / f'{open_variant}_{rule}'
    if not src.exists():
        return 0
    dst.mkdir(parents=True, exist_ok=True)
    key = {(r['query'], str(r['map'])): r for _, r in d.iterrows()}
    n = 0
    for f in sorted(src.glob('*.npz')):
        seq, q, mp = f.stem.split('__')
        r = key.get((f'{seq}/{q}', mp.replace('map', '')))
        if r is None:
            continue
        D = dict(np.load(f, allow_pickle=True))
        acc = bool(r['answered'])
        D['accepted'] = acc
        if not acc:
            D['est_R'] = np.full((2, 2), np.nan)
            D['est_t'] = np.full(2, np.nan)
            D['est_s'] = np.nan
        if line is not None:
            D['accept_line'] = float(line[0] + line[1] * r['n'])
        if ratio is not None:
            D['accept_line'] = float(ratio * r.get('count_other_engine', 0))
        verdict = 'found' if r['found'] else ('WRONG' if r['wrong'] else ('-' if not acc else 'answered'))
        D['text'] = str(D['text']).split(':')[0] + f": rule {rule}, {'answered' if acc else 'no answer'}, {verdict}, " \
            + ':'.join(str(D['text']).split(':')[1:]).split(', ', 2)[-1]
        np.savez_compressed(dst / f.name, **D)
        n += 1
    return n


def main(open_variant: str, also: list[str] = ()):
    df = pd.read_csv(WORK / 'results' / f'{open_variant}.csv')
    t = df[(df['part'] == 'tune') & df['in_map']]
    a, b = choose_line(t)
    r = choose_ratio(t)
    for other in also:                      # the same thresholds on another accept-all file (e.g. figure picks)
        o = pd.read_csv(WORK / 'results' / f'{other}.csv')
        oc = np.maximum(o['count_other_engine'].fillna(0), 1)
        for rule, acc in (('line', o['count'] >= a + b * o['n']), ('ratio', o['count'] >= r * oc),
                          ('lineratio', (o['count'] >= a + b * o['n']) & (o['count'] >= FIXED_RATIO * oc))):
            d = apply(o, acc.to_numpy())
            d.to_csv(WORK / 'results' / f'{other}_{rule}.csv', index=False)
            patch_debug(other, rule, d, line=(a, b) if rule in ('line', 'lineratio') else None,
                        ratio=r if rule == 'ratio' else None)
    out = {}
    co = np.maximum(df['count_other_engine'].fillna(0), 1)
    for rule, acc, params in (('line', df['count'] >= a + b * df['n'], dict(accept_count=a, accept_slope=b)),
                              ('ratio', df['count'] >= r * co, dict(min_ratio=r)),
                              ('lineratio', (df['count'] >= a + b * df['n']) & (df['count'] >= FIXED_RATIO * co),
                               dict(accept_count=a, accept_slope=b, min_ratio=FIXED_RATIO))):
        d = apply(df, acc.to_numpy())
        name = f'{open_variant}_{rule}'
        d.to_csv(WORK / 'results' / f'{name}.csv', index=False)
        s = summary(d)
        s['rule'] = params
        s['from'] = open_variant
        (WORK / 'results' / f'{name}_summary.json').write_text(json.dumps(s, indent=1))
        nd = patch_debug(open_variant, rule, d, line=(a, b) if rule in ('line', 'lineratio') else None,
                         ratio=r if rule == 'ratio' else None)
        out[rule] = s
        print(rule, params, json.dumps({k: v for k, v in s.items() if k in ('tune', 'report')}), f'debug {nd}')
    return out


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
