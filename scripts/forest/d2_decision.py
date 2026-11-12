"""D2: decision rules that should transfer between plots, calibrated on M1 (tune) and applied unchanged to
plot D2 (report). Input: per-query CSVs of runs where the engine answers every query (permissive threshold),
so that the answer of a rule = the engine's top group if the rule accepts it (exactly what the engine does with
that threshold). Rules:
- line:  count >= a + b N            (b on a grid, a the lowest value with zero wrong answers on M1)
- prop:  count >= f N
- ratio: count >= r * count_other    (count_other = best count of a group > 5 m / 15 deg from the top group)
- llr:   score >= t                  (likelihood vote weights + likelihood decision run; score = summed llr)
Wrong = answered and (te > 1 m or rotation > 5 deg). Usage:
  env -u PYTHONPATH uv run python scripts/forest/d2_decision.py --tune <m1 csv> --report <d2 csv> [<d2 csv> ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def stats(d: pd.DataFrame, acc: pd.Series) -> dict:
    ok = (d.te <= 1.0) & (d.re <= 5.0)
    ok2 = (d.txy <= 1.0) & (d.yaw_deg <= 5.0)
    return dict(n=len(d), answered=int(acc.sum()), correct=int((acc & ok).sum()), wrong=int((acc & ~ok).sum()),
                wrong_2d=int((acc & ~ok2).sum()))


def rules(t: pd.DataFrame, kind: str) -> dict:
    """Thresholds with zero wrong answers on the tune CSV, most answers."""
    ok = (t.te <= 1.0) & (t.re <= 5.0)
    bad = ~ok
    out = {}
    if kind == 'count':
        c, n, co = t['count'].astype(float), t.n.astype(float), t.count_other.fillna(0).astype(float)
        best = None
        for b in np.arange(0.0, 0.81, 0.01):
            a = float((c[bad] - b * n[bad]).max() + 0.5) if bad.any() else 0.0
            a = max(a, 0.0)
            k = int((c >= a + b * n).sum())
            if best is None or k > best[0]:
                best = (k, a, float(b))
        out['line'] = dict(a=best[1], b=best[2])
        f = float((c[bad] / n[bad]).max() + 1e-6) if bad.any() else 0.0
        out['prop'] = dict(f=f)
        r = float((c[bad] / co[bad].clip(lower=1)).max() + 1e-6) if bad.any() else 1.0
        out['ratio'] = dict(r=r)
    else:
        s = t.score.astype(float)
        out['llr'] = dict(t=float(s[bad].max() + 1e-6) if bad.any() else 0.0)
    return out


def accept(d: pd.DataFrame, name: str, p: dict) -> pd.Series:
    if name == 'line':
        return d['count'] >= p['a'] + p['b'] * d.n
    if name == 'prop':
        return d['count'] >= p['f'] * d.n
    if name == 'ratio':
        return d['count'] >= p['r'] * d.count_other.fillna(0).clip(lower=1)
    return d.score >= p['t']


def main(a):
    t = pd.read_csv(a.tune)
    kind = 'llr' if a.llr else 'count'
    R = rules(t, kind)
    rows = []
    for name, p in R.items():
        rows.append(dict(rule=name, params=json.dumps({k: round(v, 3) for k, v in p.items()}), data='M1 (tune)',
                         **stats(t, accept(t, name, p))))
        for f in a.report:
            d = pd.read_csv(f)
            for s, g in ([('all', d)] + (list(d.groupby('session')) if a.per_session else [])):
                rows.append(dict(rule=name, params=json.dumps({k: round(v, 3) for k, v in p.items()}),
                                 data=f'{Path(f).stem} {s}', **stats(g, accept(g, name, p))))
    df = pd.DataFrame(rows)
    pd.set_option('display.width', 220)
    print(df.to_string(index=False))
    if a.out:
        df.to_csv(a.out, index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tune', required=True)
    ap.add_argument('--report', nargs='*', default=[])
    ap.add_argument('--llr', action='store_true')
    ap.add_argument('--per-session', action='store_true')
    ap.add_argument('--out', default='')
    main(ap.parse_args())
