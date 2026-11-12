"""Decisions on the EuRoC tune part from ``prob_euroc_probe.py`` runs (accept-all engine runs, groups stored).

- count line (the rule of ``scripts/vio/decide.py``): answer the group with the highest count (ties: votes) if
  count >= c0 + c1 n; c1 from a grid, c0 just above every wrong answer (in-map pose off, or a not-in-map query),
  at least 4; the line with most found;
- likelihood decision (runs with ``decision = 'likelihood'``, threshold 0, so ``score`` = summed log-likelihood
  ratio of the llr-best group, which is ``groups[0]``): the same line rule on the score.
Found: te <= 0.25 m and re <= 5 deg. Ground truth only scores.

Usage: env -u PYTHONPATH uv run python scripts/core/prob_euroc_decide.py T3_count T3_lik ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / 'data/work/demos/prob/euroc'
TE, RE = 0.25, 5.0
C1 = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0, 1.5, 2.0]


def table(name):
    d = pd.read_json(OUT / f'{name}.jsonl', lines=True)
    meta = json.loads((OUT / f'{name}.meta.json').read_text())
    rows = []
    for r in d.itertuples():
        c, v = np.asarray(r.count, float), np.asarray(r.votes, float)
        if not len(c):
            rows.append(dict(in_map=r.in_map, n=r.n, has=False, any_ok=False, count=0.0, count_ok=False, llr=0.0,
                             llr_ok=False, correct=r.correct, time_ms=r.time_ms))
            continue
        f = lambda z: np.array([np.inf if e is None else e for e in z], float)   # JSON null = no truth
        ok = (f(r.te) <= TE) & (f(r.re) <= RE)
        b = int(np.lexsort((-v, -c))[0])
        rows.append(dict(in_map=r.in_map, n=r.n, has=True, any_ok=bool(ok.any()), count=c[b], count_ok=bool(ok[b]),
                         llr=r.score, llr_ok=bool(ok[0]), correct=r.correct, time_ms=r.time_ms))
    return pd.DataFrame(rows), meta


def line(t, score, ok):
    """(c0, c1, found, wrong-free) by the rule of vio's decide.py on columns score / ok."""
    t = t[t.has.astype(bool)].copy()
    t[ok] = t[ok].astype(bool)
    best = None
    for c1 in C1:
        bad = t[~t[ok]]
        c0 = float((bad[score] - c1 * bad.n).max()) + 1e-6 if len(bad) else 0.0
        c0 = max(c0, 4.0)
        found = int(((t[score] >= c0 + c1 * t.n) & t[ok]).sum())
        key = (found, c0 + c1 * 100)
        if best is None or key > best[0]:
            best = (key, c0, c1, found)
    return best[1], best[2], best[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='+')
    ap.add_argument('--out', default='decide')
    a = ap.parse_args()
    lines = []
    say = lambda s='': (print(s), lines.append(s))
    say('| run | in-map queries | n median | >= 1 correct cand. | any group at truth | count-best at truth | '
        'count line (c0 + c1 n) | found | llr-best at truth | llr line | found | not-in-map queries | time ms median (under load) |')
    say('|---|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|')
    for name in a.names:
        t, meta = table(name)
        im = t[t.in_map]
        c0, c1, fc = line(t, 'count', 'count_ok')
        llr_cells = '- | - | -'
        if meta['engine'].get('decision') == 'likelihood':
            l0, l1, fl = line(t, 'llr', 'llr_ok')
            llr_cells = f"{im.llr_ok.mean():.3f} | {l0:.1f} + {l1:.2f} n | {fl}"
        say(f'| {name} | {len(im)} | {im.n.median():.0f} | {(im.correct > 0).mean():.2f} | {im.any_ok.mean():.3f} | '
            f'{im.count_ok.mean():.3f} | {c0:.1f} + {c1:.2f} n | {fc} | {llr_cells} | {int((~t.in_map).sum())} | '
            f'{t.time_ms.median():.0f} |')
    (OUT / f'{a.out}.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
