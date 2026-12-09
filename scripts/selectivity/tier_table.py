"""Robustness, candidate (b): a deeper second pass for the queries without an answer (docs/scale_robust.md section 2b).
First pass: 256 entries per sub-cell with rule A (own-map statistics at 256, design S1). A query without an answer runs
a second time with 512, 1,024 or 2,048 entries per sub-cell; its answer is taken if it passes rule A with the own-map
statistics of that depth (designs T512, T1024, T2048; never refitted). The combination is made offline from the stored
runs of run_tier.sh (all 1,000 queries ran at every depth). Development set n0526; reads the ground truth (evaluation).

  tier_table.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import d2 as D2  # noqa: E402

B, MN = D2.B, D2.MN
STEPS = ('own', '100', 'x100')
DEEP = ((512, 'T512'), (1024, 'T1024'), (2048, 'T2048'))


def load(step, ccap):
    f = C.OUT / 'sl_runs' / 'n0526' / step / f'{B.fname(f"member=65536+ccap={ccap}")}_tier.jsonl'
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else None


def accept(rows, design):
    """Rule A with the own-map statistics of a design: accepted (bool per row), levels (count, lead)."""
    r = MN.file_rule(np.load(D2.NULL / f'n0526_{design}.npz'))
    ok = np.isfinite(r['best'])
    tb, tl = MN.tail_model(r['best'][ok]), MN.tail_model(r['lead'][ok])
    s, g, has = MN.sg(rows)
    with np.errstate(all='ignore'):
        S, G = -np.log10(MN.tail_p(s, tb)), -np.log10(MN.tail_p(g, tl))
    return has & (S >= 3) & (G >= 3), (float(MN.level(tb)), float(MN.level(tl)))


def cell(step, rows, acc):
    if step.startswith('x'):
        return f'{int(acc.sum())} out-of-map answers'
    c = D2.classify('n0526', rows, acc)
    return f"{c['found']} / {c['near']} / {c['wrong']} / {c['distractor']}"


def main():
    print('| design | levels (count / lead) | ' + ' | '.join(
        f'{s}: found / near / wrong / distractor' if not s.startswith('x') else s for s in STEPS) +
        ' | second pass: queries at 100 km, median ms of the pass |')
    print('|' + '---|' * (len(STEPS) + 3))
    first = {s: load(s, 256) for s in STEPS}
    a1, lev1 = {}, None
    for s in STEPS:
        if first[s] is not None:
            a1[s], lev1 = accept(first[s], 'S1')
    print(f'| 256 (first pass alone) | {lev1[0]:.1f} / {lev1[1]:.1f} | ' +
          ' | '.join(cell(s, first[s], a1[s]) if s in a1 else '-' for s in STEPS) + ' | - |')
    for ccap, design in DEEP:
        if not (D2.NULL / f'n0526_{design}.npz').exists():
            continue
        alone, comb, lev, extra = [], [], None, '-'
        for s in STEPS:
            rows = load(s, ccap)
            if rows is None or s not in a1:
                alone.append('-')
                comb.append('-')
                continue
            assert [r['frame'] for r in rows] == [r['frame'] for r in first[s]]
            ak, lev = accept(rows, design)
            alone.append(cell(s, rows, ak))
            both = [r1 if x else rk for r1, rk, x in zip(first[s], rows, a1[s])]
            comb.append(cell(s, both, a1[s] | ak))
            if s == '100':
                w = np.array([r['wall_s'] for r in rows]) * 1e3
                extra = f'{int((~a1[s]).sum())} of {len(rows)}, {np.median(w):.1f}'
        print(f'| {ccap} alone | {lev[0]:.1f} / {lev[1]:.1f} | ' + ' | '.join(alone) + ' | - |')
        print(f'| 256, then {ccap} for the queries without an answer | as the two rows | ' + ' | '.join(comb) +
              f' | {extra} |')


if __name__ == '__main__':
    main()
