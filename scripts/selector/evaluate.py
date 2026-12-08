"""Engine runs of the selectors on the validation sets of the size bench (docs/selector.md; development data only;
ground truth here only). Decision: rule A (docs/map_null.md section 10: frozen tail model, level 1e-3 on the count and
on the lead, statistics of the OWN map computed with the same engine variant by the map-only step; never refitted on
a joint map); the frozen pair of U beside it. Output: SEL/eval.json and markdown tables on stdout.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / 'scale_lookup'))
import test_eval as TE  # noqa: E402

B, MN = TE.B, TE.MN
SEL = B.Dm.MAIN / 'data' / 'work' / 'demos' / 'selector'
BASE = 'member=65536+ccap=256'
RULES = [('present rule (span)', 'sel=span'), ('rarity rule', 'sel=rare'), ('logistic regression', 'sel=lr'),
         ('MLP, geometry', 'sel=mlp_g'), ('MLP, geometry + map reads', 'sel=mlp_gr'),
         ('MLP, geometry + map reads, cost term 0.5', 'sel=mlp_gr@0.5'),
         ('MLP, geometry + map reads, cost term 1.0', 'sel=mlp_gr@1')]
STEPS = {'k13': ('own', '100', 'x100'), 'n0526': ('own', '100', 'm300', 'x100')}
KM = {'own': 'own map', '100': '100 km', 'm300': '300 km', 'x100': 'x100 (out of map)'}


def vname(sel, budget):
    return BASE + '+' + sel + ('' if budget == 1024 else f'+qcap={budget}')


def rule_a(qs, v):
    f = SEL / 'null' / f'{qs}_sub256{B.fname(v)}.npz'
    if not f.exists():
        return None
    r = MN.file_rule(np.load(f))
    ok = np.isfinite(r['best'])
    return MN.tail_model(r['best'][ok]), MN.tail_model(r['lead'][ok]), int(ok.sum())


def top5(qs, rows):
    """Queries with the true place (2 m) among the first 5 groups of the vote (ORACLE; positions only)."""
    z = np.load(B.OUT / 'queries' / f'{qs}_eval.npz')
    f = np.load(B.OUT / 'queries' / f'{qs}_frames.npy')
    idx = {int(i): k for k, i in enumerate(f)}
    n = 0
    for r in rows:
        if not r.get('g_t'):
            continue
        g = np.asarray(r['g_t'], float)[:5]
        t = z['T'][idx[r['frame']]][:3, 3]
        n += int((np.linalg.norm(g - t, axis=1) <= 2.0).any())
    return n


def main():
    frozen = json.loads((B.Dm.OUT / 'unified_frozen.json').read_text())
    recs = []
    for qs, steps in STEPS.items():
        pair = frozen[B.QSETS[qs]['pair']]
        for budget in (1024, 512):
            for rname, sel in RULES:
                v = vname(sel, budget)
                ra = rule_a(qs, v)
                for st in steps:
                    f = SEL / 'runs' / qs / st / f'{B.fname(v)}.jsonl'
                    if not f.exists():
                        continue
                    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
                    s, g, has = MN.sg(rows)
                    out = st.startswith('x')
                    rec = dict(qset=qs, step=st, budget=budget, rule=rname, variant=v, n=len(rows),
                               reads_med=float(np.median([r['counts'].get('examined', 0) for r in rows])),
                               cand_med=float(np.median([r['counts'].get('candidates', 0) for r in rows])),
                               ms_med=float(np.median([r['wall_s'] for r in rows]) * 1e3),
                               top5=None if out else top5(qs, rows))
                    accs = [('pair', has & (s >= pair['theta']) & (g >= pair['delta']))]
                    if ra is not None:
                        tb, tl, nv = ra
                        with np.errstate(all='ignore'):
                            S, G = -np.log10(MN.tail_p(s, tb)), -np.log10(MN.tail_p(g, tl))
                        accs.append(('ruleA', has & (S >= 3) & (G >= 3)))
                        rec['levels'] = [float(MN.level(tb)), float(MN.level(tl)), nv]
                    for dec, acc in accs:
                        rec[dec] = TE.classify(qs, rows, acc, out)
                    fx = f.with_name(f.stem + '_ex.jsonl')
                    if fx.exists():
                        w = np.array([json.loads(x)['wall_s'] for x in fx.read_text().splitlines() if x.strip()]) * 1e3
                        rec['ms_ex'] = [float(np.median(w)), float(np.percentile(w, 90))]
                    recs.append(rec)
    (SEL / 'eval.json').write_text(json.dumps(recs, indent=1, default=float))
    for dec in ('ruleA', 'pair'):
        print(f'\n### Decision: {"rule A" if dec == "ruleA" else "frozen pair"} (found / near / wrong / distractor; '
              'x100: out-of-map answers)\n')
        for qs, steps in STEPS.items():
            print(f'\n{qs}\n')
            print('| budget | rule | ' + ' | '.join(KM[s] for s in steps) + ' |')
            print('|' + '---|' * (2 + len(steps)))
            for budget in (1024, 512):
                for rname, sel in RULES:
                    cells = []
                    for st in steps:
                        r = next((x for x in recs if x['qset'] == qs and x['step'] == st and x['budget'] == budget
                                  and x['rule'] == rname), None)
                        if r is None or dec not in r:
                            cells.append('-')
                        elif st.startswith('x'):
                            cells.append(f"{r[dec]['answers']}")
                        else:
                            c = r[dec]
                            cells.append(f"{c['found']}/{c['near']}/{c['wrong']}/{c['distractor']}")
                    print(f'| {budget} | {rname} | ' + ' | '.join(cells) + ' |')
    print('\n### True place among the 5 candidates (ORACLE), map entries read (median, M), candidates (median, M), '
          'ms (shared GPU)\n')
    for qs, steps in STEPS.items():
        print(f'\n{qs}\n')
        print('| budget | rule | ' + ' | '.join(KM[s] for s in steps) + ' |')
        print('|' + '---|' * (2 + len(steps)))
        for budget in (1024, 512):
            for rname, sel in RULES:
                cells = []
                for st in steps:
                    r = next((x for x in recs if x['qset'] == qs and x['step'] == st and x['budget'] == budget
                              and x['rule'] == rname), None)
                    if r is None:
                        cells.append('-')
                    else:
                        cells.append(f"{r['top5'] if r['top5'] is not None else '-'}; {r['reads_med'] / 1e6:.1f}; "
                                     f"{r['cand_med'] / 1e6:.2f}; {r['ms_med']:.1f}")
                print(f'| {budget} | {rname} | ' + ' | '.join(cells) + ' |')
    print('\nRule-A levels (theta / delta, views):')
    for r in recs:
        if r['step'] == 'own' and 'levels' in r:
            print(f"- {r['qset']} {r['variant']}: {r['levels'][0]:.2f} / {r['levels'][1]:.2f} ({r['levels'][2]})")
    print('\nExclusive times (median / p90 ms):')
    for r in recs:
        if 'ms_ex' in r:
            print(f"- {r['qset']} {r['step']} {r['variant']}: {r['ms_ex'][0]:.1f} / {r['ms_ex'][1]:.1f}")
    print('\n### Recall and precision, rule A (recall = found / 1,000 queries; precision = found / answers; '
          'change of found against the present rule at the same budget)\n')
    for qs, steps in STEPS.items():
        ins = [s for s in steps if not s.startswith('x')]
        print(f'\n{qs}\n')
        print('| budget | rule | ' + ' | '.join(f'{KM[s]}: recall, precision (found vs present)' for s in ins) +
              ' | out-of-map answers (x100) |')
        print('|' + '---|' * (3 + len(ins)))
        for budget in (1024, 512):
            base = {s: next((x for x in recs if x['qset'] == qs and x['step'] == s and x['budget'] == budget
                             and x['rule'] == RULES[0][0] and 'ruleA' in x), None) for s in ins}
            for rname, sel in RULES:
                cells = []
                for st in steps:
                    r = next((x for x in recs if x['qset'] == qs and x['step'] == st and x['budget'] == budget
                              and x['rule'] == rname and 'ruleA' in x), None)
                    if r is None:
                        cells.append('-')
                        continue
                    c = r['ruleA']
                    if st.startswith('x'):
                        cells.append(str(c['answers']))
                        continue
                    ans = c['found'] + c['near'] + c['wrong'] + c['distractor']
                    b = base[st]['ruleA']['found'] if base.get(st) else None
                    d = '' if b is None else f' ({c["found"] - b:+d})'
                    cells.append(f"{c['found'] / r['n']:.3f}, {c['found'] / max(ans, 1):.3f}{d}")
                print(f'| {budget} | {rname} | ' + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
