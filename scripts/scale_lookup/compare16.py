"""16-bit table form (docs/scale_lookup.md section 14), development queries: every row of the x16 runs against the f32
and the none runs of the same step (answer pose, scores, votes, counts, groups; not the times), the plain f16 form
beside it, the share of exact tests (x16c) and the coding errors. Ground truth: in the found / near / wrong counts only.
Output: data/work/demos/scale_lookup/table16.json and tables."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_eval as TE  # noqa: E402

B, MN = TE.B, TE.MN
V = 'member=65536+ccap=256'
SKIP = ('wall_s', 'timing', 'frontend_s', 'chain_s')
STEPS = {'k13': ('own', '100', 'x100'), 'n0526': ('own', '100', 'jm300', 'x100', 'tj1000')}


def rows(qs, st, tag):
    f = B.OUT / 'runs' / qs / st / f'{V}{tag}.jsonl'
    return {r['frame']: r for r in map(json.loads, f.read_text().splitlines())} if f.exists() else None


def meta(qs, st, tag):
    f = B.OUT / 'runs' / qs / st / f'{V}{tag}.meta.json'
    return json.loads(f.read_text()) if f.exists() else {}


def diff(a, b):
    if a is None or b is None:
        return None
    keys = [k for k in a if k in b]
    return len(keys), sum(1 for k in keys if {x: y for x, y in a[k].items() if x not in SKIP} !=
                         {x: y for x, y in b[k].items() if x not in SKIP})


def counts(qs, rr, out, tb, tl, pair):
    rl = [rr[k] for k in sorted(rr)]
    s, g, has = MN.sg(rl)
    with np.errstate(all='ignore'):
        S, G = -np.log10(MN.tail_p(s, tb)), -np.log10(MN.tail_p(g, tl))
    res = {}
    for rule, acc in (('pair', has & (s >= pair['theta']) & (g >= pair['delta'])), ('A', has & (S >= 3) & (G >= 3))):
        c = TE.classify(qs, rl, acc, out)
        res[rule] = f"{c['answers']} out-of-map" if out else f"{c['found']} / {c['near']} / {c['wrong']} / {c['distractor']}"
    return res


def main():
    frozen = json.loads((B.Dm.OUT / 'unified_frozen.json').read_text())
    recs = []
    print('| set | step | queries | x16 = f32 (rows differing) | x16 = none | f16 differing from f32 | found / near / wrong / '
          'distractor, rule A: f32 / x16 / f16 | entries tested exactly (x16c) | largest coding error (mm) |')
    print('|' + '---|' * 9)
    for qs, steps in STEPS.items():
        q = B.QSETS[qs]
        r = MN.file_rule(np.load(B.OUT / 'null' / f'{qs}_q256.npz'))
        ok = np.isfinite(r['best'])
        tb, tl = MN.tail_model(r['best'][ok]), MN.tail_model(r['lead'][ok])
        pair = frozen[q['pair']]
        for st in steps:
            x, f, n, h = rows(qs, st, '_x16'), rows(qs, st, '_q256'), rows(qs, st, '_fin'), rows(qs, st, '_q256h')
            if x is None:
                continue
            out = st.startswith('x')
            dxf, dxn, dhf = diff(x, f), diff(x, n), diff(h, f)
            cf = counts(qs, f, out, tb, tl, pair) if f else None
            cx = counts(qs, x, out, tb, tl, pair)
            ch = counts(qs, h, out, tb, tl, pair) if h else None
            mc = meta(qs, st, '_x16c')
            share = (mc['x16_exact'] / mc['x16_tested']) if mc.get('x16_tested') else None
            mx = meta(qs, st, '_x16')
            x8 = rows(qs, st, '_x8')
            m8, m8c = meta(qs, st, '_x8'), meta(qs, st, '_x8c')
            share8 = (m8c['x16_exact'] / m8c['x16_tested']) if m8c.get('x16_tested') else None
            c8 = counts(qs, x8, out, tb, tl, pair) if x8 else None
            rec = dict(set=qs, step=st, queries=len(x), x16_vs_f32=dxf, x16_vs_none=dxn, f16_vs_f32=dhf,
                       rule_a=dict(f32=cf and cf['A'], x16=cx['A'], f16=ch and ch['A']),
                       pair=dict(f32=cf and cf['pair'], x16=cx['pair'], f16=ch and ch['pair']),
                       exact_share=share, tested=mc.get('x16_tested'), exact=mc.get('x16_exact'),
                       x16_err=mx.get('x16_err'), x16_step=mx.get('x16_step'),
                       gpu_gb=mx.get('map', {}).get('gpu_resident_gb'),
                       x8_vs_f32=diff(x8, f), x8_vs_none=diff(x8, n), x8_rule_a=c8 and c8['A'], x8_pair=c8 and c8['pair'],
                       x8_exact_share=share8, x8_tested=m8c.get('x16_tested'), x8_exact=m8c.get('x16_exact'),
                       x8_err=m8.get('x16_err'), x8_gpu_gb=m8.get('map', {}).get('gpu_resident_gb'))
            recs.append(rec)
            fm = lambda d: '-' if d is None else f'{d[1]} of {d[0]}'  # noqa: E731
            err = '-' if not mx.get('x16_err') else f"{1e3 * max(mx['x16_err']):.2f}"
            sh = '-' if share is None else f'{100 * share:.3f}% of {mc["x16_tested"] / 1e6:.0f} M'
            print(f"| {qs} | {st} | {len(x)} | {fm(dxf)} | {fm(dxn)} | {fm(dhf)} | "
                  f"{rec['rule_a']['f32']} / {rec['rule_a']['x16']} / {rec['rule_a']['f16']} | {sh} | {err} |")
    print('\n| set | step | x8 rows differing from f32 / none | rule A f32 / x8 | pair f32 / x8 | exact tests x16 / x8 | '
          'largest coding error x8 (mm) | GPU GB x16 / x8 |')
    print('|' + '---|' * 8)
    for r in recs:
        fm = lambda d: '-' if d is None else f'{d[1]} of {d[0]}'  # noqa: E731
        pc = lambda v: '-' if v is None else f'{100 * v:.3f}%'  # noqa: E731
        e8 = '-' if not r['x8_err'] else f"{1e3 * max(r['x8_err']):.2f}"
        print(f"| {r['set']} | {r['step']} | {fm(r['x8_vs_f32'])} / {fm(r['x8_vs_none'])} | {r['rule_a']['f32']} / "
              f"{r['x8_rule_a']} | {r['pair']['f32']} / {r['x8_pair']} | {pc(r['exact_share'])} / {pc(r['x8_exact_share'])} | "
              f"{e8} | {r['gpu_gb']} / {r['x8_gpu_gb']} |")
    (B.OUT / 'table16.json').write_text(json.dumps(recs, indent=1, default=float))


if __name__ == '__main__':
    main()
