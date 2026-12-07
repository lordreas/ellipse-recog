"""Rule A and the frozen pair on D1 and the sub-cell designs (docs/scale_lookup.md section 11; development query sets;
ground truth in the evaluation only). Rule A: frozen tail model, level 1e-3 on count and lead, statistics of the OWN map
computed with the design itself, never refitted on a joint map. Output: table on stdout, sub_rule.json."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_eval as TE  # noqa: E402

B, MN = TE.B, TE.MN
DESIGNS = [('D1 (K 4,096 per cell)', 'member=65536+ccap=4096', '_ex', lambda qs: MN.SRC / 'scale' / f'{qs}_ccap4096.npz'),
           ('sub-cells K_s 256', 'member=65536+ccap=256_subf', 'ex', lambda qs: B.OUT / 'null' / f'{qs}_sub256.npz'),
           ('sub-cells K_s 512', 'member=65536+ccap=512_subf', 'ex', lambda qs: B.OUT / 'null' / f'{qs}_sub512.npz')]
OTHER = {('k13', 'sub256'): 'k13_S1', ('k13', 'sub512'): 'k13_S2', ('n0526', 'sub256'): 'n0526_S1',
         ('n0526', 'sub512'): 'n0526_S2'}
SEL = B.Dm.MAIN / 'data' / 'work' / 'demos' / 'selectivity' / 'null'


def levels(f):
    r = MN.file_rule(np.load(f))
    ok = np.isfinite(r['best'])
    tb, tl = MN.tail_model(r['best'][ok]), MN.tail_model(r['lead'][ok])
    return tb, tl, int(ok.sum())


def main():
    frozen = json.loads((B.Dm.OUT / 'unified_frozen.json').read_text())
    recs = []
    print('| set | design | rule | ' + ' | '.join(('own', '10 km', '30 km', '100 km', '300 km', 'x100')) + ' |')
    print('|' + '---|' * 9)
    lev_lines = []
    for qs in ('k13', 'n0526'):
        pair = frozen[B.QSETS[qs]['pair']]
        for name, v, extag, nf in DESIGNS:
            f0 = nf(qs)
            key = 'sub256' if '256' in v else 'sub512' if '512' in v else None
            src = 'own'
            if not f0.exists() and key:                  # the same design's file of the descriptor agent
                f0, src = SEL / f'{OTHER[(qs, key)]}.npz', 'descriptor agent'
            tb, tl, nv = levels(f0)
            th, de = float(MN.level(tb)), float(MN.level(tl))
            note = f' [statistics: {src}]'
            if key and src == 'own' and (SEL / f'{OTHER[(qs, key)]}.npz').exists():
                ob, ol, on = levels(SEL / f'{OTHER[(qs, key)]}.npz')
                note += f'; descriptor agent: {float(MN.level(ob)):.2f} / {float(MN.level(ol)):.2f} ({on} views)'
            lev_lines.append(f'{qs}, {name}: theta / delta {th:.2f} / {de:.2f} ({nv} views){note}')
            cells = {'pair': [], 'ruleA': []}
            mem, times = [], []
            for st in ('own', '10', '30', '100', 'm300', 'x100'):
                f = B.OUT / 'runs' / qs / st / f'{B.fname(v)}.jsonl'
                if not f.exists():
                    for r in cells:
                        cells[r].append('-')
                    mem.append('-')
                    times.append('-')
                    continue
                rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
                meta = json.loads(f.with_suffix('.meta.json').read_text())
                mem.append(f"{meta['map']['gpu_resident_gb']:.2f}")
                fx = B.OUT / 'runs' / qs / st / f'{B.fname(v)}{extag}.jsonl'
                if fx.exists():
                    w = np.array([json.loads(x)['wall_s'] for x in fx.read_text().splitlines() if x.strip()]) * 1e3
                    times.append(f'{np.median(w):.1f} / {np.percentile(w, 90):.1f}')
                else:
                    times.append('-')
                s, g, has = MN.sg(rows)
                with np.errstate(all='ignore'):
                    S, G = -np.log10(MN.tail_p(s, tb)), -np.log10(MN.tail_p(g, tl))
                out = st.startswith('x')
                for rule, acc in (('pair', has & (s >= pair['theta']) & (g >= pair['delta'])),
                                  ('ruleA', has & (S >= 3) & (G >= 3))):
                    c = TE.classify(qs, rows, acc, out)
                    recs.append(dict(qset=qs, design=name, variant=v, rule=rule, step=st, **c,
                                     gpu_map_gb=meta['map']['gpu_resident_gb'], levels=[th, de]))
                    cells[rule].append(f"{c['answers']} out-of-map" if out else
                                       f"{c['found']}/{c['near']}/{c['wrong']}/{c['distractor']}")
            for r in ('pair', 'ruleA'):
                print(f'| {qs} | {name} | {"frozen pair" if r == "pair" else "rule A"} | ' + ' | '.join(cells[r]) + ' |')
            print(f'| {qs} | {name} | exclusive ms median / p90 | ' + ' | '.join(times) + ' |')
            print(f'| {qs} | {name} | GPU map GB (resident) | ' + ' | '.join(mem) + ' |')
    print()
    for x in lev_lines:
        print('-', x)
    (B.OUT / 'sub_rule.json').write_text(json.dumps(recs, indent=1, default=float))


if __name__ == '__main__':
    main()
