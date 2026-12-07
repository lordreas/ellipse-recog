"""Corrected rows (map codes of the distractor parts in the joint-map frame, tag ..._v2) next to the old rows, with the
ratios corrected / old of the kept candidates, the ORACLE first ranks and the found answers (rule A where the design
has own-map statistics, else the frozen pair).

  fix_table.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import d2  # noqa: E402

AN = __import__('analyze')
B, MN = d2.B, d2.MN
frozen = json.loads((B.Dm.OUT / 'unified_frozen.json').read_text())
# (label, variant, old tag, new tag, design of the own-map statistics or None)
ROWS = [('S3', 'member=65536+ccap=512+code=24+ck', '_s', '_s_v2', 'S3'),
        ('S4', 'member=65536+ccap=1024+code=24+ck', '_s', '_s_v2', 'S4'),
        ('S5', 'member=65536+ccap=2048+code=24+ck', '_s', '_s_v2', 'S5'),
        ('1.0 m grid, ccap 16,384 + code <= 24 (D2)', 'member=65536+ccap=16384+code=24', '_g05', '_g05_v2', 'D2'),
        ('1.0 m grid, full read + code <= 24', 'member=65536+code=24', '_g05', '_g05_v2', None)]


def stats(qs, rows, des):
    pair = frozen[B.QSETS[qs]['pair']]
    s, g, has = MN.sg(rows)
    cp = d2.classify(qs, rows, has & (s >= pair['theta']) & (g >= pair['delta']))
    ca = None
    if des:
        r = MN.file_rule(np.load(d2.NULL / f'{qs}_{des}.npz'))
        ok = np.isfinite(r['best'])
        tb, tl = MN.tail_model(r['best'][ok]), MN.tail_model(r['lead'][ok])
        with np.errstate(all='ignore'):
            S, G = -np.log10(MN.tail_p(s, tb)), -np.log10(MN.tail_p(g, tl))
        ca = d2.classify(qs, rows, has & (S >= 3) & (G >= 3))
    tr = AN.true_rank(qs, rows)
    kept = float(np.median([x['counts'].get('candidates_kept', 0) for x in rows]))
    return dict(a=ca, p=cp, first=int((tr == 0).sum()), npos=len(tr), kept=kept)


fmt = lambda c: '-' if c is None else f"{c['found']} / {c['near']} / {c['wrong']} / {c['distractor']}"  # noqa: E731
print('| query set | step | design | old: rule A; frozen pair; first; kept | corrected: rule A; frozen pair; first; kept | '
      'ratio corrected / old: kept; first; found |')
print('|---|---|---|---|---|---|')
for qs in ('k13', 'n0526'):
    for st in ('100', '30', '10', 'x100'):
        for lab, v, to, tn, des in ROWS:
            fo = C.OUT / 'sl_runs' / qs / st / f'{B.fname(v)}{to}.jsonl'
            fn = C.OUT / 'sl_runs' / qs / st / f'{B.fname(v)}{tn}.jsonl'
            if not (fo.exists() and fn.exists()):
                continue
            o = stats(qs, [json.loads(x) for x in fo.read_text().splitlines() if x.strip()], des)
            n = stats(qs, [json.loads(x) for x in fn.read_text().splitlines() if x.strip()], des)
            key = 'a' if des else 'p'
            fr = n[key]['found'] / max(o[key]['found'], 1)
            print(f"| {qs} | {st} | {lab} | {fmt(o['a'])}; {fmt(o['p'])}; {o['first']} of {o['npos']}; {o['kept']:,.0f} | "
                  f"{fmt(n['a'])}; {fmt(n['p'])}; {n['first']} of {n['npos']}; {n['kept']:,.0f} | "
                  f"{n['kept'] / max(o['kept'], 1):.2f}; {n['first'] / max(o['first'], 1):.3f}; {fr:.3f} |")
