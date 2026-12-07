"""One table of the designs S1-S5 (and D2) at own map and 100 km: rule A (own-map statistics of the same design) and
the frozen pair, ORACLE true place first, map tuples read, whole call median / p90 and the stage times (ms).

  s_table.py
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
print('| design | query set | step | rule A: found / near / wrong / distractor | frozen pair | ORACLE true place first | '
      'map tuples read | candidates / kept | ms median (p90) | codes / lookup / test / rest |')
print('|---|---|---|---|---|---|---|---|---|---|')
for des in ('S1', 'S2', 'S3', 'S4', 'S5', 'D2'):
    for qs in ('k13', 'n0526'):
        nf = d2.NULL / f'{qs}_{des}.npz'
        if not nf.exists():
            continue
        r = MN.file_rule(np.load(nf))
        ok = np.isfinite(r['best'])
        tb, tl = MN.tail_model(r['best'][ok]), MN.tail_model(r['lead'][ok])
        pair = frozen[B.QSETS[qs]['pair']]
        for st in ('own', '10', '30', '100'):
            vv, tg = (d2.V, '_g05') if des == 'D2' else (d2.variant_of(des), '_s')
            f = C.OUT / 'sl_runs' / qs / st / f'{B.fname(vv)}{tg}.jsonl'
            if not f.exists():
                continue
            rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            s, g, has = MN.sg(rows)
            with np.errstate(all='ignore'):
                S, G = -np.log10(MN.tail_p(s, tb)), -np.log10(MN.tail_p(g, tl))
            ca = d2.classify(qs, rows, has & (S >= 3) & (G >= 3))
            cp = d2.classify(qs, rows, has & (s >= pair['theta']) & (g >= pair['delta']))
            tr = AN.true_rank(qs, rows)
            md = lambda v: float(np.median(v))  # noqa: E731
            w = np.array([x['wall_s'] for x in rows]) * 1e3
            t = {k: np.array([x['timing'].get(k, 0.0) for x in rows]) * 1e3 for k in ('attr_codes_s', 'lookup_s', 'attr_s')}
            rest = w - t['attr_codes_s'] - t['lookup_s'] - t['attr_s']
            kept = md([x['counts'].get('candidates_kept', -1) for x in rows])
            fmt = lambda c: f"{c['found']} / {c['near']} / {c['wrong']} / {c['distractor']}"  # noqa: E731
            print(f"| {des} | {qs} | {st} | {fmt(ca)} | {fmt(cp)} | {int((tr == 0).sum())} of {len(tr)} | "
                  f"{md([x['counts'].get('examined', 0) for x in rows]) / 1e6:.0f} M | "
                  f"{md([x['counts'].get('candidates', 0) for x in rows]) / 1e6:.2f} M / "
                  f"{'-' if kept < 0 else f'{kept / 1e3:.0f} k'} | {md(w):.1f} ({np.percentile(w, 90):.1f}) | "
                  f"{md(t['attr_codes_s']):.1f} / {md(t['lookup_s']):.1f} / {md(t['attr_s']):.1f} / {md(rest):.1f} |")
