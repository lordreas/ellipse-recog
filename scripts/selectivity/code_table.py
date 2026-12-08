"""Section 5.2 table: the shape code on large maps (codes in the joint-map frame). Designs at hash radius 0.8 with the
sub-cell index and stored descriptors: S1 = 256 per sub-cell, S2 = 512 (no code); S3 = 512 + code <= 24, S5 = 2,048 +
code <= 24. Per step: found under rule A (own-map statistics of the design) / out-of-map answers, whole call median
(p90) ms under the exclusive lock, GPU memory (peak of the run), stored bytes per km of map.

  code_table.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import d2  # noqa: E402

B, MN = d2.B, d2.MN
D = [('S1', 'member=65536+ccap=256', ('_s', '_s_v2')), ('S2', 'member=65536+ccap=512', ('_s', '_s_v2')),
     ('S3', 'member=65536+ccap=512+code=24+ck', ('_s_v2', '_s')), ('S5', 'member=65536+ccap=2048+code=24+ck', ('_s_v2', '_s'))]
KM = {'own': None, '10': 10, '30': 30, '100': 100, 'x100': 100}


def main():
    print('| query set | step | design | rule A: found / near / wrong / distractor (out-of-map: answers) | ms median (p90) | '
          'GPU peak GB | map triples | stored MB per km (triples 36 B, landmarks 28 B) |')
    print('|---|---|---|---|---|---|---|---|')
    for qs in ('n0526', 'k13'):
        for st in ('own', '10', '30', '100', 'x100'):
            for des, v, tags in D:
                f = None
                for tg in tags:          # corrected codes first for the code designs; own map: no correction needed
                    p = C.OUT / 'sl_runs' / qs / st / f'{B.fname(v)}{tg}.jsonl'
                    if p.exists():
                        f = p
                        break
                if f is None:
                    continue
                rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
                meta = json.loads(f.with_suffix('.meta.json').read_text())
                r = MN.file_rule(np.load(d2.NULL / f'{qs}_{des}.npz'))
                ok = np.isfinite(r['best'])
                tb, tl = MN.tail_model(r['best'][ok]), MN.tail_model(r['lead'][ok])
                s, g, has = MN.sg(rows)
                with np.errstate(all='ignore'):
                    S, G = -np.log10(MN.tail_p(s, tb)), -np.log10(MN.tail_p(g, tl))
                acc = has & (S >= 3) & (G >= 3)
                if st.startswith('x'):
                    cell = f'{int(acc.sum())} out-of-map answers'
                else:
                    c = d2.classify(qs, rows, acc)
                    cell = f"{c['found']} / {c['near']} / {c['wrong']} / {c['distractor']}"
                w = np.array([x['wall_s'] for x in rows]) * 1e3
                mp = meta['map']
                mb = float('nan') if KM[st] is None else \
                    (mp['triples'] * 36 + mp['objects'] * (28 if 'code' in v else 24)) / 1e6 / KM[st]
                print(f"| {qs} | {st} | {des} | {cell} | {np.median(w):.1f} ({np.percentile(w, 90):.1f}) | "
                      f"{meta.get('gpu_peak_gb', float('nan')):.2f} | {mp['triples'] / 1e6:.1f} M | {mb:.0f} |")


if __name__ == '__main__':
    main()
