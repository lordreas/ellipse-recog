"""Check: the runs of the option (rule 'span', or option off) give the stored answers of the size bench (same variant,
docs/scale_lookup.md section 11). Usage: same.py <qset> <step> <variant of the selector runs> [stored variant]"""
import json
import sys
from pathlib import Path

import numpy as np

MAIN = Path('/home/leonard/git/ellipse-recog/data/work/demos')
qs, st, v = sys.argv[1:4]
ref = sys.argv[4] if len(sys.argv) > 4 else 'member=65536+ccap=256_subf'
a = [json.loads(x) for x in (MAIN / 'selector' / 'runs' / qs / st / f'{v}.jsonl').read_text().splitlines()]
b = [json.loads(x) for x in (MAIN / 'scale_lookup' / 'runs' / qs / st / f'{ref}.jsonl').read_text().splitlines()]
bb = {r['frame']: r for r in b}
same = n = 0
for r in a:
    o = bb.get(r['frame'])
    if o is None:
        continue
    n += 1
    eq = (r['est'] is None) == (o['est'] is None) and (r['est'] is None or np.allclose(r['est'], o['est'], atol=1e-6)) \
        and r.get('lm_score') == o.get('lm_score') and r.get('lm_margin') == o.get('lm_margin')
    same += int(eq)
print(f'{qs} {st} {v} against {ref}: {same} of {n} queries equal (answer, scores, lead)')
