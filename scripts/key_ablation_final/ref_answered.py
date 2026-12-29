"""Reference check restricted to the answered queries (both paths answer): pose, s, g, o differences."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate_final as EF  # noqa: E402

C = EF.C
out = []
for qs, steps in EF.STEPS.items():
    ma = EF.MapStat(np.load(C.BIG / 'null' / f'{qs}_tri5_t8_r0.8_c256.npz'))
    for step in steps:
        fe, fa = C.BIG / 'engine' / f'{qs}_{step}.jsonl', C.BIG / 'runs' / qs / step / 'tri5_t8_r0.8_c256.jsonl'
        if not (fe.exists() and fa.exists()):
            continue
        E = {r['frame']: r for r in EF.read_rows(fe)}
        A = EF.read_rows(fa)
        Er = [E[r['frame']] for r in A]
        res = {}
        for nm, rows in (('e', Er), ('a', A)):
            s, g, o, h = EF.sgo(rows)
            S, G, O, F, Fc = ma.scores(s, g, o)
            res[nm] = (s, g, o, h & (S >= 3) & (G >= 3) & (Fc >= 3), S, G, Fc)
        both = res['e'][3] & res['a'][3]
        pm = max([float(np.abs(np.asarray(Er[i]['est']) - np.asarray(A[i]['est'])).max()) for i in np.flatnonzero(both)]
                 or [0.0])
        d = dict(qset=qs, step=step, answered=(int(res['e'][3].sum()), int(res['a'][3].sum())), both=int(both.sum()),
                 pose_max_m=pm, s_differ=int((np.abs(res['e'][0] - res['a'][0]) > 1e-9)[both].sum()),
                 g_differ=int((np.abs(res['e'][1] - res['a'][1]) > 1e-9)[both].sum()),
                 o_differ=int((np.abs(res['e'][2] - res['a'][2]) > 1e-9)[both].sum()),
                 S_max=float(np.abs(res['e'][4] - res['a'][4])[both].max()) if both.any() else 0.0,
                 G_max=float(np.abs(res['e'][5] - res['a'][5])[both].max()) if both.any() else 0.0)
        out.append(d)
        print(json.dumps(d))
(C.BIG / 'ref_answered.json').write_text(json.dumps(out, indent=1))
