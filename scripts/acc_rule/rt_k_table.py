"""Table of the first-guess sensitivity (short road): per k and direction, found / near / wrong / refused with two and
with three tests; odometry time and difference of the steps against repair A."""
import json
from pathlib import Path
import numpy as np

O = Path('/media/leonard/T9/ellipse-recog/acc_rule')
A = Path('/media/leonard/T9/ellipse-recog/odo_fix/A')
out = {}
for k in ('0.5', '0.75', '1', '1.5', '2'):
    fs = sorted((O / 'rt_k' / f'k{k}').glob('*.jsonl'))
    if len(fs) < 9:
        print(k, 'drives', len(fs)); continue
    rows = [json.loads(x) for f in fs for x in f.read_text().splitlines()]
    e = {}
    for dr in ('same', 'opposite'):
        x = [r for r in rows if r['direction'] == dr]
        for t in ('label2', 'label3'):
            c = {l: sum(r[t] == l for r in x) for l in ('found', 'near', 'wrong')}
            c['refused'] = len(x) - sum(c.values())
            e[f'{dr}/{t}'] = c
    if k != '1':
        dt, sec = [], 0.0
        for f in sorted((O / 'odo' / f'k{k}').glob('rel_*.npy')):
            a, b = np.load(f), np.load(A / f.name)
            dt.append(np.linalg.norm(a[:, :3, 3] - b[:, :3, 3], axis=1))
            sec += json.loads(f.with_suffix('.json').read_text())['s']
        dt = np.concatenate(dt)
        e['odo'] = dict(step_diff_med_m=float(np.median(dt)), step_diff_p99_m=float(np.quantile(dt, 0.99)),
                        steps_over_5cm=int((dt > 0.05).sum()), steps=len(dt), minutes=sec / 60)
    out[k] = e
    print(k, json.dumps(e))
(O / 'rt_k_table.json').write_text(json.dumps(out, indent=1))
