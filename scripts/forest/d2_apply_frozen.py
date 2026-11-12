"""Write the frozen-decision variant of the permissive D2 gravity runs (the engine answered every top group;
the frozen line count >= 6.5 + 0.5 N of configs/forest/d2.toml [frozen_gravity] decides which are answered).
Results: results/<run>_frozen.csv + .summary.json; debug files of the run get accept_line and accepted of the line."""
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
F = REPO / 'data/work/demos/forest'
fz = tomllib.loads((REPO / 'configs/forest/d2.toml').read_text())['frozen_gravity']
a, b = fz['accept_count'], fz['accept_slope']
for run in sys.argv[1:]:
    d = pd.read_csv(F / 'results' / f'{run}.csv')
    acc = d.answered & (d['count'] >= a + b * d.n)
    ok = (d.te <= 1.0) & (d.re <= 5.0)
    d['answered'] = acc
    d['found'] = acc & ok
    d['wrong'] = acc & ~ok
    d['found_2d'] = acc & (d.txy <= 1.0) & (d.yaw_deg <= 5.0)
    d.to_csv(F / 'results' / f'{run}_frozen.csv', index=False)
    s = dict(name=f'{run}_frozen', rule=f'count >= {a} + {b} N', n=len(d), answered=int(acc.sum()),
             correct=int(d.found.sum()), wrong=int(d.wrong.sum()), correct_2d=int(d.found_2d.sum()),
             per_session={k: dict(n=len(g), answered=int(g.answered.sum()), correct=int(g.found.sum()),
                                  wrong=int(g.wrong.sum())) for k, g in d.groupby('session')})
    (F / 'results' / f'{run}_frozen.summary.json').write_text(json.dumps(s, indent=1))
    print(json.dumps(s))
    dd = F / 'debug' / run
    for p in dd.glob('*.npz') if dd.exists() else []:
        z = dict(np.load(p, allow_pickle=False))
        z['accept_line'] = np.float64(a + b * float(z['n']))
        z['accepted'] = np.bool_(bool(z['accepted']) and float(z['count']) >= z['accept_line'])
        np.savez_compressed(p, **z)
