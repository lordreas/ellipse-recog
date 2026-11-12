"""Table of the D2 runs (results/d2_*.summary.json) and the pose-search bounds (results/bound_d2_*.json)."""
import json
import sys
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[2] / 'data/work/demos/forest/results'
rows = []
for f in sorted(R.glob('d2_*.summary.json')):
    d = json.loads(f.read_text())
    b = R / f"bound_d2_{d['plot']}_{d['variant']}_{d['kind']}.json"
    bound = json.loads(b.read_text())['bound'] if b.exists() else float('nan')
    rows.append(dict(name=d['name'], part=d.get('part', ''), landmarks=d['landmarks_per_scan_median'], n=d['n'],
                     answered=d.get('answered'), correct=d.get('correct'), wrong=d['wrong'],
                     correct_2d=d.get('correct_2d'), wrong_place=d.get('wrong_place'),
                     found_again=d['found_again_in_map'], chance_mean=d['chance_mean'], chance_max=d['chance_max'],
                     bound=bound, ms=d['time_ms_median']))
df = pd.DataFrame(rows)
pd.set_option('display.width', 220)
print(df.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
df.to_csv(R / 'summary_d2.csv', index=False)
