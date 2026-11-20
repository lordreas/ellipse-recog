"""The 500.7 km distractor map with the method (docs/scale_limits.md section 5.3): per method of a cross run, found per
pack, near, wrong place in a real part, answers in a distractor copy, candidates, queries at the cap, engine time,
working memory, GPU map; and query by query the methods against the first one (status, counts, pose).

    env -u PYTHONPATH uv run python scripts/limits/report_e500.py limits-e500 [limits-e500-far]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO / 'scripts' / 'limits'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from compare import compare, load  # noqa: E402

PACKS = ('gs-val', 'fw', 'cc', 'venman', 'd2')


def main():
    runs = sys.argv[1:]
    rows, specs = [], []
    for run in runs:
        rd = work_root() / 'runs' / run
        man = json.loads((rd / 'manifest.json').read_text())
        meths = list(man['methods'])
        for m in meths:
            d = pd.concat([pd.read_json(p, lines=True) for p in sorted((rd / 'results').glob(f'*/{m}.jsonl'))])
            mi = man['methods'][m]
            part = d['ans_part'].fillna('') if 'ans_part' in d else pd.Series('', index=d.index)
            copy = part.str.contains('~') & (d['cls'] != 'found')        # answered in a distractor copy
            wrong_real = (d['cls'] == 'wrong') & ~copy
            wm = d['t_gpu_peak_mb'] - d['t_gpu_resident_mb']
            found = {pk: int(((d['pack'] == pk) & (d['cls'] == 'found')).sum()) for pk in PACKS}
            rows.append(dict(run=run, method=m, km=mi['km'], gpu_map_mb=round(mi['gpu_map_mb'], 1),
                             gpu_load_peak_mb=round(mi['gpu_load_peak_mb'], 1), load_s=round(mi['load_map_s'], 1),
                             queries=len(d), found=int((d['cls'] == 'found').sum()),
                             found_per_pack=' / '.join(str(found[p]) for p in PACKS),
                             near=int((d['cls'] == 'near').sum()), wrong_real=int(wrong_real.sum()),
                             in_copy=int(copy.sum()), cand_median=int(d['candidates'].median()),
                             cand_max=int(d['candidates'].max()), at_cap=int((d['candidates'] >= 4_000_000).sum()),
                             ms_median=round(1000 * d['t_backend_s'].median(), 2),
                             ms_p95=round(1000 * d['t_backend_s'].quantile(0.95), 2),
                             work_mb_median=round(wm.median(), 1), work_mb_max=round(wm.max(), 1)))
            specs.append((run, m))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    out = work_root() / 'demos' / 'limits' / 'tables' / f'e500_{"_".join(runs)}.csv'
    t.to_csv(out, index=False)
    # query by query against the first method of the first run, per pack
    r0, m0 = specs[0]
    for r, m in specs[1:]:
        tot = dict(queries=0, same_status=0, same_class=0, top_count_changed=0, counts_changed=0)
        dmax = 0.0
        for pk in PACKS:
            try:
                a, b = load(f'{r0}/{pk}:{m0}'), load(f'{r}/{pk}:{m}')
            except FileNotFoundError:
                continue
            c = compare(a, b, cross=True)
            for k in tot:
                tot[k] += c[k]
            dmax = max(dmax, c['max_t_diff_m'])
        print(f'{r}:{m} against {r0}:{m0}: {tot}, largest pose difference {dmax:.2e} m')
    print(out)


if __name__ == '__main__':
    main()
