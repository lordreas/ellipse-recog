"""Hash levels on the cross-dataset joint map (brief "levels", M4): per pack, the classes of the reference
(``ref2-cross-all5bu``, ``ours_gpu_tri_comb``) on the queries of a level-2 run and of each level-2 method; found within
2 m and 5 deg, near within 15 m, wrong place beyond, false = an answer for a query whose dataset is not in the map;
found gained / lost; level-2 numbers and times (medians).

    env -u PYTHONPATH uv run python scripts/limits/lv_cross_table.py lv-cross-all5bu \
        ours_gpu_tri_comb_lv2a3c4k ours_gpu_tri_comb_lv2f3c4k
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402

PACKS = ('gs-val', 'gs-test', 'fw', 'cc', 'venman', 'd2')


def rows(run, pack, meth):
    p = work_root() / 'runs' / run / 'results' / pack / f'{meth}.jsonl'
    if not p.exists():
        return {}
    return {r['uid']: r for r in (json.loads(x) for x in p.read_text().splitlines() if x.strip())}


def main():
    run, meths = sys.argv[1], sys.argv[2:]
    ref_run, ref_m = 'ref2-cross-all5bu', 'ours_gpu_tri_comb'
    print('| pack | method | queries | found | near | wrong | false | none | found gained / lost | answered at level 2 | '
          'level-2 lookup cand. | level-2 after tests | back-end ms |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    tot = {}
    for pack in PACKS:
        ref = rows(ref_run, pack, ref_m)
        for m in [ref_m] + meths:
            d = rows(run, pack, meths[0] if m == ref_m else m)
            if not d:
                continue
            R = {u: ref[u] for u in d if u in ref} if m == ref_m else d
            cls = [r['cls'] for r in R.values()]
            c = {k: sum(x == k for x in cls) for k in ('found', 'near', 'wrong', 'false', 'none')}
            if m == ref_m:
                gl = '-'
            else:
                g = sum(1 for u, r in d.items() if r['cls'] == 'found' and ref.get(u, {}).get('cls') != 'found')
                lo = sum(1 for u, r in d.items() if r['cls'] != 'found' and ref.get(u, {}).get('cls') == 'found')
                gl = f'{g} / {lo}'
            a2 = sum(int(r.get('t_level2_answered', 0) or 0) for r in R.values())
            lc = np.nanmedian([r.get('t_level2_candidates', np.nan) for r in R.values()])
            lf = np.nanmedian([r.get('t_level2_filtered', np.nan) for r in R.values()])
            ms = 1e3 * np.nanmedian([r.get('t_backend_s', np.nan) for r in R.values()])
            print(f'| {pack} | {m} | {len(R)} | {c["found"]} | {c["near"]} | {c["wrong"]} | {c["false"]} | {c["none"]} | '
                  f'{gl} | {a2 if m != ref_m else "-"} | {lc:.0f} | {lf:.0f} | {ms:.1f} |')
            t = tot.setdefault(m, dict(q=0, found=0, near=0, wrong=0, false=0))
            t['q'] += len(R)
            for k in ('found', 'near', 'wrong', 'false'):
                t[k] += c[k]
    for m, t in tot.items():
        print(f'all packs, {m}: {t}')


if __name__ == '__main__':
    main()
