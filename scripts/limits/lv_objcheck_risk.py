"""Risk side of the object check (brief "levels", lead's request): per run, the groups the object check examined
(the decision refused them only by the ratio test, the bound held), how many it accepted, and ORACLE how many of the
examined were NOT the true place (top group more than 2 m from the truth, or the query has no true place in the map);
for those their object counts (top, best far group) and the ratio. Leave-one-out maps: every examined group is a
negative (the query's dataset is not in the map).

    env -u PYTHONPATH uv run python scripts/limits/lv_objcheck_risk.py lv-cross3-all5bu lv-loo-cc lv-loo-venman lv-loo-d2
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402

M = 'ours_gpu_tri_comb_lv2o3'


def main():
    for run in sys.argv[1:]:
        rows = []
        for f in sorted(glob.glob(str(work_root() / 'runs' / run / 'results' / '*' / f'{M}.jsonl'))):
            rows += [json.loads(x) for x in open(f) if x.strip()]
        loo = run.startswith('lv-loo')
        ex = [r for r in rows if int(r.get('t_level2_examined', 0) or 0)]
        acc = [r for r in ex if int(r.get('t_level2_answered', 0) or 0)]
        neg = []
        for r in ex:
            true_top = False
            if not loo and r.get('gt') is not None and r.get('groups_t'):
                gt = np.asarray(r['gt'], float).reshape(4, 4)[:3, 3]
                true_top = bool(np.linalg.norm(np.asarray(r['groups_t'][0][:2]) - gt[:2]) <= 2.0)
            if not true_top:
                neg.append(r)
        cls = {k: sum(r['cls'] == k for r in rows) for k in ('found', 'near', 'wrong', 'false', 'none')}
        print(f'{run}: {len(rows)} queries {cls}; examined {len(ex)}, accepted {len(acc)}; examined and NOT the true '
              f'place (ORACLE) {len(neg)}, of which accepted {sum(int(r.get("t_level2_answered", 0) or 0) for r in neg)}')
        for r in neg:
            ot, of = int(r.get('t_level2_objcount_top', -1)), int(r.get('t_level2_objcount_far', -1))
            print(f'   {r["pack"]} {r["uid"]} cls {r["cls"]} top count {r.get("top_count")} far {r.get("count_far")} '
                  f'objects top {ot} far {of} ratio {ot / max(of, 1):.1f} accepted {int(r.get("t_level2_answered", 0))}')


if __name__ == '__main__':
    main()
