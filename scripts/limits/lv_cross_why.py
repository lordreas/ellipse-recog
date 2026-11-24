"""Why level 2 gains and loses on the cross-dataset sample (brief "levels", lead's questions; per-query records,
ORACLE = the truth of each record): for every query that one of the two runs finds and the other does not, and for
every level-2 answer that is not found, the decision terms of both runs: answered at level 2, top count, the best
count of a group more than 5 m away (the ratio rule needs top >= 3 x that), log10 NFA (the bound needs < -2), the
number of tests H, and whether the true place (a group within 2 m of the truth) was among the verified groups.

    env -u PYTHONPATH uv run python scripts/limits/lv_cross_why.py lv-cross-all5bu ours_gpu_tri_comb_lv2f3c4k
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
    return {r['uid']: r for r in (json.loads(x) for x in p.read_text().splitlines() if x.strip())} if p.exists() else {}


def true_group(r):
    """(index of the first group within 2 m of the truth or -1, its count, distance of the top group)."""
    if not r.get('groups_t') or r.get('gt') is None:
        return -1, 0, np.nan
    gt = np.asarray(r['gt'], float).reshape(4, 4)[:3, 3]
    t = np.asarray(r['groups_t'], float)
    d = np.linalg.norm(t[:, :2] - gt[:2], axis=1)
    i = np.flatnonzero(d <= 2.0)
    c = r.get('groups_count') or []
    return (int(i[0]) if len(i) else -1), (int(c[i[0]]) if len(i) and i[0] < len(c) else 0), float(d[0])


def fmt(r):
    tg, tc, d0 = true_group(r)
    te = r.get('te')
    return (f"{r['cls']:5s} L2={int(r.get('t_level2_answered', 0) or 0)} top={r.get('top_count')} far={r.get('count_far')} "
            f"ratio={'ok' if r.get('ratio_ok') else 'no'} log10NFA={r.get('log10_nfa', float('nan')):.1f} "
            f"bound={'ok' if r.get('bound_ok') else 'no'} H={r.get('H')} true_group={tg} (count {tc}) "
            f"top_dist={d0:.1f} m" + (f" te={te:.2f} m re={r.get('re'):.2f} deg" if te is not None else ''))


def main():
    run, meth = sys.argv[1], sys.argv[2]
    stats = dict(gained=0, gained_ref_true_verified=0, gained_ref_top_true=0, gained_ref_ratio_fail=0,
                 gained_ref_bound_fail=0, lost=0, near=0)
    for pack in PACKS:
        ref = rows('ref2-cross-all5bu', pack, 'ours_gpu_tri_comb')
        new = rows(run, pack, meth)
        for u, r in new.items():
            q = ref.get(u)
            if q is None:
                continue
            gained = r['cls'] == 'found' and q['cls'] != 'found'
            lost = r['cls'] != 'found' and q['cls'] == 'found'
            near = r['cls'] in ('near', 'wrong')
            if not (gained or lost or near):
                continue
            tag = 'GAINED' if gained else ('LOST' if lost else 'NEAR')
            print(f'{pack} {u} {tag}')
            print(f'   reference: {fmt(q)}')
            print(f'   level 2  : {fmt(r)}')
            if gained:
                stats['gained'] += 1
                tg, _, d0 = true_group(q)
                stats['gained_ref_true_verified'] += tg >= 0
                stats['gained_ref_top_true'] += tg == 0
                stats['gained_ref_ratio_fail'] += not q.get('ratio_ok')
                stats['gained_ref_bound_fail'] += not q.get('bound_ok')
            stats['lost'] += lost
            stats['near'] += near
    print(stats)


if __name__ == '__main__':
    main()
