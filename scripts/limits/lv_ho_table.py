"""Tables of the held-out run of the object check (lead's task of 2026-11-25; docs/sat_levels.md section 5c).

Per run (one split, methods `ours_gpu_tri_comb` = reference and `ours_gpu_tri_comb_lv2o3` = object check, same process):
classes per method and per set (found = within 2 m and 5 deg; near = other answers within 15 m; wrong place = beyond
15 m; none = no answer; error = the method raised); gained / lost of the object check with frame, the level-1 counts
(top group, best group more than 5 m away: the decision's ratio) and the object counts with their ratio; the groups the
object check examined (refused by the ratio test only, bound held) and accepted, and for each accepted group its class
(ORACLE: the truth is read here for the evaluation only); the level-1 numbers of the two methods compared query by
query (the object check runs the same level-1 vote); the fall-off with the distance to the map drive (nearest map
keyframe, `near_map_m` of the split); time per query.

ANALYSIS FROM THE SAME RUN OUTPUT (no new run): what a minimum number of matched objects (5, 8, 10) at the top group
would have changed: an accepted group with fewer objects would have been refused.

Per-query file: data/work/demos/limits/tables/<run>-perquery.csv (every query, both methods).

    env -u PYTHONPATH uv run python scripts/limits/lv_ho_table.py lv-ho-gs-test outbound
    env -u PYTHONPATH uv run python scripts/limits/lv_ho_table.py lv-ho-fw freeway
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from ellipse_recog.boreas import splits as splits_mod  # noqa: E402
from ellipse_recog.boreas.paths import work_root  # noqa: E402

REF, OBJ = 'ours_gpu_tri_comb', 'ours_gpu_tri_comb_lv2o3'
EDGES = [0, 5, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 100, 150, 1e9]
LABELS = ['0-5', '5-15', '15-20', '20-25', '25-30', '30-35', '35-40', '40-45', '45-50', '50-60', '60-70', '70-80',
          '80-100', '100-150', '> 150']
MINS = (5, 8, 10)


def cls_of(r) -> str:
    if r['status'] not in ('ok', 'none', 'late'):
        return 'error'
    if r.get('est') is None or r['status'] not in ('ok', 'late'):
        return 'none'
    te, re_ = float(r['te']), float(r['re'])
    return 'found' if te <= 2.0 and re_ <= 5.0 else ('near' if te <= 15.0 else 'wrong')


def load(rd: Path, meth: str) -> pd.DataFrame:
    rows = []
    for line in (rd / 'results' / f'{meth}.jsonl').read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        d = dict(uid=r['uid'], set=r['set'], sequence=r['sequence'], lidar_stamp=int(r['lidar_stamp']),
                 status=r['status'], cls=cls_of(r), te=r.get('te'), re=r.get('re'), total_s=r.get('total_s'),
                 backend_s=r.get('backend_s'), examined=int(r.get('t_level2_examined', 0) or 0),
                 accepted=int(r.get('t_level2_answered', 0) or 0),
                 obj_top=int(r.get('t_level2_objcount_top', -1) if r.get('t_level2_objcount_top') is not None else -1),
                 obj_far=int(r.get('t_level2_objcount_far', -1) if r.get('t_level2_objcount_far') is not None else -1))
        z = rd / 'debug' / meth / f"{r['uid']}.npz"
        d['l1_top'] = d['l1_far'] = -1
        d['top_dist_m'] = np.nan
        d['log10_nfa'] = np.nan
        if z.exists():
            f = np.load(z)
            if 'group_count' in f.files and len(f['group_count']):
                d['l1_top'] = int(f['group_count'][0])
                d['l1_far'] = int(f['count_far']) if 'count_far' in f.files else -1
                d['log10_nfa'] = float(f['log10_nfa']) if 'log10_nfa' in f.files else np.nan
                if r.get('gt') is not None:
                    gt = np.asarray(r['gt'], float).reshape(4, 4)[:3, 3]
                    # group_t_cm (int64), not group_t: float16 loses metres at freeway coordinates
                    d['top_dist_m'] = float(np.linalg.norm(np.asarray(f['group_t_cm'][0], float)[:2] / 100 - gt[:2]))
        rows.append(d)
    return pd.DataFrame(rows)


def counts(d: pd.DataFrame) -> dict:
    return {k: int((d['cls'] == k).sum()) for k in ('found', 'near', 'wrong', 'none', 'error')}


def main():
    run, map_split = sys.argv[1], sys.argv[2]
    rd = work_root() / 'runs' / run
    a, b = load(rd, REF), load(rd, OBJ)
    q = splits_mod.load_queries(map_split)[['sequence', 'lidar_stamp', 'near_map_m']]
    m = a.merge(b, on=['uid', 'set', 'sequence', 'lidar_stamp'], suffixes=('_ref', '_obj'), validate='one_to_one')
    m = m.merge(q, on=['sequence', 'lidar_stamp'], how='left', validate='many_to_one')
    m['ratio_l1'] = m['l1_top_obj'] / m['l1_far_obj'].clip(lower=1)
    m['ratio_obj'] = np.where(m['obj_top_obj'] >= 0, m['obj_top_obj'] / m['obj_far_obj'].clip(lower=1), np.nan)
    out = work_root() / 'demos' / 'limits' / 'tables'
    out.mkdir(parents=True, exist_ok=True)
    keep = ['uid', 'set', 'sequence', 'lidar_stamp', 'near_map_m', 'cls_ref', 'cls_obj', 'te_ref', 're_ref', 'te_obj',
            're_obj', 'l1_top_obj', 'l1_far_obj', 'ratio_l1', 'log10_nfa_obj', 'examined_obj', 'accepted_obj',
            'obj_top_obj', 'obj_far_obj', 'ratio_obj', 'top_dist_m_obj', 'l1_top_ref', 'l1_far_ref', 'total_s_ref',
            'total_s_obj', 'backend_s_ref', 'backend_s_obj', 'status_ref', 'status_obj']
    m[keep].to_csv(out / f'{run}-perquery.csv', index=False)
    print(f'## {run} (map {map_split}): {len(a)} / {len(b)} queries; per-query file {out / f"{run}-perquery.csv"}\n')

    print('| Method | queries | found | near | wrong place | none | error |')
    print('|---|---|---|---|---|---|---|')
    for name, d in (('reference ' + REF, a), ('object check ' + OBJ, b)):
        c = counts(d)
        print(f'| {name} | {len(d)} | {c["found"]} | {c["near"]} | {c["wrong"]} | {c["none"]} | {c["error"]} |')
    print('\nPer set (found / near / wrong / none), reference -> object check:')
    for s, g in m.groupby('set', sort=True):
        ca = {k: int((g['cls_ref'] == k).sum()) for k in ('found', 'near', 'wrong', 'none')}
        cb = {k: int((g['cls_obj'] == k).sum()) for k in ('found', 'near', 'wrong', 'none')}
        print(f'  {s}: {len(g)} queries; {ca["found"]}/{ca["near"]}/{ca["wrong"]}/{ca["none"]} -> '
              f'{cb["found"]}/{cb["near"]}/{cb["wrong"]}/{cb["none"]}')

    # the level 1 inside the object check against the reference, query by query
    same_l1 = int(((m['l1_top_ref'] == m['l1_top_obj']) & (m['l1_far_ref'] == m['l1_far_obj'])).sum())
    notacc = m[m['accepted_obj'] == 0]
    same_cls = int((notacc['cls_ref'] == notacc['cls_obj']).sum())
    te_r, te_o = notacc['te_ref'].astype(float), notacc['te_obj'].astype(float)
    both = te_r.notna() & te_o.notna()
    dte = float(np.abs(te_r[both] - te_o[both]).max()) if both.any() else 0.0
    print(f'\nLevel 1 of the object check = reference: same top count and best far count in {same_l1} of {len(m)}; '
          f'queries not accepted by the object check: same class in {same_cls} of {len(notacc)}, largest '
          f'difference of the translation error {dte:.3g} m')

    g = m[(m['cls_obj'] == 'found') & (m['cls_ref'] != 'found')]
    lo = m[(m['cls_obj'] != 'found') & (m['cls_ref'] == 'found')]
    print(f'\nGained {len(g)}, lost {len(lo)} (found by one method only):')
    print('| | set | frame (sequence, lidar stamp) | uid | distance to map drive m | reference | object check | '
          'te m / re deg | level-1 top / far (ratio) | objects top / far (ratio) |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for tag, d in (('gained', g), ('lost', lo)):
        for _, r in d.sort_values(['set', 'lidar_stamp']).iterrows():
            te = f"{float(r['te_obj']):.2f} / {float(r['re_obj']):.2f}" if pd.notna(r['te_obj']) else '-'
            print(f"| {tag} | {r['set']} | {r['sequence']} {r['lidar_stamp']} | {r['uid']} | {r['near_map_m']:.1f} | "
                  f"{r['cls_ref']} | {r['cls_obj']} | {te} | {r['l1_top_obj']} / {r['l1_far_obj']} "
                  f"({r['ratio_l1']:.2f}) | {r['obj_top_obj']} / {r['obj_far_obj']} ({r['ratio_obj']:.2f}) |")

    ex = m[m['examined_obj'] == 1]
    acc = ex[ex['accepted_obj'] == 1]
    print(f'\nExamined (refused by the ratio test only, bound held): {len(ex)}; accepted: {len(acc)}; '
          f'accepted by class: {acc["cls_obj"].value_counts().to_dict()}')
    true_top = ex['top_dist_m_obj'] <= 2.0
    print(f'Examined groups at the true place (ORACLE: top group within 2 m of the truth): {int(true_top.sum())}; '
          f'not at the true place: {int((~true_top).sum())} (of them beyond 15 m: '
          f'{int((ex["top_dist_m_obj"] > 15).sum())}, no group pose: {int(ex["top_dist_m_obj"].isna().sum())})')
    neg = ex[~true_top]
    print('Examined groups NOT at the true place (top group > 2 m from the truth):')
    for _, r in neg.sort_values('ratio_obj', ascending=False).iterrows():
        print(f"   {r['set']} {r['uid']} dist {r['top_dist_m_obj']:.1f} m, level-1 {r['l1_top_obj']} / "
              f"{r['l1_far_obj']} ({r['ratio_l1']:.2f}), objects {r['obj_top_obj']} / {r['obj_far_obj']} "
              f"({r['ratio_obj']:.2f}), accepted {r['accepted_obj']}, class {r['cls_obj']}")
    print('Accepted groups:')
    for _, r in acc.sort_values(['set', 'lidar_stamp']).iterrows():
        print(f"   {r['set']} {r['uid']} class {r['cls_obj']} (reference {r['cls_ref']}), top group "
              f"{r['top_dist_m_obj']:.2f} m from the truth, level-1 {r['l1_top_obj']} / {r['l1_far_obj']} "
              f"({r['ratio_l1']:.2f}), objects {r['obj_top_obj']} / {r['obj_far_obj']} ({r['ratio_obj']:.2f})")
    if len(ex):
        print('Object ratio of the examined groups: at the true place median '
              f'{np.nanmedian(ex.loc[true_top, "ratio_obj"]) if true_top.any() else float("nan"):.2f}; '
              f'not at the true place largest {np.nanmax(neg["ratio_obj"]) if len(neg) else float("nan"):.2f}')

    print('\nANALYSIS FROM THE SAME RUN OUTPUT (no new run): a minimum number of matched objects at the top group')
    for k in MINS:
        rm = acc[acc['obj_top_obj'] < k]
        print(f'  minimum {k}: {len(rm)} of {len(acc)} accepted groups refused ({rm["cls_obj"].value_counts().to_dict()}); '
              f'examined groups not at the true place with fewer objects: {int((neg["obj_top_obj"] < k).sum())} of {len(neg)}')

    print('\nFall-off with the distance to the map drive (nearest map keyframe), found reference / object check '
          '(gained / lost); near and wrong place per method:')
    m['band'] = pd.cut(m['near_map_m'], EDGES, labels=LABELS, right=True, include_lowest=True)
    print('| Distance m | queries | found, reference | found, object check | gained / lost | near ref / obj | wrong ref / obj |')
    print('|---|---|---|---|---|---|---|')
    for band, d in m.groupby('band', observed=True):
        fa, fb = int((d['cls_ref'] == 'found').sum()), int((d['cls_obj'] == 'found').sum())
        ga = int(((d['cls_obj'] == 'found') & (d['cls_ref'] != 'found')).sum())
        la = int(((d['cls_obj'] != 'found') & (d['cls_ref'] == 'found')).sum())
        print(f"| {band} | {len(d)} | {fa} ({100 * fa / len(d):.1f}%) | {fb} ({100 * fb / len(d):.1f}%) | {ga} / {la} | "
              f"{int((d['cls_ref'] == 'near').sum())} / {int((d['cls_obj'] == 'near').sum())} | "
              f"{int((d['cls_ref'] == 'wrong').sum())} / {int((d['cls_obj'] == 'wrong').sum())} |")

    print('\nTime per query (s), median / 95th percentile: total (localize) and back-end')
    for name, d in (('reference', a), ('object check', b)):
        t, be = d['total_s'].astype(float), d['backend_s'].astype(float)
        print(f'  {name}: total {t.median():.4f} / {t.quantile(0.95):.4f}; back-end {be.median():.4f} / '
              f'{be.quantile(0.95):.4f}')
    if len(ex):
        print(f"  object check, examined queries only: back-end median {ex['backend_s_obj'].astype(float).median():.4f}, "
              f"largest {ex['backend_s_obj'].astype(float).max():.4f}")


if __name__ == '__main__':
    main()
