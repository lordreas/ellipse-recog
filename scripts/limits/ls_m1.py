"""M1 of the agent "lseq" (docs/lidar_seq.md): agreement of two scans with the ORACLE motion (upper bound).

Stored run `lv-ho-fw` (freeway, 16,647 queries); no engine run. Per query: the first group of the vote is its first
hypothesis (planar pose). Decision per query and present rule (reference `ours_gpu_tri_comb` = "ref", object check
`ours_gpu_tri_comb_lv2o3` = "obj"): the present answer if the present rule accepts; otherwise the first hypothesis if
the first hypothesis of the partner scan agrees (limits/scanpair.py).

Declared before the run (docs/lidar_seq.md section 3):
- partner: a query scan of the same drive at a straight-line distance of at least D (D = 200 m declared: two scans
  that far apart share no landmarks, M0; 5, 20, 50, 100, 150, 300 m for comparison), at most D + 100 m;
  causal = the latest earlier such scan; delayed = the earlier or the later one, whichever is nearer in time;
- motion: ORACLE (truth poses, planar) with odometry-like errors: 1% of the distance per axis and 1 deg per 100 m
  (1 sigma; the noise of a pair is drawn from a seed of the two uids, the same in every setting);
- agreement: within tol + 2% of the distance and 5 deg; tol = 2 m declared, 1 m and 4 m reported;
- classes (ORACLE, evaluation only): found within 2 m and 5 deg, near within 15 m, wrong place beyond 15 m; for a new
  answer the angle is the yaw error (the tilt of a group is not stored; M0: same class as the full error in all
  accepted queries).

Per-query files: data/work/demos/limits/tables/ls-fw-<method>-<causal|delayed>-D<D>.csv.

    env -u PYTHONPATH uv run python scripts/limits/ls_m1.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ls_lib as L  # noqa: E402
from ellipse_recog.limits import scanpair as SP  # noqa: E402

GAPS = [5, 20, 50, 100, 150, 200, 300]
D_DECL, TOL_DECL = 200, 2.0
TOLS = [1.0, 2.0, 4.0]
TOL_REL, TOL_DEG = 0.02, 5.0
MAX_EXTRA = 100.0
NOISE_REL, NOISE_DEG_PER_M = 0.01, 0.01
DIRS = {'causal': 'past', 'delayed': 'both'}


def pair_seed(uq: str, up: str) -> list[int]:
    return [0, int(uq, 16) % 2 ** 32, int(up, 16) % 2 ** 32]


def first_hyp(d) -> np.ndarray:
    return np.c_[d['g_t'][:, 0, :2], d['g_yaw'][:, 0]]


def truth_pose(d) -> np.ndarray:
    """ORACLE: planar truth pose (x, y, yaw) per query."""
    return np.c_[d['gt_T'][:, :2, 3], L.yaw_of(d['gt_T'])]


def all_partners(d, D, direction):
    """Partner index per query (-1: none); chosen on the truth positions (ORACLE motion source)."""
    q = d['q']
    tp = truth_pose(d)
    out = np.full(len(q), -1, np.int64)
    for _, g in q.groupby('sequence'):
        idx = g.index.to_numpy()
        p = SP.partners(g['lidar_stamp'].to_numpy(), tp[idx, :2], float(D), MAX_EXTRA, direction)
        out[idx[p >= 0]] = idx[p[p >= 0]]
    return out


def evaluate(d, D, direction, te0, ye0, cls0):
    """Per-query frame for one partner rule: agreement per tolerance (noisy ORACLE motion) and the noise-free one."""
    q = d['q']
    hyp = first_hyp(d)
    tp = truth_pose(d)
    part = all_partners(d, D, direction)
    n = len(q)
    agree = {t: np.zeros(n, bool) for t in TOLS}
    agree_exact = np.zeros(n, bool)
    gap_m = np.full(n, np.nan)
    gap_s = np.full(n, np.nan)
    uids = q['uid'].to_numpy()
    stamps = q['lidar_stamp'].to_numpy()
    for i in np.flatnonzero(part >= 0):
        j = part[i]
        phi, dd = SP.motion(tp[j], tp[i])                 # ORACLE: motion of query i in the frame of partner j
        gap_m[i] = float(np.hypot(*dd))
        gap_s[i] = (stamps[i] - stamps[j]) / 1e6          # > 0: partner earlier; < 0: the answer waits
        agree_exact[i] = SP.agree(hyp[j], hyp[i], phi, dd, TOL_DECL, TOL_REL, TOL_DEG)
        phn, dn = SP.corrupt(phi, dd, NOISE_REL, NOISE_DEG_PER_M, np.random.default_rng(pair_seed(uids[i], uids[j])))
        for t in TOLS:
            agree[t][i] = SP.agree(hyp[j], hyp[i], phn, dn, t, TOL_REL, TOL_DEG)
    return part, gap_m, gap_s, agree, agree_exact


def main():
    d = L.load('fw')
    q = d['q']
    te, ye = L.group_errors(d)
    te0, ye0 = te[:, 0], ye[:, 0]
    cls0 = L.classify(te0, ye0)
    tabdir = L.tables_dir()
    summary = []
    for D in GAPS:
        for dname, direction in DIRS.items():
            part, gap_m, gap_s, agree, agree_exact = evaluate(d, D, direction, te0, ye0, cls0)
            cls_p = np.where(part >= 0, cls0[np.maximum(part, 0)], 'none')
            for k in L.METHODS:
                before = q[f'cls_{k}'].to_numpy()
                acc_before = before != 'none'
                te_out = np.where(acc_before, q[f'te_{k}'].to_numpy(np.float64), te0)
                re_out = np.where(acc_before, q[f're_{k}'].to_numpy(np.float64), ye0)
                f = pd.DataFrame(dict(uid=q['uid'], set=q['set'], sequence=q['sequence'], lidar_stamp=q['lidar_stamp'],
                                      near_map_m=q['near_map_m'],
                                      partner_uid=np.where(part >= 0, q['uid'].to_numpy()[np.maximum(part, 0)], ''),
                                      gap_m=np.round(gap_m, 2), gap_s=np.round(gap_s, 3), cls_first=cls0,
                                      cls_partner_first=cls_p, te=np.round(te_out, 3), re=np.round(re_out, 3),
                                      class_before=before))
                for t in TOLS:
                    acc_new = (~acc_before) & agree[t]
                    f[f'agree_t{t:g}'] = agree[t]
                    f[f'accepted_t{t:g}'] = acc_new
                    f[f'class_after_t{t:g}'] = np.where(acc_new, cls0, before)
                    for s in sorted(q['set'].unique()) + ['all']:
                        sel = (q['set'] == s).to_numpy() if s != 'all' else np.ones(len(q), bool)
                        after = f[f'class_after_t{t:g}'].to_numpy()
                        ag = sel & agree[t] & (part >= 0)
                        summary.append(dict(
                            D=D, direction=dname, method=k, tol=t, set=s, queries=int(sel.sum()),
                            answerable=int((sel & (part >= 0)).sum()),
                            refused_answerable=int((sel & (part >= 0) & ~acc_before).sum()),
                            found_before=int((sel & (before == 'found')).sum()),
                            near_before=int((sel & (before == 'near')).sum()),
                            wrong_before=int((sel & (before == 'wrong')).sum()),
                            found=int((sel & (after == 'found')).sum()), near=int((sel & (after == 'near')).sum()),
                            wrong=int((sel & (after == 'wrong')).sum()), none=int((sel & (after == 'none')).sum()),
                            new_found=int((sel & acc_new & (cls0 == 'found')).sum()),
                            new_near=int((sel & acc_new & (cls0 == 'near')).sum()),
                            new_wrong=int((sel & acc_new & (cls0 == 'wrong')).sum()),
                            lost=int((sel & (before == 'found') & (after != 'found')).sum()),
                            pairs_agree=int(ag.sum()),
                            false_agree=int((ag & (cls0 == 'wrong')).sum()),
                            false_agree_refused=int((ag & (cls0 == 'wrong') & ~acc_before).sum()),
                            true_agree=int((ag & (cls0 == 'found') & (cls_p == 'found')).sum()),
                            both_true=int((sel & (part >= 0) & (cls0 == 'found') & (cls_p == 'found')).sum()),
                            false_agree_exact=int((sel & agree_exact & (part >= 0) & (cls0 == 'wrong')).sum()),
                            new_found_exact=int((sel & agree_exact & ~acc_before & (cls0 == 'found')).sum()),
                            new_wrong_exact=int((sel & agree_exact & ~acc_before & (cls0 == 'wrong')).sum()),
                            delay_med_s=float(np.median(-gap_s[sel & acc_new & (gap_s < 0)]))
                            if (sel & acc_new & (gap_s < 0)).any() else 0.0,
                            gap_med_m=float(np.nanmedian(gap_m[sel & (part >= 0)])) if (sel & (part >= 0)).any()
                            else float('nan')))
                f['agree_exact_t2'] = agree_exact
                f.to_csv(tabdir / f'ls-fw-{k}-{dname}-D{D}.csv', index=False)
            print(f'D {D} {dname}: partners {int((part >= 0).sum())}', flush=True)
    s = pd.DataFrame(summary)
    s.to_csv(L.out_dir() / 'ls-m1-summary.csv', index=False)
    print_tables(s)


def print_tables(s: pd.DataFrame):
    print('\n## M1, freeway: ORACLE motion (noisy: 1% per axis, 1 deg / 100 m), declared D = 200 m, tol 2 m + 2%, 5 deg\n')
    for k in L.METHODS:
        for dname in DIRS:
            g = s[(s.D == D_DECL) & (s.tol == TOL_DECL) & (s.method == k) & (s.direction == dname)]
            print(f'\n### {k}, {dname}\n')
            print('| Set | queries | answerable | refused, answerable | found / near / wrong before | found / near / wrong '
                  'after | new found / near / wrong | lost | median delay s |')
            print('|---|---|---|---|---|---|---|---|---|')
            for _, r in g.iterrows():
                print(f"| {r.set} | {r.queries} | {r.answerable} | {r.refused_answerable} | {r.found_before} / "
                      f"{r.near_before} / {r.wrong_before} | {r.found} / {r.near} / {r.wrong} | {r.new_found} / "
                      f"{r.new_near} / {r.new_wrong} | {r.lost} | {r.delay_med_s:.1f} |")
    print('\n## False agreements per gap (all sets; pairs whose query hypothesis is a wrong place, > 15 m; of them '
          'refused by the present rule = new wrong answers)\n')
    print('| D m | direction | pairs (answerable) | median gap m | agree, tol 1 / 2 / 4 m | false agreements, tol 1 / 2 / '
          '4 m | new wrong ref, 1 / 2 / 4 m | new wrong obj, 1 / 2 / 4 m | new found obj, 1 / 2 / 4 m | noise-free, '
          'tol 2 m: false / new found obj / new wrong obj |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    a = s[s.set == 'all']
    for D in GAPS:
        for dname in DIRS:
            g = a[(a.D == D) & (a.direction == dname)]
            go, gr = g[g.method == 'obj'].set_index('tol'), g[g.method == 'ref'].set_index('tol')
            t2 = go.loc[TOL_DECL]
            print(f"| {D} | {dname} | {t2.answerable} | {t2.gap_med_m:.0f} | "
                  f"{' / '.join(str(go.loc[t].pairs_agree) for t in TOLS)} | "
                  f"{' / '.join(str(go.loc[t].false_agree) for t in TOLS)} | "
                  f"{' / '.join(str(gr.loc[t].new_wrong) for t in TOLS)} | "
                  f"{' / '.join(str(go.loc[t].new_wrong) for t in TOLS)} | "
                  f"{' / '.join(str(go.loc[t].new_found) for t in TOLS)} | "
                  f"{t2.false_agree_exact} / {t2.new_found_exact} / {t2.new_wrong_exact} |")


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--tables':
        print_tables(pd.read_csv(L.out_dir() / 'ls-m1-summary.csv'))
    else:
        main()
