"""Summary tables of task C3 (our method and the Commerge front part on the same keyframes of a session pair) from the
per-query tables tables/cm-mcd-<map>-<query>.csv and the merge results tables/cm-mcd-merge-<map>-<query>.json.

Also an ORACLE number per pair (uses the truth; diagnosis only): the share of query objects with a map object within
0.8 m (the engine's count radius) at the true pose ("found again").

    env -u PYTHONPATH uv run python scripts/commerge/cm_report_c3.py --pairs venman_V-01:venman_V-02 ...
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
import cm_lib as L  # noqa: E402
from mcd_run import KF, MCDW, objects  # noqa: E402


def counts(c: pd.Series) -> str:
    v = c.fillna('none').value_counts()
    return ' / '.join(str(int(v.get(k, 0))) for k in ('found', 'near', 'wrong', 'none'))


def found_again(m: str, q: str, ks) -> tuple[float, float]:
    from mcd_run import ours_map
    lm = np.load(MCDW / 'maps' / ours_map(m, q) / 'landmarks.npz')
    tree = cKDTree(lm['xyz'])
    Q = KF(q)
    off, xyz, _ = objects(q)
    share = []
    for k in ks:
        x = xyz[off[k]:off[k + 1]].astype(np.float64)
        if not len(x):
            continue
        T = Q.T[k]
        d, _ = tree.query(x @ T[:3, :3].T + T[:3, 3])
        share.append(float((d <= 0.8).mean()))
    return float(np.median(share)), float(np.mean(share))


def pair_rows(m: str, q: str) -> dict:
    t = pd.read_csv(L.WORK / 'tables' / f'cm-mcd-{m}-{q}.csv')
    t = t[t.top1.notna()]                                    # the keyframes that both methods ran on
    n = len(t)
    g5, g15 = int(t.gt_5.sum()), int(t.gt_15.sum())
    r5 = int((t.r1_5 * t.gt_5).sum())
    r15 = int((t.r1_15 * t.gt_15).sum())
    att = t[t.reg_ok == 1]
    succ_all = int(((att.te_kiss <= 2) & (att.re_kiss <= 5)).sum())
    true5 = t[(t.r1_5 == 1) & (t.reg_ok == 1)]
    succ_true = int(((true5.te_kiss <= 2) & (true5.re_kiss <= 5)).sum())
    answered = t[t.ours_cls != 'none']
    fa_med, fa_mean = found_again(m, q, t.k.astype(int).values)
    out = dict(pair=f'{m} -> {q}', n=n, gt5=g5, gt15=g15,
               recall5=f'{r5} / {g5} = {r5 / g5:.3f}' if g5 else '-',
               recall15=f'{r15} / {g15} = {r15 / g15:.3f}' if g15 else '-',
               ours=counts(t.ours_cls), front_kiss=counts(t.cls_kiss), front_gicp=counts(t.cls_gicp),
               reg_success=f'{succ_all} / {len(att)} attempts; {succ_true} / {len(true5)} with a true top 1 (5 m)',
               ours_success=f'{int((answered.ours_cls == "found").sum())} / {len(answered)} answers',
               objects=f'{np.median(t.n_objects):.0f} ({np.percentile(t.n_objects, 10):.0f}-'
                       f'{np.percentile(t.n_objects, 90):.0f})',
               points=f'{np.median(t.n_points):.0f}',
               found_again=f'{fa_med:.2f} (mean {fa_mean:.2f})',
               t_front=f'SOLiD {np.median(t.t_desc) * 1e3:.1f}, retrieval {np.median(t.t_ret) * 1e3:.2f}, '
                       f'KISS-Matcher {np.median(t.t_kiss) * 1e3:.0f}, GICP '
                       f'{np.median(t.loc[t.reg_ok == 1, "t_gicp"]) * 1e3:.0f} ms',
               t_ours=f'extraction {np.median(t.ours_extract_s) * 1e3:.0f} ms (CPU), engine '
                      f'{np.median(t.ours_engine_s) * 1e3:.1f} ms (GPU)')
    mj = L.WORK / 'tables' / f'cm-mcd-merge-{m}-{q}.json'
    if mj.exists():
        out['merge'] = json.loads(mj.read_text())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', nargs='+', required=True)
    a = ap.parse_args()
    md = []
    rows = [pair_rows(*p.split(':')) for p in a.pairs]
    md += ['| Pair | keyframes run (with a map keyframe within 5 m / 15 m) | Recall@1, 5 m rule | Recall@1, 15 m rule | '
           'ours: found / near / wrong / no answer | Commerge front part (KISS-Matcher) | with GICP | '
           'registration success (2 m, 5 deg) of the front part | ours: found of answers | objects per keyframe, median '
           '(p10-p90) | found again at the true pose (0.8 m), median per keyframe (ORACLE) |',
           '|' + '---|' * 11]
    for r in rows:
        md.append(f"| {r['pair']} | {r['n']} ({r['gt5']} / {r['gt15']}) | {r['recall5']} | {r['recall15']} | {r['ours']} | "
                  f"{r['front_kiss']} | {r['front_gicp']} | {r['reg_success']} | {r['ours_success']} | {r['objects']} | "
                  f"{r['found_again']} |")
    md += ['', '| Pair | time per query, front part (median) | time per query, ours (median) | points per keyframe |',
           '|---|---|---|---|']
    for r in rows:
        md.append(f"| {r['pair']} | {r['t_front']} | {r['t_ours']} | {r['points']} |")
    md += ['', '| Pair | method | answers used / all | transform error (m, deg) | RMSE of B\'s keyframes after the '
           'merge (m) | bytes exchanged |', '|---|---|---|---|---|---|']
    for r in rows:
        mg = r.get('merge')
        if not mg:
            continue
        ex = mg['exchange']
        for name, key, by in (
                ('ours', 'ours', f"B's query objects {ex['ours_queries_bytes'] / 1e6:.2f} MB (12 B per object), or A's "
                                 f"map {ex['ours_map_bytes'] / 1e6:.2f} MB"),
                ('Commerge front part', 'front', f"descriptors {ex['front_descriptors_bytes'] / 1e6:.2f} MB + scans of "
                                                 f"the {ex['front_accepted']} accepted matches "
                                                 f"{ex['front_scans_bytes'] / 1e6:.1f} MB")):
            e = mg[key]
            err = '-' if e['trans_m'] is None else f"{e['trans_m']:.2f}, {e['rot_deg']:.2f}"
            rm = '-' if e['rmse_m'] is None else f"{e['rmse_m']:.2f}"
            md.append(f"| {r['pair']} | {name} | {e['averaged']} / {e['answers']} | {err} | {rm} | {by} |")
        cf = mg.get('commerge_full')
        if not cf:                                   # accumulated query form: no full stage
            continue
        e = cf['errors']
        err = '-' if e['trans_m'] is None else f"{e['trans_m']:.2f}, {e['rot_deg']:.2f}"
        rm = '-' if e['rmse_m'] is None else f"{e['rmse_m']:.2f}"
        by = (f"descriptors {cf.get('bytes_descriptors', 0) / 1e6:.2f} MB + {cf['scans_a']} + {cf['scans_b']} scans "
              f"{cf.get('bytes_scans', 0) / 1e6:.1f} MB (at 1 m voxels {cf.get('bytes_scans_1m', 0) / 1e6:.1f} MB)")
        reps = cf.get('repeats') or []
        ok = [x for x in reps if x is not None]
        if reps:           # KISS-Matcher + GICP on the same submaps repeated (it is not deterministic here)
            tr = np.array([x['trans_m'] for x in ok]) if ok else np.array([])
            rmr = np.array([x['rmse_m'] for x in ok]) if ok else np.array([])
            err += (f"; {len(reps)} repeats of the registration: {len(ok)} gave a transform, {int((tr <= 2).sum())} "
                    f"within 2 m" + (f", median {np.median(tr):.2f} m ({tr.min():.2f}-{tr.max():.2f})" if len(tr) else ''))
            rm += f" (repeats: median {np.median(rmr):.2f})" if len(rmr) else ''
        md.append(f"| {r['pair']} | Commerge full matching stage (release, HiGHS) | {cf.get('pairs_within_5m', '-')} of "
                  f"{cf.get('pairs', 0)} clique pairs within 5 m | {err} | {rm} | {by} |")
    txt = '\n'.join(md)
    out = L.WORK / 'tables' / ('cm-summary-c3-' + '_'.join(p.replace(':', '-') for p in a.pairs) + '.md')
    out.write_text(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
