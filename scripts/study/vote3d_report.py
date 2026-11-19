"""Tables of the upright-free voting (docs/scale_vote3d.md) from the result and debug files of runs.

Definitions (user's decision of 2026-11-18): found = answered within 2 m and 5 deg of the truth in every set; near =
other answers within 15 m; wrong place = answers beyond 15 m; E answered = answers on the not-in-map set E (Glen
Shields) or FE / FN (freeway), at any place.

Per run:method: n, found, near, wrong place, E answered (and of them found), engine time (``backend_s``; median / p95 /
max), working memory (GPU peak - resident), candidates. Margins (medians over the queries of a fixed set: those that
the reference method finds, ``--ref``): count and votes of the top group, count and votes of the best rival (best group
more than 5 m away, the rule of the decision), their ratio, log10 of the bound (NFA) of the decision; for the
not-in-map queries the largest top count, the largest ratio and the smallest bound (closest to an answer).

``--pairs X:Y``: the rotation test, query by query (same status, pose differences of queries answered by both, found
counts); with ``--tilt`` the found share of the rotated run by the tilt of the turned query (truth read here only):
the elevation of the query's x axis in the map after the turn, |asin(R'_20)| with R' = R_true Q^T (the yaw of today's
bins is singular at 90 deg).

    env -u PYTHONPATH uv run python scripts/study/vote3d_report.py scale-v-gs-val-A --ref scale-v-gs-val-A:ours_gpu_quad_comb \
        --pairs v3_xyyaw:v3_xyyaw_rot --out gs_val_A.csv
Output: data/work/demos/scale/vote3d/<out> (and printed)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts' / 'boreas'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.eval.runner import load_results  # noqa: E402

OUT = work_root() / 'demos' / 'scale' / 'vote3d'
NOT_IN_MAP = ('E', 'FE', 'FN')


def results(spec: str) -> pd.DataFrame:
    run, _, meth = spec.partition(':')
    df = load_results(work_root() / 'runs' / run).assign(run=run)
    if meth:
        df = df[df['method'] == meth]
    return df.drop_duplicates(['method', 'uid'], keep='last')


def label(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    ok = d['status'].isin(['ok', 'late'])          # 'late' only from a kernel compile of the first query (same answer)
    te, re = d['te'].astype(float), d['re'].astype(float)
    d['answered'] = ok
    d['found'] = ok & (te <= 2) & (re <= 5)
    d['near'] = ok & ~d['found'] & (te <= 15)
    d['wrong'] = ok & ~d['found'] & ~d['near']
    d['nim'] = d['set'].isin(NOT_IN_MAP)
    return d


def margins(run: str, method: str, uids) -> pd.DataFrame:
    rows = []
    base = work_root() / 'runs' / run / 'debug' / method
    for u in uids:
        p = base / f'{u}.npz'
        if not p.exists():
            continue
        z = np.load(p)
        r = dict(uid=u)
        txt = str(z['text'])
        r['candidates'] = next((int(w.split('=')[1]) for w in txt.split() if w.startswith('candidates=')), np.nan)
        if 'group_count' in z.files and len(z['group_count']):
            c, v = z['group_count'].astype(float), z['group_votes'].astype(float)
            tcm = z['group_t_cm'].astype(float) / 100
            top = int(np.lexsort((-v, -c))[0])
            far = np.linalg.norm(tcm[:, :2] - tcm[top, :2], axis=1) > 5.0
            r.update(count=c[top], votes=v[top])
            if far.any():
                k = int(np.flatnonzero(far)[np.lexsort((-v[far], -c[far]))[0]])
                r.update(rival_count=c[k], rival_votes=v[k])
            else:
                r.update(rival_count=0.0, rival_votes=0.0)
            r['ratio'] = r['count'] / max(r['rival_count'], 1.0)
        if 'log10_nfa' in z.files:
            r['log10_nfa'] = float(z['log10_nfa'])
        rows.append(r)
    return pd.DataFrame(rows)


def summary(d: pd.DataFrame, ref_uids=None) -> list[dict]:
    out = []
    for (run, meth), g in d.groupby(['run', 'method']):
        g = label(g)
        inm, nim = g[~g['nim']], g[g['nim']]
        work = g['t_gpu_peak_mb'].astype(float) - g['t_gpu_resident_mb'].astype(float)
        ms = 1e3 * g['backend_s'].astype(float)
        r = dict(run=run, method=meth, n=len(g), n_in_map=len(inm), found=int(inm['found'].sum()),
                 near=int(inm['near'].sum()), wrong=int(inm['wrong'].sum()), nim_n=len(nim),
                 nim_answered=int(nim['answered'].sum()), nim_found=int(nim['found'].sum()),
                 nim_wrong=int(nim['wrong'].sum()), late=int(g['status'].eq('late').sum()),
                 ms_med=ms.median(), ms_p95=ms.quantile(0.95), ms_max=ms.max(), work_mb_med=work.median(),
                 work_mb_max=work.max())
        for s, gs in g.groupby('set'):
            r[f'found_{s}'] = int(gs['found'].sum())
            r[f'near_{s}'] = int(gs['near'].sum())
            r[f'wrong_{s}'] = int(gs['wrong'].sum())
        m = margins(run, meth, g['uid'])
        if len(m):
            r['cand_med'] = float(m['candidates'].median())
            sel = m[m['uid'].isin(ref_uids)] if ref_uids is not None else m[m['uid'].isin(inm.loc[inm['found'], 'uid'])]
            for k in ('count', 'votes', 'rival_count', 'rival_votes', 'ratio', 'log10_nfa'):
                if k in sel:
                    r[f'm_{k}'] = float(sel[k].median())
            mn = m[m['uid'].isin(nim['uid'])]
            if len(mn) and 'count' in mn:
                r.update(nim_count_max=float(mn['count'].max()), nim_ratio_max=float(mn['ratio'].max()),
                         nim_log10_nfa_min=float(mn['log10_nfa'].min()) if 'log10_nfa' in mn else np.nan)
        out.append(r)
    return out


def rotation_test(d: pd.DataFrame, a: str, b: str, tilt: bool) -> dict:
    A, B = (label(d[d['method'] == m]).set_index('uid') for m in (a, b))
    common = A.index.intersection(B.index)
    A, B = A.loc[common], B.loc[common]
    same = (A['answered'] == B['answered'])
    both = A['answered'] & B['answered']
    ea = np.stack(A.loc[both, 'est'].map(lambda v: np.asarray(v, float).reshape(4, 4)).to_list()) if both.any() else None
    eb = np.stack(B.loc[both, 'est'].map(lambda v: np.asarray(v, float).reshape(4, 4)).to_list()) if both.any() else None
    r = dict(pair=f'{a}:{b}', queries=len(common), same_status=int(same.sum()),
             found_a=int((A['found'] & ~A['nim']).sum()), found_b=int((B['found'] & ~B['nim']).sum()),
             near_b=int((B['near'] & ~B['nim']).sum()), wrong_b=int((B['wrong'] & ~B['nim']).sum()),
             nim_answered_b=int((B['answered'] & B['nim']).sum()),
             found_lost=int((A['found'] & ~B['found']).sum()), found_gained=int((~A['found'] & B['found']).sum()))
    if ea is not None:
        dt = np.linalg.norm(ea[:, :3, 3] - eb[:, :3, 3], axis=1)
        cosang = np.clip((np.einsum('nij,nij->n', ea[:, :3, :3], eb[:, :3, :3]) - 1) / 2, -1, 1)
        r.update(both=int(both.sum()), max_t_diff_m=float(dt.max()), n_t_diff_over_1e6=int((dt > 1e-6).sum()),
                 max_R_diff_deg=float(np.degrees(np.arccos(cosang)).max()))
    if tilt:
        from ellipse_recog.gpu.vote3d import query_rotation
        el = []
        for u in common:
            Q = query_rotation(1, u)
            Rt = np.asarray(B.at[u, 'gt'], float).reshape(4, 4)[:3, :3]
            Rp = Rt @ Q.T
            el.append(np.degrees(np.arcsin(min(1.0, abs(Rp[2, 0])))))
        el = pd.Series(el, index=common)
        bins = [0, 30, 60, 75, 85, 90.01]
        cat = pd.cut(el, bins, right=False)
        inm = ~A['nim']
        for c in cat.cat.categories:
            sel = (cat == c) & inm
            r[f'tilt_{int(c.left)}_{int(round(c.right))}'] = (f"{int(B.loc[sel, 'found'].sum())}/{int(A.loc[sel, 'found'].sum())}"
                                                              f"/{int(sel.sum())}")
    return r


def bands(specs: list[str], out: str) -> None:
    """Fall-off of the found share with the distance to the map drive (every freeway query, the bands of
    scripts/study/scale_bands.py), one row per run:method; found / near / wrong place per band."""
    sys.path.insert(0, str(ROOT / 'scripts' / 'study'))
    from scale_bands import EDGES_ALL, LABELS_ALL
    from ellipse_recog.boreas import splits as splits_mod
    q = splits_mod.load_queries('freeway')[['sequence', 'lidar_stamp', 'near_map_m']]
    rows = []
    for spec in specs:
        d = label(results(spec)).merge(q, on=['sequence', 'lidar_stamp'], validate='one_to_one')
        d['band'] = pd.cut(d['near_map_m'], EDGES_ALL, labels=LABELS_ALL, right=True, include_lowest=True)
        g = d.groupby('band', observed=False).agg(n=('found', 'size'), found=('found', 'sum'), near=('near', 'sum'),
                                                  wrong=('wrong', 'sum'))
        g['variant'] = spec
        rows.append(g.reset_index())
    t = pd.concat(rows, ignore_index=True)
    t['found_pct'] = (100 * t['found'] / t['n'].where(t['n'] > 0)).round(1)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / out, index=False)
    with pd.option_context('display.width', 300):
        print(t.pivot(index='variant', columns='band', values='n').iloc[:1].to_string())
        print(t.pivot(index='variant', columns='band', values='found_pct').loc[specs].to_string())
        print('wrong place, all bands:', t.groupby('variant')['wrong'].sum().to_dict(),
              'near:', t.groupby('variant')['near'].sum().to_dict())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='*', help='run id or run:method')
    ap.add_argument('--bands', nargs='*', default=[], help='freeway fall-off with distance for these run:method')
    ap.add_argument('--ref', default='', help='run:method whose found in-map queries fix the margin set')
    ap.add_argument('--pairs', nargs='*', default=[], help='rotation test pairs method:method_rot')
    ap.add_argument('--tilt', action='store_true')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    if a.bands:
        bands(a.bands, a.out or 'bands.csv')
        return
    d = pd.concat([results(r) for r in a.runs], ignore_index=True)
    ref = None
    if a.ref:
        rd = label(results(a.ref))
        ref = set(rd.loc[rd['found'] & ~rd['nim'], 'uid'])
    t = pd.DataFrame(summary(d, ref))
    pd.set_option('display.width', 400)
    pd.set_option('display.max_columns', 60)
    cols = [c for c in ('method', 'n_in_map', 'found', 'near', 'wrong', 'nim_n', 'nim_answered', 'nim_wrong', 'late',
                        'm_count', 'm_votes', 'm_rival_count', 'm_rival_votes', 'm_ratio', 'm_log10_nfa',
                        'nim_count_max', 'nim_ratio_max', 'nim_log10_nfa_min', 'cand_med', 'ms_med', 'ms_p95',
                        'ms_max', 'work_mb_max') if c in t]
    print(t[cols].to_string(index=False, float_format=lambda v: f'{v:.2f}'))
    pt = None
    if a.pairs:
        pt = pd.DataFrame([rotation_test(d, *p.split(':'), a.tilt) for p in a.pairs])
        print(pt.to_string(index=False))
    if a.out:
        OUT.mkdir(parents=True, exist_ok=True)
        t.to_csv(OUT / a.out, index=False)
        if pt is not None:
            pt.to_csv(OUT / a.out.replace('.csv', '_rot.csv'), index=False)


if __name__ == '__main__':
    main()
