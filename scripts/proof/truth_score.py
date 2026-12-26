"""Score every method with stored answers on MulRan DCC02, Riverside02 (across sessions) and Sejong02 against the
stored truth and against the corrected truth of truth_fix.py (M26, docs/proof/truth_corrected.md). Evaluation only:
the answers, thresholds and decisions are the stored ones; only the truth differs.

Limits unchanged: found = within 2 m and 5 deg (full 3-D angle); wrong = more than 15 m; near = every other answer;
refused = no answer. Queries without a corrected truth are scored with the stored truth and counted apart.

  truth_score.py            tables (data/work/demos/proof/truth_corrected.json, .md) and docs/proof/figs/truth_offset.png
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts' / 'paper_tables'), str(ROOT / 'scripts' / 'lidar_benchmarks'),
                str(ROOT / 'scripts' / 'kitti_baselines'), str(ROOT / 'src')]
import data as Dm  # noqa: E402

T9 = Path('/media/leonard/T9/ellipse-recog/truth_fix')
ROWS = ROOT / 'data' / 'work' / 'demos' / 'paper_tables' / 'rows'
FROWS = ROOT / 'data' / 'work' / 'demos' / 'final_f' / 'rows'
OUTJ = ROOT / 'data' / 'work' / 'demos' / 'proof'
FIG = ROOT / 'docs' / 'proof' / 'figs' / 'truth_offset.png'
SEQS = ('DCC02', 'Riverside02', 'Sejong02')
SETOF = {'DCC02': 'mxs', 'Riverside02': 'mxs', 'Sejong02': 'sejong'}
METHODS = [('ours_uf', 'Ours, single scan, two tests'), ('ours_uf3', 'Ours, single scan, with F'),
           ('ours_ufa', 'Ours, accumulation, two tests'), ('ours_ufa3', 'Ours, accumulation, with F'),
           ('bevplace', 'BEVPlace++'), ('egonn', 'EgoNN'), ('imlpr', 'ImLPR'), ('unilgl', 'UniLGL'),
           ('unilgl_j10', 'UniLGL, 10 scans'), ('sc', 'Scan Context'), ('std', 'STD'), ('btc', 'BTC'),
           ('segmap_native', 'SegMap native'), ('segmap_same', 'SegMap, same data'),
           ('segmap_j10', 'SegMap, 10 scans')]
STD_SEJONG_THR = 0.8289       # docs/baselines_extra.md 2 (map in 5 shards), as docs/proof/numbers.md D3


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def cls(te, re):
    te, re = np.asarray(te, float), np.asarray(re, float)
    return np.where((te <= 2) & (re <= 5), 'found', np.where(te > 15, 'wrong', 'near'))


def load(s, m):
    """Own queries of set s with the stored answer (acc) and estimate. F rows: decision acc3 of final_f, estimate of
    the two-test rows (same engine output; te checked equal)."""
    if m in ('ours_uf3', 'ours_ufa3'):
        base = load(s, m[:-1])
        f = pd.read_parquet(FROWS / f'{s}_{m}.parquet')
        f = f[f['own']][['seq', 'frame', 'te', 'acc3']].rename(columns={'te': 'te3'})
        d = base.drop(columns=['acc']).merge(f, on=['seq', 'frame'], how='inner', validate='1:1')
        assert len(d) == len(base), (s, m)
        assert np.allclose(d['te'], d['te3'], equal_nan=True, atol=1e-6), (s, m, 'te differs')
        return d.rename(columns={'acc3': 'acc'}).drop(columns=['te3'])
    if s == 'sejong' and m == 'std':
        import rows as R
        d = R.load('sejong', 'std')
        d = d[d['own']].copy()
        d['acc'] = d['acc'].to_numpy(bool) & (d['sc'].to_numpy(float) > STD_SEJONG_THR)
    else:
        d = pd.read_parquet(ROWS / f'{s}_{m}.parquet')
        d = d[d['own']].copy()
    return d[['seq', 'frame', 'acc', 'te', 're', 'est']].reset_index(drop=True)


def truths():
    T = {}
    for q in SEQS:
        f = T9 / 'truth' / f'{q}.parquet'
        if f.exists():
            T[q] = pd.read_parquet(f)
    return T


def score(D, T):
    out = []
    per_query = {}
    for m, name in METHODS:
        for s in ('mxs', 'sejong'):
            try:
                d = load(s, m)
            except FileNotFoundError:
                continue
            for q in [x for x in SEQS if SETOF[x] == s]:
                x = d[d['seq'] == q]
                a = x[x['acc'].astype(bool)].copy()
                a['c_st'] = cls(a['te'], a['re'])
                rec = dict(method=m, name=name, seq=q, queries=len(x), answers=len(a),
                           st={k: int((a['c_st'] == k).sum()) for k in ('found', 'near', 'wrong')})
                if q not in T:
                    out.append(rec)
                    continue
                t = T[q].set_index('frame')
                ok = t.index[t['status'] == 'ok']
                has = a['frame'].isin(ok).to_numpy()
                te, re = np.full(len(a), np.nan), np.full(len(a), np.nan)
                for k, (fr, e) in enumerate(zip(a['frame'], a['est'])):
                    if has[k]:
                        W = np.asarray(t.at[fr, 'W']).reshape(4, 4)
                        E = np.asarray(json.loads(e) if isinstance(e, str) else e, float).reshape(4, 4)
                        te[k] = np.linalg.norm(E[:3, 3] - W[:3, 3])
                        re[k] = rot_deg(W[:3, :3].T @ E[:3, :3])
                a['c_co'] = np.where(has, cls(te, re), 'none')
                a['te_co'] = te
                y = a[has]
                z = a[~has]
                trans = pd.crosstab(y['c_st'], y['c_co'])
                rec.update(
                    with_truth=int(len(set(x['frame']) & set(ok))), answers_with=int(has.sum()),
                    st_with={k: int((y['c_st'] == k).sum()) for k in ('found', 'near', 'wrong')},
                    co_with={k: int((y['c_co'] == k).sum()) for k in ('found', 'near', 'wrong')},
                    left={k: int((z['c_st'] == k).sum()) for k in ('found', 'near', 'wrong')},
                    trans={f'{i}->{j}': int(trans.at[i, j]) for i in trans.index for j in trans.columns},
                    med_te_found_st=float(np.median(a.loc[a['c_st'] == 'found', 'te'])) if (a['c_st'] == 'found').any() else None,
                    med_te_found_co=float(np.median(y.loc[y['c_co'] == 'found', 'te_co'])) if (y['c_co'] == 'found').any() else None)
                rec['co'] = {k: rec['co_with'][k] + rec['left'][k] for k in ('found', 'near', 'wrong')}
                out.append(rec)
                per_query[(m, q)] = a[['frame', 'c_st', 'c_co']]
    return out, per_query


def validate(D, T):
    res = {}
    old = pd.read_parquet(ROOT / 'data' / 'work' / 'demos' / 'paper_tables' / 'truth_check' / 'all.parquet')
    smp = pd.read_parquet(ROOT / 'data' / 'work' / 'demos' / 'paper_tables' / 'truth_check' / 'samples.parquet')
    for q, t in T.items():
        r = dict(queries=len(t), status=t['status'].value_counts().to_dict())
        ok = t[t['status'] == 'ok'].sort_values('frame')
        off = ok[['off_x', 'off_y']].to_numpy()
        L = np.hypot(off[:, 0], off[:, 1])
        r.update(off_med=float(np.median(L)), off_p90=float(np.percentile(L, 90)), off_max=float(L.max()),
                 share_off_gt2=float((L > 2).mean()), off_z_med=float(np.median(ok['off_z'])),
                 off_yaw_absmed=float(np.median(np.abs(ok['off_yaw']))), off_rot_p90=float(np.percentile(ok['off_rot'], 90)),
                 fit_med=float(np.median(ok['fit'])), fit_truth_med=float(np.median(ok['fit_truth'])),
                 a_move_med=float(np.median(ok['a_move'])), keys_med=float(np.median(ok['n_keys'])),
                 grid_ratio_med=float(np.median(ok['grid_second'] / ok['grid_score'])))
        # smoothness: neighbouring queries (consecutive in the query list) within 5 m of path (stored truth)
        P = D.poses(q)
        fr = ok['frame'].to_numpy(int)
        if len(fr) > 1:
            gap = np.linalg.norm(P[fr[1:], :3, 3] - P[fr[:-1], :3, 3], axis=1)
            dof = np.linalg.norm(off[1:] - off[:-1], axis=1)
            sel = gap <= 5.0
            r.update(smooth_n=int(sel.sum()), smooth_med=float(np.median(dof[sel])),
                     smooth_p90=float(np.percentile(dof[sel], 90)), smooth_p99=float(np.percentile(dof[sel], 99)),
                     smooth_gt1=int((dof[sel] > 1.0).sum()))
        # existing check (docs/mulran_truth_check.md): counted registrations of section 4 and of the sample
        for tag, o in (('all', old), ('sample', smp)):
            o = o[(o['seq'] == q) & o['same']]
            mm = ok.merge(o[['frame', 'W']], on='frame', suffixes=('', '_old'))
            if len(mm):
                dt = [np.linalg.norm(np.asarray(a).reshape(4, 4)[:3, 3] - np.asarray(b).reshape(4, 4)[:3, 3])
                      for a, b in zip(mm['W'], mm['W_old'])]
                dr = [rot_deg(np.asarray(a).reshape(4, 4)[:3, :3].T @ np.asarray(b).reshape(4, 4)[:3, :3])
                      for a, b in zip(mm['W'], mm['W_old'])]
                r[f'old_{tag}'] = dict(n_old=int(len(o)), n=int(len(mm)), dt_med=float(np.median(dt)),
                                       dt_p90=float(np.percentile(dt, 90)), dt_max=float(np.max(dt)),
                                       dr_med=float(np.median(dr)), n_gt05=int((np.asarray(dt) > 0.5).sum()),
                                       n_gt2=int((np.asarray(dt) > 2).sum()))
                o_not = o[~o['frame'].isin(ok['frame'])]
                r[f'old_{tag}']['old_without_new'] = int(len(o_not))
        res[q] = r
    return res


def plot(D, T):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    for q, t in T.items():
        ok = t[t['status'] == 'ok'].sort_values('frame')
        P = D.poses(q)
        fr = ok['frame'].to_numpy(int)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[fr, :3, 3], axis=0), axis=1))]) / 1000
        ax.plot(s, np.hypot(ok['off_x'], ok['off_y']), '.', ms=1.5, label=q)
    ax.axhline(2.0, color='k', lw=0.8, ls='--', label='2 m limit')
    ax.set_xlabel('path of the query session (km)')
    ax.set_ylabel('corrected minus stored truth, horizontal (m)')
    ax.set_title('Offset of the corrected truth from the stored truth')
    ax.legend(markerscale=6)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG, dpi=130)


def fmt(c):
    return f"{c['found']:,} / {c['near']:,} / {c['wrong']:,}"


def tables(out, val):
    L = []
    L.append('## Corrected truth per sequence\n')
    L.append('| Sequence | Queries | With corrected truth | Starts disagree | Low fitness | No map keyframe within 15 m of the registration | No map keyframe within 30 m of the stored truth | Other |')
    L.append('|---|---|---|---|---|---|---|---|')
    for q, r in val.items():
        st = r['status']
        oth = r['queries'] - sum(st.get(k, 0) for k in ('ok', 'starts disagree', 'low fitness', 'no map keyframe within 15 m', 'no map keyframe within 30 m'))
        L.append(f"| {q} | {r['queries']:,} | {st.get('ok', 0):,} ({100 * st.get('ok', 0) / r['queries']:.1f}%) | "
                 f"{st.get('starts disagree', 0):,} | {st.get('low fitness', 0):,} | {st.get('no map keyframe within 15 m', 0):,} | {st.get('no map keyframe within 30 m', 0):,} | {oth:,} |")
    L.append('\n| Sequence | Offset corrected - stored, horizontal, median / 90% / max (m) | Share above 2 m | Offset z median (m) | Heading offset, median of abs (deg) | Rotation offset 90% (deg) | Fitness at stored / corrected truth (median) | Start (a) moved (median m) | Map keyframes used (median) |')
    L.append('|---|---|---|---|---|---|---|---|---|')
    for q, r in val.items():
        L.append(f"| {q} | {r['off_med']:.2f} / {r['off_p90']:.2f} / {r['off_max']:.2f} | {100 * r['share_off_gt2']:.1f}% | "
                 f"{r['off_z_med']:.2f} | {r['off_yaw_absmed']:.2f} | {r['off_rot_p90']:.2f} | {r['fit_truth_med']:.2f} / {r['fit_med']:.2f} | "
                 f"{r['a_move_med']:.2f} | {r['keys_med']:.0f} |")
    L.append('\n| Sequence | Neighbour pairs (within 5 m of path) | Change of the offset between neighbours, median / 90% / 99% (m) | Pairs above 1 m |')
    L.append('|---|---|---|---|')
    for q, r in val.items():
        if 'smooth_n' in r:
            L.append(f"| {q} | {r['smooth_n']:,} | {r['smooth_med']:.3f} / {r['smooth_p90']:.3f} / {r['smooth_p99']:.3f} | {r['smooth_gt1']:,} |")
    L.append('\n| Sequence | Existing check | Counted there | Also with corrected truth here | Position difference, median / 90% / max (m) | Rotation difference, median (deg) | Above 0.5 m | Above 2 m | Counted there, no corrected truth here |')
    L.append('|---|---|---|---|---|---|---|---|---|')
    for q, r in val.items():
        for tag, nm in (('sample', 'sample (section 2)'), ('all', 'every near answer (section 4)')):
            o = r.get(f'old_{tag}')
            if o:
                L.append(f"| {q} | {nm} | {o['n_old']:,} | {o['n']:,} | {o['dt_med']:.2f} / {o['dt_p90']:.2f} / {o['dt_max']:.2f} | "
                         f"{o['dr_med']:.2f} | {o['n_gt05']:,} | {o['n_gt2']:,} | {o['old_without_new']:,} |")
    L.append('\n## Every method against both truths\n')
    L.append('Found / near / wrong among the answers. Stored = stored truth, every query. Corrected = corrected truth on '
             'the queries that have one, plus the stored truth on the queries left out. The columns in the middle split '
             'this: the queries with a corrected truth under both truths, and the left-out queries.\n')
    L.append('| Method | Sequence | Answers | Stored truth | Corrected truth | With corrected truth: stored -> corrected | Left out (stored truth) | Near -> found | Found -> near | New wrong |')
    L.append('|---|---|---|---|---|---|---|---|---|---|')
    for r in out:
        if 'co' not in r:
            L.append(f"| {r['name']} | {r['seq']} | {r['answers']:,} | {fmt(r['st'])} | not done | | | | | |")
            continue
        tr = r['trans']
        nf = tr.get('near->found', 0)
        fn = tr.get('found->near', 0) + tr.get('found->wrong', 0)
        nw = tr.get('near->wrong', 0) + tr.get('found->wrong', 0)
        L.append(f"| {r['name']} | {r['seq']} | {r['answers']:,} | {fmt(r['st'])} | {fmt(r['co'])} | "
                 f"{fmt(r['st_with'])} -> {fmt(r['co_with'])} | {fmt(r['left'])} | {nf:,} | {fn:,} | {nw:,} |")
    return '\n'.join(L)


def ranking(out):
    L = ['\n## Ranking by found answers (corrected column against stored column)\n']
    L.append('| Set | Rank | Stored truth: method (found) | Corrected truth: method (found) |')
    L.append('|---|---|---|---|')
    res = {}
    for setname, qs in (('DCC02', ['DCC02']), ('Riverside02', ['Riverside02']), ('MulRan across sessions (DCC02 + Riverside02)', ['DCC02', 'Riverside02']), ('Sejong02', ['Sejong02'])):
        agg = {}
        for r in out:
            if r['seq'] in qs and 'co' in r:
                a = agg.setdefault(r['name'], [0, 0])
                a[0] += r['st']['found']
                a[1] += r['co']['found']
        if not agg:
            continue
        st = sorted(agg, key=lambda k: -agg[k][0])
        co = sorted(agg, key=lambda k: -agg[k][1])
        res[setname] = dict(stored=st, corrected=co, agg=agg)
        for i in range(len(st)):
            L.append(f"| {setname} | {i + 1} | {st[i]} ({agg[st[i]][0]:,}) | {co[i]} ({agg[co[i]][1]:,}) |")
    return '\n'.join(L), res


def main():
    D = Dm.dataset('mulran')
    T = truths()
    val = validate(D, T)
    out, _ = score(D, T)
    md = tables(out, val)
    rk, res = ranking(out)
    md += '\n' + rk
    OUTJ.mkdir(parents=True, exist_ok=True)
    (OUTJ / 'truth_corrected.json').write_text(json.dumps(dict(validation=val, scores=out, ranking=res), indent=1, default=str))
    (OUTJ / 'truth_corrected.md').write_text(md)
    if T:
        plot(D, T)
    print(md)


if __name__ == '__main__':
    main()
