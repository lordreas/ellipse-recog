"""Scoring of the stored rows with the registered truth of truth_kitti_rt.py (docs/proof/truth_kitti_rt.md). Runs after
the registration; it is the only part that reads answers. Rule (as MulRan, NCLT, Road Trip summer loops): the
registered pose where the quality test passed (status ok), the stored truth otherwise. Labels, bounds for answers
without a stored pose, counts: scripts/proof/final_rescored.py (apply_truth, labels_both, count; imported unchanged).
Rows and decisions: scripts/proof/final_calibrated.py (ours single scan: acc_new = S >= 3, G >= 3, Fc >= 3; with
earlier scans: repair A rows; baselines: every stored row at its fixed threshold; Road Trip baselines: row A).

Phase 'sample': counts over the sampled queries only (stored and corrected truth on the same queries).
Phase 'full': counts over every own query of the set.
Output: OUTR/score_<phase>.json and the row files OUTR/rows_<phase>/<set>__<row>.parquet.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import final_rescored as FR  # noqa: E402
import truth_kitti_rt as TK  # noqa: E402

FC = FR.FC
np, pd = FR.np, FR.pd
P16, err = FR.P16, FR.err


def truth_of(setname, phase):
    t = pd.read_parquet(TK.RES / f'{setname}_{phase}.parquet')
    T = {}
    for s, k, st, w in zip(t['seq'].astype(str), t['key'], t['status'], t['W']):
        if isinstance(st, str):
            T[(s, int(k))] = (st, P16(w) if st == 'ok' else None)
    return T, t


def cnt(d):
    return FR.count(d, own=d['own'].to_numpy(bool) & d['inq'].to_numpy(bool))


def finish(d, T, key, keep):
    d = FR.labels_both(FR.apply_truth(d, T, key))
    d['inq'] = keep(d)                                 # query of this phase (sample or every query)
    return d


def union(d1, d2, k):
    m = d1.merge(d2, on=k, how='outer', suffixes=('_1', '_2'), validate='1:1')
    a1, a2 = m['acc_1'].fillna(False).to_numpy(bool), m['acc_2'].fillna(False).to_numpy(bool)
    use2 = ~a1 & a2
    u = m[k].copy()
    u['acc'] = a1 | a2
    for c in ('te', 're', 'te_c', 're_c', 'te_c_lo', 'te_c_hi', 're_c_lo', 're_c_hi', 'lab_s', 'lab_c', 'bound', 'has_c',
              'status_c', 'score', 'inq'):
        u[c] = np.where(use2, m[f'{c}_2'].to_numpy(), m[f'{c}_1'].to_numpy())
    for c in ('lab_s', 'lab_c'):
        u[c] = np.where(pd.isna(u[c]), 'none', u[c])
    u['has_c'] = u['has_c'].fillna(False).astype(bool)
    u['bound'] = u['bound'].fillna(False).astype(bool)
    u['status_c'] = u['status_c'].fillna('unmatched')
    u['inq'] = u['inq'].fillna(False).astype(bool)
    if 'direction_1' in m:
        u['direction'] = np.where(pd.isna(m['direction_1']), m.get('direction_2'), m['direction_1'])
    return u


# ---- KITTI --------------------------------------------------------------------------------------------------------------
def kitti(bench, phase, res, rows_out):
    import data as Dm
    D = Dm.dataset('kitti')
    SP = {s: D.poses(s) for s in TK.KITTI_SEQS}
    T, t = truth_of(bench, phase)
    qset = set(zip(t['seq'].astype(str), t['frame'].astype(int)))

    def keep(d):
        return np.array([(s, int(f)) in qset for s, f in zip(d['seq'], d['frame'])], bool)

    def prep(d):
        d = d.reset_index(drop=True).copy()
        d['seq'] = d['seq'].astype(str)
        d['truth'] = [SP[s][int(f)] if (o and s in SP) else None for s, f, o in zip(d['seq'], d['frame'], d['own'])]
        return d

    # ours single scan: answer pose from the paper_tables rows ours_uf (as final_rescored.nclt_poses_ours_single)
    d1, _ = FC.ours_single(bench)
    p = pd.read_parquet(FC.PROWS / f'{bench}_ours_uf.parquet')[['own', 'seq', 'frame', 'te', 'est']]
    p['seq'] = p['seq'].astype(str)
    d1 = prep(d1).drop(columns=['est'], errors='ignore').merge(p.rename(columns={'te': 'te_p'}),
                                                                on=['own', 'seq', 'frame'], how='left', validate='1:1')
    a = d1['acc'].to_numpy(bool)
    res['checks'][f'{bench}/single_te_equal_paper_rows'] = bool(np.allclose(d1['te'][a], d1['te_p'][a], atol=1e-6,
                                                                            equal_nan=True))
    d1['acc'] = d1['acc_new'].to_numpy(bool)
    d1['score'] = np.where(np.isfinite(d1['Fc'].to_numpy(float)), FR.score_min(d1['S3'], d1['G3'], d1['Fc']), np.nan)
    d2, _ = FC.ours_acc_a(bench)
    d2 = prep(d2)
    d2['acc'] = d2['acc_new'].to_numpy(bool)
    d2['est'] = None                                   # no answer pose stored: bounds
    d2['score'] = np.where(np.isfinite(d2['Fc'].to_numpy(float)), FR.score_min(d2['S'], d2['G'], d2['Fc']), np.nan)
    d1, d2 = finish(d1, T, 'frame', keep), finish(d2, T, 'frame', keep)
    u = union(d1, d2, ['own', 'seq', 'frame'])
    for nm, d in (('ours_single', d1), ('ours_accA', d2), ('ours_union', u)):
        res['rows'][f'{bench}/{nm}'] = cnt(d)
        d.drop(columns=[c for c in ('est', 'truth') if c in d]).to_parquet(rows_out / f'{bench}__{nm}.parquet')
    for mth, _ in FC.BASELINES:
        try:
            d, _src = FC.baseline_frame(bench, mth)
        except Exception as e:  # noqa: BLE001
            res['missing'][f'{bench}/{mth}'] = str(e)[:200]
            continue
        if d is None or not len(d):
            continue
        d = prep(d)
        d['acc'] = d['acc'].fillna(False).astype(bool)
        if 'est' not in d:
            d['est'] = None
        sc = next((c for c in ('score', 'sc', 'sim', 'conf') if c in d), None)
        d['score'] = d[sc].to_numpy(float) if sc else np.nan
        d = finish(d, T, 'frame', keep)
        res['rows'][f'{bench}/{mth}'] = cnt(d)
        d.drop(columns=[c for c in ('est', 'truth') if c in d]).to_parquet(rows_out / f'{bench}__{mth}.parquet')
    print(bench, 'done', flush=True)


# ---- Road Trip ------------------------------------------------------------------------------------------------------------
def rt_base(setname):
    sys.path.insert(0, str(FC.ROOT / 'scripts' / 'boreas' / 'rt_baselines'))
    import rtb
    import rtb_eval as E
    f = E.load()
    t = E.thresholds(f)
    key = f'{setname}_map'
    est = {}
    for fl in sorted(rtb.OURS_FILES[key].glob(f'{key}__*.jsonl')):
        q = fl.stem.split('__')[1]
        for ms in (rtb.PAIR, ('egonn',), ('btc',)):
            bf = rtb.run_file(key, q, ms)
            if not bf.exists():
                continue
            for x in map(json.loads, bf.read_text().splitlines()):
                for m in ms:
                    e = x.get(m)
                    if e is not None and e.get('est') is not None:
                        est[(m, q, int(x['stamp']))] = e['est']
    return f[f['key'] == key].copy(), t, est


def rt(setname, phase, res, rows_out, checks):
    T, t = truth_of(setname, phase)
    qset = set(zip(t['seq'].astype(str), t['key'].astype(np.int64)))

    def keep(d):
        return np.array([(s, int(k)) in qset for s, k in zip(d['seq'].astype(str), d['stamp'])], bool)

    import pickle
    with open(FC.AUDOBJ.parent / 'frames.pkl', 'rb') as fh:
        fr = pickle.load(fh)
    fr = fr[(fr['row'] == 'ours_uf') & (fr['set'] == setname)].copy()
    fr['stamp'] = fr['stamp'].astype(np.int64)
    truthpose = fr.set_index(['seq', 'stamp'])['truth']
    x = FC.rt_single_rows(checks)
    s1 = x[x['set'] == setname].copy()
    s1['stamp'] = s1['stamp'].astype(np.int64)
    s1['score'] = np.where(s1['acc'].to_numpy(bool), FR.score_min(s1['S3'], s1['G3'], s1['Fc']), np.nan)
    s1['acc'] = s1['acc_new'].to_numpy(bool)
    s1['own'] = True
    s1['est'] = [P16(v) for v in s1['est']]
    s1['truth'] = [P16(v) for v in s1['truth']]
    s1 = finish(s1, T, 'stamp', keep)
    a = FC.rt_acc_rows(checks)
    s2 = a[a['set'] == setname].copy()
    s2['stamp'] = s2['stamp'].astype(np.int64)
    s2['acc'] = s2['acc_new'].to_numpy(bool)
    s2['own'] = True
    s2['frame'] = s2['i']
    s2['score'] = np.where(s2['accept2'].to_numpy(bool), FR.score_min(s2['S'], s2['G'], s2['Fc']), np.nan)
    s2['est'] = None                                   # no answer pose stored: bounds
    s2['truth'] = [P16(truthpose.get((q, int(st)))) for q, st in zip(s2['seq'], s2['stamp'])]
    s2 = finish(s2, T, 'stamp', keep)
    u = union(s1[['seq', 'stamp', 'frame', 'direction', 'own', 'acc', 'te', 're', 'te_c', 're_c', 'te_c_lo', 'te_c_hi',
                  're_c_lo', 're_c_hi', 'lab_s', 'lab_c', 'bound', 'has_c', 'status_c', 'score', 'inq']],
              s2[['seq', 'stamp', 'own', 'acc', 'te', 're', 'te_c', 're_c', 'te_c_lo', 'te_c_hi', 're_c_lo', 're_c_hi',
                  'lab_s', 'lab_c', 'bound', 'has_c', 'status_c', 'score', 'inq']], ['seq', 'stamp', 'own'])
    dmap = dict(zip(zip(s1['seq'], s1['stamp']), s1['direction']))
    u['direction'] = [dmap.get((q, int(st))) for q, st in zip(u['seq'], u['stamp'])]
    dmap2 = dict(zip(zip(fr['seq'], fr['stamp']), fr['direction']))
    s2['direction'] = [dmap2.get((q, int(st))) for q, st in zip(s2['seq'], s2['stamp'])]
    for nm, d in (('ours_single', s1), ('ours_accA', s2), ('ours_union', u)):
        for dr in ('same', 'opposite'):
            k = (d['direction'] == dr).to_numpy()
            if k.any():
                res['rows'][f'{setname}/{dr}/{nm}'] = cnt(d[k].reset_index(drop=True))
        d.drop(columns=[c for c in ('est', 'truth') if c in d]).to_parquet(rows_out / f'{setname}__{nm}.parquet')
    g, thr, est = rt_base(setname)
    g['stamp'] = g['stamp'].astype(np.int64)
    g['truth'] = [P16(truthpose.get((q, int(st)))) for q, st in zip(g['seq'], g['stamp'])]
    for m in FR.RT_BASE:
        th = thr[(m, 'A')]
        if f'{m}_have' not in g:
            continue
        d = g[g[f'{m}_have'].to_numpy(bool)].copy().reset_index(drop=True)
        if not len(d):
            continue
        d['own'] = True
        d['acc'] = d[f'{m}_score'].to_numpy(float) > th
        d['score'] = d[f'{m}_score']
        d['est'] = [P16(est.get((m, q, int(st)))) for q, st in zip(d['seq'], d['stamp'])]
        d['te'] = [err(e, tr)[0] if (e is not None and tr is not None) else np.nan for e, tr in zip(d['est'], d['truth'])]
        d['re'] = [err(e, tr)[1] if (e is not None and tr is not None) else np.nan for e, tr in zip(d['est'], d['truth'])]
        a_ = d['est'].notna().to_numpy()
        chk = float(np.nanmax(np.abs(d['te'].to_numpy(float)[a_] - d[f'{m}_te'].to_numpy(float)[a_]))) if a_.any() else 0.0
        d = finish(d, T, 'stamp', keep)
        res['join'][f'{setname}/{m}'] = dict(rows=len(d), threshold=th, max_abs_te_vs_rtb_eval=chk,
                                             answers_without_pose=int((d['acc'] & d['est'].isna()).sum()))
        for dr in ('same', 'opposite'):
            k = (d['direction'] == dr).to_numpy()
            if k.any():
                res['rows'][f'{setname}/{dr}/{m}'] = cnt(d[k].reset_index(drop=True))
        d.drop(columns=[c for c in ('est', 'truth') if c in d]).to_parquet(rows_out / f'{setname}__{m}.parquet')
    print(setname, 'done', flush=True)


# ---- offsets ----------------------------------------------------------------------------------------------------------------
def offsets(setname, phase):
    _, t = truth_of(setname, phase)
    out = {}
    groups = [('all', np.ones(len(t), bool))]
    if setname.startswith('rt_'):
        groups += [(dr, (t['direction'] == dr).to_numpy()) for dr in ('same', 'opposite')]
    for g, k in groups:
        x = t[k]
        ok = (x['status'] == 'ok').to_numpy()
        st = x['status'].value_counts(dropna=False).to_dict()
        o = x[ok]
        dt, rot = o['off_dt'].to_numpy(float), o['off_rot'].to_numpy(float)
        out[g] = dict(queries=int(len(x)), registered=int(x['status'].notna().sum()), corrected=int(ok.sum()),
                      status={str(a): int(b) for a, b in st.items()},
                      dt_median=float(np.median(dt)) if ok.any() else None,
                      dt_p90=float(np.quantile(dt, 0.9)) if ok.any() else None,
                      dh_median=float(np.median(o['off_dh'])) if ok.any() else None,
                      dz_abs_median=float(np.median(np.abs(o['off_dz']))) if ok.any() else None,
                      rot_median=float(np.median(rot)) if ok.any() else None,
                      rot_p90=float(np.quantile(rot, 0.9)) if ok.any() else None,
                      share_dt_above_2m=float((dt > 2).mean()) if ok.any() else None,
                      share_rot_above_5deg=float((rot > 5).mean()) if ok.any() else None,
                      fit_truth_median=float(np.median(o['fit_truth'])) if ok.any() else None,
                      fit_reg_median=float(np.median(o['fit'])) if ok.any() else None)
    return out


def main(phase):
    rows_out = TK.OUTR / f'rows_{phase}'
    rows_out.mkdir(parents=True, exist_ok=True)
    res = dict(phase=phase, offsets={}, rows={}, join={}, missing={}, checks={})
    for s in TK.SETS:
        if not (TK.RES / f'{s}_{phase}.parquet').exists():
            res['missing'][s] = 'no registration result'
            continue
        res['offsets'][s] = offsets(s, phase)
    for s in ('kgl', 'klc'):
        if s in res['offsets']:
            kitti(s, phase, res, rows_out)
    checks = {}
    for s in ('rt_l1204', 'rt_farm', 'rt_freeway'):
        if s in res['offsets']:
            rt(s, phase, res, rows_out, checks)
    res['checks']['rt'] = checks
    (TK.OUTR / f'score_{phase}.json').write_text(json.dumps(res, indent=1, default=float))
    print('wrote', TK.OUTR / f'score_{phase}.json', flush=True)


# ---- tables -------------------------------------------------------------------------------------------------------------------
NAMES = {'kgl': 'KITTI global localisation', 'klc': 'KITTI loop closure', 'rt_l1204': 'Road Trip loop 2024-12-04',
         'rt_farm': 'Road Trip farm loop', 'rt_freeway': 'Road Trip freeway'}
ROWN = dict(FC.BASELINES) | {'ours_single': 'Ours, single scan', 'ours_accA': 'Ours, with earlier scans (repair A)',
                              'ours_union': 'Ours, union (single scan first)'} | dict(FR.RT_BASE.items())


def tables(phase):
    r = json.loads((TK.OUTR / f'score_{phase}.json').read_text())
    L = [f'### Offsets ({phase})', '',
         '| Set | Direction | queries | registered | corrected (quality test passed) | offset median / 90 % (m) | '
         'rotation offset median / 90 % (deg) | share above 2 m | share above 5 deg | fitness stored / registered (median) | '
         'not corrected (status: count) |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for s, g in r['offsets'].items():
        for dr, o in g.items():
            if not o['queries']:
                continue
            rest = ', '.join(f'{k}: {v}' for k, v in o['status'].items() if k != 'ok')
            f = (lambda v, n=2: '-' if v is None else f'{v:.{n}f}')
            L.append(f"| {NAMES[s]} | {dr} | {o['queries']:,} | {o['registered']:,} | {o['corrected']:,} "
                     f"({100 * o['corrected'] / o['queries']:.1f} %) | {f(o['dt_median'])} / {f(o['dt_p90'])} | "
                     f"{f(o['rot_median'])} / {f(o['rot_p90'])} | {f(100 * o['share_dt_above_2m'] if o['share_dt_above_2m'] is not None else None, 1)} % | "
                     f"{f(100 * o['share_rot_above_5deg'] if o['share_rot_above_5deg'] is not None else None, 1)} % | "
                     f"{f(o['fit_truth_median'], 3)} / {f(o['fit_reg_median'], 3)} | {rest} |")
    L += ['', f'### Counts ({phase}): TP / FP / FP at a wrong place, stored truth -> corrected truth', '',
          '| Set | Direction | Row | queries | stored truth | corrected truth | undetermined (bounds) | FP -> TP | TP -> FP |',
          '|---|---|---|---|---|---|---|---|---|']
    for k, v in r['rows'].items():
        p = k.split('/')
        s, dr, m = (p[0], 'all', p[1]) if len(p) == 2 else p
        a, b = v['stored'], v['corrected']
        L.append(f"| {NAMES[s]} | {dr} | {ROWN.get(m, m)} | {a['queries']:,} | {a['tp']:,} / {a['fp']:,} / {a['wrong_place']:,} | "
                 f"{b['tp']:,} / {b['fp']:,} / {b['wrong_place']:,} | {b['undetermined']:,} | {v['moved']['fp_to_tp']:,} | "
                 f"{v['moved']['tp_to_fp']:,} |")
    out = TK.OUTR / f'tables_{phase}.md'
    out.write_text('\n'.join(L) + '\n')
    print('wrote', out)
