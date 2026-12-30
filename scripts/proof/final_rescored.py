"""Stored rows scored again with the corrected truth of the full registration chain (docs/proof/final_rescored.md).

  final_rescored.py rt        Road Trip loops 2025-07-18 and 2025-08-06: ours (single scan, earlier scans, union) and
                              the stored Road Trip baselines (row A of final_calibrated.md)
  final_rescored.py nclt      the six NCLT test sessions whose truth file exists: ours and every stored car baseline
  final_rescored.py car       row files of the other five car sets (truth rule of final_calibrated.md); counts at the
                              fixed thresholds checked against final_calibrated, stops on a difference
  final_rescored.py tables    markdown tables from the JSON files

Design, scoring and stored rows: scripts/proof/final_calibrated.py (imported; its numbers are not changed). Corrected
truth: /media/leonard/T9/ellipse-recog/truth_fix/truth/{rt_l0718,rt_l0806,nclt_<session>}.parquet, written by
scripts/proof/truth_check.py (registration from the stored truth only). Rule (as MulRan): the corrected pose where the
quality test passed (status ok), the stored truth otherwise.

Join: Road Trip on (drive, time stamp), NCLT on (session, frame index of data.Nclt); unmatched queries are counted.

Answer poses: ours single scan from fp_audit/frames.pkl (Road Trip) and paper_tables rows ours_uf (NCLT); earlier
scans (repair A) from final_f/q/nclt_ours_ufa_all_odoA*.jsonl (NCLT). The Road Trip rows with earlier scans
(final_f/rows/rt_ours_ufa3.parquet) hold te and re only, no pose: there the error against the corrected truth is
bounded with the triangle inequality, |te - dt| <= te_c <= te + dt and |re - dr| <= re_c <= re + dr (dt, dr: corrected
minus stored truth of the query); an answer is a true positive if te + dt <= 2 and re + dr <= 5, a false positive if
|te - dt| > 2 or |re - dr| > 5, else undetermined (counted apart). The same bound is used for any baseline answer
without a stored pose.

Outputs (T9): /media/leonard/T9/ellipse-recog/final_rescored/{rt.json, nclt.json, tables.md, rows/<set>__<row>.parquet}.
Each row file: one row per query, the answer at the operating threshold, the method's score (ours min(S, G, Fc);
baselines their stored score), the errors and the label under the stored and the corrected truth.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import final_calibrated as FC  # noqa: E402

np, pd = FC.np, FC.pd
ROOT = FC.ROOT
TRUTH = FC.TRUTH
OUT = Path('/media/leonard/T9/ellipse-recog/final_rescored')
ROWS_OUT = OUT / 'rows'
LOOPS = ('rt_l0718', 'rt_l0806')
NCLT_SESSIONS = ('2012-02-04', '2012-03-17', '2012-06-15', '2012-09-28', '2012-11-16', '2013-02-23')
RT_BASE = {'bevplace': 'BEVPlace++', 'egonn': 'EgoNN', 'sc': 'Scan Context', 'btc': 'BTC'}
OURS_ROWS = (('single', 'Ours, single scan'), ('accA', 'Ours, with earlier scans (repair A)'),
             ('union', 'Ours, union (single scan first)'))


# ---- geometry -----------------------------------------------------------------------------------------------------------
def P16(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, str):
        v = json.loads(v)
    a = np.asarray(v, float)
    return a.reshape(4, 4) if a.size == 16 else None


def err(E, W):
    te = float(np.linalg.norm(E[:3, 3] - W[:3, 3]))
    re = float(np.degrees(np.arccos(np.clip((np.trace(W[:3, :3].T @ E[:3, :3]) - 1) / 2, -1, 1))))
    return te, re


# ---- corrected truth ----------------------------------------------------------------------------------------------------
def truth_table(name):
    """Corrected truth file: key -> (status, W). Road Trip key (drive, stamp), NCLT key (session, frame)."""
    t = pd.read_parquet(TRUTH / f'{name}.parquet')
    kc = 'stamp' if 'stamp' in t else 'frame'
    out = {}
    for s, k, st, w in zip(t['seq'].astype(str), t[kc], t['status'], t['W']):
        out[(s, int(k))] = (str(st), P16(w) if st == 'ok' else None)
    return out, kc, t


# ---- scoring of one row set ---------------------------------------------------------------------------------------------
def label(acc, te, re, out=None):
    """'none' / 'TP' / 'FP' / 'FPW' (false positive at a wrong place, inside FP)."""
    acc = np.asarray(acc, bool)
    te, re = np.asarray(te, float), np.asarray(re, float)
    out = np.zeros(len(acc), bool) if out is None else np.asarray(out, bool)
    lab = np.full(len(acc), 'none', object)
    tp = acc & ~out & (te <= 2) & (re <= 5)
    lab[acc & ~tp] = 'FP'
    lab[acc & ~tp & (out | ~(te <= 15))] = 'FPW'
    lab[tp] = 'TP'
    return lab


def apply_truth(d, T, key_col):
    """Adds te_c, re_c (corrected truth where status ok, else the stored truth), has_c, status, and the bound columns
    for answers without a pose (te_lo, te_hi, re_lo, re_hi). d needs: seq, key_col, acc, te, re, est (4x4 or None),
    truth (4x4 stored truth or None, only for the bounds)."""
    n = len(d)
    te, re = d['te'].to_numpy(float).copy(), d['re'].to_numpy(float).copy()
    te_c, re_c = te.copy(), re.copy()
    lo_t, hi_t, lo_r, hi_r = te.copy(), te.copy(), re.copy(), re.copy()
    has = np.zeros(n, bool)
    bound = np.zeros(n, bool)
    status = np.full(n, 'unmatched', object)
    acc = d['acc'].to_numpy(bool)
    seqs, keys = d['seq'].astype(str).to_numpy(), d[key_col].to_numpy(np.int64)
    est = d['est'].to_numpy(object) if 'est' in d else np.full(n, None, object)
    tru = d['truth'].to_numpy(object) if 'truth' in d else np.full(n, None, object)
    for i in range(n):
        r = T.get((seqs[i], int(keys[i])))
        if r is None:
            continue
        status[i] = r[0]
        if r[1] is None:
            continue
        has[i] = True
        if not acc[i]:
            continue
        E = P16(est[i])
        if E is not None:
            te_c[i], re_c[i] = err(E, r[1])
            lo_t[i] = hi_t[i] = te_c[i]
            lo_r[i] = hi_r[i] = re_c[i]
            continue
        Ts = P16(tru[i])
        if Ts is None:
            raise RuntimeError(f'answer without pose and without stored truth: {seqs[i]} {keys[i]}')
        dt, dr = err(Ts, r[1])
        bound[i] = True
        lo_t[i], hi_t[i] = abs(te[i] - dt), te[i] + dt
        lo_r[i], hi_r[i] = abs(re[i] - dr), re[i] + dr
        te_c[i] = re_c[i] = np.nan
    d = d.copy()
    d['te_c'], d['re_c'], d['has_c'], d['status_c'] = te_c, re_c, has, status
    d['bound'], d['te_c_lo'], d['te_c_hi'], d['re_c_lo'], d['re_c_hi'] = bound, lo_t, hi_t, lo_r, hi_r
    return d


def labels_both(d, out=None):
    acc = d['acc'].to_numpy(bool)
    d['lab_s'] = label(acc, d['te'], d['re'], out)
    lab_c = label(acc, d['te_c'], d['re_c'], out)
    b = d['bound'].to_numpy(bool) & acc
    if b.any():
        o = np.zeros(len(d), bool) if out is None else np.asarray(out, bool)
        sure_tp = b & ~o & (d['te_c_hi'].to_numpy(float) <= 2) & (d['re_c_hi'].to_numpy(float) <= 5)
        sure_fp = b & (o | (d['te_c_lo'].to_numpy(float) > 2) | (d['re_c_lo'].to_numpy(float) > 5))
        sure_w = b & (o | (d['te_c_lo'].to_numpy(float) > 15))
        lab_c[b] = 'UND'
        lab_c[sure_fp] = 'FP'
        lab_c[sure_w] = 'FPW'
        lab_c[sure_tp] = 'TP'
    d['lab_c'] = lab_c
    return d


def count(d, own=None):
    own = d['own'].to_numpy(bool) if own is None and 'own' in d else (np.ones(len(d), bool) if own is None else own)
    out = {}
    for t, c in (('stored', 'lab_s'), ('corrected', 'lab_c')):
        lab = d[c].to_numpy(object)[own]
        tp, fpw = int((lab == 'TP').sum()), int((lab == 'FPW').sum())
        fp = int((lab == 'FP').sum()) + fpw
        und = int((lab == 'UND').sum())
        q = int(own.sum())
        out[t] = dict(queries=q, tp=tp, fp=fp, wrong_place=fpw, undetermined=und, no_answer=int((lab == 'none').sum()),
                      precision=(tp / (tp + fp) if tp + fp else None) if not und else None,
                      recall=tp / q if q else None)
        if und:
            out[t]['tp_max'] = tp + und
            out[t]['precision_range'] = [tp / (tp + fp + und), (tp + und) / (tp + und + fp)]
            out[t]['recall_max'] = (tp + und) / q
    ls, lc = d['lab_s'].to_numpy(object)[own], d['lab_c'].to_numpy(object)[own]
    fs, fc = np.isin(ls, ['FP', 'FPW']), np.isin(lc, ['FP', 'FPW'])
    out['moved'] = dict(fp_to_tp=int((fs & (lc == 'TP')).sum()), tp_to_fp=int(((ls == 'TP') & fc).sum()),
                        fp_to_und=int((fs & (lc == 'UND')).sum()), tp_to_und=int(((ls == 'TP') & (lc == 'UND')).sum()),
                        wrong_to_not_wrong=int(((ls == 'FPW') & (lc != 'FPW')).sum()),
                        not_wrong_to_wrong=int(((ls != 'FPW') & (lc == 'FPW')).sum()))
    hc = d['has_c'].to_numpy(bool)[own]
    st = d['status_c'].to_numpy(object)[own]
    out['truth'] = dict(corrected=int(hc.sum()), stored=int((~hc).sum()), unmatched=int((st == 'unmatched').sum()),
                        answers_on_corrected=int((hc & (ls != 'none')).sum()),
                        answers_on_stored=int((~hc & (ls != 'none')).sum()),
                        answers_bounded=int((d['bound'].to_numpy(bool)[own]).sum()))
    return out


ROW_COLS = ['seq', 'frame', 'stamp', 'direction', 'own', 'acc', 'score', 'te', 're', 'te_c', 're_c', 'has_c', 'status_c',
            'bound', 'te_c_lo', 'te_c_hi', 're_c_lo', 're_c_hi', 'lab_s', 'lab_c']


def save_rows(d, setname, row):
    ROWS_OUT.mkdir(parents=True, exist_ok=True)
    x = d.copy()
    for c in ROW_COLS:
        if c not in x:
            x[c] = None if c in ('stamp', 'frame', 'direction') else np.nan
    x = x[ROW_COLS]
    x['own'] = x['own'].fillna(True).astype(bool)
    for c in ('lab_s', 'lab_c', 'status_c', 'seq'):
        x[c] = x[c].astype(str)
    if x['direction'].isna().all():
        x['direction'] = x['direction'].astype(object)
    x.to_parquet(ROWS_OUT / f'{setname}__{row}.parquet', index=False)


def score_min(*cols):
    m = np.minimum.reduce([np.asarray(c, float) for c in cols])
    return m


# ---- Road Trip ----------------------------------------------------------------------------------------------------------
def rt_frames():
    import pickle
    with open(FC.AUDOBJ.parent / 'frames.pkl', 'rb') as fh:
        f = pickle.load(fh)
    f = f[(f['row'] == 'ours_uf') & f['set'].isin(list(LOOPS))].copy()
    f['stamp'] = f['stamp'].astype(np.int64)
    return f[['set', 'seq', 'stamp', 'frame', 'est', 'truth', 'own']]


def rt_baseline_rows():
    """rtb_eval.load (stored truth, scores, labels) + the answer poses of the run files; row-A thresholds."""
    sys.path.insert(0, str(ROOT / 'scripts' / 'boreas' / 'rt_baselines'))
    sys.path.insert(0, str(ROOT / 'scripts' / 'boreas'))
    import rtb
    import rtb_eval as E
    f = E.load()
    t = E.thresholds(f)
    est = {}
    for key in (f'{lp}_map' for lp in LOOPS):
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
    return f, t, est


POSE_RUN = OUT / 'rt_acc_pose' / 'rt_acc'      # scripts/final_f/chain_rt_pose.sh: the same rows with the answer pose


def rt_acc_poses(a, checks):
    """Answer poses of the earlier-scans rows from the run again with the pose (chain_rt_pose.sh). Every query must
    equal the stored row (answers, S, G, F, Fc, te, re); else no pose is used and the count of differing rows is
    reported."""
    files = sorted(POSE_RUN.glob('rt_l0*_map__*.jsonl')) if POSE_RUN.exists() else []
    if len(files) != 10:
        checks['pose_run'] = dict(files=len(files), used=False)
        return None
    n = pd.DataFrame([json.loads(x) for f in files for x in f.read_text().splitlines() if x.strip()])
    n['stamp'] = n['stamp'].astype(np.int64)
    m = a.merge(n, on=['map', 'seq', 'stamp'], how='left', suffixes=('', '_n'), validate='1:1')
    miss = int(m['i_n'].isna().sum())
    diff = np.zeros(len(m), bool)
    per = {}
    # two tests: stored accept2; three tests: the design's answer from the stored S, G, Fc (acc_new) against the
    # producer's accept3, which now decides with Fc (the stored accept3 is the old design, F >= 3.7)
    for c, cn in (('accept2', 'accept2_n'), ('acc_new', 'accept3_n')):
        x = m[c].to_numpy(bool) != m[cn].fillna(False).to_numpy(bool)
        per[c] = int(x.sum())
        diff |= x
    acc2 = m['accept2'].to_numpy(bool)
    for c, cn in (('S', 'S_n'), ('G', 'G_n'), ('F', 'F_n'), ('te', 'te_n'), ('re', 're_n'), ('Fc', 'Fc_n')):
        u, v = m[c].to_numpy(float), m[cn].to_numpy(float)
        if c == 'Fc':                                   # Fc of final_calibrated: only where the two tests pass
            u, v = np.where(acc2, u, np.nan), np.where(acc2, v, np.nan)
        x = ~((u == v) | (np.isnan(u) & np.isnan(v)) | np.isclose(u, v, rtol=0, atol=1e-9))
        per[c] = int(x.sum())
        per[f'{c}_max_abs'] = float(np.nanmax(np.abs(u - v))) if np.isfinite(u - v).any() else 0.0
        diff |= x
    checks['pose_run'] = dict(files=len(files), rows=len(n), unmatched=miss, differing_rows=int(diff.sum()), per_column=per,
                              answered_without_pose=int((m['acc_new'].to_numpy(bool) & m['est'].isna()).sum()))
    if miss or diff.any():
        checks['pose_run']['used'] = False
        return None
    checks['pose_run']['used'] = True
    return dict(zip(zip(m['seq'], m['stamp']), m['est']))


def cmd_rt():
    OUT.mkdir(parents=True, exist_ok=True)
    checks = {}
    res = dict(ours={}, base={}, join={}, checks=checks)
    fr = rt_frames()
    x = FC.rt_single_rows(checks)
    x = x[x['set'].isin(list(LOOPS))].copy()
    x['stamp'] = x['stamp'].astype(np.int64)
    a = FC.rt_acc_rows(checks)
    a = a[a['set'].isin(list(LOOPS))].copy()
    a['stamp'] = a['stamp'].astype(np.int64)
    pose2 = rt_acc_poses(a, checks)
    print('pose run', json.dumps(checks['pose_run']), flush=True)
    if checks['pose_run']['files'] == 10 and not checks['pose_run']['used']:
        raise SystemExit('the run with poses differs from the stored rows: not scored (see checks above)')
    truthpose = fr.set_index(['seq', 'stamp'])['truth']
    for loop in LOOPS:
        T, kc, tt = truth_table(loop)
        assert kc == 'stamp'
        # --- join checks
        s1 = x[x['set'] == loop].copy()
        s2 = a[a['set'] == loop].copy()
        keys_t = set(T)
        k1 = set(zip(s1['seq'].astype(str), s1['stamp'].astype(int)))
        k2 = set(zip(s2['seq'].astype(str), s2['stamp'].astype(int)))
        fr_l = fr[fr['set'] == loop]
        fmap = dict(zip(zip(tt['seq'].astype(str), tt['stamp'].astype(int)), tt['frame'].astype(int)))
        frame_equal = int(sum(fmap.get((s, int(st))) == int(f) for s, st, f in zip(s1['seq'], s1['stamp'], s1['frame'])))
        res['join'][loop] = dict(truth_rows=len(tt), truth_ok=int((tt['status'] == 'ok').sum()),
                                 single_rows=len(s1), single_unmatched=len(k1 - keys_t),
                                 acc_rows=len(s2), acc_unmatched=len(k2 - keys_t), truth_without_row=len(keys_t - k1),
                                 single_frame_equal_truth_frame=frame_equal,
                                 dir_equal=int((tt.set_index(['seq', 'stamp'])['direction'].reindex(
                                     list(zip(s1['seq'], s1['stamp']))).to_numpy() == s1['direction'].to_numpy()).sum()))
        # --- ours, single scan (answer pose in frames.pkl)
        s1['score'] = np.where(s1['acc'].to_numpy(bool), score_min(s1['S3'], s1['G3'], s1['Fc']), np.nan)
        s1['acc'] = s1['acc_new'].to_numpy(bool)       # 'acc' of the stored rows = two tests; score where they pass
        s1['own'] = True
        s1['est'] = [P16(v) for v in s1['est']]
        s1['truth'] = [P16(v) for v in s1['truth']]
        s1 = labels_both(apply_truth(s1, T, 'stamp'))
        checks[f'{loop}/single_answers_without_pose'] = int((s1['acc'] & s1['est'].isna()).sum())
        # --- ours, earlier scans (repair A): no pose stored; bounds
        s2['acc'] = s2['acc_new'].to_numpy(bool)
        s2['own'] = True
        s2['frame'] = s2['i']
        s2['score'] = np.where(s2['accept2'].to_numpy(bool), score_min(s2['S'], s2['G'], s2['Fc']), np.nan)
        s2['est'] = None if pose2 is None else [P16(pose2.get((q, int(st)))) for q, st in zip(s2['seq'], s2['stamp'])]
        s2['truth'] = [P16(truthpose.get((q, int(st)))) for q, st in zip(s2['seq'], s2['stamp'])]
        s2 = labels_both(apply_truth(s2, T, 'stamp'))
        # --- union: single scan first
        u = s1[['seq', 'stamp', 'frame', 'direction', 'own']].copy().reset_index(drop=True)
        s2i = s2.set_index(['seq', 'stamp']).loc[list(zip(u['seq'], u['stamp']))].reset_index()
        s1r = s1.reset_index(drop=True)
        use2 = ~s1r['acc'].to_numpy(bool) & s2i['acc'].to_numpy(bool)
        u['acc'] = s1r['acc'].to_numpy(bool) | use2
        for c in ('te', 're', 'te_c', 're_c', 'te_c_lo', 'te_c_hi', 're_c_lo', 're_c_hi', 'lab_s', 'lab_c', 'bound',
                  'has_c', 'status_c'):
            u[c] = np.where(use2, s2i[c].to_numpy(), s1r[c].to_numpy())
        u['score'] = np.where(use2, s2i['score'], s1r['score'])
        u['from_earlier_scans'] = use2
        for nm, d in (('single', s1), ('accA', s2), ('union', u)):
            save_rows(d, loop, f'ours_{nm}')
            for dr in ('same', 'opposite'):
                k = (d['direction'] == dr).to_numpy()
                if k.any():
                    res['ours'][f'{loop}/{dr}/{nm}'] = count(d[k].reset_index(drop=True))
        # check against final_calibrated (stored truth)
        print(loop, json.dumps({k: v['stored'] for k, v in res['ours'].items() if k.startswith(loop)}), flush=True)
    # --- baselines
    f, t, est = rt_baseline_rows()
    for loop in LOOPS:
        T, _, _ = truth_table(loop)
        g = f[f['key'] == f'{loop}_map'].copy()
        g['stamp'] = g['stamp'].astype(np.int64)
        g['truth'] = [P16(truthpose.get((q, int(st)))) for q, st in zip(g['seq'], g['stamp'])]
        for m in RT_BASE:
            thr = t[(m, 'A')]
            have = g[f'{m}_have'].to_numpy(bool)
            d = g[have].copy().reset_index(drop=True)
            if not len(d):
                continue
            d['own'] = True
            d['acc'] = d[f'{m}_score'].to_numpy(float) > thr
            d['score'] = d[f'{m}_score']
            d['est'] = [P16(est.get((m, q, int(st)))) for q, st in zip(d['seq'], d['stamp'])]
            d['te'] = [err(e, tr)[0] if e is not None else np.nan for e, tr in zip(d['est'], d['truth'])]
            d['re'] = [err(e, tr)[1] if e is not None else np.nan for e, tr in zip(d['est'], d['truth'])]
            chk_te = np.nanmax(np.abs(d['te'].to_numpy(float) - d[f'{m}_te'].to_numpy(float))) if d['est'].notna().any() else 0.0
            d = labels_both(apply_truth(d, T, 'stamp'))
            save_rows(d, loop, m)
            res['join'][f'{loop}/{m}'] = dict(rows=len(d), unmatched=int((d['status_c'] == 'unmatched').sum()),
                                              answers_without_pose=int((d['acc'] & d['est'].isna()).sum()),
                                              threshold=thr, max_abs_te_vs_rtb_eval=float(chk_te))
            for dr in ('same', 'opposite'):
                k = (d['direction'] == dr).to_numpy()
                if k.any():
                    res['base'][f'{loop}/{dr}/{m}'] = count(d[k].reset_index(drop=True))
            print(loop, m, json.dumps(res['join'][f'{loop}/{m}']), flush=True)
    (OUT / 'rt.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res['join'], indent=1, default=float))
    print(json.dumps(checks, default=float)[:3000])


# ---- NCLT -----------------------------------------------------------------------------------------------------------------
def nclt_truth():
    """Merged corrected truth of the NCLT sessions whose file exists; key (session, frame)."""
    T, have, info = {}, [], {}
    for s in NCLT_SESSIONS:
        f = TRUTH / f'nclt_{s}.parquet'
        if not f.exists():
            continue
        t, kc, tt = truth_table(f'nclt_{s}')
        assert kc == 'frame'
        T.update(t)
        have.append(s)
        info[s] = dict(rows=len(tt), ok=int((tt['status'] == 'ok').sum()),
                       status=tt['status'].value_counts().to_dict())
    return T, have, info


def nclt_poses_ours_single():
    d, chk = FC.ours_single('nclt')
    p = pd.read_parquet(FC.PROWS / 'nclt_ours_uf.parquet')[['own', 'seq', 'frame', 'te', 'est']]
    p['seq'] = p['seq'].astype(str)
    n = len(d)
    d = d.drop(columns=['est'], errors='ignore').merge(p.rename(columns={'te': 'te_p'}), on=['own', 'seq', 'frame'],
                                                        how='left', validate='1:1')
    assert len(d) == n
    a = d['acc'].to_numpy(bool)
    chk['te_equal_paper_rows'] = bool(np.allclose(d['te'][a], d['te_p'][a], atol=1e-6, equal_nan=True))
    return d, chk


def nclt_poses_ours_acc():
    d, chk = FC.ours_acc_a('nclt')
    rows = []
    for f in sorted((FC.FF / 'q').glob('nclt_ours_ufa_all_odoA*.jsonl')):
        for x in f.read_text().splitlines():
            if x.strip():
                r = json.loads(x)
                rows.append(dict(seq=str(r['seq']), frame=int(r['frame']), own=bool(r['own']), est=r.get('est')))
    q = pd.DataFrame(rows).drop_duplicates(['seq', 'frame', 'own'])
    n = len(d)
    d = d.drop(columns=['est'], errors='ignore').merge(q, on=['own', 'seq', 'frame'], how='left', validate='1:1')
    assert len(d) == n
    chk['answered_without_pose'] = int((d['acc_two'].to_numpy(bool) & d['est'].isna()).sum())
    return d, chk


def nclt_stored_truth():
    import data as Dm
    D = Dm.dataset('nclt')
    return {s: D.poses(s) for s in NCLT_SESSIONS}


def mark_control(dd):
    ctl = ~dd['own'].to_numpy(bool)
    v = np.where(dd['acc'].to_numpy(bool)[ctl], 'CTRL', 'none')
    for c in ('lab_s', 'lab_c'):
        x = dd[c].to_numpy(object).copy()
        x[ctl] = v
        dd[c] = x


def per_session(d, name, res, sessions):
    own = d['own'].to_numpy(bool)
    res[f'all/{name}'] = count(d)
    res[f'have/{name}'] = count(d[(~own) | d['seq'].isin(sessions).to_numpy()].reset_index(drop=True))
    for s in sessions:
        k = (d['seq'] == s).to_numpy() & own
        res[f'{s}/{name}'] = count(d[k].reset_index(drop=True))


def cmd_nclt():
    OUT.mkdir(parents=True, exist_ok=True)
    T, have, info = nclt_truth()
    res = dict(sessions=have, missing=[s for s in NCLT_SESSIONS if s not in have], truth_info=info, ours={}, base={},
               join={}, checks={})
    if not have:
        print('no NCLT truth file yet')
        return
    SP = nclt_stored_truth()

    def prep(d):
        d = d.reset_index(drop=True).copy()
        d['seq'] = d['seq'].astype(str)
        d['truth'] = [SP[s][int(f)] if (o and s in SP) else None for s, f, o in zip(d['seq'], d['frame'], d['own'])]
        return d

    def join_info(d):
        own = d['own'].to_numpy(bool) & d['seq'].isin(have).to_numpy()
        keys = set(zip(d['seq'][own], d['frame'][own].astype(int)))
        tk = {k for k in T}
        return dict(own_rows_of_sessions=int(own.sum()), unmatched=len(keys - tk), truth_without_row=len(tk - keys))

    # ours
    d1, c1 = nclt_poses_ours_single()
    d2, c2 = nclt_poses_ours_acc()
    res['checks']['single'], res['checks']['accA'] = c1, c2
    d1, d2 = prep(d1), prep(d2)
    d1['acc'] = d1['acc_new'].to_numpy(bool)
    d1['score'] = np.where(np.isfinite(d1['Fc'].to_numpy(float)), score_min(d1['S3'], d1['G3'], d1['Fc']), np.nan)
    d2['acc'] = d2['acc_new'].to_numpy(bool)
    d2['score'] = np.where(np.isfinite(d2['Fc'].to_numpy(float)), score_min(d2['S'], d2['G'], d2['Fc']), np.nan)
    own_sess = lambda d: d['own'].to_numpy(bool)   # noqa: E731
    d1 = labels_both(apply_truth(d1, T, 'frame'))
    d2 = labels_both(apply_truth(d2, T, 'frame'))
    res['join']['ours_single'], res['join']['ours_accA'] = join_info(d1), join_info(d2)
    # union: single scan first; queries of the accumulated rows absent from the single rows do not exist (checked)
    k = ['own', 'seq', 'frame']
    m = d1.merge(d2, on=k, how='outer', suffixes=('_1', '_2'), validate='1:1')
    res['checks']['union_rows'] = dict(single=len(d1), acc=len(d2), union=len(m))
    a1 = m['acc_1'].fillna(False).to_numpy(bool)
    a2 = m['acc_2'].fillna(False).to_numpy(bool)
    use2 = ~a1 & a2
    u = m[k].copy()
    u['acc'] = a1 | a2
    for c in ('te', 're', 'te_c', 're_c', 'te_c_lo', 'te_c_hi', 're_c_lo', 're_c_hi', 'lab_s', 'lab_c', 'bound', 'has_c',
              'status_c', 'score'):
        u[c] = np.where(use2, m[f'{c}_2'].to_numpy(), m[f'{c}_1'].to_numpy())
    u['lab_s'] = np.where(pd.isna(u['lab_s']), 'none', u['lab_s'])
    u['lab_c'] = np.where(pd.isna(u['lab_c']), 'none', u['lab_c'])
    u['has_c'] = u['has_c'].fillna(False).astype(bool)
    u['bound'] = u['bound'].fillna(False).astype(bool)
    u['status_c'] = u['status_c'].fillna('unmatched')
    for nm, d in (('single', d1), ('accA', d2), ('union', u)):
        dd = d.copy()
        mark_control(dd)
        save_rows(dd, 'nclt', f'ours_{nm}')
        per_session(d, f'ours_{nm}', res['ours'], have)
    # control answers: not changed by the truth
    res['checks']['control_answers'] = {nm: int((d['acc'].to_numpy(bool) & ~d['own'].to_numpy(bool)).sum())
                                        for nm, d in (('single', d1), ('accA', d2), ('union', u))}
    print('ours', json.dumps({kk: (v['stored'], v['corrected']) for kk, v in res['ours'].items() if kk.startswith('all/')}),
          flush=True)
    # baselines
    for mth, name in FC.BASELINES:
        try:
            d, src = FC.baseline_frame('nclt', mth)
        except Exception as e:  # noqa: BLE001
            res['base'][f'missing/{mth}'] = f'{type(e).__name__}: {str(e)[:200]}'
            print(mth, 'missing', e, flush=True)
            continue
        if d is None or not len(d) or not d['own'].any():
            res['base'][f'missing/{mth}'] = 'no rows'
            continue
        d = prep(d)
        d['acc'] = d['acc'].fillna(False).astype(bool)
        if 'est' not in d:
            d['est'] = None
        sc = next((c for c in ('score', 'sc', 'sim', 'conf') if c in d), None)
        d['score'] = d[sc].to_numpy(float) if sc else np.nan
        d = labels_both(apply_truth(d, T, 'frame'))
        res['join'][mth] = join_info(d) | dict(source=src, score_column=sc,
                                               answers_without_pose=int((d['acc'] & d['est'].isna() & d['own']).sum()))
        dd = d.copy()
        mark_control(dd)
        save_rows(dd, 'nclt', mth)
        per_session(d, mth, res['base'], have)
        print(mth, json.dumps(res['join'][mth]), json.dumps(res['base'][f'all/{mth}']['stored']),
              json.dumps(res['base'][f'all/{mth}']['corrected']), flush=True)
    (OUT / 'nclt.json').write_text(json.dumps(res, indent=1, default=float))


# ---- the other car sets: row files only (truth rule of final_calibrated.md) ---------------------------------------------
CAR_OTHER = ('kgl', 'klc', 'mlc', 'mxs', 'sejong')


def car_truth(d, acc_col, bench):
    """te_c, re_c, has_c as final_calibrated.score_rows (corrected truth on MulRan across sessions and Sejong only);
    status_c 'ok' where the corrected truth is used, 'stored' otherwise."""
    d = d.reset_index(drop=True).copy()
    d['acc_any'] = d[acc_col].to_numpy(bool)
    if bench in FC.CORR_SETS:
        d = FC.with_corrected(d)
    else:
        d['te_c'], d['re_c'], d['has_c'] = d['te'].to_numpy(float), d['re'].to_numpy(float), np.zeros(len(d), bool)
    d['acc'] = d['acc_any'].to_numpy(bool)
    d['status_c'] = np.where(d['has_c'].to_numpy(bool), 'ok', 'stored')
    d['bound'] = False
    acc = d['acc'].to_numpy(bool)
    d['lab_s'] = label(acc, d['te'], d['re'])
    d['lab_c'] = label(acc, d['te_c'], d['re_c'])
    return d


def cmd_car():
    """Row files of KITTI global localisation, KITTI loop closure, MulRan loop closure, MulRan across sessions and
    Sejong from the stored rows of final_calibrated.md; the counts at each fixed threshold are checked against
    final_calibrated's ours.json / base.json (corrected cells: TP, FP, wrong place, control answers) and the command
    stops on any difference."""
    o = json.loads((FC.OUT / 'ours.json').read_text())
    b = json.loads((FC.OUT / 'base.json').read_text())
    keys = ('queries', 'tp', 'fp', 'wrong_place', 'control_answers')
    report, bad = {}, []

    def check(name, d, ref):
        got = FC.binary(d['acc'], d['own'], d['te_c'], d['re_c'])
        diff = {k: (got[k], ref[k]) for k in keys if got[k] != ref[k]}
        report[name] = dict(got={k: got[k] for k in keys}, differs=diff)
        print(name, 'equal' if not diff else f'DIFFERS {diff}', flush=True)
        if diff:
            bad.append(name)

    for bench in CAR_OTHER:
        d1, _ = FC.ours_single(bench)
        d2, _ = FC.ours_acc_a(bench)
        d1['score'] = np.where(np.isfinite(d1['Fc'].to_numpy(float)), score_min(d1['S3'], d1['G3'], d1['Fc']), np.nan)
        d2['score'] = np.where(np.isfinite(d2['Fc'].to_numpy(float)), score_min(d2['S'], d2['G'], d2['Fc']), np.nan)
        d1 = car_truth(d1, 'acc_new', bench)
        d2 = car_truth(d2, 'acc_new', bench)
        k = ['own', 'seq', 'frame']
        m = d1.merge(d2, on=k, how='outer', suffixes=('_1', '_2'), validate='1:1')
        a1, a2 = m['acc_1'].fillna(False).to_numpy(bool), m['acc_2'].fillna(False).to_numpy(bool)
        use2 = ~a1 & a2
        u = m[k].copy()
        u['acc'] = a1 | a2
        for c in ('te', 're', 'te_c', 're_c', 'lab_s', 'lab_c', 'has_c', 'status_c', 'score'):
            u[c] = np.where(use2, m[f'{c}_2'].to_numpy(), m[f'{c}_1'].to_numpy())
        for c in ('lab_s', 'lab_c'):
            u[c] = np.where(pd.isna(u[c]), 'none', u[c])
        u['has_c'] = u['has_c'].fillna(False).astype(bool)
        u['status_c'] = u['status_c'].fillna('stored')
        u['bound'] = False
        # rows of the accumulated query absent from the single rows: as final_calibrated.cmd_tables, no answer
        for nm, d in (('single', d1), ('accA', d2), ('union', u)):
            dd = d.copy()
            ref = dict(o['car'][bench][nm]['corrected'])
            if nm == 'accA':
                ref['queries'] = o['car'][bench]['accA']['corrected']['queries']
            check(f'{bench}/ours_{nm}', dd, ref)
            mark_control(dd)
            save_rows(dd, bench, f'ours_{nm}')
        for mth, _ in FC.BASELINES:
            r = b.get(f'{bench}/{mth}', {'missing': 1})
            if 'missing' in r:
                continue
            d, _ = FC.baseline_frame(bench, mth)
            d = d.reset_index(drop=True).copy()
            d['seq'] = d['seq'].astype(str)
            d['acc'] = d['acc'].fillna(False).astype(bool)
            if 'est' not in d:
                d['est'] = None
            sc = next((c for c in ('score', 'sc', 'sim', 'conf') if c in d), None)
            d['score'] = d[sc].to_numpy(float) if sc else np.nan
            d = car_truth(d, 'acc', bench)
            check(f'{bench}/{mth}', d, r['corrected'])
            report[f'{bench}/{mth}']['score_column'] = sc
            mark_control(d)
            save_rows(d, bench, mth)
    (OUT / 'car_rows.json').write_text(json.dumps(dict(checks=report, differing=bad), indent=1, default=float))
    if bad:
        raise SystemExit(f'counts differ from final_calibrated: {bad}')
    print('all counts equal final_calibrated (corrected truth)')


# ---- tables ---------------------------------------------------------------------------------------------------------------
def _n(x):
    return f'{x:,}'


def _p(x):
    return '-' if x is None else f'{100 * x:.2f}'


def _cell(c):
    tp = _n(c['tp']) if not c.get('undetermined') else f"{_n(c['tp'])}-{_n(c['tp_max'])}"
    if c.get('undetermined'):
        pr = f"{_p(c['precision_range'][0])}-{_p(c['precision_range'][1])}"
        rc = f"{_p(c['recall'])}-{_p(c['recall_max'])}"
    else:
        pr, rc = _p(c['precision']), _p(c['recall'])
    return f"{tp} | {_n(c['fp'])} | {_n(c['wrong_place'])} | {pr} | {rc}"


def _both(r):
    m = r['moved']
    mv = f"{_n(m['fp_to_tp'])} / {_n(m['tp_to_fp'])}"
    if m['fp_to_und'] or m['tp_to_und']:
        mv += f" (undetermined: from FP {_n(m['fp_to_und'])}, from TP {_n(m['tp_to_und'])})"
    return f"{_cell(r['stored'])} | {_cell(r['corrected'])} | {mv}"


HDR = ('| Row | queries | stored truth: TP | FP | of which wrong place | precision (%) | recall (%) | corrected truth: TP | '
       'FP | of which wrong place | precision (%) | recall (%) | FP -> TP / TP -> FP |')
SEP = '|---|---|---|---|---|---|---|---|---|---|---|---|---|'


def rt_tables(o):
    L = []
    names = dict(OURS_ROWS) | {f'base_{k}': f'{v} (development threshold, row A)' for k, v in RT_BASE.items()}
    for loop in LOOPS:
        for dr in ('same', 'opposite'):
            rows = [(nm, o['ours'].get(f'{loop}/{dr}/{k}')) for k, nm in OURS_ROWS]
            rows += [(names[f'base_{m}'], o['base'].get(f'{loop}/{dr}/{m}')) for m in RT_BASE]
            rows = [(a, b) for a, b in rows if b is not None]
            if not rows:
                L += [f'### Road Trip {FC.RT_NAME[loop]}, {dr} direction', '', 'No queries in this direction.', '']
                continue
            L += [f'### Road Trip {FC.RT_NAME[loop]}, {dr} direction', '', HDR, SEP]
            for nm, r in rows:
                L.append(f"| {nm} | {_n(r['stored']['queries'])} | {_both(r)} |")
            L.append('')
    L += ['### Road Trip truth per loop and direction (queries with a corrected truth)', '',
          '| Loop | Direction | queries | corrected truth | stored truth (quality test failed) | unmatched |',
          '|---|---|---|---|---|---|']
    for loop in LOOPS:
        for dr in ('same', 'opposite'):
            r = o['ours'].get(f'{loop}/{dr}/single')
            if r:
                t = r['truth']
                L.append(f"| {FC.RT_NAME[loop]} | {dr} | {_n(r['stored']['queries'])} | {_n(t['corrected'])} | "
                         f"{_n(t['stored'])} | {_n(t['unmatched'])} |")
    L.append('')
    return L


def nclt_tables(n):
    L = []
    have = n['sessions']
    title = 'six test sessions' if len(have) == 6 else f"{len(have)} of 6 test sessions ({', '.join(have)})"
    L += [f'### NCLT, {title}', '', HDR, SEP]
    for k, nm in OURS_ROWS:
        r = n['ours'][f'have/ours_{k}']
        L.append(f"| {nm} | {_n(r['stored']['queries'])} | {_both(r)} |")
    for m, nm in FC.BASELINES:
        r = n['base'].get(f'have/{m}')
        if r is None:
            L.append(f'| {nm} | not stored | | | | | | | | | | | |')
            continue
        L.append(f"| {nm} | {_n(r['stored']['queries'])} | {_both(r)} |")
    L.append('')
    for s in have:
        L += [f'### NCLT session {s}', '', HDR, SEP]
        for k, nm in OURS_ROWS:
            r = n['ours'][f'{s}/ours_{k}']
            L.append(f"| {nm} | {_n(r['stored']['queries'])} | {_both(r)} |")
        for m, nm in FC.BASELINES:
            r = n['base'].get(f'{s}/{m}')
            if r is not None:
                L.append(f"| {nm} | {_n(r['stored']['queries'])} | {_both(r)} |")
        L.append('')
    L += ['### NCLT truth per session', '', '| Session | queries | corrected truth | stored truth (quality test failed) '
          '| answers of ours (single scan) on corrected / stored truth |', '|---|---|---|---|---|']
    for s in have:
        r = n['ours'][f'{s}/ours_single']
        t = r['truth']
        L.append(f"| {s} | {_n(r['stored']['queries'])} | {_n(t['corrected'])} | {_n(t['stored'])} | "
                 f"{_n(t['answers_on_corrected'])} / {_n(t['answers_on_stored'])} |")
    L.append('')
    return L


def totals_tables(n):
    """Six car sets: final_calibrated's totals (corrected truth on MulRan across sessions and Sejong) with NCLT replaced
    by the NCLT rows scored here (stored truth where no NCLT file exists)."""
    o = json.loads((FC.OUT / 'ours.json').read_text())
    b = json.loads((FC.OUT / 'base.json').read_text())
    for s in FC.SETS:                                     # as final_calibrated.cmd_tables: rows not run = no answer
        for k in ('accA',):
            for t in ('corrected', 'stored'):
                c, q = o['car'][s][k][t], o['car'][s]['single'][t]['queries']
                c['no_answer'] += q - c['queries']
                c['queries'] = q
    keys = ('queries', 'tp', 'fp', 'wrong_place', 'no_answer', 'control_answers')
    L = ['### Six car sets, total: old total (final_calibrated.md) and new total (NCLT corrected truth)', '',
         '| Row | queries | old total: TP | FP | of which wrong place | precision (%) | recall (%) | new: TP | FP | '
         'of which wrong place | precision (%) | recall (%) | NCLT check |', SEP]
    chk = []

    def line(nm, old_cells, nclt_old, nclt_new):
        old = {kk: sum(c.get(kk, 0) for c in old_cells) for kk in keys}
        new = {kk: old[kk] - nclt_old.get(kk, 0) + nclt_new.get(kk, 0) for kk in ('tp', 'fp', 'wrong_place')}
        new['queries'] = old['queries']
        f = lambda c: (f"{_n(c['tp'])} | {_n(c['fp'])} | {_n(c['wrong_place'])} | "  # noqa: E731
                       f"{_p(c['tp'] / (c['tp'] + c['fp']) if c['tp'] + c['fp'] else None)} | "
                       f"{_p(c['tp'] / c['queries'])}")
        return f"| {nm} | {_n(old['queries'])} | {f(old)} | {f(new)} |"

    for k, nm in OURS_ROWS:
        cells = [o['car'][s][k]['corrected'] for s in FC.SETS]
        fc_nclt = o['car']['nclt'][k]['corrected']
        here = n['ours'][f'all/ours_{k}']
        ok = all(here['stored'][kk] == fc_nclt[kk] for kk in ('tp', 'fp', 'wrong_place'))
        chk.append((nm, ok))
        L.append(line(nm, cells, fc_nclt, here['corrected'])[:-1] + f"| {'equal' if ok else 'DIFFERS'} |")
    for m, nm in FC.BASELINES:
        cells = [b[f'{s}/{m}']['corrected'] for s in FC.SETS if 'missing' not in b.get(f'{s}/{m}', {'missing': 1})]
        miss = [s for s in FC.SETS if 'missing' in b.get(f'{s}/{m}', {'missing': 1})]
        r = b.get(f'nclt/{m}', {})
        here = n['base'].get(f'all/{m}')
        if 'missing' in r or here is None:
            L.append(line(nm + (f" (missing: {', '.join(miss)})" if miss else ''), cells, {}, {})[:-1] + '| - |')
            continue
        ok = all(here['stored'][kk] == r['corrected'][kk] for kk in ('tp', 'fp', 'wrong_place'))
        chk.append((nm, ok))
        L.append(line(nm + (f" (missing: {', '.join(miss)})" if miss else ''), cells, r['corrected'],
                      here['corrected'])[:-1] + f"| {'equal' if ok else 'DIFFERS'} |")
    L += ['', 'NCLT check: the NCLT rows scored here with the stored truth equal the NCLT rows of final_calibrated.md '
          '(TP, FP, wrong place).', '']
    return L, chk


def cmd_tables():
    L = []
    if (OUT / 'rt.json').exists():
        o = json.loads((OUT / 'rt.json').read_text())
        L += rt_tables(o)
    if (OUT / 'nclt.json').exists():
        n = json.loads((OUT / 'nclt.json').read_text())
        if n.get('sessions'):
            tl, chk = totals_tables(n)
            L += tl + nclt_tables(n)
            print('NCLT checks (stored truth equal to final_calibrated):', chk)
    (OUT / 'tables.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


# ---- pose error of the true positives (from the row files; no method runs) ----------------------------------------------
POSE_SETS = FC.SETS + LOOPS
POSE_ROWS = [('ours_single', 'Ours, single scan'), ('ours_accA', 'Ours, with earlier scans (repair A)'),
             ('ours_union', 'Ours, union (single scan first)')] + FC.BASELINES


def _expected_tp(s, r, car, ncl, rtj):
    """TP of the corrected truth as written by the commands car, nclt and rt (Road Trip: same direction)."""
    if s in CAR_OTHER:
        c = car['checks'].get(f'{s}/{r}')
        return None if c is None else c['got']['tp']
    if s == 'nclt':
        c = (ncl['ours'] if r.startswith('ours_') else ncl['base']).get(f'all/{r}')
        return None if c is None else c['corrected']['tp']
    k = f'{s}/same/{r[5:]}' if r.startswith('ours_') else f'{s}/same/{r}'
    c = (rtj['ours'] if r.startswith('ours_') else rtj['base']).get(k)
    return None if c is None else c['corrected']['tp']


def cmd_pose():
    """Position error (m) and rotation error (deg, full 3-D angle) of the true positives against the headline truth
    (te_c, re_c: corrected truth where it exists, else the stored truth); median and 90 % value (numpy linear
    percentile). Own queries only; Road Trip loops: queries in the same direction as the map drive. Stops if a TP count
    differs from car_rows.json, nclt.json or rt.json."""
    car, ncl, rtj = (json.loads((OUT / f).read_text()) for f in ('car_rows.json', 'nclt.json', 'rt.json'))
    res, bad = {}, []
    for s in POSE_SETS:
        for r, _ in POSE_ROWS:
            f = ROWS_OUT / f'{s}__{r}.parquet'
            if not f.exists():
                continue
            d = pd.read_parquet(f, columns=['own', 'direction', 'bound', 'lab_c', 'te_c', 're_c'])
            m = d['own'].to_numpy(bool) & (d['lab_c'].to_numpy(object) == 'TP')
            if s in LOOPS:
                m &= d['direction'].to_numpy(object) == 'same'
            if (m & d['bound'].to_numpy(bool)).any():
                raise RuntimeError(f'{s}/{r}: TP without an answer pose')
            te, re = d['te_c'].to_numpy(float)[m], d['re_c'].to_numpy(float)[m]
            if np.isnan(te).any() or np.isnan(re).any():
                raise RuntimeError(f'{s}/{r}: TP without an error')
            exp = _expected_tp(s, r, car, ncl, rtj)
            if exp is None or exp != int(m.sum()):
                bad.append((s, r, int(m.sum()), exp))
            q = (lambda a, p: float(np.percentile(a, p)) if len(a) else None)
            res[f'{s}/{r}'] = dict(tp=int(m.sum()), te_med=q(te, 50), te_p90=q(te, 90), re_med=q(re, 50),
                                   re_p90=q(re, 90))
    res['checks'] = dict(differing=bad)
    (OUT / 'pose_error.json').write_text(json.dumps(res, indent=1))
    if bad:
        print('TP counts differ:', bad)
        raise SystemExit(1)
    tot = {r: sum(res[f'{s}/{r}']['tp'] for s in FC.SETS if f'{s}/{r}' in res) for r, _ in POSE_ROWS}
    print('six car sets, TP:', json.dumps(tot))
    f2 = (lambda x: 'no TP' if x is None else f'{x:.2f}')
    names = FC.NAMES | {k: f'Road Trip {FC.RT_NAME[k]}, same direction' for k in LOOPS}
    L = ['| Set | Row | TP | position median (m) | position 90 % (m) | rotation median (deg) | rotation 90 % (deg) |',
         '|---|---|---|---|---|---|---|']
    for s in POSE_SETS:
        for r, nm in POSE_ROWS:
            c = res.get(f'{s}/{r}')
            if c is None:
                continue
            L.append(f'| {names[s]} | {nm} | {c["tp"]:,} | {f2(c["te_med"])} | {f2(c["te_p90"])} | {f2(c["re_med"])} | '
                     f'{f2(c["re_p90"])} |')
    (OUT / 'pose_error.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    {'rt': cmd_rt, 'nclt': cmd_nclt, 'car': cmd_car, 'tables': cmd_tables, 'pose': cmd_pose}[sys.argv[1]]()
