"""Recount of the side tables of the paper with the final decision (docs/proof/fc_recount.md), from stored rows only.

Final decision (user decision 2026-12-29, commit 693fba10): answer iff S >= 3, G >= 3 and Fc >= 3, Fc = -log10 P_F(F),
P_F the tail model of F over the map's own views (map_statistics.f_tail). Earlier decisions given beside for the check:
two tests (S, G >= 3) and the hand-set third test (also F >= 3.7). No query, no engine, no GPU: every Fc comes from
the stored F (or the stored s, g, o) and the stored view files of the map ('best' and 'obj').

  fc_recount.py check     reproduce published rows of final_calibrated.md (method check; must pass first)
  fc_recount.py scale     item 1: map-size study, rules 3 (own map) and 2 (answered part), three test sets
  fc_recount.py odomap    item 2: loop closure with maps from odometry poses (lc_odometry_maps.md)
  fc_recount.py accum     item 3: earlier scans with the stored odometry (ours_ufa3) on the six car sets
  fc_recount.py neg       item 4: lines of negative queries (critique_checks.md 2, intervals_and_negatives.md 5,
                          cut_map.md, hard_city_route.md)
  fc_recount.py item5     item 5: robustness rows whose stored files allow a recount
  fc_recount.py tables    markdown tables from the JSON files (OUT/tables.md)

Classes: TP = answer within 2 m and 5 deg of the truth; FP = every other answer; W = FP more than 15 m from the truth
(or outside the map box / out of map); control answers apart. Road Trip per direction. Evaluation side (reads the
truth). Outputs only in data/work/fc_recount/ (caches of the view statistics there too).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
os.environ.setdefault('KITTI_POSES', 'semantic')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
for p in ('src', 'scripts/proof', 'scripts/lidar_benchmarks', 'scripts/kitti_baselines', 'scripts/baseline_scale',
          'scripts/paper_tables', 'scripts/final_f', 'scripts/fp_audit', 'scripts/calibration'):
    sys.path.insert(0, str(ROOT / p))
from ellipse_recog.core import map_statistics as MS  # noqa: E402

OUT = ROOT / 'data' / 'work' / 'fc_recount'
DEMOS = ROOT / 'data' / 'work' / 'demos'
L3 = -np.log10(MS.EPS)
LEVEL_F_HANDSET = 3.7


def fc_module():
    """final_calibrated with its cache folder moved to OUT (copy of its T9 cache: no write outside OUT)."""
    import final_calibrated as FC
    FC.OUT = OUT
    return FC


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{name}.json').write_text(json.dumps(obj, indent=1, default=float))


def load(name):
    f = OUT / f'{name}.json'
    return json.loads(f.read_text()) if f.exists() else None


def fc_from_F(F, tail_obj):
    return -np.log10(MS.tail_p(np.asarray(F, float), tail_obj['f']))


def ok_new(two, Fc):
    return np.asarray(two, bool) & (np.nan_to_num(np.asarray(Fc, float), nan=-np.inf) >= L3)


def ok_old(two, F):
    return np.asarray(two, bool) & (np.nan_to_num(np.asarray(F, float), nan=-np.inf) >= LEVEL_F_HANDSET)


# ---- method check ---------------------------------------------------------------------------------------------------
def cmd_check():
    """Rows of final_calibrated.md section 4 again with the same code path: six-set single-scan total (stored and
    corrected truth), the KITTI global single-scan row, one Road Trip row."""
    FC = fc_module()
    tot = {k: {'stored': [], 'corrected': []} for k in ('single', 'single_old')}
    per = {}
    for b in FC.SETS:
        d, c = FC.ours_single(b)
        for nm, col in (('single', 'acc_new'), ('single_old', 'acc_old')):
            r = FC.score_rows(d, col, b)
            per[f'{b}/{nm}'] = r['corrected']
            for t in ('stored', 'corrected'):
                tot[nm][t].append(r[t])
    res = {nm: {t: FC._sum(v) for t, v in x.items()} for nm, x in tot.items()}
    chk = {}
    chk['six_single_new_stored'] = [res['single']['stored'][k] for k in ('tp', 'fp', 'wrong_place', 'no_answer')]
    chk['six_single_new_corrected'] = [res['single']['corrected'][k] for k in ('tp', 'fp', 'wrong_place', 'no_answer')]
    chk['six_single_old_corrected'] = [res['single_old']['corrected'][k] for k in ('tp', 'fp', 'wrong_place', 'no_answer')]
    chk['kgl_single_new'] = [per['kgl/single'][k] for k in ('tp', 'fp', 'wrong_place', 'no_answer')]
    pub = dict(six_single_new_stored=[48433, 5634, 0, 45969], six_single_new_corrected=[53473, 594, 0, 45969],
               six_single_old_corrected=[53161, 581, 1, 46294], kgl_single_new=[2466, 0, 0, 4669])
    # Road Trip: freeway opposite and city route same, single scan, new and old
    checks = {}
    x = FC.rt_single_rows(checks)
    s = x[~x['set'].str.startswith('rt_farm_control')]
    for st, dr, pn, po in (('rt_freeway', 'opposite', [1564, 0, 0], [1564, 0, 0]),
                           ('rt_glen', 'same', [20515, 7, 2], [20510, 3, 0]),
                           ('rt_l0718', 'same', [9105, 1403, 0], [9107, 1404, 0])):
        k = ((s['set'] == st) & (s['direction'] == dr)).to_numpy()
        out = (s['d_map'].to_numpy(float) > 200)[k] if st == 'rt_glen' else None
        own = np.ones(int(k.sum()), bool)
        for v, p in (('new', pn), ('old', po)):
            c = FC.binary(s[f'acc_{v}'].to_numpy(bool)[k], own, s['te'].to_numpy(float)[k], s['re'].to_numpy(float)[k], out)
            chk[f'rt_{st}_{dr}_single_{v}'] = [c['tp'], c['fp'], c['wrong_place']]
            pub[f'rt_{st}_{dr}_single_{v}'] = p
    ok = {k: chk[k] == pub[k] for k in pub}
    out = dict(computed=chk, published=pub, equal=ok, all_equal=all(ok.values()), rt_checks=checks)
    save('check', out)
    print(json.dumps(out, indent=1, default=float))


# ---- item 1: map-size study -----------------------------------------------------------------------------------------
MIR = np.diag([1.0, -1.0, 1.0, 1.0])


def joint_keyframes(SS, qs, jst, start, npz_mmap):
    """Horizontal keyframe positions of a joint map. The joint maps of KITTI 00 and DCC02 (all sizes) and NCLT up to
    316 km were deleted from T9 after scale_statistics.md; they are rebuilt from the parts' keyframes and the placement
    of the plan (scale_stats.block_list: G, mirror), the construction that scale_stats.py plan checked (first keyframe
    of every part at its placed position). Where the joint map is on disk, both are compared."""
    bl = SS.block_list(qs, jst)
    parts = []
    for name, base, mir, G in bl:
        kb = np.load(base / 'landmarks.npz')['keyframes']
        if mir:
            kb = MIR @ kb @ MIR
        parts.append((G @ kb)[:, :2, 3])
    K = np.concatenate(parts)
    chk = dict(rebuilt=len(K), plan_keyframes=int(start[-1]), equal_count=bool(len(K) == int(start[-1])))
    f = SS.map_dir(qs, jst) / 'landmarks.npz'
    if f.exists():
        Kj = np.asarray(npz_mmap(f, ('keyframes',))['keyframes'])[:, :2, 3]
        chk['joint_on_disk'] = True
        chk['max_abs_diff_m'] = float(np.max(np.abs(Kj - K))) if len(Kj) == len(K) else None
        K = Kj
    else:
        chk['joint_on_disk'] = False
    if not chk['equal_count']:
        raise SystemExit(f'{qs} {jst}: rebuilt keyframes {len(K)} != plan {int(start[-1])}')
    return K, chk


def cmd_scale():
    """scale_stats.py table with both third tests: rule 3 (home map statistics) and rule 2 (statistics of the part
    that holds the answered pose), the three test sets and the two development sets; out-of-map steps with two tests
    (their stored runs hold no object count)."""
    import scale_stats as SS
    FS, B, TE = SS.FS, SS.B, SS.TE
    from scipy.spatial import cKDTree
    from ellipse_recog.gpu.mapload import npz_mmap

    def dec(s, g, o, t):
        """two / old / new decision and Fc with tails t (None: no answer)."""
        z = np.zeros(len(s), bool)
        if t is None:
            return z, z, z, np.full(len(s), np.nan), z
        S, G, two = MS.decide(s, g, t['b'], t['l'])
        miss = two & ~np.isfinite(o)
        oo = np.where(np.isfinite(o), o, 0.0)
        _, _, _, F, Fc, new = MS.decide_f(s, g, oo, t['b'], t['l'], t['o'])
        return two, two & (F >= LEVEL_F_HANDSET) & ~miss, new & ~miss, Fc, miss

    def cls(qs, rows, ok, part_of):
        c = TE.classify(qs, rows, ok, False)
        tp, fp = c['found'], c['near'] + c['wrong'] + c['distractor']
        oth = int((ok & (part_of > 0)).sum()) if part_of is not None else 0
        return dict(tp=tp, fp=fp, w=c['wrong'] + c['distractor'], near=c['near'], wrong=c['wrong'],
                    distractor=c['distractor'], other_part=oth, found=c['found'])

    recs = []
    for qs in ('t_kitti00', 't_dcc02', 't_nclt0204', 'k13', 'n0526'):
        vh = MS.view_statistics(np.load(FS.OUT / 'null' / f'{qs}_q256.npz'))
        t3 = dict(b=MS.tail_model(vh['best']), l=MS.tail_model(vh['lead']), o=MS.object_tail(vh),
                  views=int(np.isfinite(vh['best']).sum()))
        for st in ('own',) + SS.STEPS[qs] + SS.XSTEPS[qs]:
            out_map = st.startswith('x')
            jst = st[1:] if out_map else st
            if out_map:
                f = B.OUT / 'runs' / qs / st / f'{FS.V}_fin.jsonl'
                rows = FS.rows_of(f) if f.exists() else None
                if rows is None:
                    continue
                s, g, has = TE.MN.sg(rows)
                two = has & MS.decide(s, g, t3['b'], t3['l'])[2]
                recs.append(dict(set=qs, step=st, out_map=True, n=len(rows), r3_two_answers=int(two.sum()),
                                 note='no object count stored; a third test only removes answers'))
                continue
            f = FS.OUT / 'runs' / qs / st / f'{FS.V}_f3.jsonl'
            if not f.exists():
                print(qs, st, 'no run', flush=True)
                continue
            rows = FS.rows_of(f)
            obj = json.loads((f.parent / 'obj_f3.json').read_text())
            s, g, has = TE.MN.sg(rows)
            o = np.array([MS.pick_value(obj.get(str(r['frame'])), r.get('lm_pick')) for r in rows])
            o = np.where(has, o, 0.0)
            rec = dict(set=qs, step=st, out_map=False, n=len(rows))
            part_of = None
            ptails = None
            if st != 'own':
                key = SS.key_of(qs, jst)
                z = SS.load_null(key)
                if z is None:
                    print(qs, st, 'map-only step incomplete', flush=True)
                    continue
                smp = np.load(SS.T9S / 'samples' / f'{key}.npz')
                start = smp['start']
                ptails = {}
                for b in range(len(start) - 1):
                    vb = smp['s2'][(smp['s2'] >= start[b]) & (smp['s2'] < start[b + 1])]
                    ptails[b] = SS.tails(SS.sub(z, vb)) if len(vb) else None
                K, kchk = joint_keyframes(SS, qs, jst, start, npz_mmap)
                rec['keyframes'] = kchk
                tree = cKDTree(K)
                est = np.array([np.asarray(r['est']).reshape(4, 4)[:2, 3] if r['est'] is not None else [np.nan] * 2
                                for r in rows])
                part_of = np.full(len(rows), -1)
                okm = np.isfinite(est).all(1)
                part_of[okm] = np.searchsorted(start, tree.query(est[okm])[1], 'right') - 1
            # rule 3
            two, old, new, Fc, miss = dec(s, g, o, t3)
            for nm, ok in (('two', two), ('old', old), ('new', new)):
                rec[f'r3_{nm}'] = cls(qs, rows, ok & has, part_of)
            rec['r3_no_object'] = int((miss & has).sum())
            # rule 2
            if ptails is not None:
                acc = {k: np.zeros(len(rows), bool) for k in ('two', 'old', 'new')}
                mi = np.zeros(len(rows), bool)
                for b, t in ptails.items():
                    m_ = part_of == b
                    if m_.any():
                        r_ = dec(s[m_], g[m_], o[m_], t)
                        acc['two'][m_], acc['old'][m_], acc['new'][m_], mi[m_] = r_[0], r_[1], r_[2], r_[4]
                for nm, ok in acc.items():
                    rec[f'r2_{nm}'] = cls(qs, rows, ok & has, part_of)
                rec['r2_no_object'] = int((mi & has).sum())
            recs.append(rec)
            print(json.dumps({k: (v if not isinstance(v, dict) or 'tp' not in v else
                                  [v['tp'], v['fp'], v['w'], v['other_part']]) for k, v in rec.items()}), flush=True)
    # check of the old numbers against scale_stats.json (rules 3 and 2, two and three tests: found/near/wrong/distractor)
    old = {(r['set'], r['step']): r for r in json.loads((DEMOS / 'scale_stats' / 'scale_stats.json').read_text())['rows']}
    bad, n = [], 0
    for r in recs:
        o_ = old.get((r['set'], r['step']))
        if r['out_map']:
            if o_ is not None and 'r3_two' in o_:
                n += 1
                if o_['r3_two'][0] != r['r3_two_answers']:
                    bad.append((r['set'], r['step'], 'r3_two', o_['r3_two'], r['r3_two_answers']))
            continue
        for rl in ('3', '2'):
            for a_, b_ in (('two', 'two'), ('old', 'three')):
                k = f'r{rl}_{a_}'
                if k not in r or o_ is None or f'r{rl}_{b_}' not in o_:
                    continue
                n += 1
                mine = [r[k][c] for c in ('found', 'near', 'wrong', 'distractor')]
                if mine != o_[f'r{rl}_{b_}']:
                    bad.append((r['set'], r['step'], k, o_[f'r{rl}_{b_}'], mine))
    chk = dict(compared=n, differ=len(bad), first=bad[:20])
    print('check against scale_stats.json:', json.dumps(chk), flush=True)
    save('scale', dict(rows=recs, check=chk))


# ---- item 2: maps from odometry poses -------------------------------------------------------------------------------
LCO = DEMOS / 'lc_odo'


def lco_tails(tag, mode, data, key, min_views):
    f = LCO / tag / 'map_null' / f'bg_{mode}' / data / f'{key}_d30_t5.npz'
    if not f.exists():
        raise FileNotFoundError(f)
    z = np.load(f)
    ok = np.isfinite(z['best'])
    if ok.sum() < min_views:
        return None
    v = {c: z[c][ok] for c in ('best', 'lead', 'obj')}
    return dict(tb=MS.tail_model(v['best']), tl=MS.tail_model(v['lead']), to=MS.object_tail(v), V=int(ok.sum()))


def lco_counts(own, acc, te, re_):
    own, acc = np.asarray(own, bool), np.asarray(acc, bool)
    f = acc & own & (te <= 2) & (re_ <= 5)
    w = acc & own & ~(te <= 15)
    return dict(queries=int(own.sum()), tp=int(f.sum()), fp=int((acc & own & ~f).sum()), w=int(w.sum()),
                near=int((acc & own & ~f & ~w).sum()), no_answer=int((own & ~acc).sum()),
                controls=int((~own).sum()), control_answers=int((acc & ~own).sum()))


def cmd_odomap():
    res = dict(rows={}, checks={}, false={})
    for data, tag, sfx in (('kitti', 'odo', ''), ('mulran', 'odo', ''), ('mulran', 'odoA', 'A')):
        for meth, mode, mv in (('ours_uf', 'f3', MS.MIN_VIEWS), ('ours_ufa', 'f3_accrw', MS.MIN_VIEWS_ACC)):
            d = pd.read_parquet(LCO / f'rows_{data}{sfx}_{meth}.parquet').reset_index(drop=True)
            two = d['acc2'].to_numpy(bool)
            Fc = np.full(len(d), np.nan)
            mx_S = mx_F = 0.0
            nostat = 0
            for key, idx in d[two].groupby('mkey').groups.items():
                ii = d.index.get_indexer(idx)
                t = lco_tails(tag, mode, data, key, mv)
                if t is None:
                    nostat += len(ii)
                    continue
                S = -np.log10(MS.tail_p(d['s'].to_numpy(float)[ii], t['tb']))
                mx_S = max(mx_S, float(np.max(np.abs(S - d['S'].to_numpy(float)[ii]))))
                Fc[ii] = fc_from_F(d['F'].to_numpy(float)[ii], t['to'])
            F = d['F'].to_numpy(float)
            old, new = ok_old(two, F), ok_new(two, Fc)
            nm = f'{data}{sfx}/{meth}'
            res['checks'][nm] = dict(max_abs_S=mx_S, no_statistic=nostat,
                                     old_equals_stored_acc3=bool(np.array_equal(old, d['acc3'].to_numpy(bool))))
            te, re_ = d['te'].to_numpy(float), d['re'].to_numpy(float)
            own = d['own'].to_numpy(bool)
            seqs = ['all'] + sorted(d['seq'].unique())
            for s in seqs:
                k = np.ones(len(d), bool) if s == 'all' else (d['seq'] == s).to_numpy()
                res['rows'][f'{nm}/{s}'] = {v: lco_counts(own[k], a[k], te[k], re_[k])
                                            for v, a in (('two', two), ('old', old), ('new', new))}
            w = d[(old | new) & (~own | (te > 15))]
            res['false'][nm] = [dict(seq=r.seq, frame=int(r.frame), own=bool(r.own), te=float(r.te), F=float(r.F),
                                     Fc=float(Fc[i]), old=bool(old[i]), new=bool(new[i]))
                                for i, r in zip(w.index, w.itertuples())]
            print(nm, json.dumps(res['rows'][f'{nm}/all']), json.dumps(res['checks'][nm]), flush=True)
    save('odomap', res)


# ---- item 3: earlier scans with the stored odometry (ours_ufa3) -----------------------------------------------------
def ufa3_rows(FC, bench):
    """ours_ufa3 rows (stored odometry): two tests from the stored S3, G3; Fc from the accumulated map statistics
    (mode f3_accrw, window exclusion) and the stored s, g, o; old decision F >= 3.7."""
    d = pd.read_parquet(DEMOS / 'final_f' / 'rows' / f'{bench}_ours_ufa3.parquet').reset_index(drop=True)
    d['seq'] = d['seq'].astype(str)
    acc = d['acc'].to_numpy(bool)
    Fc = np.full(len(d), np.nan)
    chk = dict(answered_two_stored=int(acc.sum()), no_statistic=0, max_abs_S=0.0, max_abs_F=0.0)
    for key, idx in d[acc].groupby('mkey').groups.items():
        ii = d.index.get_indexer(idx)
        t = FC.car_tails(FC.DATA[bench], 'f3_accrw', key)
        if t is None or t['to'] is None or t['V'] < MS.MIN_VIEWS_ACC:
            chk['no_statistic'] += len(ii)
            continue
        S, G, O, F, fc, ans = MS.decide_f(d['s'].to_numpy(float)[ii], d['g'].to_numpy(float)[ii],
                                          d['o'].to_numpy(float)[ii], t['tb'], t['tl'], t['to'])
        chk['max_abs_S'] = max(chk['max_abs_S'], float(np.max(np.abs(S - d['S3'].to_numpy(float)[ii]))))
        chk['max_abs_F'] = max(chk['max_abs_F'], float(np.max(np.abs(F - d['F'].to_numpy(float)[ii]))))
        Fc[ii] = fc
    two = acc & (d['S3'].to_numpy(float) >= L3) & (d['G3'].to_numpy(float) >= L3)
    d['acc_two'] = two
    d['acc_old'] = ok_old(two, d['F'].to_numpy(float))
    d['acc_new'] = ok_new(two, Fc)
    d['Fc'] = Fc
    chk['old_equals_stored_acc3'] = bool(np.array_equal(d['acc_old'].to_numpy(bool), d['acc3'].to_numpy(bool)))
    if bench in FC.CORR_SETS:
        p = pd.read_parquet(FC.PROWS / f'{bench}_ours_ufa.parquet')[['own', 'seq', 'frame', 'te', 'est']]
        p['seq'] = p['seq'].astype(str)
        p = p.rename(columns={'te': 'te_p'})
        n = len(d)
        d = d.merge(p, on=['own', 'seq', 'frame'], how='left', validate='1:1')
        assert len(d) == n
        a = d['acc'].to_numpy(bool)
        chk['te_equal_paper_rows'] = bool(np.allclose(d['te'][a], d['te_p'][a], atol=1e-6, equal_nan=True))
    else:
        d['est'] = None
    return d, chk


def cmd_accum():
    FC = fc_module()
    res = dict(car={}, checks={})
    for b in FC.SETS:
        d, c = ufa3_rows(FC, b)
        d1, _ = FC.ours_single(b)
        u, cu = FC.union(d1, d)
        res['checks'][b] = dict(c, union=cu)
        r = {}
        for nm, col in (('acc', 'acc_new'), ('acc_old', 'acc_old'), ('acc_two', 'acc_two')):
            r[nm] = FC.score_rows(d, col, b)
        for v in ('new', 'old'):
            r['union' if v == 'new' else 'union_old'] = FC.score_rows(u[v], 'acc', b)
        res['car'][b] = r
        print(b, json.dumps({k: (v['corrected'], v['classic_stored']) for k, v in r.items()}), json.dumps(c), flush=True)
    save('accum', res)


# ---- item 4: negative queries ----------------------------------------------------------------------------------------
def _fc_line(INV, name, d, fm, mn, F, Fc, uid, dev, col='s'):
    """line_rec of intervals_and_negatives three times: two tests; old (F >= 3.7); new (Fc >= 3, passed as a flag)."""
    rec = INV.line_rec(name, d, fm, mn, F, uid if not hasattr(uid, '__next__') else list(uid), dev, None, col=col)
    flag = np.where(np.isnan(Fc), np.nan, np.where(np.nan_to_num(Fc, nan=-1) >= L3, 10.0, 0.0))
    rec2 = INV.line_rec(name, d, fm, mn, flag, uid if not hasattr(uid, '__next__') else list(uid), dev, None, col=col)
    return dict(line=name, dev=dev, rows=rec['rows'], scans=rec['scans'], two=rec['two'], old=rec['F'], new=rec2['F'])


def cmd_neg():
    import crit_rate as CR
    import intervals_and_negatives as INV
    import tail_proof as TP
    import ff_table as FT
    FC = fc_module()
    res = dict(lines=[], cut=[], cut_false=[], hard_rows=[], checks={})
    # car lines, single scan: Fc of the answered rows of ours_uf3 (final_calibrated.ours_single)
    fc1, fc3 = [], []
    for b in FC.SETS:
        d1, _ = FC.ours_single(b)
        fc1.append(d1.assign(set=b)[['set', 'seq', 'frame', 'own', 'F', 'Fc']])
        d3, _ = ufa3_rows(FC, b)
        fc3.append(d3.assign(set=b)[['set', 'seq', 'frame', 'own', 'F', 'Fc']])
    fc1, fc3 = pd.concat(fc1, ignore_index=True), pd.concat(fc3, ignore_index=True)
    for meth, fcx, lines in (('ours_uf', fc1, (('Car control (six sets)', 'control'),
                                                ('Car outside the map (six sets), > 50 m', 'outside'))),
                             ('ours_ufa', fc3, (('Car control (six sets), accumulated', 'control'),
                                                ('Car outside the map (six sets), > 120 m, accumulated', 'outside')))):
        L = TP.lines(meth)
        for nm, pre in lines:
            d = CR.lab_frame(pd.concat([L[k] for k in L if k.startswith(pre)], ignore_index=True))
            d['own'] = d['kind'] != 'control'
            m = d.merge(fcx, on=['set', 'seq', 'frame', 'own'], how='left')
            assert len(m) == len(d)
            res['lines'].append(_fc_line(INV, nm, d, TP.false_mask(d), np.minimum(d['S'], d['G']).to_numpy(float),
                                         m['F'].to_numpy(float), m['Fc'].to_numpy(float),
                                         list(zip(d['data'], d['seq'], d['frame'])), 'test'))
    # Road Trip city route > 200 m, single scan: Fc of ff_table.rt_single (audit views)
    L = TP.lines('ours_uf')
    d = CR.lab_frame(L['rt city'])
    x = CR.lab_frame(FT.rt_single())
    x = x[x['set'] == 'rt_glen'][['seq', 'frame', 'F', 'Fc', 'acc']]
    x['Fc'] = np.where(x['acc'].to_numpy(bool), x['Fc'], np.nan)
    m = d.merge(x[['seq', 'frame', 'F', 'Fc']], on=['seq', 'frame'], how='left')
    assert len(m) == len(d)
    res['lines'].append(_fc_line(INV, 'Road Trip city route, > 200 m', d, TP.false_mask(d),
                                 np.minimum(d['S'], d['G']).to_numpy(float), m['F'].to_numpy(float),
                                 m['Fc'].to_numpy(float), list(zip(d['seq'], d['frame'])), 'development area'))
    for nm, k, dev in (('Road Trip farm on the freeway map, > 200 m', 'rt farm on freeway', 'test'),
                       ('Joint maps without the own map, development', 'joint dev', 'development'),
                       ('Joint maps without the own map, test', 'joint test', 'test')):
        d = L[k]
        mn = np.minimum(d['S'], d['G']).to_numpy(float)
        k2 = int((TP.false_mask(d) & (mn >= 3 - 1e-12)).sum())
        res['lines'].append(dict(line=nm, dev=dev, rows=len(d), two=dict(k=k2), old=None, new=None,
                                 note='no object count stored; two tests give %d false answers, so every third test '
                                      'gives at most %d' % (k2, k2)))
    # hard queries, six car sets and five Road Trip routes (F of final_f/tables/hard.json; Fc with the F tail of the
    # map the F was made with: f3 map views of the car map, audit views of the Road Trip map)
    H = INV.hard_frames()
    Fc = np.full(len(H), np.nan)
    for i in np.flatnonzero(np.isfinite(H['F'].to_numpy(float))):
        r = H.iloc[i]
        if str(r['set']).startswith('rt_'):
            z = dict(np.load(DEMOS / 'fp_audit' / 'obj' / f"{r['mkey']}_views.npz"))
            v = MS.view_statistics(dict(z, obj=z['split'][..., 1]))
            ok = np.isfinite(v['best'])
            to = MS.object_tail(dict(best=v['best'][ok], obj=v['obj'][ok]))
        else:
            to = FC.car_tails(r['data'], 'f3', r['mkey'])['to']
        Fc[i] = float(fc_from_F([r['F']], to)[0])
        res['hard_rows'].append(dict(set=r['set'], mkey=r['mkey'], S=float(r['S']), G=float(r['G']), F=float(r['F']),
                                     Fc=Fc[i]))
    for nm, sel, dev in (('Hard queries, six car sets (place taken out)', ~H['set'].str.startswith('rt_'), 'test'),
                         ('Hard queries, Road Trip five routes (place taken out)', H['set'].str.startswith('rt_'),
                          'short road: development route; four locked routes')):
        g = H[sel].reset_index(drop=True)
        res['lines'].append(_fc_line(INV, nm, g, g['has'].to_numpy(bool), np.minimum(g['S'], g['G']).to_numpy(float),
                                     g['F'].to_numpy(float), Fc[sel.to_numpy()], list(g['uid']), dev, col='b'))
    # hard city route (hard_city.evaluate; single scan with the audit views of rt_glen_map; accumulated with the
    # accumulated map views of the night run, ff_rt.tails)
    import hard_city as HC
    import ff_rt
    z = dict(np.load(DEMOS / 'fp_audit' / 'obj' / 'rt_glen_map_views.npz'))
    v = MS.view_statistics(dict(z, obj=z['split'][..., 1]))
    ok = np.isfinite(v['best'])
    to_single = MS.object_tail(dict(best=v['best'][ok], obj=v['obj'][ok]))
    to_acc = ff_rt.tails(ff_rt.N.routes()['glen'])['to']
    for mode, to in (('single', to_single), ('acc', to_acc)):
        hc = pd.DataFrame(HC.evaluate(mode, True))
        hc['grp'], hc['stat'], hc['data'], hc['mkey'] = 'rt_glen', 'rt_final_20', 'boreas', 'rt_glen_map'
        if 'b' not in hc:
            hc['b'] = np.nan
        has = hc['has'].to_numpy(bool)
        F3 = np.where(has, hc['F'].to_numpy(float), np.nan)
        Fc_h = np.where(has, fc_from_F(np.nan_to_num(F3, nan=0.0), to), np.nan)
        for dr in ('all', 'same', 'opposite'):
            g = hc if dr == 'all' else hc[hc['direction'] == dr]
            if not len(g):
                continue
            k = g.index.to_numpy()
            gg = g.reset_index(drop=True)
            rec = _fc_line(INV, f'Hard queries, Road Trip city route, {mode}, {dr} (place taken out)', gg,
                           has[k], np.minimum(gg['S'], gg['G']).to_numpy(float), F3[k], Fc_h[k], list(gg['uid']),
                           'development area', col='b')
            res['lines'].append(rec)
    # Road Trip city route > 200 m, accumulated, repair A (rt_ours_ufa3 with final_calibrated.rt_acc_rows)
    a = FC.rt_acc_rows(res['checks'])
    k = ((a['set'] == 'rt_glen') & (a['d_map'] > 200)).to_numpy()
    res['lines'].append(dict(line='Road Trip city route, > 200 m, accumulated, repair A', dev='development area',
                             rows=int(k.sum()), two=dict(k=int(a['accept2'].to_numpy(bool)[k].sum())),
                             old=dict(k=int(a['acc_old'].to_numpy(bool)[k].sum())),
                             new=dict(k=int(a['acc_new'].to_numpy(bool)[k].sum()))))
    # cut maps (cut_map.evaluate: decide_f now returns the Fc decision; old = two & F >= 3.7)
    import cut_map as CM
    for ds in ('nclt', 'glen'):
        q = pd.read_pickle(CM.OUT / f'queries_{ds}.pkl')
        for Lc in CM.LENGTHS:
            cfg = f'{ds}_c{Lc}'
            gm = CM.geometry(cfg, q)
            cl = CM.klass(gm)
            for mode in ('single', 'acc'):
                e = CM.evaluate(cfg, mode, q)
                if e is None:
                    continue
                d = pd.concat([e[0].reset_index(drop=True), gm.reset_index(drop=True)], axis=1)
                d['cls'] = cl
                if mode == 'acc':
                    d.loc[(d['cls'] == 'out') & (d['d_lm'] > CM.STRICT_ACC), 'cls2'] = 'out_strict'
                two = d['two'].to_numpy(bool)
                old = ok_old(two, d['F'].to_numpy(float))
                new = d['three'].to_numpy(bool)
                te, re_ = d['te'].to_numpy(float), d['re'].to_numpy(float)
                for dr in (('same', 'opposite') if ds == 'glen' else ('all',)):
                    kd = np.ones(len(d), bool) if dr == 'all' else (d['direction'] == dr).to_numpy()
                    for c in ('out', 'out_strict', 'lm_lt50_kf_ge50', 'b30_50', 'b15_30', 'lt15'):
                        kc = kd & ((d['cls2'] == c).to_numpy() if c == 'out_strict' and 'cls2' in d else
                                   (d['cls'] == c).to_numpy())
                        if c == 'out_strict' and 'cls2' not in d:
                            continue
                        rec = dict(cfg=cfg, mode=mode, direction=dr, cls=c, n=int(kc.sum()))
                        for nm, acc in (('two', two), ('old', old), ('new', new)):
                            f = acc & kc & (te <= 2) & (re_ <= 5)
                            w = acc & kc & (te > 15)
                            rec[nm] = dict(tp=int(f.sum()), fp=int((acc & kc & ~f).sum()), w=int(w.sum()))
                        res['cut'].append(rec)
                    cut = kd & (d['cls'] != 'kept').to_numpy() & (two | new | old) & (te > 15)
                    for i in np.flatnonzero(cut):
                        r = d.iloc[i]
                        res['cut_false'].append(dict(cfg=cfg, mode=mode, direction=dr, cls=r['cls'], seq=r['seq'],
                                                     uid=str(r['uid']), te=float(r['te']), S=float(r['S']),
                                                     G=float(r['G']), F=float(r['F']), two=bool(two[i]),
                                                     old=bool(old[i]), new=bool(new[i])))
                print(cfg, mode, 'done', flush=True)
    save('neg', res)
    for r in res['lines']:
        print(r['line'], r.get('rows'), (r['two'] or {}).get('k'), (r['old'] or {}).get('k'),
              (r['new'] or {}).get('k'), flush=True)


# ---- item 5 ----------------------------------------------------------------------------------------------------------
# Item 5 of the brief: robustness tables. Old decision rebuilt as two tests & F >= 3.7 (or two tests where the
# source used two); the old scripts' decide_f / decide_rows return the Fc decision since 2026-12-29.
MAIN5 = Path('/home/leonard/git/ellipse-recog')
OUT5 = MAIN5 / 'data' / 'work' / 'fc_recount' / 'item5'
L3_5 = 3.0
F_OLD = 3.7
for _p in ('src', 'scripts/proof', 'scripts/lidar_benchmarks', 'scripts/kitti_baselines'):
    if str(MAIN5 / _p) not in sys.path:
        sys.path.insert(0, str(MAIN5 / _p))


def _save5(name, obj):
    OUT5.mkdir(parents=True, exist_ok=True)
    (OUT5 / f'{name}.json').write_text(json.dumps(obj, indent=1, default=float))


def _cls5(acc, own, te, re):
    """TP / FP / W among own queries; control answers apart."""
    acc, own = np.asarray(acc, bool), np.asarray(own, bool)
    te, re = np.asarray(te, float), np.asarray(re, float)
    tp = acc & own & (te <= 2) & (re <= 5)
    fp = acc & own & ~tp
    w = fp & ~(te <= 15)
    return dict(tp=int(tp.sum()), fp=int(fp.sum()), w=int(w.sum()), own=int(own.sum()),
                controls=int((~own).sum()), control_answers=int((acc & ~own).sum()))


def _mn_redirect():
    """map_null with the map-only files read from the main checkout and its caches written to OUT5 only."""
    import map_null as MN
    if not getattr(MN, '_fc5', False):
        main_out = MN.OUT
        MN.srcdir = lambda name=None: main_out / f"src_{MN.WINDOW_MODES.get(MN.MODE['name'] if name is None else name, MN.MODE['name'] if name is None else name)}"
        MN.OUT = OUT5 / 'map_null_cache'
        MN._BG.clear()
        MN._fc5 = True
    return MN


# ---- key ablation ---------------------------------------------------------------------------------------------------
KA_WT = MAIN5 / '.claude' / 'worktrees' / 'agent-a1bcf38ba4bcc29f1'
KA_FINAL = Path('/media/leonard/T9/ellipse-recog/key_ablation_final')
KA_FIRST = Path('/media/leonard/T9/ellipse-recog/key_ablation')


def item5_keys_final():
    """tab:keys (key_ablation_final.md 4) was already decided with Fc (variant V3 of f_from_map, = final design).
    Check: decide again with ellipse_recog.core.map_statistics (object_tail / f_tail / decide_f) from the stored rows
    and the stored per-key map-only files, compare with eval_final.json; old rule (F >= 3.7) beside."""
    from ellipse_recog.core import map_statistics as MS
    sys.path.insert(0, str(KA_WT / 'scripts' / 'key_ablation'))
    import common as C                       # read only: truth of the query sets
    ev = {(r['qset'], r['step'], r['variant']): r for r in json.loads((KA_FINAL / 'eval_final.json').read_text())}
    res, mism = [], 0
    truth = {}
    for (qs, step, var), e in sorted(ev.items()):
        z = np.load(KA_FINAL / 'null' / f'{qs}_{var}.npz')
        v = MS.view_statistics({k: z[k] for k in z.files})
        ok = np.isfinite(v['best'])
        tb, tl = MS.tail_model(v['best'][ok]), MS.tail_model(v['lead'][ok])
        to = MS.object_tail({k: x[ok] for k, x in v.items()})
        rows = [json.loads(x) for x in (KA_FINAL / 'runs' / qs / step / f'{var}.jsonl').read_text().splitlines() if x.strip()]
        has = np.array([r.get('est') is not None and r.get('lm_pick') is not None for r in rows])
        s = np.array([float(r['lm_score'][int(r['lm_pick'])]) if h else -np.inf for r, h in zip(rows, has)])
        g = np.array([float(r['lm_margin']) if h else -np.inf for r, h in zip(rows, has)])
        o = np.array([float(r['lm_obj'][int(r['lm_pick'])]) if h else 0.0 for r, h in zip(rows, has)])
        S, G, O, F, Fc, ans = MS.decide_f(s, g, o, tb, tl, to)
        two = has & (S >= L3_5) & (G >= L3_5)
        new, old = has & ans, two & (F >= F_OLD)
        if step.startswith('x'):
            own = np.zeros(len(rows), bool)
            te = re = np.full(len(rows), np.nan)
        else:
            if qs not in truth:
                truth[qs] = C.truth(qs)[0]
            T = truth[qs]
            te, re = np.full(len(rows), np.inf), np.full(len(rows), np.inf)
            for k, r in enumerate(rows):
                if r.get('est') is None:
                    continue
                E = np.asarray(r['est']).reshape(4, 4)
                te[k] = np.linalg.norm(E[:3, 3] - T[k][:3, 3])
                re[k] = np.degrees(np.arccos(np.clip((np.trace(E[:3, :3].T @ T[k][:3, :3]) - 1) / 2, -1, 1)))
            own = np.ones(len(rows), bool)
        cn, co = _cls5(new, own, te, re), _cls5(old, own, te, re)
        stored = (dict(control_answers=e['control3']) if step.startswith('x') else
                  dict(tp=e['found3'], fp=e['fp3'], w=e['wrong3']))
        same = all(cn[k] == v_ for k, v_ in stored.items())
        mism += int(not same)
        res.append(dict(qset=qs, step=step, variant=var, new=cn, old_F37=co, stored_eval_final=stored,
                        new_equals_stored=same))
    out = dict(cells=res, cells_differing_from_eval_final=mism)
    _save5('keys_final', out)
    return out


def item5_keys_first():
    """tab:fc-keys (first study, docs/key_ablation.md): rows and map-only files without object counts."""
    rows_obj = 0
    nrows = 0
    for f in sorted((KA_FIRST / 'runs').rglob('*.jsonl')):
        nrows += 1
        r = json.loads(f.open().readline())
        rows_obj += int('lm_obj' in r)
    nulls = sorted((KA_FIRST / 'null').glob('*.npz'))
    null_obj = sum(int('obj' in np.load(p).files) for p in nulls)
    out = dict(run_files=nrows, run_files_with_lm_obj=rows_obj, null_files=len(nulls), null_files_with_obj=null_obj,
               recount_possible=bool(rows_obj == nrows and null_obj == len(nulls)))
    _save5('keys_first', out)
    return out


# ---- value sensitivity ----------------------------------------------------------------------------------------------
def item5_values():
    """tab:values (sensitivity.md; kb 19): every cell again from the stored rows and the stored view files of the
    variant (thresholds of the changed map's own views); new decision beside the old one; largest TP change at the
    inner steps per value, old and new."""
    import sensitivity as SE
    import tilt_test as TT
    from lc_eval import rot_deg
    P = {s: TT.dataset(s).poses(TT.SETS[s]['seq']) for s in ('nclt', 'mulran')}
    stored = {(c['var'], str(c['val']), c['set']): c for c in json.loads((SE.OUT / 'summary.json').read_text())['cells']}
    cache = {}

    def cell(var, val, sname):
        side = 'default' if var == 'default' else SE.VARIANTS[var][3]
        rvar, rval = (var, val) if side in ('default', 'query', 'map', 'decision') else ('default', 'default')
        vvar, vval = (var, val) if side in ('default', 'query', 'map') else ('default', 'default')
        kw = {}
        if side in ('decision', 'stats'):
            kw = {'views.top': dict(top=int(val)), 'views.other': dict(other=float(val)), 'stats.drop': dict(drop=float(val)),
                  'stats.q': dict(q=float(val))}[SE.VARIANTS[var][0]]
        out = {}
        for kind in ('own', 'ctl'):
            rows = SE.load_rows(rvar, rval, sname, kind)
            vf = SE.views_file(vvar, vval, sname, kind)
            if rows is None or vf is None:
                return None
            ck = (str(vf), json.dumps(kw, sort_keys=True))
            if ck not in cache:
                cache[ck] = SE.statistics(np.load(vf), **kw)
            st = cache[ck]
            d = SE.decide(rows, st)                       # d['acc']: Fc decision (decide_f) or two tests without obj
            third = st['to'] is not None
            old = d['acc2'] & (np.nan_to_num(d['F'], nan=-np.inf) >= F_OLD) if third else d['acc2']
            te, re = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
            for k, r in enumerate(rows):
                if r['est'] is None or kind == 'ctl':
                    continue
                E = np.asarray(r['est']).reshape(4, 4)
                Tg = P[sname][int(r['frame'])]
                te[k] = float(np.linalg.norm(E[:3, 3] - Tg[:3, 3]))
                re[k] = rot_deg(E[:3, :3].T @ Tg[:3, :3])
            own = np.full(len(rows), kind == 'own')
            out[kind] = dict(new=_cls5(d['acc'], own, te, re), old=_cls5(old, own, te, re), third=third)
        return dict(new=dict(tp=out['own']['new']['tp'], fp=out['own']['new']['fp'], w=out['own']['new']['w'],
                             control_answers=out['ctl']['new']['control_answers']),
                    old=dict(tp=out['own']['old']['tp'], fp=out['own']['old']['fp'], w=out['own']['old']['w'],
                             control_answers=out['ctl']['old']['control_answers']),
                    third_own=out['own']['third'], third_ctl=out['ctl']['third'])

    cells, mism = {}, []
    todo = [('default', 'default')] + [(var, v) for var in SE.ORDER for v in SE.VARIANTS[var][2]]
    for var, v in todo:
        for s in ('nclt', 'mulran'):
            c = cell(var, v, s)
            if c is None:
                continue
            cells[(var, str(v), s)] = c
            st = stored.get((var, str(v), s))
            if st is not None:
                ok = (c['old']['tp'] == st['found'] and c['old']['fp'] == st['near'] + st['wrong']
                      and c['old']['w'] == st['wrong'] and c['old']['control_answers'] == st['control_answers'])
                if not ok:
                    mism.append(dict(var=var, val=v, set=s, old=c['old'], stored=dict(
                        found=st['found'], near=st['near'], wrong=st['wrong'], control=st['control_answers'])))
            else:
                mism.append(dict(var=var, val=v, set=s, note='no stored cell'))
    sens = {}
    for var in SE.ORDER:
        inner = SE.VARIANTS[var][2][1:3]
        e = {}
        for tag in ('old', 'new'):
            big = {}
            fa = 0
            for s in ('nclt', 'mulran'):
                b0 = cells[('default', 'default', s)][tag]['tp']
                rel = [(cells[(var, str(v), s)][tag]['tp'] - b0) / b0 for v in inner if (var, str(v), s) in cells]
                big[s] = max(rel, key=abs) if rel else None
                fa += sum(cells[(var, str(v), s)][tag]['w'] + cells[(var, str(v), s)][tag]['control_answers']
                          for v in SE.VARIANTS[var][2] if (var, str(v), s) in cells)
            e[tag] = dict(inner_nclt_pct=None if big['nclt'] is None else 100 * big['nclt'],
                          inner_mulran_pct=None if big['mulran'] is None else 100 * big['mulran'], false_all_steps=fa)
        sens[var] = e
    out = dict(cells=[dict(var=k[0], val=k[1], set=k[2], **c) for k, c in cells.items()], old_mismatch=mism,
               sensitivity=sens, cells_without_obj=[f'{k}' for k, c in cells.items() if not (c['third_own'] and c['third_ctl'])])
    _save5('values', out)
    return out


# ---- Venman with our own detector (row B) ---------------------------------------------------------------------------
FMN = MAIN5 / 'data' / 'work' / 'demos' / 'baseline_scale' / 'forest_mapnull'


def item5_venman_own():
    """forest_map_rule.md 4, row B. Rows (s, g, te, re, answer) and map-only files (scores) are stored WITHOUT object
    counts. With objects as the only landmark type the object count equals the count (o = s for the query,
    obj = score for every view hypothesis; confirmed for row A in f_forests_scale.md 2), so F and Fc are derived with
    obj := score. Old rule here = the stored two-test answer."""
    from ellipse_recog.core import map_statistics as MS
    files = [p for p in sorted(FMN.glob('wpb-car_*.jsonl')) if 'q04_m03' not in p.stem]
    acc = {'two': [], 'two_stored': [], 'new': [], 'old37': []}
    te_all, re_all, maxdS = [], [], 0.0
    for f in files:
        meta = json.loads(f.with_suffix('.meta.json').read_text())
        z = dict(np.load(FMN / 'mapstep' / f'{meta["map"]}.npz'))
        z['obj'] = z['score']
        v = MS.view_statistics(z)
        ok = np.isfinite(v['best'])
        tb, tl = MS.tail_model(v['best'][ok]), MS.tail_model(v['lead'][ok])
        to = MS.object_tail({k: x[ok] for k, x in v.items()})
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        s = np.array([r.get('s', -np.inf) if r.get('s') is not None else -np.inf for r in rows], float)
        g = np.array([r.get('g', -np.inf) if r.get('g') is not None else -np.inf for r in rows], float)
        has = np.isfinite(s)
        S, G, O, F, Fc, ans = MS.decide_f(np.where(has, s, -np.inf), np.where(has, g, -np.inf), np.where(has, s, 0.0),
                                          tb, tl, to)
        Ss = np.array([r.get('S', 0.0) for r in rows], float)
        maxdS = max(maxdS, float(np.max(np.abs(np.where(has, S - Ss, 0.0)))))
        two = has & (S >= L3_5) & (G >= L3_5) & (int(ok.sum()) >= MS.MIN_VIEWS)
        acc['two'].append(two)
        acc['two_stored'].append(np.array([bool(r.get('answer')) for r in rows]))
        acc['new'].append(two & ans)
        acc['old37'].append(two & (F >= F_OLD))
        te_all.append([r.get('te', np.nan) for r in rows])
        re_all.append([r.get('re', np.nan) for r in rows])
    te, re = np.concatenate(te_all).astype(float), np.concatenate(re_all).astype(float)
    own = np.ones(len(te), bool)
    out = {k: _cls5(np.concatenate(v), own, te, re) for k, v in acc.items()}
    out['two_equals_stored_answer'] = bool(np.array_equal(np.concatenate(acc['two']), np.concatenate(acc['two_stored'])))
    out['max_abs_S_vs_stored'] = maxdS
    out['pairs'] = [f.stem for f in files]
    _save5('venman_own', out)
    return out


# ---- type label removed (no_type.md) --------------------------------------------------------------------------------
def item5_no_type():
    import no_type as NT
    ms = {(v, k): NT.map_stats(v, k) for v in ('default', 'one') for k in NT.MAPS if NT.src_file(v, k).exists()}
    d = NT.label(NT.decide(NT.load_res(), ms))          # d['acc']: Fc decision; d['F']: F
    d['old'] = d['acc2'].to_numpy(bool) & (d['F'].to_numpy(float) >= F_OLD)
    stored = json.loads((NT.OUT / 'summary.json').read_text())['tables']
    res = []
    for (sname, var), g in d.groupby(['set', 'variant']):
        own = (g['kind'] == 'own').to_numpy()
        cn = _cls5(g['acc'], own, g['te'], g['re'])
        co = _cls5(g['old'], own, g['te'], g['re'])
        st = next(t for t in stored if t['set'] == sname and t['variant'] == var)
        same = (co['tp'] == st['found'] and co['fp'] == st['near'] + st['wrong'] and co['w'] == st['wrong']
                and co['control_answers'] == st['control_answers'])
        res.append(dict(set=sname, variant=var, new=cn, old=co, old_equals_stored=same))
    _save5('no_type', res)
    return res


# ---- tilt (tilt_test.md) --------------------------------------------------------------------------------------------
def item5_tilt():
    import tilt_test as TT
    _mn_redirect()
    d = TT.label(TT.decide(TT.load_res()))                # decide_rows: S, G, F, Fc, acc (Fc decision)
    two = d['est'].notna().to_numpy() & (d['S'].to_numpy(float) >= L3_5) & (d['G'].to_numpy(float) >= L3_5)
    F = d['F'].to_numpy(float)
    to_ = d['two_only'].to_numpy(bool)
    d['old'] = np.where(to_, d['acc'].to_numpy(bool), two & (np.nan_to_num(F, nan=-np.inf) >= F_OLD))
    stored = json.loads((TT.OUT / 'summary.json').read_text())['tables']
    res, mism = [], 0
    for (sname, row, form), g in d.groupby(['set', 'row', 'form']):
        st = {(t['axis'], float(t['tilt'])): t for t in stored[f'{sname}/{row}/{form}']}
        for (axis, t), h in g.groupby(['axis', 'tilt'], sort=False):
            own = (h['kind'] == 'own').to_numpy()
            cn, co = _cls5(h['acc'], own, h['te'], h['re']), _cls5(h['old'], own, h['te'], h['re'])
            s_ = st[(axis, float(t))]
            same = (co['tp'] == s_['found'] and co['fp'] == s_['near'] + s_['wrong'] and co['w'] == s_['wrong']
                    and co['control_answers'] == s_['control_answers'])
            mism += int(not same)
            res.append(dict(set=sname, row=row, form=form, axis=axis, tilt=float(t), new=cn, old=co,
                            old_equals_stored=same, control_two_tests_only=bool(h.loc[~own, 'two_only'].any())))
    out = dict(cells=res, old_mismatch=mism)
    _save5('tilt', out)
    return out


# ---- maps from poses with errors (pose_error_map.md) ----------------------------------------------------------------
def item5_pose_error():
    import pose_error_map as PE
    import tilt_test as TT
    truth = {s: TT.dataset(s).poses(TT.SETS[s]['seq']) for s in PE.SETS}
    mapP = {key: PE.map_source(key)[3] for key in PE.KEYS}
    stored = {(r['model'], r['key'], r['row']): r for r in json.loads((PE.BIG / 'summary.json').read_text())['rows']}
    res, mism = [], 0
    for m, _, _ in PE.MODELS:
        for key, (data, sname, kind) in PE.KEYS.items():
            if not PE.pose_file(m, key).exists():
                continue
            Q = np.load(PE.pose_file(m, key))['Q']
            for row in ('single', 'acc'):
                d, st = PE.evaluate(m, key, row, truth[sname], (mapP[key], Q))
                if d is None:
                    continue
                old = d['two'].to_numpy(bool) & (d['F'].to_numpy(float) >= F_OLD)
                own = np.full(len(d), kind == 'own')
                cn, co = _cls5(d['three'], own, d['te'], d['re']), _cls5(old, own, d['te'], d['re'])
                s_ = stored.get((m, key, row))
                if kind == 'own':
                    f_, n_, w_, _ = s_['three']
                    same = (co['tp'] == f_ and co['fp'] == n_ + w_ and co['w'] == w_)
                else:
                    same = co['control_answers'] == s_['answers3']
                mism += int(not same)
                res.append(dict(model=m, key=key, set=sname, kind=kind, row=row, new=cn, old=co, old_equals_stored=same))
    out = dict(cells=res, old_mismatch=mism)
    _save5('pose_error', out)
    return out



def cmd_item5():
    """fc_recount.py item5 [name ...]: keys_final keys_first values venman_own no_type tilt pose_error (default all)."""
    fn = {k[len('item5_'):]: v for k, v in dict(globals()).items() if k.startswith('item5_')}
    for name in (sys.argv[2:] or list(fn)):
        r = fn[name]()
        print(name, json.dumps(r, default=float)[:3000], flush=True)


# ---- tables ----------------------------------------------------------------------------------------------------------
def _n(x):
    return f'{x:,}'


def item5_tables():
    def ld(n):
        f = OUT5 / f'{n}.json'
        return json.loads(f.read_text()) if f.exists() else None

    f = lambda x: f"{_n(x['tp'])} / {_n(x['fp'])} ({_n(x['w'])})"  # noqa: E731
    L = []
    k = ld('keys_final')
    if k:
        L += ['## Item 5a: key ablation (tab:keys)', '', f"Decided again with Fc from the stored rows and per-key map "
              f"files: {len(k['cells']) - k['cells_differing_from_eval_final']} of {len(k['cells'])} cells equal the "
              f"stored eval_final.json (already the final decision).", '']
    k = ld('keys_first')
    if k:
        L += [f"First key ablation (tab:fc-keys): run files with lm_obj {k['run_files_with_lm_obj']} of {k['run_files']}, "
              f"map-only files with obj {k['null_files_with_obj']} of {k['null_files']}: no recount possible.", '']
    v = ld('values')
    if v:
        L += ['## Item 5b: value sensitivity (tab:values)', '',
              f"Old cells reproduced: mismatches {len(v['old_mismatch'])}.", '',
              '| Value | inner step, largest TP change NCLT % (hand-set -> final) | MulRan % | W + control answers over all '
              'steps (hand-set -> final) |', '|---|---|---|---|']
        p = lambda x: '-' if x is None else f'{x:+.1f}'  # noqa: E731
        for var, e in v['sensitivity'].items():
            L.append(f"| {var} | {p(e['old']['inner_nclt_pct'])} -> {p(e['new']['inner_nclt_pct'])} | "
                     f"{p(e['old']['inner_mulran_pct'])} -> {p(e['new']['inner_mulran_pct'])} | "
                     f"{e['old']['false_all_steps']} -> {e['new']['false_all_steps']} |")
        L += ['', '| Value | step | set | hand-set: TP / FP (W) | final | control answers (hand-set / final) |',
              '|---|---|---|---|---|---|']
        for c in v['cells']:
            L.append(f"| {c['var']} | {c['val']} | {c['set']} | {f(c['old'])} | {f(c['new'])} | "
                     f"{c['old']['control_answers']} / {c['new']['control_answers']} |")
        L.append('')
    x = ld('venman_own')
    if x:
        L += ['## Item 5c: Venman, own detector (row B; derived o = s)', '',
              f"Two tests (stored answer reproduced: {x['two_equals_stored_answer']}): {f(x['two'])}; hand-set "
              f"F >= 3.7: {f(x['old37'])}; final: {f(x['new'])}.", '']
    x = ld('no_type')
    if x:
        L += ['## Item 5d: type label removed (no_type.md)', '', '| Set | variant | hand-set | final | old reproduced |',
              '|---|---|---|---|---|']
        for r in x:
            L.append(f"| {r['set']} | {r['variant']} | {f(r['old'])} | {f(r['new'])} | {r['old_equals_stored']} |")
        L.append('')
    x = ld('tilt')
    if x:
        L += ['## Item 5e: tilt (tilt_test.md)', '', f"Old cells reproduced: mismatches {x['old_mismatch']}.", '',
              '| Set | row | form | axis | tilt (deg) | hand-set | final | control answers (hand-set / final) |',
              '|---|---|---|---|---|---|---|---|']
        for r in x['cells']:
            L.append(f"| {r['set']} | {r['row']} | {r['form']} | {r['axis']} | {r['tilt']:g} | {f(r['old'])} | "
                     f"{f(r['new'])} | {r['old']['control_answers']} / {r['new']['control_answers']} |")
        L.append('')
    x = ld('pose_error')
    if x:
        L += ['## Item 5f: maps from poses with errors (pose_error_map.md)', '',
              f"Old cells reproduced: mismatches {x['old_mismatch']}.", '',
              '| Model | map | row | hand-set | final | control answers (hand-set / final) |', '|---|---|---|---|---|---|']
        for r in x['cells']:
            if r['kind'] == 'own':
                L.append(f"| {r['model']} | {r['key']} | {r['row']} | {f(r['old'])} | {f(r['new'])} | |")
            else:
                L.append(f"| {r['model']} | {r['key']} (control) | {r['row']} | | | "
                         f"{r['old']['control_answers']} / {r['new']['control_answers']} of {r['old']['controls']} |")
        L.append('')
    return L


def cmd_tables():
    L = []
    c = load('check')
    if c:
        L += ['## Check of the method', '', '| Row | published | recomputed | equal |', '|---|---|---|---|']
        for k in c['published']:
            L.append(f"| {k} | {c['published'][k]} | {c['computed'][k]} | {c['equal'][k]} |")
        L.append('')
    s = load('scale')
    if s:
        nm = {'t_kitti00': 'KITTI 00', 't_dcc02': 'MulRan DCC02', 't_nclt0204': 'NCLT 2012-02-04', 'k13': 'k13 (dev)',
              'n0526': 'n0526 (dev)'}
        L += ['## Item 1: map-size study', '', f"Check of the earlier numbers against scale_stats.json: "
              f"{s['check']['compared'] - s['check']['differ']} of {s['check']['compared']} cells equal.", '',
              'Entries: TP / FP / W / answers in another part of the joint map.', '',
              '| Set | Step | rule 3, hand-set (F >= 3.7) | rule 3, final (Fc >= 3) | rule 2, hand-set | rule 2, final | '
              'rule 3, two tests | rule 2, two tests |', '|---|---|---|---|---|---|---|---|']
        f = lambda x: '-' if x is None else f"{_n(x['tp'])} / {_n(x['fp'])} / {_n(x['w'])} / {_n(x['other_part'])}"  # noqa: E731
        for r in s['rows']:
            if r['out_map']:
                continue
            L.append(f"| {nm[r['set']]} | {r['step']} | {f(r.get('r3_old'))} | {f(r.get('r3_new'))} | "
                     f"{f(r.get('r2_old'))} | {f(r.get('r2_new'))} | {f(r.get('r3_two'))} | {f(r.get('r2_two'))} |")
        L += ['', '| Set | Out-of-map step | queries | answers, two tests (home-map statistics) |', '|---|---|---|---|']
        for r in s['rows']:
            if r['out_map']:
                L.append(f"| {nm[r['set']]} | {r['step']} | {_n(r['n'])} | {r['r3_two_answers']} |")
        L.append('')
    o = load('odomap')
    if o:
        L += ['## Item 2: maps from odometry poses', '', '| Map, input mode | two tests | hand-set (F >= 3.7) | '
              'final (Fc >= 3) | controls: answers (two / hand-set / final) |', '|---|---|---|---|---|']
        f = lambda x: f"{_n(x['tp'])} / {_n(x['fp'])} / {_n(x['w'])}"  # noqa: E731
        for k, v in o['rows'].items():
            if not k.endswith('/all'):
                continue
            L.append(f"| {k[:-4]} | {f(v['two'])} | {f(v['old'])} | {f(v['new'])} | "
                     f"{v['two']['control_answers']} / {v['old']['control_answers']} / {v['new']['control_answers']} "
                     f"of {_n(v['two']['controls'])} |")
        L.append('')
    a = load('accum')
    if a:
        sets = list(a['car'])
        for truth in ('corrected', 'stored'):
            L += [f'## Item 3: earlier scans, stored odometry (ours_ufa3), {truth} truth', '',
                  '| Set | queries | earlier scans, hand-set | earlier scans, final | union, hand-set | union, final | '
                  'two tests |', '|---|---|---|---|---|---|---|']
            f = lambda x: (f"{_n(x['tp'])} / {_n(x['fp'])} / {_n(x['wrong_place'])}; ctl {x['control_answers']}")  # noqa: E731
            tot = {k: [] for k in ('acc_old', 'acc', 'union_old', 'union', 'acc_two')}
            for b in sets:
                r = a['car'][b]
                for k in tot:
                    tot[k].append(r[k][truth])
                L.append(f"| {b} | {_n(r['acc'][truth]['queries'])} | {f(r['acc_old'][truth])} | {f(r['acc'][truth])} | "
                         f"{f(r['union_old'][truth])} | {f(r['union'][truth])} | {f(r['acc_two'][truth])} |")
            T = {k: {c: sum(x[c] for x in v) for c in v[0]} for k, v in tot.items()}
            L.append(f"| total | {_n(T['acc']['queries'])} | {f(T['acc_old'])} | {f(T['acc'])} | {f(T['union_old'])} | "
                     f"{f(T['union'])} | {f(T['acc_two'])} |")
            L.append('')
    n = load('neg')
    if n:
        L += ['## Item 4: negative queries', '', '| Line | rows | false, two tests (places) | false, hand-set | '
              'false, final (Fc) |', '|---|---|---|---|---|']
        f = lambda x: '-' if x is None else (f"{x['k']} ({x['places']})" if 'places' in x else f"{x['k']}")  # noqa: E731
        for r in n['lines']:
            L.append(f"| {r['line']} | {_n(r['rows'])} | {f(r['two'])} | {f(r['old'])} | {f(r['new'])} |")
        L += ['', '### Cut maps (cut queries; TP / FP / W)', '', '| Config | mode | dir. | class | rows | two tests | '
              'hand-set | final |', '|---|---|---|---|---|---|---|---|']
        f = lambda x: f"{_n(x['tp'])} / {_n(x['fp'])} / {_n(x['w'])}"  # noqa: E731
        for r in n['cut']:
            L.append(f"| {r['cfg']} | {r['mode']} | {r['direction']} | {r['cls']} | {_n(r['n'])} | {f(r['two'])} | "
                     f"{f(r['old'])} | {f(r['new'])} |")
        L += ['', '### False answers of cut queries', '', '| Config | mode | class | query | te (m) | S | G | F | '
              'two | hand-set | final |', '|---|---|---|---|---|---|---|---|---|---|---|']
        for r in n['cut_false']:
            L.append(f"| {r['cfg']} | {r['mode']} | {r['cls']} | {r['seq']} / {r['uid']} | {r['te']:.0f} | {r['S']:.2f} | "
                     f"{r['G']:.2f} | {r['F']:.2f} | {r['two']} | {r['old']} | {r['new']} |")
        L += ['', '### Hard queries with an F (S, G >= 3)', '', '| Set | map | S | G | F | Fc |', '|---|---|---|---|---|---|']
        for r in n['hard_rows']:
            L.append(f"| {r['set']} | {r['mkey']} | {r['S']:.2f} | {r['G']:.2f} | {r['F']:.2f} | {r['Fc']:.2f} |")
        L.append('')
    L += item5_tables()
    (OUT / 'tables.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    {'check': cmd_check, 'scale': cmd_scale, 'odomap': cmd_odomap, 'accum': cmd_accum, 'neg': cmd_neg,
     'item5': cmd_item5, 'tables': cmd_tables}[sys.argv[1]]()
