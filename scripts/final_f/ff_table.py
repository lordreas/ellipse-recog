"""Tables of docs/final_design_f.md: the design with two tests (stored rows) against the design with the third test F
(docs/map_null.md section 17), per set; every false answer that remains. Evaluation only (reads the ground truth).

  ff_table.py car        six car test sets, single scan (ours_uf3) and accumulated query (ours_ufa3)
  ff_table.py rt1        Road Trip, single scan, per route and direction (object counts of the audit's re-run)
  ff_table.py rtacc      Road Trip, accumulated query with the A odometry, per route and direction
  ff_table.py odoa       accumulated car rows with repair A (--stored --sets sejong: check on the stored outputs)
  ff_table.py ctlcheck   control queries of klc, mlc, sejong: stored-odometry run against the stored rows, S / G / F
Outputs: data/work/demos/final_f/tables/*.md, *.json, rows/*.parquet (the new rows: ours_uf3, ours_ufa3).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ff  # noqa: E402
import map_null as MN  # noqa: E402
from ellipse_recog.core import map_statistics as MS  # noqa: E402

OUT = ff.OUT
TAB = OUT / 'tables'
NAMES = {'kgl': 'KITTI global localisation', 'klc': 'KITTI loop closure', 'mlc': 'MulRan loop closure',
         'mxs': 'MulRan across sessions', 'nclt': 'NCLT', 'sejong': 'MulRan Sejong', 'helipr': 'HeLiPR Town (held out)'}
NEW = {'ours_uf': 'ours_uf3', 'ours_ufa': 'ours_ufa3'}


def labels(te, re_, acc):
    lab = np.where((te <= 2) & (re_ <= 5), 'found', np.where(te <= 15, 'near', 'wrong'))
    return np.where(acc, lab, 'none')


def counts(lab, own):
    lab, own = np.asarray(lab), np.asarray(own, bool)
    return dict(found=int(((lab == 'found') & own).sum()), near=int(((lab == 'near') & own).sum()),
                wrong=int(((lab == 'wrong') & own).sum()), control=int(((lab != 'none') & ~own).sum()))


def check_rerun(info, where):
    """The re-run file must belong to the row (docs/proof/design_changes_review.md finding 1): every answered query
    re-run, with the stored count and lead. Raises otherwise; no table is made from a partial or foreign file."""
    bad = {k: info[k] for k in ('rerun', 's_equal', 'g_equal') if info[k] != info['answered']}
    if bad:
        raise ValueError(f'{where}: re-run file does not match the stored row ({info["answered"]} answered, {bad})')


def car_set(bench, meth):
    """Stored rows (two tests) and the re-decision with F: one row per stored query."""
    mode, mv, fmode = ff.MODE_OF[meth]
    if bench == 'sejong':
        import rows as R
        d = R.ours_sejong(meth).reset_index(drop=True)
        d['mkey'] = np.where(d['own'], 'ours_u_Sejong01', 'other')
        d['s'] = [(-np.inf if not isinstance(sc, list) or p is None or (isinstance(p, float) and np.isnan(p))
                   else float(sc[int(p)])) for sc, p in zip(d['lm_score'], d['lm_pick'])]
        d['g'] = pd.to_numeric(d['lm_margin'], errors='coerce').fillna(-np.inf).to_numpy()
    else:
        d = MN.rule_frame(bench, meth, mode, mv).reset_index(drop=True)
    d['seq'] = d['seq'].astype(str)
    d['frame'] = d['frame'].astype(int)
    files = sorted((OUT / 'q').glob(f'{bench}_{meth}.jsonl')) + sorted(          # re-runs with the stored odometry
        f for f in (OUT / 'q').glob(f'{bench}_{meth}_*.jsonl') if '_all_odo' not in f.name)
    q = pd.DataFrame([json.loads(x) for f in files for x in f.read_text().splitlines() if x.strip()])
    if not len(q):
        raise FileNotFoundError(f'no re-run file q/{bench}_{meth}*.jsonl')
    q['seq'] = q['seq'].astype(str)
    q = q.drop_duplicates(['seq', 'frame', 'own'])
    q['o'] = [float(ob[int(p)]) if isinstance(ob, list) and p is not None and not (isinstance(p, float) and np.isnan(p))
              else np.nan for ob, p in zip(q['lm_obj'], q['lm_pick'])]
    q['s_new'] = [float(sc[int(p)]) if isinstance(sc, list) and p is not None and not (isinstance(p, float) and np.isnan(p))
                  else np.nan for sc, p in zip(q['lm_score'], q['lm_pick'])]
    q['g_new'] = pd.to_numeric(q['lm_margin'], errors='coerce')
    d = d.merge(q[['seq', 'frame', 'own', 'o', 's_new', 'g_new']], on=['seq', 'frame', 'own'], how='left')
    acc = d['acc'].to_numpy(bool)
    info = dict(answered=int(acc.sum()), rerun=int((acc & d['s_new'].notna()).sum()),
                s_equal=int((acc & np.isclose(d['s_new'], d['s'])).sum()),
                g_equal=int((acc & np.isclose(d['g_new'], d['g'])).sum()))
    check_rerun(info, f'{bench}/{meth}')
    # the decision of the final-design method itself (map_null.decide_rows with the map files of mode f3 / f3_accrw:
    # S, G and F), on the answered rows; a map key without a map-only file: class "no_statistic" (never "removed")
    MN.set_mode(fmode)
    keys_missing = sorted(k for k in d.loc[acc, 'mkey'].dropna().unique() if MN.src(ff.DATA[bench], k) is None)
    nostat = acc & d['mkey'].isin(keys_missing).to_numpy()
    q2 = q.drop_duplicates(['seq', 'frame', 'own']).set_index(['seq', 'frame', 'own'])['lm_obj']
    sub = d[acc & ~nostat].copy()
    sub['lm_obj'] = [q2.get((r.seq, r.frame, r.own)) for r in sub.itertuples()]
    sub = MN.decide_rows(sub.rename(columns={'S': 'S_st', 'G': 'G_st'}), ff.DATA[bench], mv, third=True)
    MN.set_mode('')
    S, G, O, F = (np.zeros(len(d)) for _ in range(4))
    ok3 = np.zeros(len(d), bool)
    ii = d.index.get_indexer(sub.index)
    S[ii], G[ii], O[ii], F[ii], ok3[ii] = sub['S'], sub['G'], sub['O'], sub['F'], sub['acc']
    d['S3'], d['G3'], d['O'], d['F'] = S, G, O, F
    info['keys_missing'] = keys_missing
    info['max_abs_S'] = float(np.max(np.abs(S[ii] - d['S'].to_numpy(float)[ii]))) if len(ii) else 0.0
    info['max_abs_G'] = float(np.max(np.abs(G[ii] - d['G'].to_numpy(float)[ii]))) if len(ii) else 0.0
    info['no_object_count'] = int((acc & d['o'].isna()).sum())
    info['no_statistic'] = int(nostat.sum())
    d['acc3'] = acc & ~nostat & ok3
    te, re_ = d['te'].to_numpy(float), d['re'].to_numpy(float)
    d['lab2'] = labels(te, re_, acc)
    d['lab3'] = np.where(nostat, 'no_statistic', labels(te, re_, d['acc3'].to_numpy(bool)))
    return d, info


def cmd_car(a):
    TAB.mkdir(parents=True, exist_ok=True)
    (OUT / 'rows').mkdir(parents=True, exist_ok=True)
    res, lines, wrong = {}, [], []
    for bench in a.sets.split(','):
        for meth in ('ours_uf', 'ours_ufa'):
            d, info = car_set(bench, meth)
            if d is None:
                res[f'{bench}/{meth}'] = info
                lines.append(f'| {NAMES[bench]} | {meth} | not run | | | |')
                continue
            own = d['own'].to_numpy(bool)
            c2, c3 = counts(d['lab2'], own), counts(d['lab3'], own)
            lost = 100.0 * (c2['found'] - c3['found']) / max(c2['found'], 1)
            res[f'{bench}/{meth}'] = dict(info, queries=int(own.sum()), controls=int((~own).sum()), two=c2, three=c3,
                                          found_lost_pct=lost)
            lines.append(f"| {NAMES[bench]} | {'single' if meth == 'ours_uf' else 'accumulated'} | {int(own.sum())} | "
                         f"{c2['found']} / {c2['near']} / {c2['wrong']} / {c2['control']} | "
                         f"{c3['found']} / {c3['near']} / {c3['wrong']} / {c3['control']} | {lost:.2f} % |")
            for r in d[d['lab3'].isin(['wrong']) | (d['acc3'] & ~d['own'])].itertuples():
                wrong.append(dict(set=bench, row=NEW[meth], seq=r.seq, frame=int(r.frame), te=float(r.te),
                                  S=float(r.S3), G=float(r.G3), O=float(r.O), F=float(r.F)))
            for r in d[(d['lab2'] == 'wrong') & (d['lab3'] == 'none')].itertuples():
                res[f'{bench}/{meth}'].setdefault('removed_wrong', []).append(
                    dict(seq=r.seq, frame=int(r.frame), te=float(r.te), S=float(r.S3), G=float(r.G3), O=float(r.O),
                         F=float(r.F)))
            keep = ['own', 'seq', 'frame', 'mkey', 'te', 're', 's', 'g', 'o', 'S', 'G', 'S3', 'G3', 'O', 'F', 'acc',
                    'acc3', 'lab2', 'lab3']
            d[[c for c in keep if c in d]].to_parquet(OUT / 'rows' / f'{bench}_{NEW[meth]}.parquet')
            print(lines[-1], json.dumps(info), flush=True)
    md = ['| Set | Row | own queries | two tests: found / near / wrong / control answers | three tests (F >= 3.7) | found lost |',
          '|---|---|---|---|---|---|'] + lines
    (TAB / 'car.md').write_text('\n'.join(md) + '\n\nFalse answers that remain:\n' +
                                '\n'.join(json.dumps(w) for w in wrong) + '\n')
    old = json.loads((TAB / 'car.json').read_text()) if (TAB / 'car.json').exists() else {}
    old.update(res)
    (TAB / 'car.json').write_text(json.dumps(dict(old, remaining=wrong), indent=1, default=float))
    print('\n'.join(md))
    print('remaining false answers:', wrong)


# ---- Road Trip, single scan (audit re-run with the split counts; docs/fp_audit.md 7) -------------------------------
AUD = ff.AUD / 'obj'


def rt_single():
    with open(ff.AUD / 'frames.pkl', 'rb') as fh:
        f = pickle.load(fh)
    f = f[f['set'].str.startswith('rt_') & (f['row'] == 'ours_uf')].copy()
    out = []
    for key, g in f.groupby('mkey'):
        vf = AUD / f'{key}_views.npz'
        if not vf.exists():
            continue
        z = dict(np.load(vf))
        v = MS.view_statistics(dict(z, obj=z['split'][..., 1]))
        ok = np.isfinite(v['best'])
        tb, tl = (MS.tail_model(v[c][ok]) for c in ('best', 'lead'))
        to = MS.object_tail(dict(best=v['best'][ok], obj=v['obj'][ok]))
        parts = []
        for qd, gg in g.groupby('seq'):
            p = AUD / f'{key}__{qd}_q.npy'
            if not p.exists():
                continue
            arr = np.load(p)
            m = pd.DataFrame(dict(frame=arr[:, 0].astype(int), o=arr[:, 6], s_rerun=arr[:, 3]))
            parts.append(gg.merge(m, on='frame', how='left'))
        x = pd.concat(parts, ignore_index=True)
        acc = x['acc'].to_numpy(bool)
        S, G, O, F, Fc = (np.zeros(len(x)) for _ in range(5))
        ok3 = np.zeros(len(x), bool)
        if acc.any():                        # only the answered queries carry an object count (raises without one)
            S[acc], G[acc], O[acc], F[acc], Fc[acc], ok3[acc] = MS.decide_f(
                x['s'].to_numpy(float)[acc], x['g'].to_numpy(float)[acc], x['o'].to_numpy(float)[acc], tb, tl, to)
        x['S3'], x['G3'], x['O'], x['F'], x['Fc'] = S, G, O, F, Fc
        x['acc3'] = acc & ok3
        x['check_S'] = np.where(acc, np.abs(S - x['S'].to_numpy(float)), 0.0)
        x['lab3'] = np.where(x['acc3'], x['lab'], 'none')
        out.append(x)
    return pd.concat(out, ignore_index=True)


def rt_lines(x, lab2, lab3, title):
    lines = []
    for st, g in x.groupby('set'):
        for dr in ('same', 'opposite'):                 # per direction only, never one total
            h = g[g['direction'] == dr]
            if not len(h):
                continue
            c2 = {k: int((h[lab2] == k).sum()) for k in ('found', 'near', 'wrong')}
            c3 = {k: int((h[lab3] == k).sum()) for k in ('found', 'near', 'wrong')}
            lost = 100.0 * (c2['found'] - c3['found']) / max(c2['found'], 1)
            lines.append(f"| {st} | {dr} | {len(h)} | {c2['found']} / {c2['near']} / {c2['wrong']} | "
                         f"{c3['found']} / {c3['near']} / {c3['wrong']} | {lost:.2f} % |")
    return [f'**{title}**', '', '| Set | Direction | queries | before: found / near / wrong | after: found / near / wrong | found lost |',
            '|---|---|---|---|---|---|'] + lines


def cmd_rt1(a):
    TAB.mkdir(parents=True, exist_ok=True)
    x = rt_single()
    x = x[~x['set'].str.startswith('rt_farm_control')]
    md = rt_lines(x, 'lab', 'lab3', 'Road Trip, single scan (two tests -> three tests)')
    w = x[(x['lab3'] == 'wrong')]
    rem = [dict(set=r.set, seq=r.seq, frame=int(r.frame), te=float(r.te), S=float(r.S3), G=float(r.G3), O=float(r.O),
                F=float(r.F)) for r in w.itertuples()]
    out_map = x[x['d_map'] > 200]
    cal = dict(glen_out200_n=int((out_map['set'] == 'rt_glen').sum()),
               glen_out200_false2=int(((out_map['set'] == 'rt_glen') & (out_map['lab'] != 'none')).sum()),
               glen_out200_false3=int(((out_map['set'] == 'rt_glen') & (out_map['lab3'] != 'none')).sum()),
               max_abs_S_check=float(x['check_S'].max()), no_object_count=int((x['acc'] & x['o'].isna()).sum()))
    (TAB / 'rt1.md').write_text('\n'.join(md) + '\n\nremaining false answers: ' + json.dumps(rem) + '\n' + json.dumps(cal) + '\n')
    (TAB / 'rt1.json').write_text(json.dumps(dict(remaining=rem, calibration=cal), indent=1))
    x[['set', 'seq', 'frame', 'direction', 'd_map', 'te', 're', 's', 'g', 'o', 'S', 'G', 'O', 'F', 'acc', 'acc3', 'lab',
       'lab3']].to_parquet(OUT / 'rows' / 'rt_ours_uf3.parquet')
    print('\n'.join(md))
    print(rem, cal)


def cmd_rtacc(a):
    TAB.mkdir(parents=True, exist_ok=True)
    rs = [json.loads(x) for f in sorted((OUT / 'rt_acc').glob('*.jsonl')) for x in f.read_text().splitlines() if x.strip()]
    x = pd.DataFrame(rs)
    route = {'rt_short_map': 'rt_short', 'rt_glen_map': 'rt_glen', 'rt_l1204_map': 'rt_l1204', 'rt_farm_map': 'rt_farm',
             'rt_freeway_map': 'rt_freeway', 'rt_l0718_map': 'rt_l0718', 'rt_l0806_map': 'rt_l0806'}
    x['set'] = x['map'].map(route)
    with open(ff.AUD / 'frames.pkl', 'rb') as fh:
        f = pickle.load(fh)
    f = f[f['set'].str.startswith('rt_') & (f['row'] == 'ours_ufa')][['set', 'seq', 'stamp', 'lab']]
    f['stamp'] = f['stamp'].astype(np.int64)
    x = x.merge(f.rename(columns={'lab': 'lab_stored'}), on=['set', 'seq', 'stamp'], how='left')
    md = rt_lines(x, 'lab_stored', 'label3', 'Road Trip, accumulated: stored row (two tests, stored odometry) -> three '
                  'tests with the A odometry')
    md += [''] + rt_lines(x, 'label2', 'label3', 'Road Trip, accumulated with the A odometry: two tests -> three tests '
                          '(the price of F alone)')
    w = x[x['label3'] == 'wrong']
    rem = [dict(set=r.set, seq=r.seq, frame=int(r.i), te=float(r.te), S=float(r.S), G=float(r.G), O=float(r.O),
                F=float(r.F)) for r in w.itertuples()]
    done = sorted(x['seq'].unique().tolist())
    cal = dict(glen_out200_n=int(((x['set'] == 'rt_glen') & (x['d_map'] > 200)).sum()),
               glen_out200_false_A2=int(((x['set'] == 'rt_glen') & (x['d_map'] > 200) & (x['label2'] != 'none')).sum()),
               glen_out200_false_A3=int(((x['set'] == 'rt_glen') & (x['d_map'] > 200) & (x['label3'] != 'none')).sum()),
               no_object_count=int((x['accept2'] & x['o'].isna()).sum()), drives=done)
    (TAB / 'rtacc.md').write_text('\n'.join(md) + '\n\nremaining false answers: ' + json.dumps(rem) + '\n' +
                                  json.dumps(cal) + '\n')
    (TAB / 'rtacc.json').write_text(json.dumps(dict(remaining=rem, calibration=cal), indent=1))
    x.drop(columns=[c for c in ('views',) if c in x]).to_parquet(OUT / 'rows' / 'rt_ours_ufa3.parquet')
    print('\n'.join(md))
    print(rem, cal)


# ---- accumulated row with repair A on the car sets (third column; ff.py queries/lc --all --odo A) -------------------
SEJONG_PARTS = (('Sejong02_own', 'ours_u_Sejong01', True), ('Sejong02_control', 'ours_u_DCC01', False),
                ('DCC02_own_ctlSejong01', 'ours_u_Sejong01', False))     # the parts of rows.ours_sejong


def odoa_sejong(stored=False, odo='A'):
    """odoa_set for MulRan Sejong. The frame: the stored rows of rows.ours_sejong (sejong_eval.rows, the three parts of
    SEJONG_PARTS); answer pose and engine outputs replaced by the A run, pose errors by xs_eval.score_rows (the code of
    the stored row), decided by map_null.decide_rows (the decision of rows.ours_sejong: S, G >= 3 against the map-only
    file of the part's map; with F in mode f3_accrw). stored: the stored engine outputs as input (check of the code;
    the object counts of the answered queries from the re-run with the stored odometry, q/sejong_ours_ufa.jsonl)."""
    import data as Dm
    import sejong_eval as SE
    import xs_eval as XE
    raw = {name: pd.DataFrame(SE.rows('ours_ufa', name)) for name, _, _ in SEJONG_PARTS}
    if stored:
        obj = {}
        for x in (OUT / 'q' / 'sejong_ours_ufa.jsonl').read_text().splitlines():
            if x.strip():
                r = json.loads(x)
                obj[(str(r['seq']), int(r['frame']), bool(r['own']))] = r['lm_obj']
        new = {}
        for name, _, own in SEJONG_PARTS:
            for r in raw[name].to_dict('records'):
                k = (str(r['seq']), int(r['frame']), own)
                new[k] = dict(r, lm_obj=obj.get(k))
    else:
        q = [json.loads(x) for f in sorted((OUT / 'q').glob(f'sejong_ours_ufa_all_odo{odo}*.jsonl'))
             for x in f.read_text().splitlines() if x.strip()]
        if not q:
            raise FileNotFoundError(f'no run with the {odo} odometry: q/sejong_ours_ufa_all_odo{odo}*.jsonl')
        if any(r['odo'] != odo for r in q):
            raise ValueError('rows with another odometry in the A files')
        new = {}
        for r in q:
            new.setdefault((str(r['seq']), int(r['frame']), bool(r['own'])), r)
    D = Dm.dataset('mulran')
    left = {'kept': 0, 'not_run': 0}
    parts = []
    for name, key, own in SEJONG_PARTS:
        df = raw[name]
        keys = [(str(s), int(f), own) for s, f in zip(df['seq'], df['frame'])]
        hit = np.array([k in new for k in keys], bool)
        left['kept'] += int(hit.sum())
        left['not_run'] += int((~hit).sum())
        if not hit.any():
            continue
        df = df[hit].copy()
        for c in ('est', 'lm_score', 'lm_pick', 'lm_margin', 'lm_obj'):
            df[c] = [new[k].get(c) for k, h in zip(keys, hit) if h]
        d = XE.score_rows(D, df)
        d['own'], d['mkey'] = own, key
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d['seq'] = d['seq'].astype(str)
    d['s'] = [(-np.inf if not isinstance(sc, list) or p is None or (isinstance(p, float) and np.isnan(p))
               else float(sc[int(p)])) for sc, p in zip(d['lm_score'], d['lm_pick'])]
    d['g'] = pd.to_numeric(d['lm_margin'], errors='coerce').fillna(-np.inf).to_numpy()
    res = {}
    try:
        for mode, third in (('final_accrw', False), ('f3_accrw', True)):
            MN.set_mode(mode)
            miss = np.array([MN.src('mulran', k) is None for k in d['mkey']], bool)
            if not miss.any():
                res[mode] = MN.decide_rows(d.copy(), 'mulran', 100, third)
                continue
            if not third:
                raise FileNotFoundError(f'no map-only file of mode {mode} for {sorted(set(d["mkey"][miss]))}')
            # the rule of odoa_set: F only removes answers; rows of a map without an F file keep their two-test refusal
            if (miss & res['final_accrw']['acc'].to_numpy(bool)).any():
                raise FileNotFoundError('answered row of a map without a map-only file of the third test')
            t = MN.decide_rows(d[~miss].copy(), 'mulran', 100, third)
            rest = res['final_accrw'][miss].copy()
            rest['O'], rest['F'] = np.nan, np.nan
            res[mode] = pd.concat([t, rest]).sort_index()
            left['no_f_file_refused_by_two_tests'] = int(miss.sum())
    finally:
        MN.set_mode('')
    return res['final_accrw'], res['f3_accrw'], left


def odoa_set(bench, stored=False, odo='A'):
    """Every stored query of the accumulated row of ``bench``, run again with repair A (q/<bench>_ours_ufa_all_odoA*),
    decided by the methods' rule (map_null.rule_frame): two tests (mode final_accrw) and three tests (mode f3_accrw).
    The stored rows are the frame of the evaluation: their answer pose and engine outputs are replaced by the new ones;
    queries that were not run again are left out and counted. Evaluation only (reads the ground truth).
    stored (Sejong only): the stored engine outputs as input (check of the code). odo 'stored': the files of the run
    with the stored odometry (q/<bench>_ours_ufa_all_odostored*; check of the control queries, ctlcheck)."""
    if bench == 'sejong':
        two, three, n_two = odoa_sejong(stored, odo)
        return odoa_counts(two, three), n_two, three
    if stored:
        raise ValueError('--stored: Sejong only')
    import lc_eval as LE
    import u_test_eval  # noqa: F401  (sets the paths of eval_kitti)
    import xs_eval as XE
    files = sorted((OUT / 'q').glob(f'{bench}_ours_ufa_all_odo{odo}*.jsonl'))
    q = pd.DataFrame([json.loads(x) for f in files for x in f.read_text().splitlines() if x.strip()])
    if not len(q):
        raise FileNotFoundError(f'no run with the {odo} odometry: q/{bench}_ours_ufa_all_odo{odo}*.jsonl')
    if (q['odo'] != odo).any():
        raise ValueError('rows with another odometry in the A files')
    q['seq'] = q['seq'].astype(str)
    new = {(r.seq, int(r.frame), bool(r.own)): r for r in q.drop_duplicates(['seq', 'frame', 'own']).itertuples()}
    left = {'kept': 0, 'not_run': 0}

    def swap(df, seq, own):
        if df is None:
            return None
        keys = [(str(seq), int(f), own) for f in df['frame']]
        hit = np.array([k in new for k in keys], bool)   # bool also for an empty frame
        left['kept'] += int(hit.sum())
        left['not_run'] += int((~hit).sum())
        if not hit.any():                                    # nothing of this frame was run again (e.g. the controls)
            return None
        df = df[hit].copy()
        for c in ('est', 'lm_score', 'lm_pick', 'lm_margin', 'lm_obj'):
            df[c] = [getattr(new[k], c) for k, h in zip(keys, hit) if h]
        return df
    import eval_kitti as EK
    orig = (EK.load, LE.load, LE.control_run, XE.load)
    EK.load = lambda m, s, kind: swap(orig[0](m, s, kind), s, kind == 'own')
    LE.load = lambda root, m, s, kind, rule: swap(orig[1](root, m, s, kind, rule), s, kind == 'lc')
    # lc_eval.control_run is not swapped: on KITTI it reads its frame through lc_eval.load (swapped above; a second
    # swap would count the 1,718 controls twice); MulRan loop closure takes its controls from xs_eval.load
    # (u_test_eval.frames), the frame of lc_eval.control_run is read there but not used
    XE.load = lambda root, m, s, kind, tag='': swap(orig[3](root, m, s, kind, tag), s, kind == 'own')
    try:
        two = MN.rule_frame(bench, 'ours_ufa', 'final_accrw', 100)
        n_two = dict(left)
        try:
            three = MN.rule_frame(bench, 'ours_ufa', 'f3_accrw', 100)
        except FileNotFoundError:
            # A map without a map-only file of the third test (NCLT control map). F only removes answers: a row that
            # the two tests refuse stays refused. Such rows keep their two-test refusal; an answered one raises.
            MN.set_mode('f3_accrw')
            miss = np.array([k is not None and MN.src(MN.TEST_DATA[bench], k) is None for k in two['mkey']], bool)
            if (miss & two['acc'].to_numpy(bool)).any():
                raise
            three = MN.rule_frame(bench, 'ours_ufa', 'f3_accrw', 100, frames=two[~miss])
            rest = two[miss].copy()
            rest['O'], rest['F'] = np.nan, np.nan
            three = pd.concat([three, rest], ignore_index=True)
            n_two['no_f_file_refused_by_two_tests'] = int(miss.sum())
    finally:
        EK.load, LE.load, LE.control_run, XE.load = orig
        MN.set_mode('')
    return odoa_counts(two, three), n_two, three


def odoa_counts(two, three):
    out = []
    for name, d in (('A two tests', two), ('A three tests', three)):
        own = d['own'].to_numpy(bool)
        out.append((name, counts(labels(d['te'].to_numpy(float), d['re'].to_numpy(float), d['acc'].to_numpy(bool)), own),
                    int(own.sum()), int((~own).sum())))
    return out


def cmd_odoa(a):
    res = json.loads((TAB / 'odoa.json').read_text()) if (TAB / 'odoa.json').exists() else {}
    for bench in a.sets.split(','):
        try:
            out, n, d = odoa_set(bench, a.stored)
        except FileNotFoundError as e:
            print(bench, e)
            continue
        r = dict(rows=n, **{name.replace('A ', 'stored ' if a.stored else 'A '): dict(c, queries=nq, controls=nc)
                            for name, c, nq, nc in out})
        if a.stored:                                         # check only: nothing is written
            print(bench, 'stored engine outputs:', json.dumps(r), flush=True)
            continue
        res[bench] = r
        d[[c for c in ('own', 'seq', 'frame', 'mkey', 'te', 're', 's', 'g', 'S', 'G', 'O', 'F', 'acc') if c in d]].to_parquet(
            OUT / 'rows' / f'{bench}_ours_ufa3_odoA.parquet')
        print(bench, json.dumps(res[bench]), flush=True)
    (TAB / 'odoa.json').write_text(json.dumps(res, indent=1))


def _pick(p):
    return None if p is None or (isinstance(p, float) and np.isnan(p)) else int(p)


def cmd_ctlcheck(a):
    """Control queries of klc, mlc, Sejong (ff.py queries --all --controls). Per query, the run with the stored
    odometry against the stored control row (pick, count s, lead g, answer pose); control answers and the largest S,
    G, F among the control queries with two and three tests, stored odometry and (when run) repair A."""
    res = json.loads((TAB / 'ctlcheck.json').read_text()) if (TAB / 'ctlcheck.json').exists() else {}
    for bench in a.sets.split(','):
        r = {}
        f = OUT / 'q' / f'{bench}_ours_ufa_all_odostored_ctl.jsonl'
        if f.exists():
            q = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            cmp = dict(queries=len(q), pick_equal=0, s_equal=0, g_equal=0, est_equal=0, est_max_abs=0.0, diff=[])
            for x in q:
                pk, pk0 = _pick(x['lm_pick']), x['pick_st']
                s = -np.inf if pk is None else float(x['lm_score'][pk])
                g = -np.inf if x['lm_margin'] is None else float(x['lm_margin'])
                e, e0 = x['est'], x['est_st']
                ok = dict(pick=pk == pk0, s=bool(np.isclose(s, x['s_st']) or s == x['s_st']),
                          g=bool(np.isclose(g, x['g_st']) or g == x['g_st']),
                          est=(e is None and e0 is None) or (e is not None and e0 is not None and
                                                             np.allclose(e, e0, atol=1e-6)))
                if e is not None and e0 is not None:
                    cmp['est_max_abs'] = max(cmp['est_max_abs'], float(np.max(np.abs(np.subtract(e, e0)))))
                for k in ('pick', 's', 'g', 'est'):
                    cmp[f'{k}_equal'] += int(ok[k])
                if not all(ok.values()):
                    cmp['diff'].append(dict(seq=x['seq'], frame=x['frame'], pick=pk, pick_st=pk0, s=s, s_st=x['s_st'],
                                            g=g, g_st=x['g_st']))
            r['stored_vs_stored_row'] = cmp
        for odo in ('stored', 'A'):
            try:
                out, n, d3 = odoa_set(bench, odo=odo)
            except FileNotFoundError as e:
                r[odo] = str(e)
                continue
            c = d3[~d3['own'].to_numpy(bool)]
            top = {}
            for k in ('S', 'G', 'F'):
                v = pd.to_numeric(c[k], errors='coerce')
                i = v.idxmax() if v.notna().any() else None
                top[k] = None if i is None else dict(value=float(v[i]), seq=str(c.at[i, 'seq']), frame=int(c.at[i, 'frame']))
            ans = c[c['acc'].to_numpy(bool)]
            r[odo] = dict(rows=n, controls_run=int(len(c)), **{name: cc['control'] for name, cc, _, _ in out},
                          largest=top, answers_three=[dict(seq=str(x.seq), frame=int(x.frame), map=x.mkey, S=float(x.S),
                                                           G=float(x.G), F=float(x.F)) for x in ans.itertuples()])
        res[bench] = r
        print(bench, json.dumps(r, default=float), flush=True)
    (TAB / 'ctlcheck.json').write_text(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['car', 'rt1', 'rtacc', 'odoa', 'ctlcheck'])
    ap.add_argument('--sets', default='kgl,klc,mlc,mxs,nclt,sejong')
    ap.add_argument('--stored', action='store_true', help='odoa, Sejong: stored engine outputs as input (check)')
    a = ap.parse_args()
    {'car': cmd_car, 'rt1': cmd_rt1, 'rtacc': cmd_rtacc, 'odoa': cmd_odoa, 'ctlcheck': cmd_ctlcheck}[a.cmd](a)


if __name__ == '__main__':
    main()
