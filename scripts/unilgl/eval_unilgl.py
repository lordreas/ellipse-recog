"""Evaluation of the UniLGL runs (docs/baseline_unilgl.md); reads the ground truth. Runs in the repository environment
(main checkout's .venv), with the readers of the stored baselines.

  eval_unilgl.py choice --root choice_<tag> [--root ...]   intensity factor: top-1 found and recall@1 on development data
  eval_unilgl.py devscore                                  both scores (descriptor similarity, GNC inliers) on every
                                                           development set: threshold by the stored rule, found / near /
                                                           wrong at it; the score with more found answers in total
  eval_unilgl.py rescore --field inliers|sim               the 'score' field of the development rows = that field
  eval_unilgl.py thresholds                                one threshold per task by the stored rule, written under
                                                           'unilgl' into each task's thresholds.json (others untouched)
  eval_unilgl.py sanity --seq 07                           single scan, ORACLE input, BEVPlace++ on a KITTI dev sequence
  eval_unilgl.py drycheck                                  the readers on the rows of the dry run (code path only)
  eval_unilgl.py tables [--methods ...]                    three count forms on the six test sets beside the stored rows
                                                           of ours and BEVPlace++, recall at 100% precision by the full
                                                           sweep; data/work/demos/unilgl/tables.{json,md}, counts_b.json

Count forms (as docs/map_null.md section 13.1, docs/eval_overlap.md, docs/baseline_scale.md section 5):
  (a) papers' rule: queries with a map entry within R (5 m; MulRan loop closure 3 m); TP by place / by pose (answers on
      positives, of them beyond R); R100 (a) = recall at 100% precision over the positives, right = within R.
  (b) all queries: found (2 m, 5 deg) / near / wrong (beyond 15 m), control answers; R100 (b): right = found, false =
      wrong place or control answer, over all own queries.
  (c) queries whose scan overlap with the map is at least 20% (overlap.py): found / near (2-15 m, as overlap.cmd_table)
      / wrong among them, recall; R100 (c) by the full sweep (overlap.py sweep: false answers over all queries).
      Form (b) counts as near every answer within 15 m that is not found (also within 2 m with more than 5 deg).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
os.environ.setdefault('KITTI_POSES', 'semantic')        # stage 1: the pose file of the stored runs
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for sub in ('lidar_benchmarks', 'kitti_baselines', 'spires_baselines', 'baseline_scale'):
    sys.path.insert(0, str(REPO / 'scripts' / sub))
import data as Dm  # noqa: E402
import eval_kitti as EK  # noqa: E402
import kitti as K  # noqa: E402
import lc as L  # noqa: E402
import lc_eval as LE  # noqa: E402
import xs as X  # noqa: E402
import xs_eval as XE  # noqa: E402

M = 'unilgl'
OWN = Dm.OUT.parent / 'unilgl'
FROZEN = REPO / 'configs' / 'lidar_benchmarks' / 'unilgl_frozen.json'
SETS = ('kgl', 'klc', 'mlc', 'mxs', 'nclt', 'sejong')
PLAIN = {'kgl': 'KITTI global localisation', 'klc': 'KITTI loop closure', 'mlc': 'MulRan loop closure',
         'mxs': 'MulRan across sessions', 'nclt': 'NCLT', 'sejong': 'MulRan Sejong'}
ROWS = {'ours_ufa': 'Ours, accumulation (final design)', 'ours_uf': 'Ours, single scan (final design)',
        'bevplace': 'BEVPlace++', 'unilgl': 'UniLGL', 'unilgl_j10': 'UniLGL, 10 joined scans'}
FROZEN_J10 = REPO / 'configs' / 'lidar_benchmarks' / 'unilgl_j10_frozen.json'


# ---- development runs of each task (the files of the stored layout) ------------------------------------------------
def dev_runs(task, root=None):
    """[(kind, scored rows, classes function)] of the development data of a task (scores not applied)."""
    out = []
    if task == 'kgl':
        for s in K.DEV:
            for kind in ('own', 'control'):
                d = EK.load(M, s, kind)
                if d is not None:
                    out.append(('own' if kind == 'own' else 'control', EK.score_rows(d), EK.classes))
        for s in K.NEG:
            d = EK.load(M, s, 'neg')
            if d is not None:
                out.append(('control', EK.score_rows(d), EK.classes))
    elif task in ('klc', 'mlc'):
        D = Dm.dataset('kitti' if task == 'klc' else 'mulran')
        r = L.out_root(D.name)
        for s in LE.dev_seqs(D):
            d = LE.load(r, M, s, 'lc', 'main')
            if d is not None:
                out.append(('own', LE.score_rows(D, d), LE.classes))
            c = LE.control_run(D, r, M, s)
            if c is not None:
                out.append(('control', LE.score_rows(D, c, 'main'), LE.classes))
    else:
        D = Dm.dataset('mulran' if task == 'mxs' else 'nclt')
        for _, s in XE.dev_pairs(D):
            for kind in ('own', 'control'):
                d = XE.load(X.out_root(D.name), M, s, kind)
                if d is not None:
                    out.append(('own' if kind == 'own' else 'control', XE.score_rows(D, d), LE.classes))
    return out


def with_score(d, field):
    d = d.copy()
    d['sc'] = pd.to_numeric(d[field], errors='coerce') if field in d else np.nan
    d['acc'] = d['est'].notna() & d['sc'].notna()
    return d


def rule(runs, field):
    """Stored rule (eval_kitti / lc_eval / xs_eval cmd_thresholds): threshold = the largest score of a wrong place
    (beyond 15 m) or of a control / negative answer; accept above it. Found / near / wrong of the own queries."""
    rs = [(k, with_score(d, field), cl) for k, d, cl in runs]
    bad = pd.concat([d.loc[d['acc'] & ((k != 'own') | (d['te'] > LE.WRONG_M)), 'sc'] for k, d, _ in rs])
    thr = float(bad.max()) if len(bad) else -np.inf
    c = pd.concat([cl(d, thr) for k, d, cl in rs if k == 'own'])
    ctl = sum(int((cl(d, thr) == 'wrong').sum()) for k, d, cl in rs if k != 'own')
    return dict(threshold=thr, found=int((c == 'found').sum()), near=int((c == 'near').sum()),
                wrong=int((c == 'wrong').sum()), control=ctl, queries=int(len(c)))


def cmd_devscore(a):
    res = {}
    for task in ('kgl', 'klc', 'mlc', 'mxs', 'nclt'):
        runs = dev_runs(task)
        if not runs:
            print(task, 'no development runs', flush=True)
            continue
        res[task] = {f: rule(runs, f) for f in ('inliers', 'sim')}
        print(task, json.dumps(res[task]), flush=True)
    tot = {f: sum(v[f]['found'] for v in res.values()) for f in ('inliers', 'sim')}
    res['total_found'] = tot
    res['choice'] = max(tot, key=lambda f: (tot[f], f == 'inliers'))
    (OWN / 'devscore.json').write_text(json.dumps(res, indent=1))
    print('total found', tot, 'choice', res['choice'], flush=True)


def dev_files():
    """The development files of UniLGL in the stored layout."""
    fs = []
    for s in K.DEV:
        fs += [K.OUT / 'runs' / M / f'{s}_{k}.jsonl' for k in ('own', 'control')]
    fs += [K.OUT / 'runs' / M / f'{s}_neg.jsonl' for s in K.NEG]
    kit, mul, ncl = (Dm.dataset(n) for n in ('kitti', 'mulran', 'nclt'))
    fs += [L.out_root('kitti') / 'runs' / M / f'{s}_lc_main.jsonl' for s in kit.DEV + kit.NEG]
    fs += [L.out_root('kitti') / 'runs' / M / f'{s}_control_main.jsonl' for s in kit.DEV]
    fs += [L.out_root('mulran') / 'runs' / M / f'{s}_lc_main.jsonl' for s in mul.LC_DEV]
    fs += [X.out_root('mulran') / 'runs' / M / f'{s}_{k}.jsonl' for _, s in mul.XS_DEV for k in ('own', 'control')]
    fs += [X.out_root('nclt') / 'runs' / M / f'{s}_{k}.jsonl' for s in ncl.DEV for k in ('own', 'control')]
    return fs


def cmd_rescore(a):
    for f in dev_files():
        if not f.exists():
            print('missing', f, flush=True)
            continue
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        for r in rows:
            r['score'] = r.get(a.field)
        f.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        print(f'{f}: score = {a.field} ({len(rows)} rows)', flush=True)


def cmd_thresholds(a):
    """kgl: the rule of eval_kitti.cmd_thresholds on the SemanticKITTI development runs, only the key 'unilgl' of
    kitti_baselines/sem/thresholds.json; klc, mlc: lc_eval thresholds; mxs, nclt: xs_eval thresholds (both update
    only the listed method)."""
    out = {}
    runs = dev_runs('kgl')
    if runs:
        r = rule(runs, 'score')
        old = json.loads(EK.THR.read_text()) if EK.THR.exists() else {}
        old[M] = dict(threshold=r['threshold'], dev=f"{r['found']} / {r['near']} / {r['wrong']}",
                      dev_queries=r['queries'], dev_control_neg_answers=r['control'])
        EK.THR.write_text(json.dumps(old, indent=1))
        out['kgl'] = old[M]
    ns = argparse.Namespace(methods=M)
    for data in ('kitti', 'mulran'):
        LE.cmd_thresholds(argparse.Namespace(data=data, methods=M))
        out['klc' if data == 'kitti' else 'mlc'] = json.loads(LE.thr_file(L.out_root(data)).read_text()).get(M)
    for data in ('mulran', 'nclt'):
        XE.cmd_thresholds(argparse.Namespace(data=data, methods=M))
        out['mxs' if data == 'mulran' else 'nclt'] = json.loads(XE.thr_file(X.out_root(data)).read_text()).get(M)
    _ = ns
    (OWN / f'thresholds_{M}.json').write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float), flush=True)


# ---- choice of the intensity factor ---------------------------------------------------------------------------------
def cmd_choice(a):
    """Top-1 answer without a threshold on the development queries of the choice runs: found (2 m, 5 deg), recall@1
    at 5 m over the queries with a map entry within 5 m."""
    res = {}
    for root in a.root:
        base = OWN / root
        rows = []
        for s in K.DEV:
            p = base / K.OUT.relative_to(Dm.OUT.parent) / 'runs' / M / f'{s}_own.jsonl'
            if p.exists():
                d = EK.score_rows(pd.DataFrame([json.loads(x) for x in p.read_text().splitlines() if x.strip()]))
                rows.append(('kitti', d))
        p = base / X.out_root('mulran').relative_to(Dm.OUT.parent) / 'runs' / M / 'Riverside03_own.jsonl'
        if p.exists():
            d = XE.score_rows(Dm.dataset('mulran'), pd.DataFrame([json.loads(x) for x in p.read_text().splitlines()]))
            d['pos'], d['r1'] = d['pos5'], d['r1_5']
            rows.append(('mulran', d))
        for data in ('kitti', 'mulran'):
            ds = [d for k, d in rows if k == data]
            if not ds:
                continue
            d = pd.concat(ds, ignore_index=True)
            found = int((d['est'].notna() & (d['te'] <= 2.0) & (d['re'] <= 5.0)).sum())
            res[f'{root}/{data}'] = dict(queries=int(len(d)), found_top1=found, positives=int(d['pos'].sum()),
                                         recall1=round(100.0 * float(d.loc[d['pos'].astype(bool), 'r1'].mean()), 2))
            print(root, data, res[f'{root}/{data}'], flush=True)
    (OWN / 'choice.json').write_text(json.dumps(res, indent=1))


# ---- test tables ------------------------------------------------------------------------------------------------------
def frame(bench, m):
    """Stored rows of a method on a test set with its decision (acc) and score (sc): the readers of the stored
    tables (map_null.rule_frame for ours, u_test_eval.frames for the baselines, sejong_eval.frame for Sejong)."""
    import map_null as MN
    import u_test_eval as UT
    if bench == 'sejong':
        import sejong_eval as SE
        d = SE.frame(m)
        MN.set_mode('')
        return d
    if m == 'ours_uf':
        d = MN.rule_frame(bench, 'ours_uf', 'final')
    elif m == 'ours_ufa':
        d = MN.rule_frame(bench, 'ours_ufa', 'final_accrw', 100)
    else:
        MN.set_mode('')
        fs = UT.frames(bench, m)
        d = pd.concat(fs, ignore_index=True) if fs else None
    MN.set_mode('')
    if d is not None:
        d = d.copy()
        d['seq'] = d['seq'].astype(str)
        d['sc'] = pd.to_numeric(d['sc'], errors='coerce').fillna(-np.inf)
    return d


def overlap_form(bench, d, t=0.2):
    """Form (c): overlap.cmd_table counts and overlap.cmd_sweep R100 at overlap t."""
    import overlap as O
    import u_test_eval as UT
    files = sorted(O.OUT.glob(f'{bench}_*.parquet'))
    if not files:
        return None
    ov = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    ov['seq'] = ov['seq'].astype(str)
    d = d.merge(ov[['seq', 'frame', 'ov_a']].drop_duplicates(['seq', 'frame']), on=['seq', 'frame'], how='left')
    own, acc = d['own'].to_numpy(bool), d['acc'].to_numpy(bool)
    te, re = d['te'].to_numpy(float), d['re'].to_numpy(float)
    pose = (te <= 2.0) & (re <= 5.0)
    ans = own & (d['ov_a'].fillna(0).to_numpy() >= t)
    found = acc & ans & pose
    wrong = acc & ans & (te > 15.0)
    near = acc & ans & (te > 2.0) & (te <= 15.0) & ~found          # overlap.cmd_table: 2-15 m (not the rotation misses)
    sc = np.where(np.isfinite(d['sc'].to_numpy(float)), d['sc'].to_numpy(float), -np.inf)
    false = (own & (te > 15.0)) | ~own
    return dict(counted=int(ans.sum()), found=int(found.sum()), near=int(near.sum()), wrong=int(wrong.sum()),
                recall=round(100.0 * found.sum() / max(int(ans.sum()), 1), 1),
                false_all=int((acc & false).sum()), r100=UT.r100(ans & pose, false, sc, int(ans.sum())))


def cmd_tables(a):
    import map_null as MN
    res = {}
    for bench in SETS:
        for m in a.methods.split(','):
            try:
                d = frame(bench, m)
            except Exception as e:                                       # noqa: BLE001  (no rows of a method)
                print(bench, m, 'no rows:', type(e).__name__, str(e)[:100], flush=True)
                continue
            if d is None or not d['own'].any():
                print(bench, m, 'no rows', flush=True)
                continue
            r = MN.test_table(d, d['acc'].to_numpy(bool), d['sc'].to_numpy(float))
            r['c'] = overlap_form(bench, d)
            w = pd.to_numeric(d.loc[d['own'], 'wall_s'], errors='coerce') if 'wall_s' in d else pd.Series(dtype=float)
            r['ms_bulk_median'] = round(1e3 * float(w.median()), 1) if w.notna().any() else None
            res[f'{bench}/{m}'] = r
            print(bench, m, json.dumps(r), flush=True)
    OWN.mkdir(parents=True, exist_ok=True)
    tag = a.tag
    (OWN / f'tables{tag}.json').write_text(json.dumps(res, indent=1, default=float))
    (OWN / f'tables{tag}.md').write_text(markdown(res, a.methods.split(',')))
    for m, name in (('unilgl', 'counts_b.json'), ('unilgl_j10', 'counts_b_j10.json')):
        if m in a.methods.split(',') and all(f'{b}/{m}' in res for b in SETS):
            cb = [[res[f'{b}/{m}']['b'][k] for k in ('found', 'near', 'wrong', 'control')] for b in SETS]
            (OWN / name).write_text(json.dumps(cb))
    print((OWN / f'tables{tag}.md').read_text(), flush=True)


def fmt(v):
    return '-' if v is None else f'{v:,}' if isinstance(v, int) else f'{v}'


def markdown(res, methods):
    out = []
    head = '| Method | ' + ' | '.join(PLAIN[b] for b in SETS) + ' |'
    sep = '|---' * (len(SETS) + 1) + '|'
    out += ['### Form (a), papers\' rule: TP by place / by pose (answers on positives, of them beyond R); R100 (a) %',
            '', head, sep]
    for m in methods:
        cells = []
        for b in SETS:
            r = res.get(f'{b}/{m}')
            cells.append('-' if r is None else f"{fmt(r['a']['place'])} / {fmt(r['a']['pose'])} ({fmt(r['a']['answers'])}, "
                         f"{fmt(r['a']['wrong'])}); {r['r100_a']}")
        out.append(f'| {ROWS.get(m, m)} | ' + ' | '.join(cells) + ' |')
    out += ['', '### Form (b), all queries: found / near / wrong, c = control answers; R100 (b) %', '', head, sep]
    for m in methods:
        cells = []
        for b in SETS:
            r = res.get(f'{b}/{m}')
            cells.append('-' if r is None else f"{fmt(r['b']['found'])} / {fmt(r['b']['near'])} / {fmt(r['b']['wrong'])}, "
                         f"c {fmt(r['b']['control'])}; {r['r100_b']}")
        out.append(f'| {ROWS.get(m, m)} | ' + ' | '.join(cells) + ' |')
    out += ['', '### Form (c), scan overlap of at least 20%: found / near (2-15 m) / wrong among the counted queries; '
            'recall %; false answers over all queries; R100 by the full sweep %', '', head, sep]
    for m in methods:
        cells = []
        for b in SETS:
            r = res.get(f'{b}/{m}')
            c = None if r is None else r.get('c')
            cells.append('-' if c is None else f"{fmt(c['found'])} / {fmt(c['near'])} / {fmt(c['wrong'])}; {c['recall']}; "
                         f"{fmt(c['false_all'])}; {c['r100']}")
        out.append(f'| {ROWS.get(m, m)} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(out) + '\n'


def cmd_sanity(a):
    """KITTI development sequence, stage-1 form, SemanticKITTI poses: recall@1 at 5 m and success (top-1 pose within
    2 m and 5 deg) over the queries with a map frame within 5 m, found over all queries, median error of the found;
    UniLGL single scan, UniLGL with the ORACLE input (10 scans joined with the ground truth) and the stored BEVPlace++
    row (its map was built with the KITTI poses: answers re-anchored to the SemanticKITTI poses as section 2R)."""
    seq = a.seq or '07'
    S, A = K.poses(seq, 'semantic'), K.poses(seq, 'kitti')
    mf = K.map_frames(seq)
    from scipy.spatial import cKDTree
    tree_s, tree_a = cKDTree(S[mf, :3, 3]), cKDTree(A[mf, :3, 3])
    files = {'UniLGL, single scan': OWN / 'sanity' / f'{seq}_single.jsonl',
             'UniLGL, ORACLE input (10 scans joined with the ground truth)': OWN / 'sanity' / f'{seq}_oracle.jsonl',
             'BEVPlace++ (stored row)': Dm.OUT.parent / 'kitti_baselines' / 'runs' / 'bevplace' / f'{seq}_own.jsonl'}
    res = {}
    for name, f in files.items():
        if not f.exists():
            continue
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        reanchor = name.startswith('BEVPlace')
        te, re_, pos, r1 = [], [], [], []
        for r in rows:
            Tg = S[r['frame']]
            pos.append(tree_s.query(Tg[:3, 3])[0] <= 5.0)
            c = r.get('cand') or []
            r1.append(bool(c) and np.linalg.norm(S[c[0], :3, 3] - Tg[:3, 3]) <= 5.0)
            if r.get('est') is None:
                te.append(np.inf)
                re_.append(np.inf)
                continue
            T = np.asarray(r['est']).reshape(4, 4)
            if reanchor:
                m = mf[tree_a.query(T[:3, 3])[1]]
                T = S[m] @ np.linalg.inv(A[m]) @ T
            te.append(float(np.linalg.norm(T[:3, 3] - Tg[:3, 3])))
            re_.append(LE.rot_deg(T[:3, :3].T @ Tg[:3, :3]))
        te, re_, pos, r1 = map(np.asarray, (te, re_, pos, r1))
        found = (te <= 2.0) & (re_ <= 5.0)
        res[name] = dict(queries=len(rows), positives=int(pos.sum()), recall1=round(100 * float(r1[pos].mean()), 1),
                         success=round(100 * float(found[pos].mean()), 1), found_all=int(found.sum()),
                         median_err_m=round(float(np.median(te[found])), 2) if found.any() else None,
                         median_err_deg=round(float(np.median(re_[found])), 2) if found.any() else None,
                         ms_median=round(1e3 * float(np.median([r['wall_s'] for r in rows])), 1))
        print(name, res[name], flush=True)
    (OWN / f'sanity_{seq}.json').write_text(json.dumps(res, indent=1))


def cmd_sanity_mulran(a):
    """MulRan Riverside01 -> Riverside03 (development pair): the queries of the ORACLE run (10 scans joined with the
    ground truth) and the same queries of the single-scan development run and of the stored BEVPlace++ row; recall@1 at
    5 m and 20 m (xs_eval: positives = a map entry within 5 / 20 m), top-1 found (2 m, 5 deg) over all, within 15 m."""
    D = Dm.dataset('mulran')
    f_or = OWN / 'sanity' / 'Riverside01_Riverside03_oracle.jsonl'
    load = lambda p: pd.DataFrame([json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()])   # noqa: E731
    o = load(f_or)
    q = set(o['frame'].astype(int))
    files = {'UniLGL, single scan (development run)': X.out_root('mulran') / 'runs' / M / 'Riverside03_own.jsonl',
             'UniLGL, ORACLE input (10 scans joined with the ground truth)': f_or,
             'BEVPlace++ (stored row)': X.out_root('mulran') / 'runs' / 'bevplace' / 'Riverside03_own.jsonl'}
    res = {}
    for name, f in files.items():
        if not Path(f).exists():
            continue
        d = load(f)
        d = d[d['frame'].astype(int).isin(q)].reset_index(drop=True)
        s = XE.score_rows(D, d)
        found = s['est'].notna() & (s['te'] <= 2.0) & (s['re'] <= 5.0)
        res[name] = dict(queries=int(len(s)), pos5=int(s['pos5'].sum()), pos20=int(s['pos20'].sum()),
                         recall1_5=round(100 * float(s.loc[s['pos5'], 'r1_5'].mean()), 1),
                         recall1_20=round(100 * float(s.loc[s['pos20'], 'r1_20'].mean()), 1),
                         found_top1=int(found.sum()), within15=int((s['te'] <= 15.0).sum()),
                         rot_err_median_within15=round(float(s.loc[s['te'] <= 15.0, 're'].median()), 1))
        print(name, res[name], flush=True)
    (OWN / 'sanity_Riverside01_Riverside03.json').write_text(json.dumps(res, indent=1))


def cmd_perseq(a):
    """Per test sequence, method UniLGL at its frozen threshold: queries, found / near / wrong (form b), control answers
    of the sequence's control run, and the retrieval recall@1 of the first candidate over the queries with a map entry
    within R (no threshold; the papers' retrieval metric). data/work/demos/unilgl/perseq.json."""
    out = {}
    for bench in SETS:
        d = frame(bench, M)
        if d is None:
            continue
        own = d[d['own']]
        for s, g in own.groupby('seq'):
            pose = (g['te'] <= 2.0) & (g['re'] <= 5.0)
            acc = g['acc'].astype(bool)
            r = dict(queries=int(len(g)), found=int((acc & pose).sum()), wrong=int((acc & (g['te'] > 15.0)).sum()))
            r['near'] = int(acc.sum()) - r['found'] - r['wrong']
            r['found_top1_no_threshold'] = int((np.isfinite(g['te'].to_numpy(float)) & pose).sum())
            out[f'{bench}/{s}'] = r
        ctl = d[~d['own']]
        out[f'{bench}/control'] = dict(queries=int(len(ctl)), answers=int(ctl['acc'].astype(bool).sum()))
    # retrieval recall@1 (first candidate within R of the query; over the queries with an entry within R)
    D = Dm.dataset('kitti')
    for s in K.TEST:
        z = EK.load(M, s, 'own')
        if z is not None:
            z = EK.score_rows(z)
            out[f'kgl/{s}']['recall1_5m'] = round(100 * float(z.loc[z['pos'], 'r1'].mean()), 1)
    for name, data in (('mxs', 'mulran'), ('nclt', 'nclt')):
        Dx = Dm.dataset(data)
        for _, s in XE.test_pairs(Dx):
            z = XE.load(X.out_root(data), M, s, 'own')
            if z is not None:
                z = XE.score_rows(Dx, z)
                out[f'{name}/{s}']['recall1_5m'] = round(100 * float(z.loc[z['pos5'], 'r1_5'].mean()), 1)
    z = XE.load(X.out_root('mulran'), M, 'Sejong02', 'own')
    if z is not None:
        z = XE.score_rows(Dm.dataset('mulran'), z)
        out['sejong/Sejong02']['recall1_5m'] = round(100 * float(z.loc[z['pos5'], 'r1_5'].mean()), 1)
    for k, v in out.items():
        print(k, v, flush=True)
    (OWN / ('perseq.json' if M == 'unilgl' else f'perseq_{M}.json')).write_text(json.dumps(out, indent=1))
    _ = D


def cmd_drycheck(a):
    """The readers of the stored runs on the rows of the dry run (random weights, data/work/demos/unilgl/dry): the
    output roots are pointed at the dry folder; scoring, labels and the threshold rule of every task run on them
    (thresholds.json files of the dry folder only). A test of the code path, not a result."""
    import u_test_eval as UT
    dry = OWN / 'dry'
    K.OUT = dry / K.OUT.relative_to(Dm.OUT.parent)
    EK.THR = K.OUT / 'thresholds.json'
    L.out_root = lambda data: dry / 'lidar_benchmarks' / f'{data}_lc'
    X.out_root = lambda data: dry / 'lidar_benchmarks' / f'{data}_xs'
    for task in ('kgl', 'klc', 'mlc', 'mxs', 'nclt'):
        runs = dev_runs(task)
        print(task, [(k, len(d)) for k, d, _ in runs], {f: rule(runs, f) for f in ('inliers', 'sim')}, flush=True)
    for data in ('kitti', 'mulran'):
        LE.cmd_thresholds(argparse.Namespace(data=data, methods=M))
    for data in ('mulran', 'nclt'):
        XE.cmd_thresholds(argparse.Namespace(data=data, methods=M))
    # a test-set reader on the dry rows: the development sequences taken as the test list of each reader
    LE.test_seqs = LE.dev_seqs
    XE.test_pairs = XE.dev_pairs
    for bench in ('klc', 'mlc', 'mxs', 'nclt'):
        fs = UT.frames(bench, M)
        d = pd.concat(fs, ignore_index=True)
        import map_null as MN
        print(bench, 'u_test_eval.frames rows', len(d), 'test_table', MN.test_table(d, d['acc'].to_numpy(bool),
                                                                              d['sc'].to_numpy(float)), flush=True)


def cmd_freeze(a):
    """configs/lidar_benchmarks/unilgl_frozen.json: the intensity factors (after ``choice``), then the score and the
    thresholds of every task (after ``devscore``, ``rescore``, ``thresholds``); commit it before the first test run."""
    import hashlib
    import datetime
    z = json.loads(FROZEN.read_text()) if FROZEN.exists() else {}
    sys.path.insert(0, str(HERE))
    import unilgl_adapter as UA
    z.update(method=M, code=f'github.com/shenhm516/UniLGL@{UA.COMMIT}', checkpoint=UA.CKPT.name)
    if UA.CKPT.exists():
        z['checkpoint_md5'] = hashlib.md5(UA.CKPT.read_bytes()).hexdigest()
    if a.intensity:
        z['intensity'] = {k: float(v) for k, v in (kv.split('=') for kv in a.intensity.split(','))}
    if a.score:
        z['score'] = a.score
    f = OWN / 'thresholds_unilgl.json'
    if a.with_thresholds and f.exists():
        z['thresholds'] = {k: (v or {}).get('threshold') for k, v in json.loads(f.read_text()).items()}
    z['written'] = datetime.date.today().isoformat()
    FROZEN.write_text(json.dumps(z, indent=1) + '\n')
    print(FROZEN.read_text(), flush=True)


# ---- second row: 10 joined scans ---------------------------------------------------------------------------------------
ORACLE_SETS = [('kgl', s) for s in K.DEV] + [('mlc', 'Riverside03'), ('mxs', 'Riverside03'), ('nclt', '2012-05-26')]


def _scored(task, seq, root=None):
    """Rows of the joined row (stored layout) or of the ORACLE run (root = data/work/demos/unilgl/j10_oracle)."""
    base = Dm.OUT.parent
    if task == 'kgl':
        f = K.OUT / 'runs' / M / f'{seq}_own.jsonl'
    elif task == 'mlc':
        f = L.out_root('mulran') / 'runs' / M / f'{seq}_lc_main.jsonl'
    else:
        f = X.out_root('mulran' if task == 'mxs' else 'nclt') / 'runs' / M / f'{seq}_own.jsonl'
    if root is not None:
        f = root / f.relative_to(base)
    if not f.exists():
        return None
    d = pd.DataFrame([json.loads(x) for x in f.read_text().splitlines() if x.strip()])
    if task == 'kgl':
        d = EK.score_rows(d)
        d['r1x'] = d['r1']
    elif task == 'mlc':
        D = Dm.dataset('mulran')
        d = LE.score_rows(D, d)
        P = D.poses(seq)
        c0 = d['cand'].map(lambda c: c[0] if isinstance(c, list) and c else -1).to_numpy()
        d['r1x'] = [c >= 0 and np.linalg.norm(P[c, :3, 3] - P[fr, :3, 3]) <= 3.0 for c, fr in zip(c0, d['frame'])]
    else:
        d = XE.score_rows(Dm.dataset('mulran' if task == 'mxs' else 'nclt'), d)
        d['pos'], d['r1x'] = d['pos5'], d['r1_5']
    return d


def cmd_devj10(a):
    """Development of the joined row: the threshold of every task by the stored rule (inlier count, the frozen score)
    and the ORACLE diagnosis (ground-truth poses on the query side) on the development own queries."""
    global M
    M = 'unilgl_j10'
    res = {}
    for task in ('kgl', 'klc', 'mlc', 'mxs', 'nclt'):
        runs = dev_runs(task)
        if runs:
            res[task] = rule(runs, 'inliers')
            print(task, json.dumps(res[task]), flush=True)
    thr = {'kgl': 'kgl', 'mlc': 'mlc', 'mxs': 'mxs', 'nclt': 'nclt'}
    orc = {}
    for task, seq in ORACLE_SETS:
        t = res.get(thr[task], {}).get('threshold')
        for form, root in (('odometry', None), ('oracle', OWN / 'j10_oracle')):
            d = _scored(task, seq, root)
            if d is None:
                continue
            pose = d['est'].notna() & (d['te'] <= 2.0) & (d['re'] <= 5.0)
            acc = d['est'].notna() & (pd.to_numeric(d['inliers'], errors='coerce') > (t if t is not None else -np.inf))
            o = orc.setdefault(f'{task}/{form}', dict(queries=0, positives=0, recall1=0, top1_found=0, found=0,
                                                      wrong=0))
            o['queries'] += int(len(d))
            o['positives'] += int(d['pos'].astype(bool).sum())
            o['recall1'] += int(d.loc[d['pos'].astype(bool), 'r1x'].astype(bool).sum())
            o['top1_found'] += int(pose.sum())
            o['found'] += int((acc & pose).sum())
            o['wrong'] += int((acc & (d['te'] > 15.0)).sum())
    for k, o in orc.items():
        o['recall1_pct'] = round(100.0 * o['recall1'] / max(o['positives'], 1), 1)
        print('ORACLE diagnosis', k, o, flush=True)
    (OWN / 'devj10.json').write_text(json.dumps(dict(rule=res, oracle=orc), indent=1, default=float))


def cmd_freezej10(a):
    """configs/lidar_benchmarks/unilgl_j10_frozen.json: input form, odometry files, thresholds of the joined row (after
    devj10 and thresholds --method unilgl_j10); commit before the test runs."""
    import datetime
    z = json.loads((REPO / 'configs' / 'lidar_benchmarks' / 'unilgl_frozen.json').read_text())
    t = json.loads((OWN / 'thresholds_unilgl_j10.json').read_text())
    out = dict(method='unilgl_j10', base=dict(code=z['code'], checkpoint_md5=z.get('checkpoint_md5'),
                                              intensity=z['intensity'], score=z['score']),
               input=('10 consecutive scans (i-9 .. i; fewer at the start of a drive) joined in the frame of scan i; '
                      'query side: the stored scan-to-scan GICP odometry of the accumulation rows; map side: the map '
                      'poses of the protocol; then the authors\' single-scan values (crop 40 m, voxel 0.1 m and 0.4 m, '
                      'getBEV), as gen_bev.py with --bach_size=10'),
               odometry={'KITTI (stage 1, loop closure)': 'lidar_benchmarks/kitti_lc/kf/<seq>/rel.npy',
                         'MulRan loop closure': 'lidar_benchmarks/mulran_lc/kf/<seq>/rel.npy',
                         'MulRan across sessions, Sejong, NCLT, xs.py controls': 'lidar_benchmarks/<data>_xs/kf/<seq>/rel.npz'},
               thresholds={k: (v or {}).get('threshold') for k, v in t.items()},
               written=datetime.date.today().isoformat())
    FROZEN_J10.write_text(json.dumps(out, indent=1) + '\n')
    print(FROZEN_J10.read_text(), flush=True)


def main():
    global M
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['choice', 'devscore', 'rescore', 'thresholds', 'tables', 'freeze', 'drycheck', 'sanity',
                                    'sanity_mulran', 'perseq', 'devj10', 'freezej10'])
    ap.add_argument('--method', default='unilgl', help='unilgl (single scan) or unilgl_j10 (10 joined scans)')
    ap.add_argument('--intensity', default='', help='freeze: kitti=255,mulran=1,nclt=1')
    ap.add_argument('--score', default='', help='freeze: inliers or sim')
    ap.add_argument('--with-thresholds', action='store_true')
    ap.add_argument('--root', action='append', default=[])
    ap.add_argument('--field', default='inliers')
    ap.add_argument('--methods', default='ours_ufa,ours_uf,bevplace,unilgl,unilgl_j10')
    ap.add_argument('--tag', default='')
    ap.add_argument('--seq', default='07')
    a = ap.parse_args()
    M = a.method
    {'choice': cmd_choice, 'devscore': cmd_devscore, 'rescore': cmd_rescore, 'thresholds': cmd_thresholds,
     'tables': cmd_tables, 'freeze': cmd_freeze, 'drycheck': cmd_drycheck,
     'sanity': cmd_sanity, 'sanity_mulran': cmd_sanity_mulran,
     'perseq': cmd_perseq, 'devj10': cmd_devj10, 'freezej10': cmd_freezej10}[a.cmd](a)


if __name__ == '__main__':
    main()
