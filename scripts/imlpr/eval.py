"""Evaluation of the ImLPR runs (docs/baseline_imlpr.md). Reads the ground truth (evaluation only). Main environment.

  eval.py sanity                      the paper's MulRan DCC protocol (intra-session, 3 m sampling, 10 m, 60 s / 90 s)
  eval.py nclt_variant                NCLT intensity as stored or inverted: recall@1 at 5 m on the development sessions
  eval.py kitti_variant               KITTI rows linear over the data sheet field or from the nominal beam table: recall@1
                                      of the papers' rule on the KITTI development sequences (both KITTI tasks)
                                      (both write the choice to OUT/variants.json)
  eval.py thresholds --task kgl|klc|mlc|mxs|nclt   frozen threshold of a task from its development runs (written to the
                                      task's thresholds.json under 'imlpr' and to OUT/frozen.json); kgl without
                                      KITTI_POSES (the default pose file of the stored development runs), it is copied to
                                      the stage-1 'sem' file as well
  eval.py tables                      the count forms of the six test sets for ImLPR, ours (single scan, accumulation) and
                                      BEVPlace++ from the stored rows; OUT/tables.json, OUT/tables.md (KITTI_POSES=semantic)
  eval.py mapsize                     bytes per map entry and per km of map path

Count forms: (a) the papers' rule (queries with a map entry within R = 5 m, 3 m in MulRan loop closure): true by place
(within R) / by pose (2 m, 5 deg), answers, of them beyond R; (b) all queries, full check: found (2 m and 5 deg) / near
/ wrong (beyond 15 m), control answers; (c) all queries, position only: found within 2 m / near / wrong beyond 15 m;
(d) queries with a scan overlap of at least 20% (docs/eval_overlap.md), full check. Recall at 100% precision (R100) by
a full sweep of the score over all rows (u_test_eval.r100; control answers count as false).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LB = HERE.parent / 'lidar_benchmarks'
for p in (LB, HERE.parent / 'kitti_baselines', HERE.parent / 'spires_baselines', HERE.parent / 'baseline_scale'):
    sys.path.insert(0, str(p))
import data as Dm  # noqa: E402

M = 'imlpr'
OUT = Dm.MAIN / 'data' / 'work' / 'demos' / 'imlpr'
FROZEN = OUT / 'frozen.json'
BENCH = {'kgl': 'KITTI global localisation', 'klc': 'KITTI loop closure', 'mlc': 'MulRan loop closure',
         'mxs': 'MulRan across sessions', 'nclt': 'NCLT', 'sejong': 'MulRan Sejong'}
ROWS = {'imlpr': 'ImLPR', 'ours_uf': 'Ours, single scan', 'ours_ufa': 'Ours, accumulation', 'bevplace': 'BEVPlace++'}


# ---- sanity check: the paper's protocol on MulRan DCC -------------------------------------------------------------
def load_desc(data, seq, variant=''):
    import rows as R
    return R.Store(data, seq, variant)


def cmd_sanity(a):
    """Intra-session retrieval on DCC01, DCC02, DCC03 as the authors' eval/evaluate.py with the pickles of
    preprocess/generate_test_sets_img.py: frames every 3 m (straight-line distance to the last kept frame, base poses),
    queries at least 90 s after the first frame, database entries older than the query by more than 60 s, true
    neighbours within 10 m (x, y), the 200 nearest descriptors (L2) filtered to the older entries; recall@1 over the
    queries with a true neighbour; maximum F1 over 1,000 distance thresholds in [0, 1] (first neighbour)."""
    from scipy.spatial import cKDTree
    D = Dm.dataset('mulran')
    res = {}
    for seq in ('DCC01', 'DCC02', 'DCC03'):
        st = load_desc('mulran', seq)
        f1m = D.sampled(seq)
        Tb = D.poses(seq) @ np.linalg.inv(D.T_base_ouster)              # base poses (global_pose.csv frame)
        xyz = Tb[f1m, :3, 3]
        keep, last = [0], xyz[0]
        for k in range(1, len(f1m)):
            if np.linalg.norm(xyz[k] - last) > 3.0:
                keep.append(k)
                last = xyz[k]
        fr = f1m[keep]
        G = st.G[st.rows(fr)]
        ts = D.times(seq)[fr]
        xy = Tb[fr, :2, 3]
        tree_xy = cKDTree(xy)
        sq = (G ** 2).sum(1)
        t0 = ts.min()
        hits, n_eval, skipped = 0, 0, 0
        thr = np.linspace(0, 1, 1000)
        tp, fp, fn = np.zeros(1000), np.zeros(1000), np.zeros(1000)
        for q in range(len(fr)):
            if ts[q] - t0 < 90:
                continue
            true = [j for j in tree_xy.query_ball_point(xy[q], r=10.0) if ts[j] < ts[q] - 60]
            if not true:
                continue
            d2 = np.maximum(sq + sq[q] - 2.0 * (G @ G[q]), 0.0)        # exact L2 search (the authors' KDTree)
            idx = np.argsort(d2, kind='stable')[:min(200, len(fr))]
            dist = np.sqrt(d2[idx])
            ok = ts[idx] < ts[q] - 60
            idx, dist = idx[ok], dist[ok]
            if not len(idx):
                skipped += 1
                continue
            n_eval += 1
            right = idx[0] in true
            hits += right
            below = dist[0] < thr
            tp += below & right
            fp += below & ~right
            fn += ~below & right
        prec, rec = tp / (tp + fp + 1e-8), tp / (tp + fn + 1e-8)
        f1 = float(np.max(2 * prec * rec / (prec + rec + 1e-8)))
        res[seq] = dict(frames_3m=int(len(fr)), queries=n_eval, skipped_all_recent=skipped, r1=hits / max(n_eval, 1),
                        f1=f1)
        print(seq, res[seq], flush=True)
    res['average'] = dict(r1=float(np.mean([res[s]['r1'] for s in ('DCC01', 'DCC02', 'DCC03')])),
                          f1=float(np.mean([res[s]['f1'] for s in ('DCC01', 'DCC02', 'DCC03')])),
                          frames_3m=int(sum(res[s]['frames_3m'] for s in ('DCC01', 'DCC02', 'DCC03'))))
    res['paper'] = dict(DCC01=(0.909, 0.965), DCC02=(0.861, 0.945), DCC03=(0.825, 0.918), average=(0.865, 0.943),
                        scans=4328)
    print('average', res['average'], flush=True)
    (OUT / 'sanity.json').write_text(json.dumps(res, indent=1))


# ---- NCLT intensity: development choice ----------------------------------------------------------------------------
def cmd_nclt_variant(a):
    """Recall@1 at 5 m (BEVPlace++ Table IV form) over the development queries with a map entry within 5 m, per variant
    of the intensity channel; development sessions 2012-05-26 and 2012-08-20 against the 2012-01-15 map."""
    from scipy.spatial import cKDTree
    D = Dm.dataset('nclt')
    ent = D.sampled(D.MAP)
    PM = D.poses(D.MAP)[ent, :3, 3]
    tree = cKDTree(PM)
    res = {}
    for var in ('', 'inv'):
        r = {}
        mg = load_desc('nclt', D.MAP, var)
        Gm = mg.G[mg.rows(ent)]
        for s in D.DEV:
            st = load_desc('nclt', s, var)
            q = D.sampled(s)
            P = D.poses(s)[q, :3, 3]
            pos = tree.query(P)[0] <= 5.0
            top = np.argmax(st.G[st.rows(q)] @ Gm.T, axis=1)
            ok = np.linalg.norm(PM[top] - P, axis=1) <= 5.0
            r[s] = dict(positives=int(pos.sum()), hits=int(ok[pos].sum()), r1=round(100 * float(ok[pos].mean()), 2))
        r['both'] = round(100 * sum(r[s]['hits'] for s in D.DEV) / sum(r[s]['positives'] for s in D.DEV), 2)
        res[var or 'raw'] = r
        print(var or 'raw', r, flush=True)
    res['choice'] = max(('raw', 'inv'), key=lambda v: res[v]['both'])
    (OUT / 'nclt_variant.json').write_text(json.dumps(res, indent=1))
    _variant('nclt', '' if res['choice'] == 'raw' else res['choice'])
    print('choice', res['choice'])


def _variant(data, v):
    f = OUT / 'variants.json'
    z = json.loads(f.read_text()) if f.exists() else {}
    z[data] = v
    f.write_text(json.dumps(z, indent=1))
    _frozen_update(f'input_{data}', dict(kitti={'': 'linear rows over the data sheet field +2 to -24.8 deg',
                                               'beam': 'nearest beam of the nominal HDL-64E table'},
                                        nclt={'': 'intensity as stored', 'inv': 'intensity 255 - i'})[data][v]
                   + f" (describe.py --variant '{v}')")


def cmd_kitti_variant(a):
    """Recall@1 of the papers' rule per KITTI row form ('' linear rows over +2 to -24.8 deg, 'beam' nearest nominal beam)
    on the development sequences of both KITTI tasks: global localisation (07, 09, 13, 15, 16, 18; map and queries of
    the split, positives: a map frame within 5 m, the default pose file of the stored development runs) and loop closure
    (07, 09, 13, 15, 16, 18, 03, 04, 10; every frame, entries j < i - 100, positives: an entry within 5 m, SemanticKITTI
    poses). Hit: the first candidate within 5 m. The pooled recall decides (lead's rule of 2026-12-10)."""
    import kitti as K
    if K.POSES == 'semantic':
        raise SystemExit('kitti_variant: run without KITTI_POSES (the pose file of the development runs)')
    D = Dm.dataset('kitti')
    res = {}
    for var in ('', 'beam'):
        r = dict(kgl={}, klc={})
        for s in K.DEV:
            st = load_desc('kitti', s, var)
            P = K.poses(s)[:, :3, 3]
            mf, qf = K.map_frames(s), K.query_frames(s)
            Gm = st.G[st.rows(mf)]
            top = mf[np.argmax(st.G[st.rows(qf)] @ Gm.T, axis=1)]
            dmin = np.min(np.linalg.norm(P[qf][:, None] - P[mf][None], axis=2), axis=1)
            pos = dmin <= 5.0
            hit = np.linalg.norm(P[top] - P[qf], axis=1) <= 5.0
            r['kgl'][s] = dict(positives=int(pos.sum()), hits=int((hit & pos).sum()))
        for s in tuple(D.DEV) + tuple(D.NEG):
            st = load_desc('kitti', s, var)
            n = D.n(s)
            P = D.poses(s)[:, :3, 3]
            Gn = st.G[st.rows(np.arange(n))]
            pos_n, hit_n = 0, 0
            for i in range(101, n):
                m = i - 100
                d = np.linalg.norm(P[:m] - P[i], axis=1)
                if d.min() > 5.0:
                    continue
                pos_n += 1
                j = int(np.argmax(Gn[:m] @ Gn[i]))
                hit_n += d[j] <= 5.0
            r['klc'][s] = dict(positives=pos_n, hits=int(hit_n))
        for t in ('kgl', 'klc'):
            hp = sum(v['hits'] for v in r[t].values()), sum(v['positives'] for v in r[t].values())
            r[t + '_r1'] = round(100 * hp[0] / max(hp[1], 1), 2)
        tot = [sum(v['hits'] for t in ('kgl', 'klc') for v in r[t].values()),
               sum(v['positives'] for t in ('kgl', 'klc') for v in r[t].values())]
        r['pooled_r1'] = round(100 * tot[0] / max(tot[1], 1), 2)
        res[var or 'linear'] = r
        print(var or 'linear', {k: v for k, v in r.items() if k.endswith('r1')}, flush=True)
    res['choice'] = max(('linear', 'beam'), key=lambda v: res[v]['pooled_r1'])
    (OUT / 'kitti_variant.json').write_text(json.dumps(res, indent=1))
    _variant('kitti', '' if res['choice'] == 'linear' else 'beam')
    print('choice', res['choice'])


# ---- thresholds -----------------------------------------------------------------------------------------------------
def _frozen_update(key, val):
    z = json.loads(FROZEN.read_text()) if FROZEN.exists() else {}
    z[key] = val
    FROZEN.parent.mkdir(parents=True, exist_ok=True)
    FROZEN.write_text(json.dumps(z, indent=1))


def cmd_thresholds(a):
    if a.task == 'kgl':
        import kitti as K
        import eval_kitti as EK
        if K.POSES == 'semantic':
            raise SystemExit('kgl thresholds: run without KITTI_POSES (development runs with the default pose file)')
        runs = EK.dev_runs(M)
        bad = pd.concat([r.loc[r['acc'] & ((r['kind'] != 'own') | (r['te'] > EK.WRONG_M)), 'sc'] for r in runs])
        thr = float(bad.max()) if len(bad) else -np.inf
        own = [r for r in runs if r['kind'].iloc[0] == 'own']
        c = pd.concat([EK.classes(r, thr) for r in own])
        ctl = sum(int((EK.classes(r, thr) == 'wrong').sum()) for r in runs if r['kind'].iloc[0] != 'own')
        res = dict(threshold=thr, dev=EK.fnw(c), dev_queries=int(len(c)),
                   dev_positives=int(sum(r['pos'].sum() for r in own)), dev_control_neg_answers=ctl,
                   note='development runs with the default pose file (as the stored baselines); copied to sem/')
        for f in (EK.THR, EK.THR.parent / 'sem' / 'thresholds.json'):
            z = json.loads(f.read_text())
            z[M] = res
            f.write_text(json.dumps(z, indent=1))
        print(M, res, flush=True)
        _frozen_update('kgl', res)
        return
    import lc as L
    import lc_eval as LE
    import xs as X
    import xs_eval as XE
    ns = argparse.Namespace(methods=M)
    if a.task in ('klc', 'mlc'):
        ns.data = 'kitti' if a.task == 'klc' else 'mulran'
        LE.cmd_thresholds(ns)
        f = L.out_root(ns.data) / 'thresholds.json'
    else:
        ns.data = 'nclt' if a.task == 'nclt' else 'mulran'
        XE.cmd_thresholds(ns)
        f = X.out_root(ns.data) / 'thresholds.json'
    _frozen_update(a.task, json.loads(f.read_text())[M])


# ---- tables ---------------------------------------------------------------------------------------------------------
def frame(bench, m):
    """Scored rows of a method on a test set (columns own, seq, frame, te, re, R, pos, acc, sc), with the conventions of
    the stored tables: u_test_eval.frames for the baselines, the map rule (map_null.rule_frame) for ours, sejong_eval.frame
    for Sejong."""
    import map_null as MN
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
        import u_test_eval as UT
        MN.set_mode('')
        d = pd.concat(UT.frames(bench, m), ignore_index=True)
    MN.set_mode('')
    return d


def forms(d):
    import map_null as MN
    import u_test_eval as UT
    acc, sc = d['acc'].to_numpy(bool), d['sc'].to_numpy(float)
    sc = np.where(np.isfinite(sc), sc, -np.inf)
    r = MN.test_table(d, acc, sc)
    own = d['own'].to_numpy(bool)
    te = d['te'].to_numpy(float)
    near2 = te <= 2.0
    c = dict(queries=int(own.sum()), found=int((acc & own & near2).sum()), wrong=int((acc & own & (te > 15.0)).sum()),
             control=int((acc & ~own).sum()))
    c['near'] = int((acc & own).sum()) - c['found'] - c['wrong']
    r['c'] = c
    r['r100_c'] = UT.r100(own & near2, (own & (te > 15.0)) | ~own, sc, int(own.sum()))
    return r


def overlap_form(bench, d, t=0.2):
    """Form (d): queries with overlap >= t (overlap.py parquet, variant a); found / near / wrong among them, recall,
    R100 by the full sweep (overlap.py sweep); control rows false."""
    import overlap as O
    import u_test_eval as UT
    files = sorted(O.OUT.glob(f'{bench}_*.parquet'))
    if not files:
        return None
    ov = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    ov['seq'] = ov['seq'].astype(str)
    d = d.copy()
    d['seq'] = d['seq'].astype(str)
    d = d.merge(ov[['seq', 'frame', 'ov_a']].drop_duplicates(['seq', 'frame']), on=['seq', 'frame'], how='left')
    own, acc = d['own'].to_numpy(bool), d['acc'].to_numpy(bool)
    te, re = d['te'].to_numpy(float), d['re'].to_numpy(float)
    sc = np.where(np.isfinite(d['sc'].to_numpy(float)), d['sc'].to_numpy(float), -np.inf)
    pose = (te <= 2.0) & (re <= 5.0)
    false = (own & (te > 15.0)) | ~own
    ans = own & (d['ov_a'].fillna(0).to_numpy() >= t)
    found = acc & ans & pose
    wrong = acc & ans & (te > 15.0)
    return dict(counted=int(ans.sum()), found=int(found.sum()), near=int((acc & ans).sum() - found.sum() - wrong.sum()),
                wrong=int(wrong.sum()), recall=round(100.0 * found.sum() / max(ans.sum(), 1), 1),
                false_all=int((acc & false).sum()), r100=UT.r100(ans & pose, false, sc, int(ans.sum())))


def times(bench, d):
    out = {}
    for k in ('wall_s', 't_img', 't_net', 't_retr'):
        if k in d:
            v = pd.to_numeric(d.loc[d['own'], k], errors='coerce')
            if v.notna().any():
                out[k] = round(1e3 * float(v.median()), 2)
    return out


def cmd_tables(a):
    os.environ.setdefault('KITTI_POSES', 'semantic')
    import kitti as K
    if K.POSES != 'semantic':
        raise SystemExit('tables: KITTI_POSES=semantic')
    res = json.loads((OUT / 'tables.json').read_text()) if (OUT / 'tables.json').exists() else {}
    for bench in a.bench.split(','):
        for m in a.methods.split(','):
            try:
                d = frame(bench, m)
            except Exception as e:                       # noqa: BLE001  (recorded)
                res[f'{bench}/{m}'] = dict(error=f'{type(e).__name__}: {e}'[:300])
                print(bench, m, res[f'{bench}/{m}'], flush=True)
                continue
            if d is None:
                continue
            r = forms(d)
            r['d20'] = overlap_form(bench, d)
            if m == M:
                r['time_ms'] = times(bench, pd.concat(_raw(bench), ignore_index=True))
            res[f'{bench}/{m}'] = r
            print(bench, m, json.dumps(r), flush=True)
            (OUT / 'tables.json').write_text(json.dumps(res, indent=1))
    md(res)


def _raw(bench):
    """The ImLPR rows with their timing columns (own rows only)."""
    import u_test_eval as UT
    if bench == 'sejong':
        import xs as X
        import xs_eval as XE
        d = XE.load(X.out_root('mulran'), M, 'Sejong02', 'own')
        return [d.assign(own=True)]
    return [f[f['own']] for f in UT.frames(bench, M)]


def md(res):
    L = ['| Set | Method | (a) papers: positives; place / pose; answers (beyond R) | R100 (a) | (b) all, full check: '
         'found / near / wrong; control | R100 (b) | (c) all, position only: found / near / wrong; control | R100 (c) | '
         '(d) overlap 20%: counted; found / near / wrong; recall | R100 (d) |', '|---|---|---|---|---|---|---|---|---|---|']
    for bench in BENCH:
        for m in ROWS:
            r = res.get(f'{bench}/{m}')
            if not r or 'error' in r:
                continue
            A, B, C, O = r['a'], r['b'], r['c'], r.get('d20') or {}
            L.append(f"| {BENCH[bench]} | {ROWS[m]} | {A['positives']:,}; {A['place']:,} / {A['pose']:,}; {A['answers']:,} "
                     f"({A['wrong']:,}) | {r['r100_a']} | {B['found']:,} / {B['near']:,} / {B['wrong']:,}; {B['control']} | "
                     f"{r['r100_b']} | {C['found']:,} / {C['near']:,} / {C['wrong']:,}; {C['control']} | {r['r100_c']} | "
                     + (f"{O['counted']:,}; {O['found']:,} / {O['near']:,} / {O['wrong']:,}; {O['recall']} | {O['r100']} |"
                        if O else '- | - |'))
    (OUT / 'tables.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


# ---- map size -------------------------------------------------------------------------------------------------------
def cmd_mapsize(a):
    os.environ.setdefault('KITTI_POSES', 'semantic')
    import kitti as K
    B = 8448 * 4                                          # one float32 descriptor per entry; the pose (128 B) apart
    out = {}

    def km(P):
        return float(np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1).sum()) / 1e3

    for s in K.TEST:
        mf = K.map_frames(s)
        out[f'kgl/{s}'] = dict(entries=len(mf), km=km(K.poses(s)[mf]))
    Kd = Dm.dataset('kitti')
    for s in Kd.TEST:
        out[f'klc/{s}'] = dict(entries=Kd.n(s), km=km(Kd.poses(s)))
    Md = Dm.dataset('mulran')
    for s in Md.LC_TEST + ('DCC01', 'Riverside01', 'Sejong01'):
        e = Md.sampled(s)
        out[f'mulran/{s}'] = dict(entries=len(e), km=km(Md.poses(s)[e]))
    Nd = Dm.dataset('nclt')
    e = Nd.sampled(Nd.MAP)
    out[f'nclt/{Nd.MAP}'] = dict(entries=len(e), km=km(Nd.poses(Nd.MAP)[e]))
    for v in out.values():
        v.update(bytes_per_entry=B, mb=round(v['entries'] * B / 1e6, 1), mb_per_km=round(v['entries'] * B / 1e6 / v['km'], 1),
                 km=round(v['km'], 2))
    (OUT / 'mapsize.json').write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['sanity', 'nclt_variant', 'kitti_variant', 'thresholds', 'tables', 'mapsize'])
    ap.add_argument('--task', default='')
    ap.add_argument('--bench', default=','.join(BENCH))
    ap.add_argument('--methods', default=','.join(ROWS))
    a = ap.parse_args()
    {'sanity': cmd_sanity, 'nclt_variant': cmd_nclt_variant, 'kitti_variant': cmd_kitti_variant,
     'thresholds': cmd_thresholds, 'tables': cmd_tables,
     'mapsize': cmd_mapsize}[a.cmd](a)


if __name__ == '__main__':
    main()
