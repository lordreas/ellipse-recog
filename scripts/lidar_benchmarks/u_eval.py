"""Unified method U on the development sets (docs/unified_method.md): the test2 decision (theta, delta) applied to the
stored scores of KITTI, MulRan, NCLT and Oxford Spires tuning; calibration by the policy of docs/spires_tls_bench.md
19.0 (tls_lmrules.calibrate). Evaluation only (reads the ground truth).

  u_eval.py [--method ours_u|ours_uo]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'spires'))
import data as Dm  # noqa: E402
import lc as L  # noqa: E402
import lc_eval as LE  # noqa: E402
import xs as X  # noqa: E402
import xs_eval as XE  # noqa: E402

LAB = {'found': 'true', 'near': 'near', 'wrong': 'wrong', 'none': 'none'}


def _frame_rows(d, cls, kind, R=5.0):
    s = [(-np.inf if (sc is None or not isinstance(sc, list) or p is None) else float(sc[int(p)]))
         for sc, p in zip(d['lm_score'], d['lm_pick'])]
    g = [(-np.inf if m is None or (isinstance(m, float) and np.isnan(m)) else float(m)) for m in d['lm_margin']]
    n = [float(x) if x is not None and not (isinstance(x, float) and np.isnan(x)) else 1.0 for x in d['n_lm']]
    lab = ['control' if kind == 'control' and c != 'none' else LAB[c] if kind != 'control' else 'none' for c in cls]
    top1 = list(d['top_ok']) if 'top_ok' in d else [False] * len(d)
    pos = d['pos'] if 'pos' in d else d['pos5'] if 'pos5' in d else [False] * len(d)
    return pd.DataFrame(dict(s=s, g=g, n=n, lab=lab, top1=top1, own=kind != 'control', pos=list(pos),
                             te=list(d['te']), R=R, part=kind))


def lc_data(name, method):
    D = Dm.dataset(name)
    root = L.out_root(name)
    parts = []
    for s in LE.dev_seqs(D):
        d = LE.load(root, method, s, 'lc', 'main')
        if d is not None:
            d = LE.score_rows(D, d)
            parts.append(_frame_rows(d, LE.classes(d), 'lc', float(d['R'].iloc[0])))
        c = LE.control_run(D, root, method, s)
        if c is not None:
            c = LE.score_rows(D, c, 'main')
            parts.append(_frame_rows(c, LE.classes(c), 'control'))
    return parts


def mulran_data(method):
    D = Dm.dataset('mulran')
    parts = lc_data('mulran', method)
    root = X.out_root('mulran')
    d = XE.load(root, method, 'Riverside03', 'own')
    if d is not None:
        d = XE.score_rows(D, d)
        c = XE.classes(d, None)
        parts.append(_frame_rows(d, c, 'xs'))
    return pd.concat(parts, ignore_index=True)


def nclt_xs_data(method):
    """NCLT development from xs.py runs (the accumulation row ours_ua)."""
    D = Dm.dataset('nclt')
    root = X.out_root('nclt')
    parts = []
    for s in D.DEV:
        for kind in ('own', 'control'):
            d = XE.load(root, method, s, kind)
            if d is None:
                continue
            d = XE.score_rows(D, d)
            parts.append(_frame_rows(d, XE.classes(d, None), 'xs' if kind == 'own' else 'control'))
    return pd.concat(parts, ignore_index=True)


def nclt_data():
    """NCLT: run lm_test2 of nclt_diag.py (scanner values, list of 50, test2 scores); n from the landmark cache."""
    import nclt_lmeval as NE
    from ellipse_recog.landmarks.base import CachedExtractor, make_extractor
    D = Dm.dataset('nclt')
    cfg = json.loads((NE.ROOT / 'lm_test2' / 'config.json').read_text())['set']
    ex = CachedExtractor(make_extractor(cfg['landmarks'], **cfg['landmark_params']),
                         Dm.REPO / 'data' / 'work' / 'landmarks')          # the cache of the runs (this checkout)
    rows = NE.load('lm_test2')
    raw = [json.loads(x) for k in ('own', 'control')
           for x in open(NE.ROOT / 'lm_test2' / f'2012-05-26_2012-08-20_{k}.jsonl')]
    ex2 = CachedExtractor(make_extractor(cfg['landmarks'], **cfg['landmark_params']),
                          Dm.MAIN / 'data' / 'work' / 'landmarks')         # the shared cache (other checkouts)
    n = []
    for r in raw:
        p = ex.path(D.uid(r['seq'], r['frame']))
        p = p if p.exists() else ex2.path(D.uid(r['seq'], r['frame']))
        if not p.exists():
            raise FileNotFoundError(f'no landmark cache for {r["seq"]} {r["frame"]}: n unknown')
        n.append(float(len(np.load(p)['xyz'])))
    lab = [{'found': 'true', 'control': 'control'}.get(r['cls'], r['cls']) for r in rows]
    from scipy.spatial import cKDTree
    ent = cKDTree(D.poses(D.MAP)[D.sampled(D.MAP)][:, :3, 3])           # the 1 m map entries of the baselines
    te, pos = [], []
    for r in raw:
        T = D.poses(r['seq'])[r['frame']]
        pos.append(ent.query(T[:3, 3])[0] <= 5.0)
        te.append(np.inf if r['est'] is None else float(np.linalg.norm(np.asarray(r['est']).reshape(4, 4)[:3, 3]
                                                                         - T[:3, 3])))
    return pd.DataFrame(dict(s=[r['s'] for r in rows], g=[r['gap'] for r in rows], n=n, lab=lab,
                             top1=[r['top1'] for r in rows], own=[r['kind'] == 'own' for r in rows], pos=pos, te=te,
                             R=5.0))


def spires_data(var='C'):
    """Oxford Spires tuning, variant C (objects + top-view corners, list of 50), stored round-10 scores."""
    import tls_lmrules as T
    Ls = T.lists(var)
    S = pd.read_pickle(T.D.DENSE / f'r10_{var}.pkl')
    s, g, lab, _ = T.candidates_t2(Ls, S, ('excess', '03'), 'b')
    return pd.DataFrame(dict(s=s, g=g, n=np.maximum(Ls['n'].to_numpy(float), 1), lab=lab, top1=False,
                             own=(Ls['form'] == 'B').to_numpy(), pos=(Ls['form'] == 'B').to_numpy(), te=np.nan,
                             R=5.0))                                       # every tuning query lies in the map


def T_first_true(var):
    import tls_lmrules as T
    Ls = T.lists(var)
    return [isinstance(q['lab'], list) and bool(q['lab']) and q['lab'][0] == 'true' for q in Ls[Ls['form'] == 'B'].to_dict('records')]


def evaluate(d, th, de, share=False):
    s, g = (d['s'] / d['n'], d['g'] / d['n']) if share else (d['s'], d['g'])
    acc = (s >= th) & (g >= de)
    o = {k: int((acc & (d['lab'] == k)).sum()) for k in ('true', 'near', 'wrong', 'control')}
    own = d['own'].astype(bool)
    p = acc & d['pos'].astype(bool) & own                          # form 1: the papers' positives
    known = d['te'].notna().any()
    place = d['te'] <= d['R']
    o['p'] = dict(positives=int((d['pos'].astype(bool) & own).sum()), answers=int(p.sum()),
                  tp_place=int((p & place).sum()) if known else None, tp_pose=int((p & (d['lab'] == 'true')).sum()),
                  wrong=int((p & ~place).sum()) if known else int((p & (d['lab'] == 'wrong')).sum()))
    return o


def calibrate(d, share=False):
    import tls_lmrules as T
    s, g = (d['s'] / d['n'], d['g'] / d['n']) if share else (d['s'], d['g'])
    grid, mg = (T.GRID_DS, T.MARGIN_SHARE) if share else (T.GRID_DC, T.MARGIN_COUNT)
    th, de, _, _ = T.calibrate(s.to_numpy(float), g.to_numpy(float), d['lab'].to_numpy(object), grid, mg,
                               np.ones(len(d), bool))
    return float(th), float(de)


def fmt(o):
    p = o['p']
    return (f"pos {p['positives']}: place {p['tp_place']} pose {p['tp_pose']} of {p['answers']} answers, wrong "
            f"{p['wrong']} | all: {o['true']} / {o['near']} / {o['wrong']}, control {o['control']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', default='ours_u')
    a = ap.parse_args()
    data = {'KITTI': pd.concat(lc_data('kitti', a.method), ignore_index=True), 'MulRan': mulran_data(a.method)}
    if a.method == 'ours_ua':
        data['NCLT'] = nclt_xs_data(a.method)
    if a.method == 'ours_u':
        data['NCLT'] = nclt_data()
        data['Spires'] = spires_data()
    res = {}
    for k, d in data.items():
        own = d[d['own']]
        op = own[own['pos'].astype(bool)]
        res[k] = dict(queries=int(len(own)), control_queries=int((~d['own']).sum()),
                      oracle_top1_on_positives=round(100 * float(op['top1'].mean()), 1),
                      transfer=fmt(evaluate(d, 18.8, 5.0)), cal=calibrate(d), cal_share=calibrate(d, True))
        res[k]['own_cal'] = fmt(evaluate(d, *res[k]['cal']))
    if len(data) == 4:
        th = max(r['cal'][0] for r in res.values())
        de = max(r['cal'][1] for r in res.values())
        ths = max(r['cal_share'][0] for r in res.values())
        des = max(r['cal_share'][1] for r in res.values())
        for k, d in data.items():
            rest = pd.concat([v for kk, v in data.items() if kk != k], ignore_index=True)
            lth, lde = calibrate(rest)
            sth, sde = calibrate(rest, True)
            res[k].update(common=fmt(evaluate(d, th, de)), common_share=fmt(evaluate(d, ths, des, True)),
                          lodo=(lth, lde), lodo_result=fmt(evaluate(d, lth, lde)),
                          lodo_share=(sth, sde), lodo_share_result=fmt(evaluate(d, sth, sde, True)))
        res['common'] = dict(theta=th, delta=de, theta_share=ths, delta_share=des)
    if 'part' in data['MulRan']:                     # MulRan by part (loop closure Riverside03; Riverside01 -> 03)
        d = data['MulRan']
        for part in ('lc', 'xs'):
            sub = d[(d['part'] == part) | (d['part'] == 'control')] if part == 'xs' else d[d['part'] == part]
            res[f'MulRan_{part}'] = dict(transfer=fmt(evaluate(sub, 18.8, 5.0)),
                                         own_cal=fmt(evaluate(sub, *res['MulRan']['cal'])),
                                         **({'common': fmt(evaluate(sub, res['common']['theta'],
                                                                    res['common']['delta']))} if 'common' in res else {}))
    if a.method == 'ours_u':                         # item A: Spires single scans (variant Cs), own calibration
        d = spires_data('Cs')
        c = calibrate(d)
        res['Spires_scan'] = dict(queries=int(d['own'].sum()), transfer=fmt(evaluate(d, 18.8, 5.0)), cal=c,
                                  own_cal=fmt(evaluate(d, *c)),
                                  common=fmt(evaluate(d, res['common']['theta'], res['common']['delta'])),
                                  oracle_top1=round(100 * float(np.mean(T_first_true('Cs'))), 1))
    for name in ('kitti', 'mulran'):                 # oracle top 1 (position within the revisit radius) on positives
        D = Dm.dataset(name)
        o = []
        for m in ('ours', a.method):
            v = []
            for sq in LE.dev_seqs(D):
                dd = LE.load(L.out_root(name), m, sq, 'lc', 'main')
                if dd is not None:
                    dd = LE.score_rows(D, dd)
                    v += list(dd.loc[dd['pos'], 'top_ok'])
            o.append(round(100 * float(np.mean(v)), 1) if v else None)
        res[f'oracle_top1_lc_{name}_list8_vs_list50'] = o
    for k, v in res.items():
        print(k, json.dumps(v))
    (Dm.OUT / f'unified_{a.method}.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
