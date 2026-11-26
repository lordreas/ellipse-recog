"""Learned-retrieval baseline, B4 step 3: answer, labels and decision per map size and K (tune part only).

    M="scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python"
    $M scripts/aerial/lr_eval.py --tag full --var megaloc_black_r24 --sizes 1,4,9,16,25,49,100 --Ks 20,100

Per query and map size: the merged top-K list of the retrieval (``lr_query.merged``), the RoMa result of every pair
(``lr_match.py``, store of ``lr_pairs.py``). The answer is the tile with the most RANSAC inliers (ties: the better
retrieval rank) and the pose of its fit. The CONTROL is the same on the control list (the tiles within 300 m of the
truth removed): every answer there is false.

Decision: accept if the inlier count of the answer exceeds a threshold. Two rules, both with the threshold of a
query taken from the other half of the queries (even / odd index; the half split of ``g2_eval.evaluate``):
- ``tail``: the tail rule 1e-3 of ``g2_eval.tail_threshold`` on the inlier counts of the false hypotheses (fitted pose
  more than 50 m from the truth; tile centre if no fit) among the K of every query of the half, in-map and control;
  the larger of the two values;
- ``maxctrl``: the largest inlier count of a control answer of the half.

Labels (evaluation, ORACLE): found = within 10 m and 5 deg; near = within 50 m, not found; wrong place = beyond 50 m
(or no pose). ``true_in_K`` = a pair of the K whose fitted pose is found. ``r@K`` = a tile of the first K whose
centre is within 50 m of the true nadir point. Output: results/lr-<tag>-<var>-<matcher>.csv (one row per map size, K,
rule, query) and a printed table.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lr_common as L  # noqa: E402
import lr_query as LQ  # noqa: E402
from lr_pairs import store  # noqa: E402

P_QUERY = 1e-3


def tail_threshold(v, N, p_query=P_QUERY, q_u=0.99):
    """``g2_eval.tail_threshold`` on a pooled vector of false-hypothesis scores."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    u = float(np.quantile(v, q_u))
    ex = v[v > u] - u
    if len(ex) < 5:
        return np.nan
    beta = float(ex.mean())
    return u + beta * math.log(N * (1 - q_u) / p_query)


def load_store(tag, var, matcher):
    res = {}
    for f in sorted(glob.glob(f'{store(tag, var)}/pairs_*.npz')):
        name = os.path.basename(f)[6:-4]
        o = f'{store(tag, var)}/{matcher}_{name}.npz'
        if not os.path.exists(o):
            print('not matched yet:', o)
            continue
        p, r = np.load(f), np.load(o)
        assert r['done'].all(), o
        cols = {k: r[k] for k in ('inl', 'inl4', 'inl12', 'te', 'tn', 'head', 'scale', 'n_conf', 'ms_match', 'ms_crop',
                                  'ms_fit') if k in r.files}
        for i, key in enumerate(zip(p['frame'].tolist(), p['piece'].tolist(), p['idx'].tolist())):
            res[key] = {k: float(v[i]) for k, v in cols.items()}
    return res


def table(lst, frames, R, K, score, T, H):
    """Per query arrays of the first K pairs of a list: scores, poses, labels."""
    Pi, Ii = lst[0][:, :K], lst[1][:, :K]
    C = LQ.centres(Pi, Ii)
    nq = len(frames)
    sc = np.zeros((nq, K))
    pose = np.full((nq, K, 3), np.nan)
    for q in range(nq):
        for k in range(K):
            r = R[(int(frames[q]), int(Pi[q, k]), int(Ii[q, k]))]
            sc[q, k] = r[score]
            pose[q, k] = (r['te'], r['tn'], r['head'])
    d = np.hypot(pose[..., 0] - T[:, None, 0], pose[..., 1] - T[:, None, 1])
    dc = np.hypot(*(C - T[:, None, :]).transpose(2, 0, 1))
    he = L.ang_diff(pose[..., 2], H[:, None])
    dd = np.where(np.isfinite(d), d, dc)
    found = (d <= L.FOUND_M) & (he <= L.FOUND_DEG)
    return sc, d, he, dd, found, dc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--var', required=True)
    ap.add_argument('--matcher', default='out')
    ap.add_argument('--sizes', default='1')
    ap.add_argument('--Ks', default='20')
    ap.add_argument('--scores', default='inl')
    ap.add_argument('--out', default='', help='output CSV (default results/lr-<tag>-<var>-<matcher>.csv)')
    ap.add_argument('--frozen', default='', help='JSON file {K: threshold}: one frozen threshold per K for every query '
                    '(rule "frozen"; the held-out run); no threshold is fitted here')
    a = ap.parse_args()
    frozen = {int(k): float(v) for k, v in json.load(open(a.frozen))['thr'].items()} if a.frozen else None
    meta = json.load(open(f'{L.LR}/q/{a.tag}/meta.json'))
    frames = np.array(meta['frames'])
    T, H = L.truth(frames)                                      # ORACLE (labels and calibration of the threshold)
    R = load_store(a.tag, a.var, a.matcher)
    nq = len(frames)
    halves = {'even': np.arange(0, nq, 2), 'odd': np.arange(1, nq, 2)}
    rows = []
    summ = []
    for P in [int(s) for s in a.sizes.split(',')]:
        lin = LQ.merged(a.tag, a.var, L.nested(P))
        lco = LQ.merged(a.tag, a.var, L.nested(P), control=True)
        for K in [int(k) for k in a.Ks.split(',')]:
            try:
                tin = {s: table(lin, frames, R, K, s, T, H) for s in a.scores.split(',')}
                tco = {s: table(lco, frames, R, K, s, T, H) for s in a.scores.split(',')}
            except KeyError as e:
                print(f'{L.KM2[P]} km2, K {K}: pair {e} not matched; skipped')
                continue
            for s in tin:
                sc, d, he, dd, found, dc = tin[s]
                scc, dcc, hec, ddc, foundc, dcc_tile = tco[s]
                assert (dcc_tile > LQ.CTRL_M).all(), 'a control tile lies within 300 m of the truth'
                j = np.argmax(sc, 1)                            # first maximum = best retrieval rank among ties
                jc = np.argmax(scc, 1)
                best = sc[np.arange(nq), j]
                bestc = scc[np.arange(nq), jc]
                thr = {}
                if frozen is None:
                    for h, rows_h in halves.items():
                        v_in = np.concatenate([sc[q][dd[q] > L.WRONG_M] for q in rows_h])
                        v_c = scc[rows_h].ravel()
                        t_tail = max(tail_threshold(v_in, K), tail_threshold(v_c, K))
                        thr[h] = dict(tail=t_tail, maxctrl=float(bestc[rows_h].max()))
                    rules = ('tail', 'maxctrl')
                else:
                    if K not in frozen:
                        continue
                    thr = {h: dict(frozen=frozen[K]) for h in halves}
                    rules = ('frozen',)
                rtrue = dc <= L.TRUE_TILE_M
                ms = np.array([sum(R[(int(frames[q]), int(lin[0][q, k]), int(lin[1][q, k]))].get(c, 0.0)
                                   for k in range(K) for c in ('ms_crop', 'ms_match', 'ms_fit')) for q in range(nq)])
                for rule in rules:
                    for q in range(nq):
                        h = 'even' if q % 2 == 0 else 'odd'
                        th = thr['odd' if h == 'even' else 'even'][rule]
                        if not np.isfinite(th):
                            th = thr['odd' if h == 'even' else 'even']['maxctrl']
                        acc = bool(best[q] > th)
                        k = j[q]
                        te, re_ = d[q, k], he[q, k]
                        fnd = bool(found[q, k])
                        near = bool(not fnd and np.isfinite(te) and te <= L.WRONG_M)
                        rows.append(dict(km2=L.KM2[P], K=K, score=s, rule=rule, frame=int(frames[q]), half=h, thr=th,
                                         chosen=int(k), score_best=best[q], accepted=acc, te=te, he=re_,
                                         found=acc and fnd, near=acc and near, wrong_place=acc and not fnd and not near,
                                         best_found=fnd, true_in_K=bool(found[q].any()),
                                         first_true_tile=int(np.argmax(rtrue[q])) if rtrue[q].any() else -1,
                                         ctrl_score=bestc[q], ctrl_accepted=bool(bestc[q] > th),
                                         ctrl_te=dcc[q, jc[q]], ctrl_chosen=int(jc[q]), ms_matching=ms[q]))
                    df = pd.DataFrame([r for r in rows if r['km2'] == L.KM2[P] and r['K'] == K and r['score'] == s
                                       and r['rule'] == rule])
                    summ.append(dict(km2=L.KM2[P], K=K, score=s, rule=rule,
                                     **{f'r@{k}': int(((df.first_true_tile >= 0) & (df.first_true_tile < k)).sum())
                                        for k in (1, 5, 20, 100, 300) if k <= K},
                                     true_in_K=int(df.true_in_K.sum()), best_found=int(df.best_found.sum()),
                                     found=int(df.found.sum()), near=int(df.near.sum()),
                                     wrong=int(df.wrong_place.sum()), no_answer=int((~df.accepted).sum()),
                                     ctrl_acc=int(df.ctrl_accepted.sum()),
                                     thr=f"{thr['even'][rule]:.0f}/{thr['odd'][rule]:.0f}"))
    out = a.out or f'{L.RES}/lr-{a.tag}-{a.var}-{a.matcher}.csv'
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(summ).to_string(index=False))
    print('->', out)


if __name__ == '__main__':
    main()
