"""Evaluator of the Commerge front part on Boreas: per-query table with the truth (evaluation only).

Reads the raw rows of `cm_query.py` (data/work/demos/commerge/raw/<tag>/*.jsonl), the ground truth of the query
(the data layer's `gt_T_map_lidar`) and the map keyframe poses, and writes data/work/demos/commerge/tables/cm-<tag>.csv
with one row per query:

- retrieval: top-1 keyframe, SOLiD similarity of the top 1 and 2, distance of the top-1 keyframe to the true query
  position (`top1_dist`), distance of the nearest map keyframe (`kf_dist`); Recall@1 terms for their true-match rule
  (5 m, Commerge / SOLiD release: "a pair is correct within 5 m in ground truth") and for 15 m (`r1_5`, `gt_5`,
  `r1_15`, `gt_15`);
- registration: KISS-Matcher inliers, the pose errors after KISS-Matcher (`te_kiss`, `re_kiss`) and after GICP
  (`te_gicp`, `re_gicp`);
- decision with the thresholds of `thresholds.json` (chosen on Glen Shields validation by `cm_thresholds.py`):
  `acc`, class after KISS-Matcher `cls_kiss` and after GICP `cls_gicp` (found / near / wrong / none);
- times (`t_desc`, `t_ret`, `t_kiss`, `t_gicp`, s) and, on the freeway, the direction, the distance to the map drive
  and our stored reference class (`ours`, column `obj` of fw-direction-perscan.csv).

    env -u PYTHONPATH uv run python scripts/commerge/cm_eval.py --tag fw-same
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import cm_lib as L  # noqa: E402
from cm_query import PACK_MAP  # noqa: E402

PERSCAN = L.DATA / 'work/demos/limits/tables/fw-direction-perscan.csv'
GSE_REF = L.DATA / 'work/demos/limits/tables/fo-f2a-gse.csv'


def load_raw(tag: str) -> pd.DataFrame:
    rows = []
    for p in sorted((L.WORK / 'raw' / tag).glob('*.jsonl')):
        for s in p.read_text().splitlines():
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError:
                pass                                # a line cut by a killed run
    d = pd.DataFrame(rows).drop_duplicates('uid')
    return d


def thresholds() -> dict:
    p = L.WORK / 'thresholds.json'
    return json.loads(p.read_text()) if p.exists() else {'sim': 0.0, 'inliers': 0}


def evaluate(tag: str, pack: str, thr: dict | None = None) -> pd.DataFrame:
    from ellipse_recog.boreas.sequence import Sequence
    d = load_raw(tag)
    z = np.load(L.WORK / 'maps' / f'{PACK_MAP[pack]}.npz', allow_pickle=True)
    kf = z['T'][:, :3, 3]
    seqs = {}
    out = []
    for r in d.itertuples():
        if r.sequence not in seqs:
            seqs[r.sequence] = Sequence(r.sequence, L.BOREAS, require_complete=False)
        Tg = seqs[r.sequence].gt_T_map_lidar(int(r.lidar_stamp))          # evaluator only
        p = Tg[:3, 3]
        dist = np.linalg.norm(kf - p, axis=1)
        top1 = int(r.top[0])
        Tk = np.asarray(r.T_kiss).reshape(4, 4)
        Tq = np.asarray(r.T_gicp).reshape(4, 4)
        tek, rek = L.pose_error(Tk, Tg) if r.reg_ok else (np.nan, np.nan)
        teg, reg_ = L.pose_error(Tq, Tg) if r.reg_ok else (np.nan, np.nan)
        out.append(dict(uid=r.uid, set=r.set, sequence=r.sequence, lidar_stamp=r.lidar_stamp,
                        top1=top1, sim1=r.sim[0], sim2=r.sim[1], top1_dist=float(dist[top1]),
                        kf_dist=float(dist.min()),
                        r1_5=int(dist[top1] <= 5.0), gt_5=int(dist.min() <= 5.0),
                        r1_15=int(dist[top1] <= 15.0), gt_15=int(dist.min() <= 15.0),
                        # the right place along the route: top 1 within 15 m of the map keyframe nearest to the truth
                        place_dist=float(np.linalg.norm(kf[top1] - kf[int(np.argmin(dist))])),
                        r1_place=int(np.linalg.norm(kf[top1] - kf[int(np.argmin(dist))]) <= 15.0),
                        reg_ok=int(r.reg_ok), inliers=r.inliers, gicp_ok=int(r.gicp_ok), gicp_err=r.gicp_err,
                        te_kiss=tek, re_kiss=rek, te_gicp=teg, re_gicp=reg_,
                        t_desc=r.t_desc, t_ret=r.t_ret, t_kiss=r.t_kiss, t_gicp=r.t_gicp, t_load=r.t_load,
                        n_points=r.n_points))
    t = pd.DataFrame(out)
    thr = thr or thresholds()
    apply_thresholds(t, thr)
    if pack in ('fw-same', 'fw-opp'):
        ps = pd.read_csv(PERSCAN, dtype={'uid': str})
        t = t.merge(ps[['uid', 'direction', 'near_map_m', 's', 'route_km', 'obj']].rename(columns={'obj': 'ours'}),
                    on='uid', how='left')
    elif pack == 'fw-gse':
        g = pd.read_csv(GSE_REF, dtype={'uid': str})
        t = t.merge(g[['uid', 'ref_cls']].rename(columns={'ref_cls': 'ours'}), on='uid', how='left')
    t = t.sort_values(['sequence', 'lidar_stamp']).reset_index(drop=True)
    t.attrs['thr'] = thr
    return t


def apply_thresholds(t: pd.DataFrame, thr: dict) -> None:
    acc = (t.reg_ok == 1) & (t.sim1 >= thr['sim']) & (t.inliers >= thr['inliers'])
    t['acc'] = acc.astype(int)
    t['cls_kiss'] = [L.classify(a, te, re) for a, te, re in zip(acc, t.te_kiss, t.re_kiss)]
    t['cls_gicp'] = [L.classify(a, te, re) for a, te, re in zip(acc, t.te_gicp, t.re_gicp)]
    # post hoc (chosen after the small freeway pass; on Glen Shields validation it changes nothing): also require that
    # GICP converged (the release falls back to the KISS-Matcher pose when it does not)
    conv = acc & (t.gicp_ok == 1)
    t['cls_conv'] = [L.classify(a, te, re) for a, te, re in zip(conv, t.te_gicp, t.re_gicp)]
    t.attrs['thr'] = thr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--pack', default='')
    a = ap.parse_args()
    pack = a.pack or a.tag.split('.')[0]
    t = evaluate(a.tag, pack)
    out = L.WORK / 'tables' / f'cm-{a.tag}.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out, index=False, float_format='%.6g')
    thr = t.attrs['thr']
    print(f'{out}: {len(t)} queries; thresholds sim {thr["sim"]}, inliers {thr["inliers"]}')
    print(t.groupby('set')[['cls_kiss', 'cls_gicp']].value_counts().unstack(fill_value=0))


if __name__ == '__main__':
    main()
