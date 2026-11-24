"""ORACLE of hash level 3 on LiDAR (brief "levels", step 5; ground truth for diagnosis only): Glen Shields validation,
the map of the reference, objects built inside each map keyframe view.

Level 1: the level-1 triples of the object rule ``--rule1`` are the level-1 OBJECTS (centroids). Level 2: the triple
rule on their centroids; the level-2 triples of the rule ``--rule2`` (compact<n>: per anchor the n most compact) are
the level-2 OBJECTS (centroid of the three centroids). Level 3: the triple rule on the level-2 object centroids. A
tuple of level k is TRUE if all its level-(k-1) members are true and the map built the same tuple. Per query: true
level-2 triples (all, as the level-2 lookup sees them), true level-2 objects, true level-3 triples; and the share of
queries with at least one. No key or attribute test (an upper bound of a lookup).

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/limits/lv_oracle_l3.py --every 5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))


def enc(T):
    T = np.sort(np.asarray(T, np.int64), axis=1)
    return (T[:, 0] << 42) | (T[:, 1] << 21) | T[:, 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rule1', default='compact3')
    ap.add_argument('--rule2', default='compact1')
    ap.add_argument('--take', type=int, default=8)
    ap.add_argument('--radius', type=float, default=40.0)
    ap.add_argument('--min-span', type=float, default=4.0)
    ap.add_argument('--max-span', type=float, default=60.0)
    ap.add_argument('--every', type=int, default=5)
    ap.add_argument('--found-m', type=float, default=0.8)
    a = ap.parse_args()
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.core import levels as LV
    from ellipse_recog.cross import data as D
    from ellipse_recog.landmarks.map import LandmarkMap
    from ellipse_recog.methods.ours_engine import boreas_views
    lmap = LandmarkMap.load(D.MAPS['gs'] / 'landmarks.npz')
    xm = np.asarray(lmap.xyz, np.float64)
    views = boreas_views(lmap)
    rule1 = (8, 25.0, 4.0, 40.0)
    r2 = (a.take, a.radius, a.min_span, a.max_span)
    per2 = int(a.rule2[7:]) if a.rule2.startswith('compact') else 0

    def build(x):
        """(level-1 objects as sorted point ids, their centroids, level-2 triples (rows of the level-1 objects), level-2
        objects (rows), their centroids, level-3 triples (rows of the level-2 objects)) of one point set."""
        o1, at1 = LV.objects_of(x, a.rule1, *rule1)
        c1 = at1['centroid']
        t2 = LV.anchor_triples(c1, *r2) if len(o1) >= 3 else np.zeros((0, 3), np.int64)
        o2 = LV.anchor_triples(c1, *r2, per_anchor=per2) if len(o1) >= 3 else np.zeros((0, 3), np.int64)
        c2 = c1[o2].mean(1) if len(o2) else np.zeros((0, 3))
        t3 = LV.anchor_triples(c2, *r2) if len(o2) >= 3 else np.zeros((0, 3), np.int64)
        return o1, t2, o2, t3

    # the map: per view, in global ids (level-1 objects: point ids; level-2 tuples: level-1 object keys; ...)
    K2, KO2, K3 = set(), set(), set()
    for ids in views:
        ids = np.unique(np.asarray(ids, np.int64))
        if len(ids) < 3:
            continue
        o1, t2, o2, t3 = build(xm[ids])
        if not len(o1):
            continue
        g1 = enc(ids[o1])                              # global key of every level-1 object of the view
        # level-2 tuples and objects as sorted triples of level-1 object keys
        for T, S in ((t2, K2), (o2, KO2)):
            if len(T):
                kk = np.sort(g1[T], axis=1)
                S.update(zip(kk[:, 0].tolist(), kk[:, 1].tolist(), kk[:, 2].tolist()))
        if len(t3):
            k2o = np.sort(g1[o2], axis=1)              # level-2 objects of the view as key triples
            for t in t3:
                K3.add(tuple(sorted(tuple(k2o[j]) for j in t)))
    print(f'map: level-2 triples {len(K2)}, level-2 objects {len(KO2)}, level-3 triples {len(K3)}', flush=True)
    P = D.Pack.load('gs-val')
    tree = cKDTree(xm)
    rows = []
    for i in range(0, len(P), a.every):
        x = np.asarray(P.landmarks(i), np.float64)
        T = P.T_gt[i]
        d, jn = tree.query(x @ T[:3, :3].T + T[:3, 3], distance_upper_bound=a.found_m)
        mq = np.where(np.isfinite(d), jn, -1)
        seen = set()
        for k in np.argsort(d):
            if mq[k] >= 0:
                if int(mq[k]) in seen:
                    mq[k] = -1
                else:
                    seen.add(int(mq[k]))
        o1, t2, o2, t3 = build(x)
        g = np.full(len(o1), -1, np.int64)            # global key of the map object a query object is
        for j, o in enumerate(o1):
            m = mq[o]
            if (m >= 0).all():
                g[j] = int(enc(m[None])[0])
        row = dict(uid=str(P.uid[i]), n=len(x), obj1=len(o1), obj1_found=int((g >= 0).sum()), l2=len(t2), obj2=len(o2),
                   l3=len(t3))

        def true_set(T, S):
            ok = np.zeros(len(T), bool)
            for j, t in enumerate(T):
                if (g[t] >= 0).all() and tuple(sorted(g[t].tolist())) in S:
                    ok[j] = True
            return ok
        ok2 = true_set(t2, K2)
        ok2o = true_set(o2, KO2)
        row['l2_true'] = int(ok2.sum())
        row['obj2_true'] = int(ok2o.sum())
        n3 = 0
        for t in t3:
            if ok2o[t].all():
                key = tuple(sorted(tuple(sorted(g[o2[j]].tolist())) for j in t))
                n3 += key in K3
        row['l3_true'] = n3
        rows.append(row)
    df = pd.DataFrame(rows)
    out = work_root() / 'demos' / 'limits' / 'tables' / f'lv-oracle-l3-{a.rule1}-{a.rule2}-t{a.take}.csv'
    df.to_csv(out, index=False)
    print(out)
    print(df.drop(columns='uid').median().to_dict())
    for k in ('l2_true', 'obj2_true', 'l3_true'):
        print(f'queries with >= 1 {k}: {int((df[k] > 0).sum())} of {len(df)}')


if __name__ == '__main__':
    main()
