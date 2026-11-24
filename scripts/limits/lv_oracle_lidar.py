"""ORACLE of the hash levels on LiDAR (brief "levels"; ground truth for diagnosis only): Glen Shields validation pack,
the map of the reference. Per query: objects (level-1 triples of the object rule), true objects (all three query
objects found again within the count radius at the true pose, the map built the same object), level-2 triples and
true level-2 triples, and for the true ones the deviations of the level-2 key, the shapes and the orientations.

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/limits/lv_oracle_lidar.py --rule compact2
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))


def key3(T, base):
    T = np.sort(np.asarray(T, np.int64), axis=1)
    return (T[:, 0] * base + T[:, 1]) * base + T[:, 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pack', default='gs-val')
    ap.add_argument('--map', default='gs')
    ap.add_argument('--rules', nargs='+', default=['compact1', 'compact2', 'compact3', 'all'])
    ap.add_argument('--take2', type=int, default=8)
    ap.add_argument('--radius2', type=float, default=40.0)
    ap.add_argument('--min-span2', type=float, default=4.0)
    ap.add_argument('--max-span2', type=float, default=60.0)
    ap.add_argument('--min-dist2', type=float, default=0.0)
    ap.add_argument('--pairs', action='store_true', help='level-2 pairs of objects instead of triples')
    ap.add_argument('--cap', type=int, default=0, help='query level-2 triples: largest span first, at most cap')
    ap.add_argument('--found-m', type=float, default=0.8)
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--no-views', action='store_true', help='map objects on the whole map (not per keyframe view)')
    ap.add_argument('--out', default='lv-oracle-lidar')
    a = ap.parse_args()
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.core import levels as LV
    from ellipse_recog.core.triples import _descriptor
    from ellipse_recog.cross import data as D
    from ellipse_recog.landmarks.map import LandmarkMap
    P = D.Pack.load(a.pack)
    from ellipse_recog.methods.ours_engine import boreas_views
    lmap = LandmarkMap.load(D.MAPS[a.map] / 'landmarks.npz')
    xm = np.asarray(lmap.xyz, np.float64)
    tree = cKDTree(xm)
    rule1 = (8, 25.0, 4.0, 40.0)
    views = None if a.no_views else boreas_views(lmap)
    lv = dict(take=a.take2, radius=a.radius2, min_span=a.min_span2, max_span=a.max_span2, min_dist=a.min_dist2,
              form='pairs' if a.pairs else 'triples')
    maps = {}
    base = len(xm) + 1

    def key2(T, b):
        T = np.sort(np.asarray(T, np.int64), axis=1)
        return T[:, 0] * b + T[:, 1]
    for rule in a.rules:
        mo, ma, mt, mh = LV.view_levels(xm, views, rule, rule1, lv)
        kf = key2 if a.pairs else key3
        maps[rule] = (mo, ma, mt, mh, {int(k): j for j, k in enumerate(key3(mo, base))},
                      {int(k): j for j, k in enumerate(kf(mt, len(mo) + 1))})
        print(f'{rule}: {len(xm)} map objects, {len(views) if views else 1} views, {len(mo)} level-1 objects, '
              f'{len(mt)} level-2 triples', flush=True)
    rows = []
    for i in range(0, len(P), a.every):
        x = np.asarray(P.landmarks(i), np.float64)
        T = P.T_gt[i]
        p = x @ T[:3, :3].T + T[:3, 3]
        head = math.atan2(T[1, 0], T[0, 0])
        d, jn = tree.query(p, distance_upper_bound=a.found_m)
        mq = np.where(np.isfinite(d), jn, -1)
        seen = set()
        for k in np.argsort(d):
            if mq[k] < 0:
                continue
            if int(mq[k]) in seen:
                mq[k] = -1
            else:
                seen.add(int(mq[k]))
        row = dict(uid=str(P.uid[i]), set=str(P.set[i]), n=len(x), found=int((mq >= 0).sum()))
        for rule in a.rules:
            qo, qa = LV.objects_of(x, rule, *rule1)
            mo, ma, mt, mh, oi, ki = maps[rule]
            base2 = len(mo) + 1
            if a.cap:                                  # the engine's query pool: largest span first, at most cap
                qt = LV.level_pool(qa['centroid'], dict(lv, cap=a.cap)).astype(np.int64)
            else:
                qt, _ = LV.level_triples(qa['centroid'], a.take2, a.radius2, a.min_span2, a.max_span2,
                                         min_dist=a.min_dist2)
            om = np.full(len(qo), -1)
            for j, o in enumerate(qo):
                g = mq[o]
                if (g < 0).any():
                    continue
                om[j] = oi.get(int(key3(g[None], base)[0]), -1)
            if a.pairs:
                qt = LV.anchor_pairs(qa['centroid'], a.take2, a.radius2, a.min_span2, a.max_span2, a.min_dist2)
            st = dict(obj=len(qo), obj_true=int((om >= 0).sum()), l2=len(qt), l2_true=0, l2_key=0, l2_shape=0,
                      l2_attr=0)
            dk, ds, do = [], [], []
            for j, t3 in enumerate(qt if a.pairs else []):          # level-2 pairs
                m2 = om[t3]
                if (m2 < 0).any() or ki.get(int(key2(m2[None], base2)[0]), -1) < 0:
                    continue
                st['l2_true'] += 1
                dq, oqa, oqb = LV.pair_numbers(qa['centroid'], qa['orient2'], t3[None])
                dm, oma, omb = LV.pair_numbers(ma['centroid'], ma['orient2'], m2[None])
                e_k = abs(float(dq[0] - dm[0]))
                e_s = max(float(np.linalg.norm(qa['shape'][t3[0]] - ma['shape'][m2[0]])),
                          float(np.linalg.norm(qa['shape'][t3[1]] - ma['shape'][m2[1]])))
                e_o = 0.0
                for oq, omm, f in ((oqa[0], oma[0], qa['flip'][t3[0]] or ma['flip'][m2[0]]),
                                   (oqb[0], omb[0], qa['flip'][t3[1]] or ma['flip'][m2[1]])):
                    e = float(LV.wrap(oq - omm, 2 * math.pi))
                    if f:
                        e = min(e, float(LV.wrap(oq - omm + math.pi, 2 * math.pi)))
                    e_o = max(e_o, e)
                dk.append(e_k)
                ds.append(e_s)
                do.append(e_o)
                st['l2_key'] += e_k <= 0.8
                st['l2_shape'] += (e_k <= 0.8) and e_s <= 1.2
                st['l2_attr'] += (e_k <= 0.8) and e_s <= 1.2 and e_o <= math.radians(15)
            for j, t3 in enumerate([] if a.pairs else qt):
                m3 = om[t3]
                if (m3 < 0).any():
                    continue
                r = ki.get(int(key3(m3[None], base2)[0]), -1)
                if r < 0:
                    continue
                st['l2_true'] += 1
                order = [int(np.flatnonzero(m3 == u)[0]) for u in mt[r]]
                qobj = t3[order]
                hq, _ = _descriptor(qa['centroid'][qobj][None], np)
                e_k = float(np.linalg.norm(hq[0] - mh[r]))
                e_s = float(np.linalg.norm(qa['shape'][qobj] - ma['shape'][mt[r]], axis=1).max())
                e_o = float(LV.wrap(qa['orient'][qobj] + head - ma['orient'][mt[r]], math.pi).max())
                dk.append(e_k)
                ds.append(e_s)
                do.append(e_o)
                st['l2_key'] += e_k <= 0.8
                st['l2_shape'] += (e_k <= 0.8) and e_s <= 1.2
                st['l2_attr'] += (e_k <= 0.8) and e_s <= 1.2 and e_o <= math.radians(15)
            st['dev_key_med'] = float(np.median(dk)) if dk else np.nan
            st['dev_shape_med'] = float(np.median(ds)) if ds else np.nan
            st['dev_orient_med_deg'] = float(np.degrees(np.median(do))) if do else np.nan
            for k, v in st.items():
                row[f'{rule}_{k}'] = v
        rows.append(row)
    df = pd.DataFrame(rows)
    out = work_root() / 'demos' / 'limits' / 'tables' / \
        f'{a.out}-t{a.take2}-s{a.min_span2:g}-{a.max_span2:g}-d{a.min_dist2:g}{"-pairs" if a.pairs else ""}{f"-c{a.cap}" if a.cap else ""}.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(out)
    print('median n', df.n.median(), 'found', df.found.median())
    for rule in a.rules:
        c = [f'{rule}_{k}' for k in ('obj', 'obj_true', 'l2', 'l2_true', 'l2_key', 'l2_shape', 'l2_attr',
                                     'dev_key_med', 'dev_shape_med', 'dev_orient_med_deg')]
        print(rule, df[c].median().round(2).to_dict())
        for k in ('l2_true', 'l2_key', 'l2_shape', 'l2_attr'):
            print(f'  queries with >= 1 {k}: {int((df[f"{rule}_{k}"] > 0).sum())} of {len(df)}')


if __name__ == '__main__':
    main()
