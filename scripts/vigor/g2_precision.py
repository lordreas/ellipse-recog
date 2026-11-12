"""Which marking parts are seen in both views? (G2 tuning on the tune part, diagnosis with ground truth.)

    env -u PYTHONPATH uv run python scripts/vigor/g2_precision.py --area m1

Pose of each tune panorama: the labelled pose corrected by the dense correlation of ``g1_labels.py``
(only panoramas with a clear peak). All marking parts of both views (detector ``mk1``, no cut check) are
described by (end or centre, length, width, range for the panorama). Map part points within 14 m of such a
panorama are "seen"; a seen map point is "matched" if a query point lies within 0.8 m. The same in the other
direction for query points. Output: matched share per bin of width and length, both sides.
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import data as D
import frontend as FE
import landmarks as LM
import mosaic
import osm
import pano
import seg


def rot(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--area', default='m1')
    ap.add_argument('--labels', default='labels_m1_all.csv')
    a = ap.parse_args()
    p = dict(LM.DEFAULT, cut_check=False)
    A, img = mosaic.load(a.area)
    res = mosaic.m_per_px(A)
    px, info = LM.map_marks(img, res, p, osm.road_mask(a.area))
    Mx = mosaic.to_xy(A, px[:, 0], px[:, 1])
    tree = cKDTree(Mx)
    lab_df = pd.read_csv(D.OUT / a.labels)
    lab_df = lab_df[(lab_df.ncc - lab_df.ncc2) > 0.03]
    P = pd.read_csv(D.OUT / f'panos_{a.area}.csv').set_index('pid')
    seen = np.zeros(len(Mx), int)
    hit = np.zeros(len(Mx), int)
    qrows = []
    for _, r in lab_df.iterrows():
        row = P.loc[r.pid]
        im, k, delta = pano.load(row.file)
        lab = seg.load(r.pid)
        h = pano.CAM_H * r.scale
        xy, qi = LM.pano_marks(im, lab, p, h)
        th = delta + math.radians(r.dheading)
        t = np.array([row.x + r.de, row.y + r.dn])
        Pq = xy @ rot(th).T + t
        near = tree.query_ball_point(t, 14.0)
        if not near:
            continue
        near = np.asarray(near)
        seen[near] += 1
        if len(Pq):
            d, _ = cKDTree(Pq).query(Mx[near])
            hit[near] += d < 0.8
            dq, _ = tree.query(Pq)
            for j in range(len(Pq)):
                qrows.append(dict(pid=r.pid, end=qi[j, 1], length=qi[j, 2], width=qi[j, 3],
                                  range=float(np.hypot(*xy[j])), matched=dq[j] < 0.8))
    m = pd.DataFrame(dict(end=info[:, 1], length=info[:, 2], width=info[:, 3], seen=seen, hit=hit))
    m = m[m.seen > 0]
    m['matched'] = m.hit > 0
    q = pd.DataFrame(qrows)
    out = D.OUT / 'g2'
    out.mkdir(exist_ok=True)
    m.to_csv(out / f'precision_map_{a.area}.csv', index=False)
    q.to_csv(out / f'precision_query_{a.area}.csv', index=False)
    wb = [0, 0.12, 0.2, 0.3, 0.45, 0.7, 2]
    lb = [0, 0.8, 1.5, 3, 6, 15, 100]
    for name, d in (('map', m), ('query', q)):
        print(f'--- {name}: {len(d)} points seen, matched share {d.matched.mean():.3f}')
        d = d.assign(wb=pd.cut(d.width, wb), lb=pd.cut(d.length, lb))
        print(d.pivot_table(index='wb', columns='lb', values='matched', aggfunc='mean', observed=False).round(2))
        print(d.pivot_table(index='wb', columns='lb', values='matched', aggfunc='size', observed=False))
        print(d.groupby('end').matched.agg(['mean', 'size']).round(3))
    if len(q):
        print(q.assign(rb=pd.cut(q['range'], [0, 4, 8, 12, 16, 20])).groupby('rb', observed=True).matched.agg(['mean', 'size']).round(3))


if __name__ == '__main__':
    main()
