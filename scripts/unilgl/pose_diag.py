"""Diagnosis of the UniLGL pose step on pairs of scans with a known relative pose (ground truth; evaluation only, no
result row): same-direction pairs 2-6 m apart, the same pairs with the query turned by 180 deg about z, and
opposite-direction pairs across two sessions. Development sequences only (MulRan Riverside01 / 03, KITTI 07).

  pose_diag.py [--n 40]       -> data/work/demos/unilgl/pose_diag.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_unilgl as R  # noqa: E402
import unilgl_adapter as UA  # noqa: E402

RZ = np.diag([-1.0, -1.0, 1.0, 1.0])          # 180 deg about z


def yaw(T):
    return np.degrees(np.arctan2(T[1, 0], T[0, 0]))


def pose_pair(pq, pd, sq, sd):
    import torch
    qi, qp = UA.prep(UA.UniLGL(sq).scaled(pq))
    di, dp = UA.prep(UA.UniLGL(sd).scaled(pd))
    xq, xd = UA.net_input(qi[None]), UA.net_input(di[None])
    _, lq = UA.describe(xq, 'release', local=True)
    _, ld = UA.describe(xd, 'release', local=True)
    feat = UA.interpolate(torch.cat((lq, ld), 0).flatten(0, 1)).permute(0, 2, 3, 1)
    ml = UA.match_pixels(xq[0, 0], xd[0, 0], feat[0], feat[2])
    mi = UA.match_pixels(xq[0, 3], xd[0, 3], feat[1], feat[3])
    H, n, _ = UA.solve(qp, dp, ml, mi)
    return H, n, len(ml[0]), len(mi[0])


def err(H, G):
    if H is None:
        return np.inf, np.inf
    E = np.linalg.inv(H) @ G
    return float(np.linalg.norm(E[:3, 3])), float(np.degrees(np.arccos(np.clip((np.trace(E[:3, :3]) - 1) / 2, -1, 1))))


def pairs_same(D, seq, n, rng):
    P = D.poses(seq)
    ent = np.asarray(D.sampled(seq) if D.name != 'kitti' else np.arange(D.n(seq)))
    out = []
    for i in rng.permutation(len(ent)):
        a = ent[i]
        d = np.linalg.norm(P[ent, :3, 3] - P[a, :3, 3], axis=1)
        dy = np.abs((np.array([yaw(np.linalg.inv(P[a]) @ P[b]) for b in ent]) + 180) % 360 - 180)
        ok = np.flatnonzero((d >= 2) & (d <= 6) & (dy < 30) & (np.abs(ent - a) < 200))
        if len(ok):
            out.append((int(a), int(ent[rng.choice(ok)])))
        if len(out) == n:
            break
    return out


def pairs_cross(D, qseq, mseq, n, rng, lo=0.0, hi=12.0):
    Pq, Pm = D.poses(qseq), D.poses(mseq)
    q, m = np.asarray(D.sampled(qseq)), np.asarray(D.sampled(mseq))
    from scipy.spatial import cKDTree
    tr = cKDTree(Pm[m, :3, 3])
    out = {'same': [], 'opposite': []}
    for i in rng.permutation(len(q)):
        a = q[i]
        dist, k = tr.query(Pq[a, :3, 3])
        if not (lo <= dist <= hi):
            continue
        b = m[k]
        dy = abs((yaw(np.linalg.inv(Pm[b]) @ Pq[a]) + 180) % 360 - 180)
        key = 'same' if dy < 30 else 'opposite' if dy > 150 else None
        if key and len(out[key]) < n:
            out[key].append((int(a), int(b)))
        if all(len(v) == n for v in out.values()):
            break
    return out


def run_set(name, D, qseq, mseq, pairs, rot=False):
    sc = R.frozen()['intensity'][D.name]
    Pq, Pm = D.poses(qseq), D.poses(mseq)
    res = []
    for a, b in pairs:
        pq = R.RD.scan4(D, qseq, a)
        G = np.linalg.inv(Pm[b]) @ Pq[a]
        if rot:
            pq = np.column_stack([pq[:, :3] @ RZ[:3, :3].T, pq[:, 3]]).astype(np.float32)
            G = G @ RZ.T
        H, n, nl, ni = pose_pair(pq, R.RD.scan4(D, mseq, b), sc, sc)
        te, re = err(H, G)
        res.append(dict(q=a, m=b, dist=float(np.linalg.norm(G[:3, 3])), te=te, re=re, inliers=n, ml=nl, mi=ni))
    te = np.array([r['te'] for r in res])
    re = np.array([r['re'] for r in res])
    s = dict(pairs=len(res), success=int(((te <= 2) & (re <= 5)).sum()), te_median=round(float(np.median(te)), 2),
             re_median=round(float(np.median(re)), 1), inliers_median=float(np.median([r['inliers'] for r in res])))
    print(name, s, flush=True)
    return s, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=40)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    mul, kit = R.Dm.dataset('mulran'), R.Dm.dataset('kitti')
    out = {}
    pk = pairs_same(kit, '07', a.n, rng)
    out['kitti07_same'] = run_set('KITTI 07, same direction, 2-6 m', kit, '07', '07', pk)
    out['kitti07_rot180'] = run_set('KITTI 07, same pairs, query turned 180 deg', kit, '07', '07', pk, rot=True)
    pm = pairs_same(mul, 'Riverside01', a.n, rng)
    out['riv01_same'] = run_set('MulRan Riverside01, same direction, 2-6 m', mul, 'Riverside01', 'Riverside01', pm)
    out['riv01_rot180'] = run_set('MulRan Riverside01, same pairs, query turned 180 deg', mul, 'Riverside01',
                                  'Riverside01', pm, rot=True)
    pc = pairs_cross(mul, 'Riverside03', 'Riverside01', a.n, rng)
    out['riv03_01_same'] = run_set('MulRan Riverside03 -> 01 nearest entry, same direction', mul, 'Riverside03',
                                   'Riverside01', pc['same'])
    out['riv03_01_opp'] = run_set('MulRan Riverside03 -> 01 nearest entry, opposite direction', mul, 'Riverside03',
                                  'Riverside01', pc['opposite'])
    f = R.OWN / 'pose_diag.json'
    f.write_text(json.dumps({k: dict(summary=v[0], rows=v[1]) for k, v in out.items()}, indent=1, default=float))
    print('wrote', f, flush=True)


if __name__ == '__main__':
    os.environ.setdefault('KITTI_POSES', 'semantic')
    main()
