"""ORACLE of level-2 PAIRS of triangle objects (brief "levels", lead's request; tune part, CPU; ground truth for
diagnosis only).

A level-2 pair = two objects (level-1 triples of the object rule) that are neighbours (each object with each of its
``take`` nearest objects within the radius, centroid distance within the span limits). Its numbers: the centroid
distance (key) and the two full orientations (A to B of the canonical order of core/triples) relative to the
connecting line (period 360 deg; an object whose A and B are within 1.8 m of a swap may also be turned by 180 deg),
the two shapes (sorted side lengths). Per tune query: query pairs, TRUE pairs (both objects true, the map built the
same pair), and how many of them pass the distance key, the orientation and shape tests and the corner-direction
test. Map pairs per km2 around the flight area.

    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/aerial/lv_oracle_pairs.py --rules compact1 all
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
import tomllib

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import load_config, part_frames  # noqa: E402

from ellipse_recog.aerial import levels as AL  # noqa: E402
from ellipse_recog.aerial import pieces as PC  # noqa: E402
from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial.data import OUT, Frames, Mount  # noqa: E402
from ellipse_recog.core import levels as LV  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def k3(T, base):
    T = np.sort(np.asarray(T, np.int64), axis=1)
    return (T[:, 0] * base + T[:, 1]) * base + T[:, 2]


def k2(T, base):
    T = np.sort(np.asarray(T, np.int64), axis=1)
    return T[:, 0] * base + T[:, 1]


def circ(d, period):
    d = np.mod(d, period)
    return np.minimum(d, period - d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', default='big_d_harris05_d5k_z19')
    ap.add_argument('--half', type=float, default=5000.0)
    ap.add_argument('--variant', default='d_harris05_d5k_ow4_z19')
    ap.add_argument('--map-dir', default='harris05_d5k_ow4')
    ap.add_argument('--config', default='configs/aerial/ft/c64_h25_f10n10.toml')
    ap.add_argument('--ref', default='pc-tune-B5km-single-dircd12k_h25-g512-s0')
    ap.add_argument('--rules', nargs='+', default=['compact1', 'compact2', 'compact3', 'all'])
    ap.add_argument('--take', type=int, default=8)
    ap.add_argument('--radius', type=float, default=100.0)
    ap.add_argument('--min-span', type=float, default=10.0)
    ap.add_argument('--max-span', type=float, default=150.0)
    ap.add_argument('--min-dist', type=float, default=0.0)
    ap.add_argument('--found-m', type=float, default=2.0)
    ap.add_argument('--key-tol', type=float, default=2.0)
    ap.add_argument('--shape-tol', type=float, default=2.5)
    ap.add_argument('--orient-deg', type=float, default=15.0)
    ap.add_argument('--dir-deg', type=float, default=10.0)
    ap.add_argument('--out', default='lv-oracle-pairs')
    a = ap.parse_args()
    cfg, _ = load_config(f'{REPO}/{a.config}')
    t0 = time.time()
    log = lambda s: print(f'[{time.time() - t0:6.1f} s] {s}', flush=True)  # noqa: E731
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    var = V[a.variant]
    F, M = Frames(), Mount.load()
    frames = part_frames(F, 'tune', Q.cached_frames())
    ref = pd.read_csv(f'{OUT}/results/{a.ref}.csv').set_index('frame')
    fl = F.enu[frames, :2]
    lo, hi = fl.min(0) - 1000, fl.max(0) + 1000
    ilo, ihi = fl.min(0) - 700, fl.max(0) + 700
    xall = PC.box_landmarks(a.map, a.half)
    dall = PC.box_dirs(a.map, a.half, a.map_dir)
    w = np.flatnonzero((xall[:, 0] >= lo[0]) & (xall[:, 0] < hi[0]) & (xall[:, 1] >= lo[1]) & (xall[:, 1] < hi[1]))
    xm, md = xall[w], dall[w]
    inner = (xm[:, 0] >= ilo[0]) & (xm[:, 0] < ihi[0]) & (xm[:, 1] >= ilo[1]) & (xm[:, 1] < ihi[1])
    area = float(np.prod(ihi - ilo)) / 1e6
    tree = cKDTree(xm)
    base = len(xm) + 1
    pr = (a.take, a.radius, a.min_span, a.max_span, a.min_dist)
    maps = {}
    for rule in a.rules:
        objs, at = AL.objects(xm, cfg, rule)
        P = LV.anchor_pairs(at['centroid'], *pr)
        oin = inner[objs].all(1)
        maps[rule] = dict(objs=objs, at=at, oi={int(k): i for i, k in enumerate(k3(objs, base))},
                          pi={int(k): i for i, k in enumerate(k2(P, len(objs) + 1))}, P=P)
        log(f'{rule}: map objects {len(objs)} ({oin.sum() / area:.0f} per km2), pairs {len(P)} '
            f'({oin[P].all(1).sum() / area:.0f} per km2)')
    rows = []
    tol_o, tol_d = math.radians(a.orient_deg), math.radians(a.dir_deg)
    for i in frames:
        i = int(i)
        q, _, _ = Q.frame_points(i, var)
        qd = Q.frame_dirs(i, var)
        if len(q) < 4:
            continue
        R, t, _ = F.true_similarity(i, M, 80.0)
        qm = q * float(F.agl[i]) / 80.0
        p = qm @ R.T + t
        head = math.atan2(R[1, 0], R[0, 0])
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
        r_ = ref.loc[i] if i in ref.index else None
        row = dict(frame=i, n=len(q), wins=bool(r_ is not None and r_.true_rank >= 0))
        for rule in a.rules:
            mp = maps[rule]
            objs, at = AL.objects(qm, cfg, rule)
            P = LV.anchor_pairs(at['centroid'], *pr)
            om = np.full(len(objs), -1)
            for j, o in enumerate(objs):
                g = mq[o]
                if (g >= 0).all():
                    om[j] = mp['oi'].get(int(k3(g[None], base)[0]), -1)
            st = dict(obj=len(objs), obj_true=int((om >= 0).sum()), p=len(P), p_true=0, p_key=0, p_attr=0, p_dir=0)
            ma = mp['at']
            for qa, qb in P:
                ma_, mb_ = om[qa], om[qb]
                if ma_ < 0 or mb_ < 0:
                    continue
                if mp['pi'].get(int(k2(np.array([[ma_, mb_]]), len(mp['objs']) + 1)[0]), -1) < 0:
                    continue
                st['p_true'] += 1
                dq, oqa, oqb = LV.pair_numbers(at['centroid'], at['orient2'], np.array([[qa, qb]]))
                dm, oma, omb = LV.pair_numbers(ma['centroid'], ma['orient2'], np.array([[ma_, mb_]]))
                if abs(dq[0] - dm[0]) > a.key_tol:
                    continue
                st['p_key'] += 1
                ok = True
                for oq, om_, fq, fm in ((oqa, oma, at['flip'][qa], ma['flip'][ma_]),
                                        (oqb, omb, at['flip'][qb], ma['flip'][mb_])):
                    e = circ(oq[0] - om_[0], 2 * np.pi)
                    if fq or fm:
                        e = min(e, circ(oq[0] - om_[0] + np.pi, 2 * np.pi))
                    ok &= e <= tol_o
                ok &= np.linalg.norm(at['shape'][qa] - ma['shape'][ma_]) <= a.shape_tol
                ok &= np.linalg.norm(at['shape'][qb] - ma['shape'][mb_]) <= a.shape_tol
                if not ok:
                    continue
                st['p_attr'] += 1
                cq = np.unique(objs[[qa, qb]].ravel())
                dq_, dm_ = qd[cq], md[mq[cq]]
                okd = ~np.isfinite(dq_) | ~np.isfinite(dm_) | (circ(dq_ + head - dm_, math.pi / 2) <= tol_d)
                st['p_dir'] += bool(okd.all())
            for k, v in st.items():
                row[f'{rule}_{k}'] = v
        rows.append(row)
    df = pd.DataFrame(rows)
    path = f'{OUT}/diag/{a.out}-t{a.take}-r{int(a.radius)}-s{int(a.min_span)}-{int(a.max_span)}-d{int(a.min_dist)}.csv'
    df.to_csv(path, index=False)
    log(path)
    for rule in a.rules:
        c = [f'{rule}_{k}' for k in ('obj', 'obj_true', 'p', 'p_true', 'p_key', 'p_attr', 'p_dir')]
        print(rule, df[c].median().to_dict())
        print('  queries with >= 1: ' + ', '.join(f'{k} {int((df[f"{rule}_{k}"] > 0).sum())}'
                                                  for k in ('p_true', 'p_key', 'p_attr', 'p_dir')) + f' of {len(df)}')


if __name__ == '__main__':
    main()
