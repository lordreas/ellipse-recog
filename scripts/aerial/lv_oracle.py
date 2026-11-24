"""ORACLE of the hash levels (brief "levels", docs/sat_levels.md; tune part, CPU; ground truth for diagnosis only).

Per tune query and object rule: how many level-1 objects and level-2 triples the query has, how many of them are
TRUE (all corners found again at the true pose, the map built the same object / the same level-2 triple), and how
many of the true level-2 triples pass the lookup key (5-number descriptor of the three centroids within
``--key-tol``) and the attribute tests (shape, orientation, corner directions). Map structures per km2 from the map
around the flight area. The queries are split by the reference run (true group among the verified groups or not).

    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/aerial/lv_oracle.py --rules compact1 compact2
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

from ellipse_recog.aerial import pieces as PC  # noqa: E402
from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial.data import OUT, Frames, Mount  # noqa: E402
from ellipse_recog.core import levels as LV  # noqa: E402
from ellipse_recog.core.triples import _descriptor  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def key3(T: np.ndarray, base: int) -> np.ndarray:
    T = np.sort(np.asarray(T, np.int64), axis=1)
    return (T[:, 0] * base + T[:, 1]) * base + T[:, 2]


def lift(x):
    return np.c_[x, np.zeros(len(x))]


def build(x2: np.ndarray, rule: str, cfg, l2: dict):
    """Objects and level-2 triples of a point set (the same code for query and map)."""
    x3 = lift(x2)
    per = int(rule.replace('compact', '')) if rule.startswith('compact') else 0
    objs = LV.anchor_triples(x3, int(cfg.take), float(cfg.neighborhood_radius), float(cfg.min_span),
                             float(cfg.max_span), per_anchor=per)
    at = LV.attributes(x3, objs)
    if rule.startswith('span'):                        # objects = level-1 triples with the longest side in [lo, hi]
        lo_, hi_ = (float(v) for v in rule[4:].split('-'))
        k = (at['shape'][:, 2] >= lo_) & (at['shape'][:, 2] <= hi_)
        objs, at = objs[k], {n_: v[k] for n_, v in at.items()}
    t2, h2 = LV.level_triples(at['centroid'], l2['take'], l2['radius'], l2['min_span'], l2['max_span'],
                              min_dist=l2['min_dist'])
    return objs, at, t2, h2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', default='big_d_harris05_d5k_z19')
    ap.add_argument('--half', type=float, default=5000.0)
    ap.add_argument('--variant', default='d_harris05_d5k_ow4_z19')
    ap.add_argument('--map-dir', default='harris05_d5k_ow4')
    ap.add_argument('--config', default='configs/aerial/ft/c64_h25_f10n10.toml')
    ap.add_argument('--ref', default='pc-tune-B5km-single-dircd12k_h25-g512-s0', help='run for the win / loss split')
    ap.add_argument('--rules', nargs='+', default=['compact1', 'compact2', 'compact3'])
    ap.add_argument('--take2', type=int, default=8)
    ap.add_argument('--radius2', type=float, default=100.0)
    ap.add_argument('--min-span2', type=float, default=10.0)
    ap.add_argument('--max-span2', type=float, default=150.0)
    ap.add_argument('--min-dist2', type=float, default=0.0, help='level-2 neighbours at this distance or more')
    ap.add_argument('--found-m', type=float, default=2.0)
    ap.add_argument('--key-tol', type=float, default=2.0)
    ap.add_argument('--shape-tol', type=float, default=2.5)
    ap.add_argument('--orient-deg', type=float, default=15.0)
    ap.add_argument('--dir-deg', type=float, default=10.0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='lv-oracle')
    a = ap.parse_args()
    cfg, _ = load_config(f'{REPO}/{a.config}')
    l2 = dict(take=a.take2, radius=a.radius2, min_span=a.min_span2, max_span=a.max_span2, min_dist=a.min_dist2)
    t0 = time.time()
    log = lambda s: print(f'[{time.time() - t0:6.1f} s] {s}', flush=True)  # noqa: E731
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    var = V[a.variant]
    F, M = Frames(), Mount.load()
    cf = Q.cached_frames()
    frames = part_frames(F, 'tune', cf)
    if a.limit:
        frames = frames[:a.limit]
    ref = pd.read_csv(f'{OUT}/results/{a.ref}.csv').set_index('frame')
    # map window: the flight area of the tune frames plus 1,000 m; structures counted inside plus 700 m
    fl = F.enu[frames, :2]
    lo, hi = fl.min(0) - 1000, fl.max(0) + 1000
    ilo, ihi = fl.min(0) - 700, fl.max(0) + 700
    xall = PC.box_landmarks(a.map, a.half)
    dall = PC.box_dirs(a.map, a.half, a.map_dir)
    w = np.flatnonzero((xall[:, 0] >= lo[0]) & (xall[:, 0] < hi[0]) & (xall[:, 1] >= lo[1]) & (xall[:, 1] < hi[1]))
    xm, md = xall[w], dall[w]
    inner = (xm[:, 0] >= ilo[0]) & (xm[:, 0] < ihi[0]) & (xm[:, 1] >= ilo[1]) & (xm[:, 1] < ihi[1])
    area = float(np.prod(ihi - ilo)) / 1e6
    log(f'map window {len(xm)} landmarks, inner {int(inner.sum())} ({area:.1f} km2), {len(frames)} tune frames')
    tree = cKDTree(xm)
    base = len(xm) + 1
    # level-1 pool of the map (for the level-1 reference numbers)
    T1 = LV.anchor_triples(lift(xm), int(cfg.take), float(cfg.neighborhood_radius), float(cfg.min_span),
                           float(cfg.max_span))
    k1 = set(key3(T1, base).tolist())
    n1_inner = int(inner[T1].all(1).sum())
    log(f'map level-1 triples {len(T1)}, inner {n1_inner} ({n1_inner / area:.0f} per km2)')
    del T1
    maps = {}
    for rule in a.rules:
        objs, at, t2, h2 = build(xm, rule, cfg, l2)
        ko = key3(objs, base)
        oi = {int(k): i for i, k in enumerate(ko)}
        base2 = len(objs) + 1
        k2 = {int(k): i for i, k in enumerate(key3(t2, base2))}
        oin = inner[objs].all(1)
        tin = oin[t2].all(1) if len(t2) else np.zeros(0, bool)
        maps[rule] = dict(objs=objs, at=at, t2=t2, h2=h2, oi=oi, k2=k2, base2=base2)
        log(f'{rule}: map objects {len(objs)} ({oin.sum() / area:.0f} per km2), level-2 triples {len(t2)} '
            f'({tin.sum() / area:.0f} per km2)')
    rows = []
    for qi, i in enumerate(frames):
        i = int(i)
        q, _, _ = Q.frame_points(i, var)
        qd = Q.frame_dirs(i, var)
        if len(q) < 4:
            continue
        R, t, s = F.true_similarity(i, M, 80.0)
        qm = q * float(F.agl[i]) / 80.0
        p = qm @ R.T + t
        head = math.atan2(R[1, 0], R[0, 0])
        d, jn = tree.query(p, distance_upper_bound=a.found_m)
        mq = np.where(np.isfinite(d), jn, -1)
        # one query corner per map corner (the nearest)
        o = np.argsort(d)
        seen = set()
        for k in o:
            if mq[k] < 0:
                continue
            if int(mq[k]) in seen:
                mq[k] = -1
            else:
                seen.add(int(mq[k]))
        r = ref.loc[i] if i in ref.index else None
        row = dict(frame=i, n=len(q), found_corners=int((mq >= 0).sum()),
                   wins=bool(r is not None and r.true_rank >= 0), found_ref=bool(r is not None and r.found))
        # level 1 (reference): the uncapped pool of the query, true = all found and the map pool has it
        T1q = LV.anchor_triples(lift(qm), int(cfg.take), float(cfg.neighborhood_radius), float(cfg.min_span),
                                float(cfg.max_span))
        m1 = mq[T1q]
        f1 = (m1 >= 0).all(1)
        row['l1'] = len(T1q)
        row['l1_found'] = int(f1.sum())
        row['l1_true'] = int(sum(int(k) in k1 for k in key3(m1[f1], base))) if f1.any() else 0
        for rule in a.rules:
            mp = maps[rule]
            objs, at, t2, h2 = build(qm, rule, cfg, l2)
            mo = mq[objs] if len(objs) else np.zeros((0, 3), int)
            fo = (mo >= 0).all(1) if len(objs) else np.zeros(0, bool)
            omap = np.full(len(objs), -1)
            for j in np.flatnonzero(fo):
                omap[j] = mp['oi'].get(int(key3(mo[j:j + 1], base)[0]), -1)
            st = dict(obj=len(objs), obj_found=int(fo.sum()), obj_true=int((omap >= 0).sum()), l2=len(t2),
                      l2_found=0, l2_true=0, l2_key=0, l2_attr=0, l2_dir=0)
            if len(t2):
                m2 = omap[t2]
                st['l2_found'] = int(fo[t2].all(1).sum())
                good = np.flatnonzero((m2 >= 0).all(1))
                for j in good:
                    mrow = mp['k2'].get(int(key3(m2[j:j + 1], mp['base2'])[0]), -1)
                    if mrow < 0:
                        continue
                    st['l2_true'] += 1
                    mt = mp['t2'][mrow]                        # map objects in canonical order
                    qo = np.array([int(np.flatnonzero(m2[j] == u)[0]) for u in mt])
                    qobj = t2[j][qo]                           # query objects in the map's order
                    hq, _ = _descriptor(lift(at['centroid'][qobj][:, :2])[None], np)
                    if np.linalg.norm(hq[0] - mp['h2'][mrow]) > a.key_tol:
                        continue
                    st['l2_key'] += 1
                    ds = np.linalg.norm(at['shape'][qobj] - mp['at']['shape'][mt], axis=1).max()
                    do = LV.wrap(at['orient'][qobj] + head - mp['at']['orient'][mt], math.pi).max()
                    if ds > a.shape_tol or do > math.radians(a.orient_deg):
                        continue
                    st['l2_attr'] += 1
                    cq = np.unique(objs[qobj].ravel())
                    dq, dm = qd[cq], md[mq[cq]]
                    ok = ~np.isfinite(dq) | ~np.isfinite(dm) | (LV.wrap(dq + head - dm, math.pi / 2)
                                                                <= math.radians(a.dir_deg))
                    if ok.all():
                        st['l2_dir'] += 1
            for k, v in st.items():
                row[f'{rule}_{k}'] = v
        rows.append(row)
        if qi % 25 == 0:
            log(f'query {qi}/{len(frames)} frame {i}: ' + ', '.join(f'{r_}: {row[r_ + "_l2_true"]}/{row[r_ + "_l2"]}'
                                                                   for r_ in a.rules))
    df = pd.DataFrame(rows)
    os.makedirs(f'{OUT}/diag', exist_ok=True)
    tag = f'{a.out}-t{a.take2}-r{int(a.radius2)}-s{int(a.min_span2)}-{int(a.max_span2)}-d{int(a.min_dist2)}' \
          f'-f{a.found_m:g}'
    path = f'{OUT}/diag/{tag}.csv'
    df.to_csv(path, index=False)
    log(path)
    grp = df.wins.map({True: 'win', False: 'loss'})
    print(df.groupby(grp)[['n', 'found_corners', 'l1', 'l1_found', 'l1_true']].median().to_string())
    for rule in a.rules:
        cols = [f'{rule}_{k}' for k in ('obj', 'obj_found', 'obj_true', 'l2', 'l2_found', 'l2_true', 'l2_key',
                                        'l2_attr', 'l2_dir')]
        print(f'--- {rule}: median per query')
        print(df.groupby(grp)[cols].median().to_string())
        for k in ('l2_true', 'l2_key', 'l2_attr', 'l2_dir'):
            c = f'{rule}_{k}'
            print(f'  queries with >= 1 {k}: all {int((df[c] > 0).sum())} of {len(df)}, wins '
                  f'{int((df[c][df.wins] > 0).sum())} of {int(df.wins.sum())}, losses '
                  f'{int((df[c][~df.wins] > 0).sum())} of {int((~df.wins).sum())}')


if __name__ == '__main__':
    main()
