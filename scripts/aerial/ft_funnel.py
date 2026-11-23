"""ORACLE funnel of the true votes (night 2026-11-23; tune, CPU, truth side, never a method): for each query, how many
query triples reach each step on the way to a true vote, at the true pose:
  1 formed (the pool rule of the engine: each landmark with every pair of its `take` nearest, neighbourhood and span
    limits; block_tuples on the query, duplicates removed),
  2 kept by the query cap (largest span first),
  3 all three corners found again (a map corner within 2 m at the true pose, the nearest),
  4 the map triple of those three corners exists in the map pool (the same rule on the map side),
  5 it survives the stop list (cap_random 20% over the whole single map),
  6 it passes the lookup tolerance (5-number descriptor of the query corners in the map triple's order against the
    map triple's descriptor, Euclidean, hash_radius),
  7 it passes the direction test (o4, 10 deg, under the heading of the 3-point fit).
The queries are split by the vote outcome of a run (true group among the verified groups or not).

    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/aerial/ft_funnel.py \
        --run ft-tune-B12.5km-c64_f10n10_cd12k-s0 [--strip 3 --config configs/aerial/ft/c64_q4k_f10n10.toml]
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import sys
import tomllib

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import load_config  # noqa: E402

from ellipse_recog.aerial import maps as MP  # noqa: E402
from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial.blocktuples import block_tuples  # noqa: E402
from ellipse_recog.aerial.data import OUT, Frames, Mount  # noqa: E402
from ellipse_recog.aerial.satmap import map_dirs  # noqa: E402
from ellipse_recog.core.triples import _descriptor  # noqa: E402
from ellipse_recog.core.tuples import select_map_tuples  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STEPS = ['formed', 'found_all', 'capped', 'found', 'in_pool', 'stop_list', 'lookup', 'direction']


def wrap(d, period):
    d = np.mod(d, period)
    return np.minimum(d, period - d)


def fit_heading(a, b):
    """Heading of the 2D rigid fit that maps points a (3, 2) onto b (3, 2)."""
    a0, b0 = a - a.mean(0), b - b.mean(0)
    h = a0.T @ b0
    return math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='ft-tune-B12.5km-c64_f10n10_cd12k-s0')
    ap.add_argument('--map', default='big_d_harris05_d5k_z19')
    ap.add_argument('--half', type=float, default=12500.0)
    ap.add_argument('--variant', default='d_harris05_d5k_ow4_z19')
    ap.add_argument('--map-dir', default='harris05_d5k_ow4')
    ap.add_argument('--config', default='configs/aerial/ft/c64_f10n10.toml')
    ap.add_argument('--strip', type=int, default=0)
    ap.add_argument('--found-m', type=float, default=2.0)
    ap.add_argument('--dir-deg', type=float, default=10.0)
    ap.add_argument('--map-take', type=int, default=0, help='the map pool built with this take (run.py --map-take)')
    ap.add_argument('--no-stop', action='store_true', help='no stop list (run.py without --map-select)')
    a = ap.parse_args()
    cfg, _ = load_config(f'{REPO}/{a.config}')
    import copy
    import hashlib
    import json
    from ellipse_recog.core.engine import map_key
    cfg_map = copy.deepcopy(cfg)
    if a.map_take:
        cfg_map.take = a.map_take
    key = hashlib.sha1(json.dumps([a.map, a.half, False, map_key(cfg_map)], sort_keys=True,
                                  default=str).encode()).hexdigest()[:12]
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    var = V[a.variant]
    runs = pd.read_csv(f'{OUT}/results/{a.run}.csv').set_index('frame')
    F, M = Frames(), Mount.load()
    allf = list(Q.cached_frames())
    motion = Q.motion_table() if a.strip else None
    mp = MP.build_map(a.map, a.half, V)
    xm = np.asarray(mp.x)[:, :2]
    md = map_dirs(a.map, a.half, a.map_dir)
    tree = cKDTree(xm)
    # queries first: their matched map corners restrict the map pool that has to be searched
    Qd = {}
    for i in runs.index:
        i = int(i)
        if a.strip:
            j = allf.index(i)
            fs = allf[max(0, j - a.strip):j + a.strip + 1]
            q, _, _, _, qd = Q.strip_points(fs, i, var, motion, with_dir=True)
        else:
            q, _, _ = Q.frame_points(i, var)
            qd = Q.frame_dirs(i, var)
        if len(q) < 4:
            continue
        R, t, s = F.true_similarity(i, M, 80.0)
        p = s * q @ R.T + t                           # map frame (true pose)
        qm = q * float(F.agl[i]) / 80.0                # metres, as the engine sees the query (measured height)
        d, jn = tree.query(p, distance_upper_bound=a.found_m)
        mq = np.where(np.isfinite(d), jn, -1)
        Qd[i] = dict(qm=qm, qd=qd, p=p, mq=mq)
    matched = np.unique(np.concatenate([v['mq'][v['mq'] >= 0] for v in Qd.values()]))
    bp = f'{OUT}/maps/{a.map}_h{int(a.half)}_{key}_blocks.npz'
    if not os.path.exists(bp):
        bp = glob.glob(f'{OUT}/maps/{a.map}_h{int(a.half)}_*_blocks.npz')[0] if not a.map_take else bp
    z = np.load(bp)
    tu, hu = z['tuples'], z['hashes']
    if a.no_stop:
        kept = np.ones(len(tu), bool)
    else:
        rows_keep, _ = select_map_tuples(tu, hu, dict(rule='cap_random', drop=0.2), cfg.hash_radius)
        kept = np.zeros(len(tu), bool)
        kept[rows_keep] = True
        del rows_keep
    sel = np.isin(tu[:, 0], matched) & np.isin(tu[:, 1], matched) & np.isin(tu[:, 2], matched)
    pool = {}
    for r in np.flatnonzero(sel):
        pool[tuple(sorted(int(v) for v in tu[r]))] = (tu[r].astype(int), hu[r], bool(kept[r]))
    del tu, hu, kept, z
    print(f'map pool rows among the matched corners: {len(pool)}', flush=True)
    rows = []
    for i, v in Qd.items():
        x3 = np.c_[v['qm'], np.zeros(len(v['qm']))]
        qt, _ = block_tuples(x3, cfg, block_m=10 ** 6)
        if len(qt):
            P = x3[qt][:, :, :2]
            span = np.max(np.linalg.norm(P[:, :, None] - P[:, None, :], axis=-1), axis=(1, 2))
            qt = qt[np.argsort(-span, kind='stable')]
        n = dict(formed=len(qt))
        mall = v['mq'][qt] if len(qt) else np.zeros((0, 3), int)          # found again among all formed (no cap)
        n['found_all'] = int(np.sum(np.all(mall >= 0, 1) & (mall[:, 0] != mall[:, 1]) & (mall[:, 0] != mall[:, 2])
                                    & (mall[:, 1] != mall[:, 2]))) if len(qt) else 0
        qc = qt[:int(cfg.query_cap)]
        n['capped'] = len(qc)
        c = dict.fromkeys(STEPS[3:], 0)
        for tri in qc:
            m3 = v['mq'][tri]
            if np.any(m3 < 0) or len(set(m3.tolist())) < 3:
                continue
            c['found'] += 1
            key = tuple(sorted(int(u) for u in m3))
            if key not in pool:
                continue
            c['in_pool'] += 1
            mt, mh, kp = pool[key]
            if not kp:
                continue
            c['stop_list'] += 1
            order = [int(np.flatnonzero(m3 == u)[0]) for u in mt]    # query corners in the map triple's order
            qpts = x3[tri[order]]
            desc, _ = _descriptor(qpts[None], np)
            if np.linalg.norm(desc[0] - mh) > cfg.hash_radius:
                continue
            c['lookup'] += 1
            hdg = fit_heading(qpts[:, :2], xm[mt])
            dq, dm = v['qd'][tri[order]], md[mt]
            ok = ~np.isfinite(dq) | ~np.isfinite(dm) | (wrap(dq + hdg - dm, math.pi / 2) <= math.radians(a.dir_deg))
            if np.all(ok):
                c['direction'] += 1
        n.update(c)
        r = runs.loc[i]
        n.update(frame=i, n=len(v['qm']), wins=bool(r.true_rank >= 0), found_=bool(r.found))
        rows.append(n)
    df = pd.DataFrame(rows)
    out = f'{OUT}/diag/ft_funnel_{a.run}.csv'
    df.to_csv(out, index=False)
    print(out)
    print('median query triples at each step (queries whose true group is among the verified groups / not):')
    t = df.groupby(df.wins.map({True: 'true group verified', False: 'vote loses'}))[STEPS + ['n']].median()
    t['queries'] = df.groupby(df.wins.map({True: 'true group verified', False: 'vote loses'})).size()
    print(t.round(1).to_string())


if __name__ == '__main__':
    main()
