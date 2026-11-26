"""Descriptor count of the hypotheses of a merged list (agent "desc", docs/sat_desc.md; offline, no truth in the
scores).

For every hypothesis (nadir point t, heading) of a list of ``pc_order --write`` (1,000 per query in the tail order):
the dense query corners (12,000 per km2 set, o4 directions) placed by the pose; each takes its nearest dense map corner
within 2 m, a map corner keeps its closest query corner, a pair counts if the directions agree within 10 deg
(period 90 deg): ``c_geo`` (the count of the engine, recomputed at the stored pose); and ``c_desc`` = the pairs of
c_geo whose codes agree (cosine of the 8-bit codes >= thr; the query code of the rotation bank nearest the heading).
Scores: the binomial tail of ``pc_order`` (p = (1 - exp(-rho pi r^2)) f, rho = density of the dense map corners within
40 m, f = 20 / 90): ``tail_geo`` with c_geo and p; ``tail_desc`` with c_desc and p s_c (s_c = the share of chance
pairs that pass the code test, from ``ds_thr.py``).

    scripts/tools/mem_run.sh 10 env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_rescore.py \
        --list pc-hyp1000-pc-tk2460-t12-g512-s0-ordnfa --keep 16
Output: results/ds-rs-<list>-k<keep>.npz (per query and hypothesis: c_geo, c_desc, n, p, tail_geo, tail_desc) and,
for in-map lists, the ORACLE ranks of the first true hypothesis per order in results/ds-rs-<list>-k<keep>.csv.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import bdtrc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_lib as D  # noqa: E402
from ds_mapdesc import SETS  # noqa: E402

R_COUNT, TOL, F_DIR, REACH = 2.0, math.radians(10.0), 20.0 / 90.0, 40.0


def unit(c):
    x = c.astype(np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12), n[..., 0] > 0


def tail(c, n, p):
    return np.where(c > 0, -np.log10(np.maximum(bdtrc(np.maximum(c - 1, 0), n, p), 1e-300)), 0.0)


def first_true(order, ist):
    pos = np.flatnonzero(ist[order])
    return int(pos[0]) if len(pos) else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', required=True)
    ap.add_argument('--keep', type=int, default=16, help='chance share kept by the code test: 1 / keep')
    ap.add_argument('--R', type=int, default=12)
    ap.add_argument('--n', type=int, default=1000, help='hypotheses per query')
    a = ap.parse_args()
    thr = json.load(open(f'{D.DESC}/thr_sp50_m32.json'))[f'h12k/1/{a.keep}']
    tau, s_c = thr['thr'], thr['chance_keep']
    L = np.load(f'{D.RES}/{a.list}.npz')
    z = np.load(SETS['h12k'])
    mx, md = z['x'], z['d'].astype(np.float64)
    mcode, mok = unit(np.load(f'{D.DESC}/map/sp50_m32_h12k.npy', mmap_mode='r')[:])
    t0 = time.time()
    tree = cKDTree(mx)
    print(f'tree of {len(mx)} dense map corners: {time.time() - t0:.0f} s', flush=True)
    qc = np.load(f'{D.DESC}/query/sp50_m32_R{a.R}_h12k.npz')
    frames = L['frame']
    nh = min(a.n, L['t'].shape[1])
    out = {k: np.full((len(frames), nh), np.nan) for k in ('c_geo', 'c_desc', 'p', 'tail_geo', 'tail_desc', 'miss')}
    nq = np.zeros(len(frames), int)
    for k, fr in enumerate(frames):
        q, qd = D.drone_points('h12k', int(fr))
        qcode, _ = unit(qc[f'f{int(fr)}'])
        nq[k] = len(q)
        t = L['t'][k, :nh, :2]
        hd = L['head'][k, :nh]
        ok = np.isfinite(hd) & (L['count'][k, :nh] >= 0)
        for h in np.flatnonzero(ok):
            c, s = math.cos(hd[h]), math.sin(hd[h])
            P = q @ np.array([[c, -s], [s, c]]).T + t[h]
            dd, jj = tree.query(P, distance_upper_bound=R_COUNT)
            hit = np.isfinite(dd)
            qi, mj, dj = np.flatnonzero(hit), jj[hit], dd[hit]
            if len(qi):                                   # a map corner keeps its closest query corner
                o = np.lexsort((dj, mj))
                first = np.r_[True, mj[o][1:] != mj[o][:-1]]
                qi, mj = qi[o][first], mj[o][first]
            dok = D.angdiff(qd[qi] + hd[h], md[mj], np.pi / 2) <= TOL
            dok |= ~np.isfinite(qd[qi]) | ~np.isfinite(md[mj])
            qi, mj = qi[dok], mj[dok]
            b = int(np.floor(hd[h] / (2 * np.pi / a.R) + 0.5)) % a.R
            sim = (qcode[b, qi] * mcode[mj]).sum(1)
            pas = (sim >= tau) | ~mok[mj]
            rho = tree.query_ball_point(t[h], REACH, return_length=True) / (math.pi * REACH ** 2)
            p = float(np.clip((1 - math.exp(-rho * math.pi * R_COUNT ** 2)) * F_DIR, 1e-4, 1 - 1e-9))
            out['c_geo'][k, h] = len(qi)
            out['c_desc'][k, h] = int(pas.sum())
            out['miss'][k, h] = int((~mok[mj]).sum())
            out['p'][k, h] = p
        m = np.isfinite(out['p'][k])
        out['tail_geo'][k, m] = tail(out['c_geo'][k, m], nq[k], out['p'][k, m])
        out['tail_desc'][k, m] = tail(out['c_desc'][k, m], nq[k], out['p'][k, m] * s_c)
        if k % 20 == 0:
            print(f'query {k}/{len(frames)} {time.time() - t0:.0f} s', flush=True)
    name = f'ds-rs-{a.list}-k{a.keep}'
    np.savez_compressed(f'{D.RES}/{name}.npz', frame=frames, n=nq, thr=tau, s_c=s_c, **out)
    if a.list.endswith('-nim'):
        return
    # ORACLE: rank of the first true hypothesis (10 m, 5 deg) per order
    Rt, tt, ht = D.truth(frames)
    rows = []
    for k, fr in enumerate(frames):
        t = L['t'][k, :nh, :2]
        hd = L['head'][k, :nh]
        ist = (np.hypot(*(t - tt[k]).T) <= 10.0) & (np.degrees(np.abs((hd - ht[k] + np.pi) % (2 * np.pi) - np.pi)) <= 5.0)
        r = dict(frame=int(fr), n=int(nq[k]), true_in_list=bool(ist.any()))
        idx = np.arange(nh)
        orders = {'stored': idx,
                  'tail_geo': np.lexsort((idx, -np.nan_to_num(out['tail_geo'][k], nan=-1))),
                  'tail_desc': np.lexsort((idx, -np.nan_to_num(out['tail_desc'][k], nan=-1))),
                  'c_desc': np.lexsort((idx, -np.nan_to_num(out['tail_desc'][k], nan=-1),
                                        -np.nan_to_num(out['c_desc'][k], nan=-1)))}
        for o, ordr in orders.items():
            r[f'rank_{o}'] = first_true(ordr, ist)
        j = np.flatnonzero(ist)
        if len(j):
            r['c_geo_true'], r['c_desc_true'] = out['c_geo'][k, j[0]], out['c_desc'][k, j[0]]
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(f'{D.RES}/{name}.csv', index=False)
    for o in ('stored', 'tail_geo', 'tail_desc', 'c_desc'):
        rk = df[f'rank_{o}']
        print(f'{o:10s}: true first {int((rk == 0).sum())}, in 5 {int(((rk >= 0) & (rk < 5)).sum())}, in 20 '
              f'{int(((rk >= 0) & (rk < 20)).sum())}, in 100 {int(((rk >= 0) & (rk < 100)).sum())}, in 300 '
              f'{int(((rk >= 0) & (rk < 300)).sum())}, in list {int((rk >= 0).sum())}')


if __name__ == '__main__':
    main()
