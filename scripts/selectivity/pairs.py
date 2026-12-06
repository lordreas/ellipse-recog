"""Task 2 of docs/tuple_selectivity.md: true and chance query-map triple pairs with landmark attributes (ORACLE labels:
the ground truth of DEVELOPMENT queries labels the pairs; it never reaches a method).

  pairs.py extract --set kitti13|nclt|mulran [--n 150]    map keyframes and queries: landmarks + attributes (GPU)
  pairs.py cands --set ...                                  lookup of every query (CPU, radius 0.8 m), labels

A candidate = (probe = one ordering of a query triple, map triple) with descriptor distance <= 0.8 m (the engine's
test). True (ORACLE) = each of the three ordered query landmarks, moved with the true pose, lies within 1.0 m of its
map landmark. True candidates are found for every probe (the map triple of the true nearest map landmarks); chance
candidates are counted on a random sample of probes per query (weights = probes / sampled probes, and the
subsampling of large queries).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import attrs as A  # noqa: E402,I001

PD = C.OUT / 'pairs'
TRUE_R = 1.0
R = 0.8
SAMPLE_PROBES = 400
MAX_CHANCE = 40_000


def yaw_of(T):
    return np.arctan2(T[..., 1, 0], T[..., 0, 0])


def cmd_extract(a):
    from ellipse_recog.landmarks.map import LandmarkMap
    name = a.set
    s = C.SETS[name]
    D = C.Dm.dataset(s['data'])
    ex = C.extractor(name)
    PD.mkdir(parents=True, exist_ok=True)
    wd = C.map_dir(name)
    lm = LandmarkMap.load(wd / 'landmarks.npz')
    out_map = PD / f'{name}_map.npz'
    if not out_map.exists():
        kf = C.map_frames(name)
        P = D.poses(s['mseq'])
        assert len(kf) == len(lm.keyframes), (len(kf), len(lm.keyframes))
        assert np.abs(P[kf] - lm.keyframes).max() < 1e-6
        per_kf = np.bincount(lm.obs_kf, minlength=len(kf))
        atts, yaws, bad = [], [], 0
        t0 = time.perf_counter()
        for k, i in enumerate(kf):
            p = D.scan(s['mseq'], int(i))
            L = ex.extract(C.frame(D.uid(s['mseq'], i), p))
            x = np.asarray(L.xyz, np.float64)
            tag = np.zeros(len(x), np.int8) if L.tag is None else np.asarray(L.tag, np.int8)
            if len(x) != per_kf[k]:
                bad += 1
                raise RuntimeError(f'keyframe {k}: {len(x)} landmarks, map has {per_kf[k]} observations')
            yw = float(yaw_of(P[i]))
            at = A.scan_attrs(p, x, tag, phi=yw)
            at['tag'] = tag
            atts.append(at)
            yaws.append(np.full(len(x), yw))
            if k % 200 == 0:
                print(f'map keyframe {k}/{len(kf)} {time.perf_counter() - t0:.0f} s', flush=True)
        obs = {key: np.concatenate([d[key] for d in atts]) for key in atts[0]}
        # the observations are in keyframe order (landmarks.map.build_landmark_map): check the merged positions
        M = A.merge_obs(obs, np.concatenate(yaws), lm.obs_owner, len(lm.xyz))
        tag_m = np.zeros(len(lm.xyz), np.int8) if lm.tag is None else lm.tag
        np.savez(out_map, tag=tag_m, xyz=lm.xyz, **{k: v for k, v in M.items()},
                 obs_tag=obs['tag'], obs_owner=lm.obs_owner)
        print(f'map attributes: {len(lm.xyz)} landmarks, {len(obs["tag"])} observations, '
              f'{time.perf_counter() - t0:.0f} s', flush=True)
    out_q = PD / f'{name}_queries.npz'
    if out_q.exists():
        return
    qf = C.query_frames(name, a.n)
    Pq = D.poses(s['qseq'])
    rows = {}
    lens = []
    t0 = time.perf_counter()
    for j, i in enumerate(qf):
        p = D.scan(s['qseq'], int(i))
        L = ex.extract(C.frame(D.uid(s['qseq'], i), p))
        x = np.asarray(L.xyz, np.float64)
        tag = np.zeros(len(x), np.int8) if L.tag is None else np.asarray(L.tag, np.int8)
        at = A.scan_attrs(p, x, tag, banks=True)
        at['tag'] = tag
        at['x'] = x
        for k, v in at.items():
            rows.setdefault(k, []).append(v)
        lens.append(len(x))
        if j % 25 == 0:
            print(f'query {j}/{len(qf)} {time.perf_counter() - t0:.0f} s', flush=True)
    np.savez(out_q, frames=qf, T=Pq[qf], lens=np.array(lens), **{k: np.concatenate(v) for k, v in rows.items()})
    print(f'{len(qf)} queries, {sum(lens)} landmarks', flush=True)


def cmd_cands(a):
    from scipy.spatial import cKDTree
    import bits as B
    from ellipse_recog.core.triples import PERM3
    name = a.set
    wd = C.map_dir(name)
    cache = C.engine_cache(wd)
    z = np.load(cache)
    xm, tup, hm = z['x'], np.asarray(z['tuples'], np.int64), np.asarray(z['hashes'], np.float64)
    cfg = B.engine_cfg(cache)
    M = np.load(PD / f'{name}_map.npz')
    assert np.allclose(M['xyz'], xm)
    Q = np.load(PD / f'{name}_queries.npz')
    t0 = time.perf_counter()
    tree = cKDTree(hm)
    mtree = cKDTree(xm)
    key = (tup[:, 0] << 42) | (tup[:, 1] << 21) | tup[:, 2]
    korder = np.argsort(key)
    ksorted = key[korder]
    print(f'trees {time.perf_counter() - t0:.0f} s, {len(hm)} map triples', flush=True)
    rng = np.random.default_rng(1)
    offs = np.r_[0, np.cumsum(Q['lens'])]
    out = {k: [] for k in ('qi', 'q', 'm', 'dist', 'w', 'true', 'probe_comp')}
    stats = []
    for j in range(len(Q['lens'])):
        x = Q['x'][offs[j]:offs[j + 1]]
        tag = Q['tag'][offs[j]:offs[j + 1]]
        T = Q['T'][j]
        h, ti, tc, pool, oi = B.probe_descriptors(x, tag, cfg)
        V = len(h)
        if not V:
            continue
        qo = np.take_along_axis(pool[ti], PERM3[oi], axis=1)                 # (V, 3) ordered query landmarks
        xw = x @ T[:3, :3].T + T[:3, 3]
        d, nn = mtree.query(xw, distance_upper_bound=TRUE_R)
        nn = np.where(np.isfinite(d), nn, -1)
        mq = nn[qo]
        ok = (mq >= 0).all(1)
        kq = (mq[:, 0] << 42) | (mq[:, 1] << 21) | mq[:, 2]
        pos = np.clip(np.searchsorted(ksorted, kq), 0, len(ksorted) - 1)
        hit = ok & (ksorted[pos] == kq)
        rows = korder[pos[hit]]
        dist = np.linalg.norm(h[hit] - hm[rows], axis=1)
        good = dist <= R
        tv = np.flatnonzero(hit)[good]
        trow = rows[good]
        # chance: a sample of probes
        S = rng.choice(V, min(V, SAMPLE_PROBES), replace=False)
        lists = tree.query_ball_point(h[S], R, workers=4)
        cnt = np.array([len(li) for li in lists])
        pv = np.repeat(S, cnt)
        pr = np.concatenate([np.asarray(li, np.int64) for li in lists]) if cnt.sum() else np.zeros(0, np.int64)
        mt = tup[pr]
        dd = np.linalg.norm(xw[qo[pv]] - xm[mt], axis=2)
        istrue = (dd <= TRUE_R).all(1)
        cv, cr = pv[~istrue], pr[~istrue]
        w = V / len(S)
        n_ch = len(cv)
        if n_ch > MAX_CHANCE:
            k = rng.choice(n_ch, MAX_CHANCE, replace=False)
            cv, cr = cv[k], cr[k]
            w *= n_ch / MAX_CHANCE
        stats.append(dict(probes=V, true=len(tv), chance_est=n_ch * V / len(S), sampled_true=int(istrue.sum())))
        for v, r_, tr in ((tv, trow, True), (cv, cr, False)):
            out['qi'].append(np.full(len(v), j, np.int32))
            out['q'].append((qo[v] + offs[j]).astype(np.int32))
            out['m'].append(tup[r_].astype(np.int32))
            out['dist'].append(np.linalg.norm(h[v] - hm[r_], axis=1).astype(np.float32))
            out['w'].append(np.full(len(v), 1.0 if tr else w, np.float32))
            out['true'].append(np.full(len(v), tr))
            out['probe_comp'].append(tc[ti[v]].astype(np.int8))
        if j % 25 == 0:
            print(f'query {j}: probes {V}, true {len(tv)}, chance est {n_ch * V / len(S):.0f} '
                  f'{time.perf_counter() - t0:.0f} s', flush=True)
    res = {k: np.concatenate(v) for k, v in out.items()}
    np.savez(PD / f'{name}_cands.npz', **res, stats_probes=np.array([s['probes'] for s in stats]),
             stats_true=np.array([s['true'] for s in stats]), stats_chance=np.array([s['chance_est'] for s in stats]))
    st = np.array([[s['probes'], s['true'], s['chance_est']] for s in stats])
    print(f'{name}: queries {len(stats)}, probes median {np.median(st[:, 0]):.0f}, true per query median '
          f'{np.median(st[:, 1]):.0f}, chance per query median {np.median(st[:, 2]):.0f}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('extract')
    p.add_argument('--set', required=True)
    p.add_argument('--n', type=int, default=150)
    p = sp.add_parser('cands')
    p.add_argument('--set', required=True)
    a = ap.parse_args()
    {'extract': cmd_extract, 'cands': cmd_cands}[a.cmd](a)


if __name__ == '__main__':
    main()
