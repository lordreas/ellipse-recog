"""Task 1 of docs/tuple_selectivity.md: the bit budget of the triple descriptor.

  bits.py probes --set kitti_dev|nclt|mulran [--n 60]      query landmarks of development scans -> probes (GPU front-end)
  bits.py maps [--maps a,b,...]                             per map: cell entropy, candidates per probe, by type

Definitions (all on the map content; no ground truth):
- lookup cell: the 1.6 m (2 x hash radius) cell of the 5-number descriptor (the cell of the map-tuple stop list);
- H_cell: Shannon entropy of the share of map triples per occupied cell (bits); log2(N) is the most it can be;
- candidates per probe: map triples within 0.8 m of a query descriptor (the engine's radius test); a probe is one
  ordering of a query triple (the slack rule of core/triples.variants); per query triple = summed over its orderings;
- b_probe = log2(N / mean candidates per probe): the bits one probe resolves; chance near one per probe needs
  log2(N) bits, so the missing bits at a map of N triples are log2(mean candidates per probe).
Maps above ``SUB_MAX`` triples are counted on a random subsample (counts scaled by N / subsample, stated in the output).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

R = 0.8
CELL = 1.6
SUB_MAX = 12_000_000


def engine_cfg(cache: Path):
    from ellipse_recog.core.engine import config_from_dict
    z = np.load(cache, mmap_mode='r')
    return config_from_dict(json.loads(str(z['cfg'])))


def probe_descriptors(x: np.ndarray, tag: np.ndarray, cfg):
    """Query pool (CPU reference of the GPU pool) and the orderings of the slack rule: h (V, 5), triple index (V,),
    corners per triple (T,)."""
    import torch
    from ellipse_recog.core.triples import variants
    from ellipse_recog.core.tuples import query_pool
    pool = query_pool(np.asarray(x, np.float64), cfg)
    if not len(pool):
        return np.zeros((0, 5)), np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3), int), np.zeros(0, int)
    P = torch.as_tensor(np.asarray(x, np.float64)[pool])
    h, L, ti, oi = variants(P, float(cfg.order_slack))
    return h.numpy(), ti.numpy(), tag[pool].sum(1).astype(int), pool, oi.numpy()


PROBE_SETS = {
    'kitti_dev': [('kitti', s) for s in ('07', '09', '15', '16', '18')],
    'nclt': [('nclt', '2012-05-26')],
    'mulran': [('mulran', 'Riverside03')],
}


def cmd_probes(a):
    from ellipse_recog.landmarks.base import make_extractor
    out = C.OUT / 'bits' / f'probes_{a.set}.npz'
    out.parent.mkdir(parents=True, exist_ok=True)
    nclt = a.set == 'nclt'
    ex = make_extractor('objects_topview', objects=dict(C.NCLT_OBJECTS), topview={}) if nclt else \
        make_extractor('frontend_cuda', objects=dict(C.CAR_OBJECTS), topview={})
    xs, tags, uids = [], [], []
    seqs = PROBE_SETS[a.set]
    per = max(1, a.n // len(seqs))
    for data, s in seqs:
        D = C.Dm.dataset(data)
        n = D.n(s)
        for i in np.linspace(50, n - 50, per).round().astype(int):
            lm = ex.extract(C.frame(D.uid(s, i), D.scan(s, int(i))))
            xs.append(np.asarray(lm.xyz, np.float64))
            tags.append(np.zeros(len(lm.xyz), np.int8) if lm.tag is None else np.asarray(lm.tag, np.int8))
            uids.append(D.uid(s, i))
    lens = np.array([len(x) for x in xs])
    np.savez(out, x=np.concatenate(xs), tag=np.concatenate(tags), lens=lens, uids=np.array(uids))
    print(f'{out}: {len(xs)} scans, landmarks per scan median {np.median(lens):.0f}, corners share '
          f'{np.concatenate(tags).mean():.2f}')


def maps_table():
    P = C.MAPSIZE / 'parts' / 'ours_u_kitti'
    spires = ['2024-03-18-christ-church-02_312', '2024-03-18-christ-church-03_130', '2024-03-12-keble-college-02_143',
              '2024-03-12-keble-college-03_138', '2024-03-12-keble-college-04_380',
              '2024-03-13-observatory-quarter-01_193']
    J = C.MAPSIZE / 'maps' / 'ours_u'
    return {
        'kitti13': ([C.map_dir('kitti13')], 'kitti_dev'),
        'nclt_0115': ([C.map_dir('nclt')], 'nclt'),
        'mulran_riv03': ([P / 'ours_u_kitti_mulran_Riverside03_2783' / 'map'], 'mulran'),
        'mulran_riv01': ([C.map_dir('mulran')], 'mulran'),
        'spires_tuning': ([P / f'ours_u_kitti_spires_{s}' / 'map' for s in spires], 'kitti_dev'),
        'joint_10': ([J / 'ours_u_kitti00_all_x10' / 'map'], 'kitti_dev'),
        'joint_30': ([J / 'ours_u_kitti00_all_x30' / 'map'], 'kitti_dev'),
        'joint_100': ([J / 'ours_u_kitti00_all_x100' / 'map'], 'kitti_dev'),
    }


def load_map(wds):
    """Descriptors (float32), corners per triple, landmark count and km of driving (keyframes x 2 m)."""
    from ellipse_recog.landmarks.map import LandmarkMap
    hs, comp, nlm, nkf = [], [], 0, 0
    for wd in wds:
        cache = C.engine_cache(wd)
        z = np.load(cache, mmap_mode='r')
        lm = LandmarkMap.load(wd / 'landmarks.npz')
        tag = np.zeros(len(lm.xyz), np.int8) if lm.tag is None else np.asarray(lm.tag, np.int8)
        t = z['tuples']
        c = np.zeros(len(t), np.int8)
        for k in range(0, len(t), 5_000_000):
            tt = np.asarray(t[k:k + 5_000_000])
            c[k:k + len(tt)] = tag[tt].sum(1)
        hs.append(np.asarray(z['hashes'], np.float32))
        comp.append(c)
        nlm += len(lm.xyz)
        nkf += len(lm.keyframes)
    return np.concatenate(hs), np.concatenate(comp), nlm, nkf


def entropy(h: np.ndarray) -> tuple[float, int]:
    lo = h.min(0)
    ij = np.floor((h - lo) / CELL).astype(np.int64)
    span = ij.max(0) + 1
    key = np.zeros(len(h), np.int64)
    for d in range(h.shape[1]):
        key = key * int(span[d]) + ij[:, d]
    _, cnt = np.unique(key, return_counts=True)
    p = cnt / cnt.sum()
    return float(-(p * np.log2(p)).sum()), int(len(cnt))


def cmd_maps(a):
    from scipy.spatial import cKDTree
    table = maps_table()
    names = a.maps.split(',') if a.maps else list(table)
    rng = np.random.default_rng(0)
    res_path = C.OUT / 'bits' / 'maps.json'
    res = json.loads(res_path.read_text()) if res_path.exists() else {}
    for name in names:
        wds, pset = table[name]
        t0 = time.perf_counter()
        h, comp, nlm, nkf = load_map(wds)
        N = len(h)
        cfg = engine_cfg(C.engine_cache(wds[0]))
        r = dict(triples=N, landmarks=nlm, keyframes=nkf, km=round(nkf * 2.0 / 1000, 1),
                 log2N=float(np.log2(N)), comp_share=[float((comp == k).mean()) for k in range(4)])
        H, cells = entropy(h)
        r.update(H_cell=H, cells=cells)
        r['H_cell_by_comp'] = {}
        for k in range(4):
            if (comp == k).sum() > 1000:
                r['H_cell_by_comp'][k] = entropy(h[comp == k])[0]
        # per dimension: spread and entropy at 1.6 m
        r['dim_H'] = [entropy(h[:, [d]])[0] for d in range(5)]
        # candidates per probe
        sub = None
        if N > SUB_MAX:
            sub = np.sort(rng.choice(N, SUB_MAX, replace=False))
        hh, cc = (h, comp) if sub is None else (h[sub], comp[sub])
        scale = 1.0 if sub is None else N / len(hh)
        r['subsample'] = None if sub is None else len(hh)
        del h
        pz = np.load(C.OUT / 'bits' / f'probes_{pset}.npz')
        xs = np.split(pz['x'], np.cumsum(pz['lens'])[:-1])
        ts = np.split(pz['tag'], np.cumsum(pz['lens'])[:-1])
        trees = {k: cKDTree(hh[cc == k]) for k in range(4) if (cc == k).sum()}
        tree_all = cKDTree(hh)
        per_probe, per_tri, probe_comp, mirror, n_tri, n_probe = [], [], [], [], 0, 0
        by_map_comp = np.zeros(4)
        for x, tg in zip(xs, ts):
            out = probe_descriptors(x, tg, cfg)
            hq, ti, tc = out[0], out[1], out[2]
            if not len(hq):
                continue
            cnt = tree_all.query_ball_point(hq, R, return_length=True, workers=4) * scale
            for k, tr in trees.items():
                by_map_comp[k] += tr.query_ball_point(hq, R, return_length=True, workers=4).sum() * scale
            hm = hq.copy()
            hm[:, 2] *= -1
            mirror.append(tree_all.query_ball_point(hm, R, return_length=True, workers=4) * scale)
            per_probe.append(cnt)
            probe_comp.append(tc[ti])
            per_tri.append(np.bincount(ti, weights=cnt, minlength=len(tc)))
            n_tri += len(tc)
            n_probe += len(hq)
        cnt = np.concatenate(per_probe)
        pc = np.concatenate(probe_comp)
        tri = np.concatenate(per_tri)
        mir = np.concatenate(mirror)
        mean = float(cnt.mean())
        r.update(probes=int(n_probe), query_triples=int(n_tri), probes_per_triple=n_probe / max(n_tri, 1),
                 cand_per_probe_mean=mean, cand_per_probe_median=float(np.median(cnt)),
                 cand_per_probe_p90=float(np.percentile(cnt, 90)),
                 cand_per_triple_mean=float(tri.mean()), cand_per_query=float(tri.sum() / len(xs)),
                 b_probe=float(np.log2(N / max(mean, 1e-9))), missing_bits=float(np.log2(max(mean, 1e-9))),
                 mirror_cand_per_probe=float(mir.mean()),
                 cand_by_probe_comp={int(k): float(cnt[pc == k].mean()) for k in range(4) if (pc == k).any()},
                 probe_comp_share=[float((pc == k).mean()) for k in range(4)],
                 cand_share_by_map_comp=(by_map_comp / by_map_comp.sum()).tolist(),
                 seconds=time.perf_counter() - t0)
        res[name] = r
        res_path.write_text(json.dumps(res, indent=1))
        print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('probes')
    p.add_argument('--set', required=True)
    p.add_argument('--n', type=int, default=60)
    p = sp.add_parser('maps')
    p.add_argument('--maps', default='')
    a = ap.parse_args()
    {'probes': cmd_probes, 'maps': cmd_maps}[a.cmd](a)


if __name__ == '__main__':
    main()
