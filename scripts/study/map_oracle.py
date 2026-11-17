"""Map oracle (scale plan S6 B): which part of the map carries the matches of a query. Offline, CPU only.

Ground truth is used only here, in the evaluation; no method reads it. Per query of a stored run:

1. The query objects (cached object front-end, LiDAR frame) are moved into the map with the true pose.
2. Objects: distance of every query object to its nearest map object (3D), the share within the hash and count
   radius (0.8 m), and the class of that map object by the number of keyframes that saw it (2, 3-5, 6-10, > 10).
   Control: the same share at the true pose moved 10 m forward (chance level of a dense map).
3. Map side: map objects within 60 m (horizontal) of the true position, per class, and how many of them are the
   nearest map object of a query object within 0.8 m.
4. Triples: the query triples of the engine's query rule (``core.tuples.query_pool``, largest span first, at most
   ``query_cap``) and every ordering the engine probes (``core.triples.variants``). A probe has a *true hit* if a
   map triple in the stored map tuple list has, in the engine's pairing (probe order against canonical map
   order), each object within 0.8 m of its query object at the true pose, and its descriptor within the hash
   radius of the probe. ``hit_fit``: also the RMS of the three pair distances at the true pose at most
   ``fit_radius`` (an upper bound of the candidate fit's residual). Per query triple: all three objects have a
   map object within 0.8 m; some map triple of such objects exists (any order); a true hit exists.
5. Optional (``--count``): candidates per probe (map triples within the hash radius, k-d tree on the map
   descriptors) in the engine's probe order; a hit is *reached* if its probe starts before the candidate cap
   (``max_candidates``; the engine cuts the rows at the cap in probe order).
6. Thinning bound: hits whose map triple holds only objects seen in at least 3, 5, 10 keyframes (these triples
   stay in a map with ``min_obs`` = 3, 5, 10; that map also forms new triples, so this is a lower bound).

Found / not found per query from the stored run (answered and within 2 m and 5 deg before ICP).

  env -u PYTHONPATH uv run python scripts/study/map_oracle.py --split outbound --runs engine-tri-val \
      --sets A B B2 C D --tag gs_val
  scripts/tools/mem_run.sh 12 env -u PYTHONPATH uv run python scripts/study/map_oracle.py --split freeway \
      --runs freeway-tri freeway-tri-fc --sets FA FB FC --every 5 --count --tag fw
  (variant map of a run: --runs scale-m-thin-val --method tri_minobs3 --map-of-run)
Outputs in data/work/demos/scale/map/: <tag>_queries.csv (one row per query), <tag>_objects.parquet (one row
per query object), <tag>_hits.npz (map tuple row, probe rank and reached flag of every true hit),
<tag>_summary.txt (the tables, also printed).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas import splits as splits_mod  # noqa: E402
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.core.engine import EXTRA, config_from_dict  # noqa: E402
from ellipse_recog.core.triples import PERM3, variants  # noqa: E402
from ellipse_recog.core.tuples import query_pool  # noqa: E402
from ellipse_recog.eval.runner import load_results  # noqa: E402
from ellipse_recog.landmarks.base import CachedExtractor, Landmarks, make_extractor  # noqa: E402
from ellipse_recog.landmarks.map import LandmarkMap  # noqa: E402

OUT = work_root() / 'demos' / 'scale' / 'map'
FROZEN_MAP = 'ours-681279b46ff1'
FROZEN_CACHE = {'outbound': 'ours-681279b46ff1-97af4139.npz', 'freeway': 'freeway-ours-681279b46ff1-97af4139.npz'}
CLASSES = ((2, 2, '2'), (3, 5, '3-5'), (6, 10, '6-10'), (11, 10 ** 9, '>10'))
RADIUS = 0.8
NEAR_M = 60.0
CONTROL_M = 10.0
D_EDGES = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.6, 2.0, 3.0)
RANGE_EDGES = (0, 20, 40, 60, 100, 1e9)


def frozen_engine_cfg():
    """``EngineConfig`` and method parameters of the frozen triples (``ours_engine_tri`` of engine.toml)."""
    with open(REPO / 'configs' / 'boreas' / 'engine.toml', 'rb') as f:
        m = tomllib.load(f)['methods']['ours_engine_tri']
    return config_from_dict(m['engine']), m


def n_class(n):
    out = np.full(len(n), -1, np.int64)
    for i, (lo, hi, _) in enumerate(CLASSES):
        out[(n >= lo) & (n <= hi)] = i
    return out


class MapData:
    """Map objects, map triples (canonical order) and their descriptors of one map variant."""

    def __init__(self, landmarks: Path, cache: Path, count: bool = False):
        lm = LandmarkMap.load(landmarks)
        z = np.load(cache, allow_pickle=False)
        x = z['x']
        if x.shape != lm.xyz.shape or not np.allclose(x, lm.xyz):
            raise ValueError(f'{cache} holds other map objects than {landmarks}')
        self.x, self.n_obs = np.asarray(lm.xyz, np.float64), np.asarray(lm.n_obs, np.int64)
        self.cls = n_class(self.n_obs)
        self.keyframes = lm.keyframes
        self.tuples = np.asarray(z['tuples'], np.int64)
        self.hashes = np.asarray(z['hashes'], np.float64)
        self.B = np.int64(len(self.x))
        key = self._key(self.tuples)
        self.order = np.argsort(key, kind='stable')
        self.key_sorted = key[self.order]
        self.ukey = np.unique(self._key(np.sort(self.tuples, axis=1)))
        self.tree = cKDTree(self.x)
        self.xy_tree = cKDTree(self.x[:, :2])
        self.min_obs_t = self.n_obs[self.tuples].min(1)
        self.htree = cKDTree(self.hashes) if count else None

    def _key(self, t):
        t = np.asarray(t, np.int64)
        return (t[..., 0] * self.B + t[..., 1]) * self.B + t[..., 2]

    def find(self, ordered):
        """Rows of the map tuples equal to ``ordered`` (K, 3) in canonical order; -1 if absent."""
        if not len(ordered):
            return np.zeros(0, np.int64)
        k = self._key(ordered)
        i = np.searchsorted(self.key_sorted, k).clip(max=len(self.key_sorted) - 1)
        return np.where(self.key_sorted[i] == k, self.order[i], -1)

    def exists_any(self, tri):
        if not len(tri):
            return np.zeros(0, bool)
        k = self._key(np.sort(tri, axis=1))
        i = np.searchsorted(self.ukey, k).clip(max=len(self.ukey) - 1)
        return self.ukey[i] == k


def query_objects(extract: CachedExtractor, uid: str) -> np.ndarray:
    p = extract.path(uid)
    if not p.exists():
        raise FileNotFoundError(f'no cached objects for {uid} ({p})')
    return Landmarks.load(p).xyz.astype(np.float64)


def one_query(M: MapData, x: np.ndarray, T: np.ndarray, cfg, cap: int, count: bool):
    """Oracle numbers of one query (see the module text). Returns (row, objects table, hits)."""
    import torch
    R, t = T[:3, :3], T[:3, 3]
    xm = x @ R.T + t
    d, j = M.tree.query(xm)
    matched = d <= RADIUS
    heading = R[:, 0]
    dc, _ = M.tree.query(xm + CONTROL_M * heading)
    row = dict(n_obj=len(x), n_matched=int(matched.sum()), share_08=float(matched.mean()) if len(x) else np.nan,
               control_08=float((dc <= RADIUS).mean()) if len(x) else np.nan,
               d_med_matched=float(np.median(d[matched])) if matched.any() else np.nan)
    cls = np.where(matched, M.cls[j], -1)
    for i, (_, _, name) in enumerate(CLASSES):
        row[f'q_{name}'] = int((cls == i).sum())
    # map side: map objects near the true position, per class, and those matched by a query object
    near = np.asarray(M.xy_tree.query_ball_point(t[:2], NEAR_M), np.int64)
    hit_obj = np.unique(j[matched])
    is_hit = np.isin(near, hit_obj)
    for i, (_, _, name) in enumerate(CLASSES):
        c = M.cls[near] == i
        row[f'm_{name}'] = int(c.sum())
        row[f'mhit_{name}'] = int((c & is_hit).sum())
    objects = pd.DataFrame(dict(range_m=np.linalg.norm(x[:, :2], axis=1).astype(np.float32),
                                z=x[:, 2].astype(np.float32), d=d.astype(np.float32),
                                n_obs=np.where(d <= 3.0, M.n_obs[j], -1).astype(np.int32)))
    # triples
    pool = query_pool(x, cfg) if len(x) >= 3 else np.zeros((0, 3), np.int64)
    row['n_triples'] = len(pool)
    empty_hits = (np.zeros(0, np.int64),) * 3
    if not len(pool):
        row.update(n_probes=0, tri_matched=0, tri_exists=0, tri_hit=0, tri_hit_fit=0, n_hit=0, n_hit_fit=0)
        return row, objects, empty_hits
    nb = M.tree.query_ball_point(xm, RADIUS)
    tri_matched = matched[pool].all(1)
    # some map triple of near objects exists (any order); small products per query triple
    exists = np.zeros(len(pool), bool)
    for k in np.flatnonzero(tri_matched):
        a, b, c = (nb[i] for i in pool[k])
        combo = np.array(np.meshgrid(a, b, c, indexing='ij')).reshape(3, -1).T
        combo = combo[(combo[:, 0] != combo[:, 1]) & (combo[:, 0] != combo[:, 2]) & (combo[:, 1] != combo[:, 2])]
        exists[k] = M.exists_any(combo).any() if len(combo) else False
    P = torch.as_tensor(x[pool], dtype=torch.float64)
    h, _, ti, oi = variants(P, cfg.order_slack)
    h, ti, oi = h.numpy(), ti.numpy(), oi.numpy()
    ordered = np.take_along_axis(pool[ti], PERM3[oi], axis=1)        # (V, 3) query objects in probe order
    row['n_probes'] = len(h)
    # every combination of near map objects per probe, in probe order
    pr, mt = [], []
    for v in np.flatnonzero(tri_matched[ti]):
        a, b, c = (nb[i] for i in ordered[v])
        combo = np.array(np.meshgrid(a, b, c, indexing='ij')).reshape(3, -1).T
        pr.append(np.full(len(combo), v))
        mt.append(combo)
    hit_probe = hit_row = np.zeros(0, np.int64)
    hit_fit = np.zeros(0, bool)
    if pr:
        pr, mt = np.concatenate(pr), np.concatenate(mt)
        rows = M.find(mt)
        ok = rows >= 0
        pr, mt, rows = pr[ok], mt[ok], rows[ok]
        dh = np.linalg.norm(M.hashes[rows] - h[pr], axis=1)
        ok = dh <= cfg.hash_radius
        hit_probe, mt, hit_row = pr[ok], mt[ok], rows[ok]
        res = np.linalg.norm(xm[ordered[hit_probe]] - M.x[mt], axis=2)
        hit_fit = np.sqrt((res ** 2).mean(1)) <= cfg.fit_radius
    tri_hit = np.zeros(len(pool), bool)
    tri_hit[ti[hit_probe]] = True
    tri_hit_fit = np.zeros(len(pool), bool)
    tri_hit_fit[ti[hit_probe[hit_fit]]] = True
    row.update(tri_matched=int(tri_matched.sum()), tri_exists=int(exists.sum()), tri_hit=int(tri_hit.sum()),
               tri_hit_fit=int(tri_hit_fit.sum()), n_hit=len(hit_row), n_hit_fit=int(hit_fit.sum()))
    for k in (3, 5, 10):
        row[f'n_hit_fit_obs{k}'] = int((hit_fit & (M.min_obs_t[hit_row] >= k)).sum())
    reached = np.ones(len(hit_row), bool)
    if count:
        n = M.htree.query_ball_point(h, cfg.hash_radius, return_length=True, workers=4).astype(np.int64)
        start = np.cumsum(n) - n
        row.update(cand_uncapped=int(n.sum()), cand=int(min(n.sum(), cap)),
                   probes_reached=int((start < cap).sum()))
        reached = start[hit_probe] < cap
        row['n_hit_fit_reached'] = int((hit_fit & reached).sum())
        row['tri_hit_fit_reached'] = int(len(np.unique(ti[hit_probe[hit_fit & reached]])))
    return row, objects, (hit_row[hit_fit], hit_probe[hit_fit], reached[hit_fit])


def load_queries(split: str, runs: list[str], sets: list[str], every: int, method: str) -> pd.DataFrame:
    d = pd.concat([load_results(work_root() / 'runs' / r).assign(run=r) for r in runs], ignore_index=True)
    d = d[(d['method'] == method) & d['set'].isin(sets)].drop_duplicates('uid')
    d = d.sort_values(['set', 'sequence', 'lidar_stamp'])
    if every > 1:                                       # fixed subsample: every k-th query per set, route order
        d = pd.concat([g.iloc[::every] for _, g in d.groupby('set', sort=False)])
    d = d.reset_index(drop=True)
    te, re = d['te'].astype(float), d['re'].astype(float)
    d['answered'] = d['est'].notna()
    d['found'] = d['answered'] & (te <= 2) & (re <= 5)
    d['wrong'] = d['answered'] & ~d['found']
    q = splits_mod.load_queries(split)[['sequence', 'lidar_stamp', 'near_map_m']]
    d = d.merge(q, on=['sequence', 'lidar_stamp'], how='left', validate='one_to_one')
    if split == 'freeway':
        kf = splits_mod.load_map('freeway')
        tree, s = cKDTree(kf[['x', 'y']].to_numpy()), kf['s'].to_numpy()
        xy = np.stack([np.asarray(g, float).reshape(4, 4)[:2, 3] for g in d['gt']])
        d['route_km'] = s[tree.query(xy)[1]] / 1000
    return d


def summary(Q: pd.DataFrame, O: pd.DataFrame, split: str) -> str:
    lines = []
    Q = Q.assign(is_found=Q['found'])

    def table(title, t):
        lines.append(f'== {title}')
        lines.append(t.to_string())
        lines.append('')

    def agg(g):
        r = dict(n=len(g), found=int(g['is_found'].sum()),
                 share_08_med=g['share_08'].median(), control_08_med=g['control_08'].median(),
                 d_matched_med=g['d_med_matched'].median(),
                 triples_med=g['n_triples'].median(),
                 tri_matched_pct=100 * g['tri_matched'].sum() / max(g['n_triples'].sum(), 1),
                 tri_exists_pct=100 * g['tri_exists'].sum() / max(g['n_triples'].sum(), 1),
                 tri_hit_pct=100 * g['tri_hit_fit'].sum() / max(g['n_triples'].sum(), 1),
                 hits_med=g['n_hit_fit'].median(), no_hit_pct=100 * (g['n_hit_fit'] == 0).mean())
        if 'n_hit_fit_reached' in g:
            r.update(hits_reached_med=g['n_hit_fit_reached'].median(),
                     reached_pct=100 * g['n_hit_fit_reached'].sum() / max(g['n_hit_fit'].sum(), 1),
                     cand_med=g['cand'].median(), cand_uncapped_med=g['cand_uncapped'].median())
        for k in (3, 5, 10):
            r[f'kept_obs{k}_pct'] = 100 * g[f'n_hit_fit_obs{k}'].sum() / max(g['n_hit_fit'].sum(), 1)
        return pd.Series(r)

    fmt = {'display.width': 250, 'display.max_columns': 40, 'display.float_format': '{:.2f}'.format}
    with pd.option_context(*[v for kv in fmt.items() for v in kv]):
        table('per set', Q.groupby('set').apply(agg, include_groups=False))
        table('per set and found', Q.groupby(['set', 'found']).apply(agg, include_groups=False))
        if split == 'freeway':
            fc = Q[Q['set'] == 'FC'].copy()
            fc['band'] = pd.cut(fc['near_map_m'], [15, 20, 25, 30, 35, 40, 45, 50])
            table('FC per distance band', fc.groupby('band', observed=True).apply(agg, include_groups=False))
            table('FC per distance band and found',
                  fc.groupby(['band', 'found'], observed=True).apply(agg, include_groups=False))
        # map side: which classes carry the matches
        rows = []
        for s, g in Q.groupby('set'):
            for _, _, name in CLASSES:
                rows.append(dict(set=s, cls=name, map_near=int(g[f'm_{name}'].sum()),
                                 map_matched=int(g[f'mhit_{name}'].sum()),
                                 p_matched=g[f'mhit_{name}'].sum() / max(g[f'm_{name}'].sum(), 1),
                                 share_of_matches=g[f'q_{name}'].sum() / max(g['n_matched'].sum(), 1),
                                 share_of_map_near=g[f'm_{name}'].sum() / max(sum(g[f'm_{c}'].sum()
                                                                                  for _, _, c in CLASSES), 1)))
        table(f'map objects within {NEAR_M:.0f} m of the true position, per class (keyframes that saw it): '
              'share matched by a query object within 0.8 m', pd.DataFrame(rows).set_index(['set', 'cls']))
        # centroid distance of the query objects to the nearest map object
        O = O.copy()
        O['range'] = pd.cut(O['range_m'], RANGE_EDGES, right=False)
        rows = []
        for keys, g in [((s,), g) for s, g in O.groupby('set')] + \
                [((s, str(r)), g) for (s, r), g in O.groupby(['set', 'range'], observed=True)]:
            dd = g['d'].to_numpy()
            r = dict(key=' '.join(keys), objects=len(dd))
            for e in D_EDGES:
                r[f'<= {e}'] = 100 * (dd <= e).mean()
            m = dd[dd <= RADIUS]
            r['median of <= 0.8'] = np.median(m) if len(m) else np.nan
            r['p90 of <= 0.8'] = np.quantile(m, 0.9) if len(m) else np.nan
            rows.append(r)
        table('query objects: % with the nearest map object within d (m), per set and range (m)',
              pd.DataFrame(rows).set_index('key'))
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True, choices=['outbound', 'freeway'])
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--sets', nargs='+', required=True)
    ap.add_argument('--method', default='ours_engine_tri')
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--map', default=None, help='map folder (default: the frozen map of the split)')
    ap.add_argument('--cache', default=None, help='engine cache with the map triples (default: the frozen one)')
    ap.add_argument('--count', action='store_true', help='candidates per probe and the cap')
    ap.add_argument('--map-of-run', action='store_true',
                    help="map folder and engine cache of --method in the manifest of the first run")
    ap.add_argument('--tag', required=True)
    ap.add_argument('--summary-only', action='store_true', help='tables from the stored outputs of this tag')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.summary_only:
        Qo = pd.read_csv(OUT / f'{a.tag}_queries.csv')
        O = pd.read_parquet(OUT / f'{a.tag}_objects.parquet')
        head = (OUT / f'{a.tag}_summary.txt').read_text().split('\n')[0] if (OUT / f'{a.tag}_summary.txt').exists() else ''
        text = head + '\n\n' + summary(Qo, O, a.split)
        (OUT / f'{a.tag}_summary.txt').write_text(text)
        print(text)
        return
    wr = work_root()
    mapdir = Path(a.map) if a.map else wr / 'maps' / a.split / FROZEN_MAP
    cache = Path(a.cache) if a.cache else wr / 'demos' / 'boreas' / 'engine' / FROZEN_CACHE[a.split]
    if a.map_of_run:                                    # the map and engine cache that the run's method used
        from ellipse_recog.methods.ours_engine import engine_cache_path
        man = json.loads((wr / 'runs' / a.runs[0] / 'manifest.json').read_text())
        p = man['methods'][a.method]
        mapdir = Path(man['maps'][a.method]['map_dir'])
        cache = engine_cache_path(mapdir, config_from_dict(p.get('engine')), p.get('map_select'))
    cfg, mparams = frozen_engine_cfg()
    cap = int({**EXTRA, **cfg.extra}['max_candidates'])
    t0 = time.time()
    M = MapData(mapdir / 'landmarks.npz', cache, count=a.count)
    print(f'map {mapdir.name}: {len(M.x)} objects, {len(M.tuples)} triples ({time.time() - t0:.0f} s)', flush=True)
    extract = CachedExtractor(make_extractor(mparams['landmarks'], **mparams['landmark_params']))
    Q = load_queries(a.split, a.runs, a.sets, a.every, a.method)
    print(f'{len(Q)} queries: {Q.groupby("set").size().to_dict()}', flush=True)
    rows, objs, hits = [], [], []
    for i, r in enumerate(Q.itertuples()):
        x = query_objects(extract, r.uid)
        row, ob, (hr, hp, hreach) = one_query(M, x, np.asarray(r.gt, float).reshape(4, 4), cfg, cap, a.count)
        rows.append(row)
        objs.append(ob.assign(q=i))
        hits.append((np.full(len(hr), i), hr, hp, hreach))
        if i % 200 == 0:
            print(f'  {i}/{len(Q)} ({time.time() - t0:.0f} s)', flush=True)
    keep = ['uid', 'run', 'set', 'sequence', 'lidar_stamp', 'status', 'answered', 'found', 'wrong', 'te', 're',
            'near_map_m'] + (['route_km'] if 'route_km' in Q else [])
    Qo = pd.concat([Q[keep], pd.DataFrame(rows)], axis=1)
    O = pd.concat(objs, ignore_index=True)
    O = O.join(Qo[['set', 'found']], on='q')
    Qo.to_csv(OUT / f'{a.tag}_queries.csv', index=False)
    O.to_parquet(OUT / f'{a.tag}_objects.parquet', index=False)
    hq, hr, hp, hreach = (np.concatenate(v) for v in zip(*hits))
    np.savez_compressed(OUT / f'{a.tag}_hits.npz', query=hq, map_row=hr, probe=hp, reached=hreach,
                        uids=Qo['uid'].to_numpy().astype(str), n_map_tuples=len(M.tuples),
                        info=json.dumps(dict(map=str(mapdir), cache=str(cache), runs=a.runs, sets=a.sets,
                                             every=a.every, count=a.count)))
    text = (f'map {mapdir} ({len(M.x)} objects), triples {cache.name} ({len(M.tuples)}); runs {a.runs}; '
            f'every {a.every}. query objects of the cached front-end; true pose = ground truth (evaluation only)\n\n'
            + summary(Qo, O, a.split))
    (OUT / f'{a.tag}_summary.txt').write_text(text)
    print(text)
    print(f'done in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
