"""Candidate coverage study (docs/spires_candidates.md, 2026-12-03): how often is the true place among the first K
hypotheses of the vote, for hand-held 1 s submaps against the TLS map of virtual scans (Oxford Spires, tuning set).

ORACLE diagnosis: the true pose is read only here (evaluation of the hypothesis list), and by the map builder of
the mobile maps (not used here). A method gets the query landmarks (levelled with the IMU) and nothing else.
The engine and the methods are those of tls_e2e.py (configs/spires/e2e.toml); the only change is the length of the
hypothesis list (existing option: ``engine.groups`` of the triples, ``vote.groups`` of the quads; default 8,
at most 64 by the kernels) and, for the tolerance rows, existing engine values given as a patch.

Landmark specs: a detector name of the bench caches (``objects``, ``ell``, ``topview@r03``, ``edges:curv``, ...) or
a union ``a+b+...``: one landmark set, each part with its own tag (``Landmarks.tag``), merged per part by the map
builder (as tls_e2e COMBOS); the matching treats all parts alike (tag weight 1).
Map variants: ``v5sub`` (stored, 5 m grid), ``v3sub`` (stored, 3 m grid), ``v2.5sub`` (built here: ``vmap``).
New outputs: WORK_ROOT/demos/spires_tls/cand/ (landmark caches of new detector variants, virtual-scan maps of new
grids, engine map folders, result files, tables).

  extract --dets objects@lo [--workers 4]                 query landmarks (tuning queries, submaps) of new variants
  vmap    --dets objects --spacing 2.5 [--height 1.6]     TLS map from virtual 1 s submaps on a new grid
  run     --spec objects --variant v5sub --method tri|quad [--groups 50] [--patch JSON] [--tag T]
  table                                                    coverage tables (cand/tables.md)
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tls_bench as B  # noqa: E402
import tls_e2e as E  # noqa: E402

CAND = B.OUT / 'cand'
METHOD = {'tri': 'ours_gpu_tri_comb', 'quad': 'v3_quat_nb_q'}
KS = (1, 5, 20, 50)
DIST_BINS = ((0.0, 2.0, '0-2 m'), (2.0, 5.0, '2-5 m'), (5.0, np.inf, '> 5 m'))

# new detector variants (tuning only), both sides (queries and virtual scans)
NEW_VARIANTS = {
    'objects@lo': dict(min_points=3, min_extent_z=0.15, min_height=0.2),     # smaller and fewer-point clusters
    'objects@fp8': dict(max_footprint=8.0),                                   # larger footprints (indoor furniture)
}
B.VARIANTS.update(NEW_VARIANTS)
_lm_path_orig = B._lm_path


def _lm_path(det, cloud, uid):
    """Caches of the new variants under cand/lm (the stored caches stay where they are)."""
    if det in NEW_VARIANTS:
        return CAND / 'lm' / det / cloud / f'{uid}.npz'
    return _lm_path_orig(det, cloud, uid)


B._lm_path = _lm_path


def parts(spec: str):
    """(detector, tag) of a spec; a query-side cap ``#N`` of a part (strongest N by |score|) is not part of the name."""
    ps = [p.split('#')[0] for p in spec.split('+')]
    return tuple((p, None if len(ps) == 1 else i) for i, p in enumerate(ps))


def map_spec(spec: str) -> str:
    return '+'.join(p.split('#')[0] for p in spec.split('+'))


def caps(spec: str) -> list:
    return [int(p.split('#')[1]) if '#' in p else None for p in spec.split('+')]


def lm_raw(spec: str, cloud: str, uid: str):
    """Query landmarks of a spec in the scan frame (not levelled): xyz, |score|, size, tag."""
    xs, ss, zs, tg = [], [], [], []
    for (part, tag), cap in zip(parts(spec), caps(spec)):
        z = B.load_lm(part, cloud, uid)
        x, s_, sz = np.asarray(z['xyz'], np.float64).reshape(-1, 3), np.abs(z['score']), z['size']
        if cap is not None and len(x) > cap:
            k = np.argsort(-s_, kind='stable')[:cap]
            x, s_, sz = x[k], s_[k], sz[k]
        xs.append(x)
        ss.append(s_)
        zs.append(sz)
        tg.append(np.full(len(x), 0 if tag is None else tag, np.int8))
    return np.concatenate(xs), np.concatenate(ss), np.concatenate(zs), np.concatenate(tg)


def to_landmarks(spec, x, s_, sz, tg):
    from ellipse_recog.landmarks.base import Landmarks
    return Landmarks(x.astype(np.float32), s_.astype(np.float32), sz.astype(np.float32), {}, spec, 0.0,
                     tg if '+' in spec else None)


def register(spec: str) -> None:
    if '+' in spec:
        E.COMBOS[spec] = parts(spec)


def tls_map(det: str, site: str, variant: str) -> dict:
    src, kinds = B.source(det)
    f = B.OUT / 'tlsmap' / variant / src / f'{site}.npz'
    if not f.exists():
        f = CAND / 'tlsmap' / variant / src / f'{site}.npz'
    z = dict(np.load(f))
    if kinds is not None:
        sel = np.isin(z['kind'], kinds)
        z = {k: (v[sel] if k not in ('t', 'n_points') else v) for k, v in z.items()}
    return z


def grid_file(site: str, variant: str) -> Path:
    sp = variant[1:].replace('sub', '').replace('scan', '')
    f = B.OUT / 'vscan' / f'{site}_grid{sp}.npy'
    return f if f.exists() else CAND / 'vscan' / f'{site}_grid{sp}.npy'


def map_dir(spec: str, site: str, variant: str) -> Path:
    spec = map_spec(spec)
    for cloud in ('sub', 'scan'):
        if '+' not in spec and variant == f'v5{cloud}' and \
                (E.MAPS / E.map_name(spec, 'B', site, cloud) / 'landmarks.npz').exists():
            return E.MAPS / E.map_name(spec, 'B', site, cloud)    # the stored map of tls_e2e (same builder)
    return CAND / 'maps' / f'{site}-{spec}-{variant}'


def build_map(spec: str, site: str, variant: str) -> Path:
    wd = map_dir(spec, site, variant)
    if (wd / 'landmarks.npz').exists():
        return wd
    t0 = time.perf_counter()
    base, _, opt = variant.partition('@')            # '@o1': map builder with min_obs 1 (default 2)
    eyes = np.load(grid_file(site, base))
    poses = np.tile(np.eye(4), (len(eyes), 1, 1))
    poses[:, :3, 3] = eyes
    obs = []
    for part, tag in parts(spec):
        z = tls_map(part, site, base)
        obs.append(((z['xyz'], np.abs(z['score']), z['size'], z['view']), tag))
    keep = E.MIN_OBS
    E.MIN_OBS = 1 if opt == 'o1' else keep
    try:
        lm = E._landmark_map(E._merged(obs, len(eyes)), poses, map_spec(spec))
    finally:
        E.MIN_OBS = keep
    info = {}
    if opt.startswith('nb'):
        lm, info = neighbour_views(lm, eyes, float(opt[2:]))
    wd.mkdir(parents=True, exist_ok=True)
    lm.save(wd / 'landmarks.npz')
    (wd / '.built').write_text(json.dumps(dict(spec=spec, site=site, variant=variant, landmarks=len(lm),
                                               views=len(eyes), merge_s=time.perf_counter() - t0, **info), indent=1))
    return wd


NB_DZ = 1.5         # same floor: height difference of two viewpoints below this


def neighbour_views(lm, eyes: np.ndarray, r: float):
    """Map-builder option (part 3; variant ``@nb<r>``, off by default): the view of a viewpoint = its landmarks plus
    the landmarks of the viewpoints within ``r`` m (horizontal) on the same floor (height difference below NB_DZ).
    Implemented on the observation records: every observation (view n, landmark) is also recorded for each neighbour
    view of n; a landmark is the merged landmark of the map builder, so duplicates are merged already. The engine forms
    its triples inside the views with its own rule; nothing else changes."""
    from scipy.spatial import cKDTree
    nb = cKDTree(eyes[:, :2]).query_ball_point(eyes[:, :2], r + 1e-6)
    nb = [[j for j in n if j != i and abs(eyes[j, 2] - eyes[i, 2]) < NB_DZ] for i, n in enumerate(nb)]
    ok = lm.obs_owner >= 0
    kf, own = lm.obs_kf[ok].astype(np.int64), lm.obs_owner[ok].astype(np.int64)
    ek, eo = [kf], [own]
    for k in range(len(eyes)):
        if not nb[k]:
            continue
        sel = own[kf == k]
        for j in nb[k]:
            ek.append(np.full(len(sel), j, np.int64))
            eo.append(sel)
    pairs = np.unique(np.c_[np.concatenate(ek), np.concatenate(eo)], axis=0)
    lm.obs_kf, lm.obs_owner = pairs[:, 0].astype(np.int32), pairs[:, 1].astype(np.int32)
    per_view = np.bincount(pairs[:, 0], minlength=len(eyes))
    before = np.bincount(np.unique(np.c_[kf, own], axis=0)[:, 0], minlength=len(eyes))
    return lm, dict(nb_radius=r, nb_median=float(np.median([len(n) for n in nb])),
                    landmarks_per_view_before=float(np.median(before)), landmarks_per_view_after=float(np.median(per_view)))


# ---- extraction and maps of new variants -------------------------------------------------------------------------
def cmd_extract(a):
    a.split = 'tune'                     # queries ('query') or the views of the rolling window ('view'), tuning only
    B.cmd_extract(a)


def cmd_vmap(a):
    """As tls_bench.cmd_vmap (virtual 1 s submaps, detectors with the hand-held values), outputs under cand/.
    ``--height``: viewpoint height above the floor (default 1.6 m as the stored maps)."""
    import multiprocessing as mp
    from ellipse_recog.spires_tls import viewpoints, virtual_submap
    hs = '' if a.height == B.VIEW_HEIGHT else f'h{a.height:g}'
    variant = f'v{a.spacing:g}{hs}sub'
    for site in a.sites.split(','):
        todo = [d for d in a.dets.split(',') if not (CAND / 'tlsmap' / variant / d / f'{site}.npz').exists()
                and not (B.OUT / 'tlsmap' / variant / d / f'{site}.npz').exists()]
        if not todo:
            continue
        f = CAND / 'vscan' / f'{site}_grid{a.spacing:g}{hs}.npy'
        if not hs and (B.OUT / 'vscan' / f'{site}_grid{a.spacing:g}.npy').exists():
            f = B.OUT / 'vscan' / f'{site}_grid{a.spacing:g}.npy'          # the stored grid (5 m, 3 m)
        t0 = time.time()
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            np.save(f, viewpoints(B.tls_cloud(site), step=a.spacing, height=a.height))
        t_grid = time.time() - t0
        eyes = np.load(f)
        p = B.tls_cloud(site, B.TLS_VOXEL)
        pool = mp.get_context('fork').Pool(a.workers) if a.workers else None    # 0: detectors in this process (GPU)
        import torch
        P = torch.as_tensor(p.astype(np.float32), device='cuda')
        res = {d: [] for d in todo}
        t_vs = 0.0
        bs = 4 * max(a.workers, 1)
        for b0 in range(0, len(eyes), bs):
            t1 = time.time()
            clouds = [(i, virtual_submap(P, eyes[i], max_range=B.VS_RANGE)) for i in range(b0, min(b0 + bs, len(eyes)))]
            t_vs += time.time() - t1
            for i, out in (pool.map if pool else map)(B._vmap_cpu_job, [(todo, q, i) for i, q in clouds]):
                for d, o in out.items():
                    res[d].append((i, o))
        if pool:
            pool.close()
        del P
        torch.cuda.empty_cache()
        for d, lst in res.items():
            out = dict(xyz=np.concatenate([o['xyz'] + eyes[i] for i, o in lst]),
                       size=np.concatenate([o['size'] for _, o in lst]), kind=np.concatenate([o['kind'] for _, o in lst]),
                       score=np.concatenate([o['score'] for _, o in lst]),
                       view=np.concatenate([np.full(len(o['xyz']), i) for i, o in lst]),
                       t=np.array([o['t'] for _, o in lst]))
            if 'cov' in lst[0][1]:
                out['cov'] = np.concatenate([o['cov'] for _, o in lst])
            g = CAND / 'tlsmap' / variant / d / f'{site}.npz'
            g.parent.mkdir(parents=True, exist_ok=True)
            np.savez(g, **out)
        wall = time.time() - t0
        print(f'{site} {variant} {todo}: {len(eyes)} viewpoints; grid {t_grid:.0f} s, virtual submaps {t_vs:.0f} s, '
              f'all {wall:.0f} s ({a.workers} workers)', flush=True)
        with open(CAND / 'vmap_cost.jsonl', 'a') as fh:
            fh.write(json.dumps(dict(site=site, variant=variant, dets=todo, viewpoints=len(eyes), grid_s=t_grid,
                                     vscan_s=t_vs, wall_s=wall, workers=a.workers)) + '\n')


# ---- run ----------------------------------------------------------------------------------------------------------
def viewpoint_distance(Q: pd.DataFrame, T: dict) -> np.ndarray:
    """3D distance of every query to the nearest viewpoint of the stored 5 m grid (evaluation side)."""
    from scipy.spatial import cKDTree
    out = np.zeros(len(Q))
    for site, g in Q.groupby('site'):
        eyes = np.load(B.OUT / 'vscan' / f'{site}_grid5.npy')
        pos = np.stack([T[u][:3, 3] for u in g['uid']])
        out[g.index.to_numpy()] = cKDTree(eyes).query(pos)[0]
    return out


def true_rank(debug: dict, Tg: np.ndarray, R: np.ndarray) -> tuple[int | None, int]:
    """ORACLE: 1-based rank (decision order) of the first group within 2 m (horizontal) and 5 deg (heading) of the
    truth; None if none. Heading of the query frame as the method sees it (levelled with ``R``)."""
    t = debug.get('group_t')
    if t is None or not len(t):
        return None, 0
    t = np.asarray(t, np.float64)
    d = np.linalg.norm(t[:, :2] - Tg[:2, 3], axis=1)
    Rq = Tg[:3, :3] @ R.T
    yaw_true = np.arctan2(Rq[1, 0], Rq[0, 0])
    dy = np.abs((np.asarray(debug['group_yaw'], np.float64) - yaw_true + np.pi) % (2 * np.pi) - np.pi)
    ok = np.flatnonzero((d <= E.FOUND_M) & (np.degrees(dy) <= E.FOUND_DEG))
    pos = np.flatnonzero(d <= E.FOUND_M)                # position only (heading free): rank_pos
    true_rank.pos = int(pos[0]) + 1 if len(pos) else None
    true_rank.near10 = int(np.flatnonzero(d <= 10.0)[0]) + 1 if (d <= 10.0).any() else None
    return (int(ok[0]) + 1 if len(ok) else None), len(t)


def set_query_take(m, take: int) -> None:
    """Part 4: the query triples with another neighbour count than the map's (``engine.take`` sets both; the map
    triples are built by core.tuples with any take). take <= 8: the GPU pool kernel with that take; take > 8 (the
    kernel holds at most 8 neighbours): the same rule on the processor (``core.tuples.query_pool``: each landmark with
    every 2 of its ``take`` nearest, span and neighbourhood limits, largest span first, at most ``query_cap``), handed
    to the unchanged GPU pipeline. The query triples' count before the cap is returned as the kernel does."""
    import dataclasses
    import torch
    from ellipse_recog.core.tuples import _take, descriptor, spatial_config
    from ellipse_recog.methods.ours import wide_pool
    from ellipse_recog.gpu import kernels_tri as KT
    orig = getattr(KT.pool, '_orig', KT.pool)

    def pool(x, cfg, cap, take_cfg, tag=None, weight=1.0):
        t = int(take)
        if 0 < t <= 8:
            return orig(x, cfg, cap, t, tag, weight)
        cfg2 = dataclasses.replace(cfg, take=abs(t))         # negative: the processor rule (check of take 8)
        xn = x.detach().cpu().numpy()
        p = wide_pool(xn, descriptor(cfg2), spatial_config(cfg2), _take(cfg2)) if len(xn) >= 3 else np.zeros((0, 3), int)
        n_all = len(p)
        if n_all:                                           # the order and cap of core.tuples.query_pool
            s = np.linalg.norm(xn[p][:, [0, 0, 1]] - xn[p][:, [1, 2, 2]], axis=-1).max(1)
            p = p[np.argsort(-s, kind='stable')][:cap]
        out = torch.zeros((cap, 3), dtype=torch.int32, device=x.device)
        if len(p):
            out[:len(p)] = torch.as_tensor(np.asarray(p, np.int32), device=x.device)
        return out, torch.tensor([n_all], dtype=torch.int32, device=x.device)
    pool._orig = orig
    KT.pool = pool


def cmd_run(a):
    import torch
    from ellipse_recog.api import Estimate, make_method
    from ellipse_recog.geometry import pose_errors
    from spires_e2e import _frame, _map_tuples, _stats
    register(a.spec)
    name = METHOD[a.method]
    cfg = tomllib.loads(E.CONFIG.read_text())['methods'][name]
    patch = {'engine': {'groups': a.groups}} if a.method == 'tri' else {'vote': {'groups': a.groups}}
    if a.groups == 8:
        patch = {}                                  # the reference configuration as it is
    if a.patch:
        patch = E._deep_merge(patch, json.loads(a.patch))
    Q = E.queries('tune')
    if a.limit:
        Q = Q.groupby('site').head(a.limit).reset_index(drop=True)
    T = B.truth()
    vd = viewpoint_distance(Q, T)
    cloud = 'scan' if 'scan' in a.variant else 'sub'
    win = f'_grow{a.grow.replace(",", "-")}' if a.grow else ''
    out = CAND / 'runs' / f'{a.spec}_{a.variant}_{a.method}_g{a.groups}{win}{a.tag}{"_smoke" if a.limit else ""}.jsonl'
    if out.exists() and not a.force:
        print(f'{out.name}: exists', flush=True)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    hz, odo = {}, {}
    if a.grow:                  # growing horizon of round 7 (views every d m of odometry path, at most L m)
        L, d = (float(v) for v in a.grow.split(','))
        hz = E._horizon_grow(Q, B.views_items('tune'), L, d)
        odo = {sname: B.odometry(sname) for sname in Q['sequence'].unique()}
    raw = {}

    def lm_scan(uid):
        if uid not in raw:
            raw[uid] = lm_raw(a.spec, cloud, uid)
        return raw[uid]

    def query(r):
        """Levelled query landmarks (window: the views moved by the walk odometry into the query frame) and views."""
        R = B.level_rotation(np.load(B.OUT / 'chain' / f'{r.uid}.npz')['up'])
        pts = [lm_scan(r.uid)]
        if a.grow:
            Tq = odo[r.sequence]['T'][int(r.scan)]
            for vu, vs in hz[r.uid][1]:
                Tqv = np.linalg.inv(Tq) @ odo[r.sequence]['T'][vs]
                x, s_, sz, tg = lm_scan(vu)
                pts.append((x @ Tqv[:3, :3].T + Tqv[:3, 3], s_, sz, tg))
        cat = [np.concatenate([p_[i] for p_ in pts]) for i in range(4)]
        cat[0] = cat[0] @ R.T
        ends = np.cumsum([len(p_[0]) for p_ in pts])
        views = [(int(e - len(p_[0])), int(e)) for p_, e in zip(pts, ends) if len(p_[0])] if a.grow else None
        return to_landmarks(a.spec, *cat), R, views
    rows, maps = [], {}
    for site, g in Q.groupby('site'):
        wd = build_map(a.spec, site, a.variant)
        p = E._deep_merge(cfg, patch)
        m = make_method(p.pop('method'), p)
        m.name = name
        t0 = time.perf_counter()
        if a.query_take:
            set_query_take(m, a.query_take)
        m.load_map(wd)
        maps[site] = dict(map=str(wd), load_s=time.perf_counter() - t0, map_landmarks=int(len(m.lmap.xyz)),
                          map_tuples=_map_tuples(m))
        provider = {}
        m.extract = lambda frame: provider[frame.uid]
        for r in g.itertuples():
            lm, R, views = query(r)
            provider[r.uid] = lm
            status = 'ok'
            m.query_views = views if views and len(views) > 1 else None
            try:
                est = m.localize(_frame(r.uid), None)
            except Exception as e:                                       # recorded per query
                est, status = Estimate.none(), f'error {type(e).__name__}: {e}'[-300:]
            m.query_views = None
            Te = None
            if est.T_map_lidar is not None:
                L = np.eye(4)
                L[:3, :3] = R
                Te = np.asarray(est.T_map_lidar) @ L
            Tg = T[r.uid]
            te, re = pose_errors(Te, Tg)
            true_rank.pos = true_rank.near10 = None
            rank, ng = true_rank(est.debug, Tg, R)
            st = _stats(est.debug.get('text', ''))
            rows.append(dict(uid=r.uid, sequence=r.sequence, site=site, env=r.env, vp_dist=float(vd[r.Index]),
                             status=status, n=len(lm), answered=Te is not None,
                             te=float(te) if np.isfinite(te) else None, re=float(re) if np.isfinite(re) else None,
                             rank=rank, rank_pos=true_rank.pos, rank_10m=true_rank.near10, groups=ng, tuples=st.get('tuples'), candidates=st.get('candidates'),
                             t_backend_s=float(est.timing.get('backend_s', np.nan)),
                             n_views=1 + len(hz[r.uid][1]) if a.grow else 1,
                             g_t=np.round(np.asarray(est.debug.get('group_t', np.zeros((0, 3))), float), 2).tolist(),
                             g_yaw=np.round(np.degrees(np.asarray(est.debug.get('group_yaw', []), float)), 1).tolist(),
                             g_count=np.asarray(est.debug.get('group_count', []), int).tolist(),
                             yaw_true=float(np.degrees(np.arctan2((Tg[:3, :3] @ R.T)[1, 0], (Tg[:3, :3] @ R.T)[0, 0]))),
                             truth=np.round(Tg[:3, 3], 2).tolist()))
        del m
        gc.collect()
        torch.cuda.empty_cache()
    with open(out, 'w') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    out.with_suffix('.maps.json').write_text(json.dumps(dict(maps=maps, patch=patch), indent=1))
    d = pd.DataFrame(rows)
    print(f'{out.stem}: ' + ' '.join(f'cov@{k} {(d["rank"].fillna(999) <= k).sum()}' for k in KS) +
          f'; found {found(d)}; n median {d["n"].median():.0f}; engine {1000 * d["t_backend_s"].median():.2f} ms; '
          f'errors {(d["status"] != "ok").sum()}', flush=True)


def found(d: pd.DataFrame) -> str:
    te, re = d['te'].astype(float), d['re'].astype(float)
    ans = d['answered']
    f = ans & (te <= 2) & (re <= 5)
    w = ans & (te > 15)
    return f'{int(f.sum())} / {int((ans & ~f & ~w).sum())} / {int(w.sum())}'


# ---- tables -------------------------------------------------------------------------------------------------------
def cov(d: pd.DataFrame, k: int) -> str:
    if not len(d):
        return '-'
    return f'{100 * (d["rank"].fillna(999) <= k).mean():.1f}'


def cmd_table(a):
    files = sorted((CAND / 'runs').glob('*.jsonl'))
    files = [f for f in files if not f.stem.endswith('_smoke')]
    lines = ['ORACLE diagnosis: coverage@K = % of the tuning queries (1 s submaps) with a hypothesis group within 2 m '
             '(horizontal) and 5 deg (heading) of the truth among the first K groups of the vote (decision order).', '']
    hdr = ('| run | K | all | indoor | outdoor | vp 0-2 m | vp 2-5 m | vp > 5 m | landmarks (median) | engine ms | '
           'list length (median) |')
    lines += [hdr, '|' + '---|' * 11]
    for f in files:
        d = pd.DataFrame([json.loads(x) for x in f.read_text().splitlines() if x.strip()])
        for k in KS:
            if k > d['groups'].max() and k > 8:
                continue
            row = [f.stem if k == KS[0] else '', str(k), cov(d, k), cov(d[d.env == 'indoor'], k),
                   cov(d[d.env == 'outdoor'], k)]
            row += [cov(d[(d.vp_dist >= lo) & (d.vp_dist < hi)], k) for lo, hi, _ in DIST_BINS]
            row += [f'{d["n"].median():.0f}', f'{1000 * d["t_backend_s"].median():.2f}', f'{d["groups"].median():.0f}'] \
                if k == KS[0] else ['', '', '']
            lines.append('| ' + ' | '.join(row) + ' |')
    # query counts per bin (the first file)
    if files:
        d = pd.DataFrame([json.loads(x) for x in files[0].read_text().splitlines() if x.strip()])
        lines += ['', 'Queries per bin: all %d, indoor %d, outdoor %d, ' % (len(d), (d.env == 'indoor').sum(),
                                                                        (d.env == 'outdoor').sum()) +
                  ', '.join(f'{lab} {((d.vp_dist >= lo) & (d.vp_dist < hi)).sum()}' for lo, hi, lab in DIST_BINS)]
    (CAND / 'tables.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def cmd_indoor(a):
    """ORACLE diagnosis of what limits the queries, per environment and detector: query landmarks, map landmarks
    near the true position, landmarks found again (a merged map landmark within 1 m at the true pose; count and
    share), and the same for the virtual views (map landmarks per view of the grid)."""
    from scipy.spatial import cKDTree
    Q = E.queries('tune')
    T = B.truth()
    vd = viewpoint_distance(Q, T)
    rows = []
    for spec in a.dets.split(','):
        for site, g in Q.groupby('site'):
            wd = build_map(spec, site, a.variant)
            z = np.load(wd / 'landmarks.npz')
            xm = z['xyz'] if 'xyz' in z else z[list(z.keys())[0]]
            tree, tree2 = cKDTree(xm), cKDTree(xm[:, :2])
            for r in g.itertuples():
                q = B.load_lm(spec, 'sub', r.uid) if '+' not in spec else None
                if q is None:
                    continue
                Tg = T[r.uid]
                x = np.asarray(q['xyz'], np.float64) @ Tg[:3, :3].T + Tg[:3, 3]
                hit = tree.query(x)[0] <= 1.0 if len(x) else np.zeros(0, bool)
                near = len(tree2.query_ball_point(Tg[:2, 3], 20.0))
                rows.append(dict(spec=spec, env=r.env, vp=float(vd[r.Index]), n=len(x), found=int(hit.sum()),
                                 share=float(hit.mean()) if len(x) else np.nan, map20=near))
    d = pd.DataFrame(rows)
    lines = ['ORACLE diagnosis (tuning, 1 s submaps, map ' + a.variant + '): median per query (p25, p75)', '',
             '| detector | env | queries | query landmarks | found again within 1 m (count) | found again share % '
             '(pooled) | queries with >= 4 found | map landmarks within 20 m |', '|' + '---|' * 8]

    def q3(s):
        return f'{s.median():.0f} ({s.quantile(.25):.0f}, {s.quantile(.75):.0f})'
    for (spec, env), g in d.groupby(['spec', 'env']):
        lines.append(f'| {spec} | {env} | {len(g)} | {q3(g.n)} | {q3(g.found)} | '
                     f'{100 * g.found.sum() / max(g.n.sum(), 1):.1f} | {100 * (g.found >= 4).mean():.1f} | {q3(g.map20)} |')
    lines += ['', 'Found again share % (pooled) by distance to the nearest viewpoint of the 5 m grid (queries):', '',
              '| detector | env | ' + ' | '.join(lab for _, _, lab in DIST_BINS) + ' |', '|' + '---|' * 5]
    for (spec, env), g in d.groupby(['spec', 'env']):
        cells = []
        for lo, hi, _ in DIST_BINS:
            s = g[(g.vp >= lo) & (g.vp < hi)]
            cells.append(f'{100 * s.found.sum() / max(s.n.sum(), 1):.1f} ({len(s)})' if len(s) else '-')
        lines.append(f'| {spec} | {env} | ' + ' | '.join(cells) + ' |')
    out = CAND / f'indoor_{a.variant}.md'
    out.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def cmd_cost(a):
    """Map size per run (landmarks and map triples or quads, sum of the three sites; engine files on disk) and the
    stored map build costs."""
    lines = ['| run | map landmarks (3 sites) | map tuples (3 sites) | map load s (3 sites) |', '|---|---|---|---|']
    for f in sorted((CAND / 'runs').glob('*.maps.json')):
        if '_smoke' in f.name:
            continue
        m = json.loads(f.read_text())['maps']
        lines.append(f"| {f.name[:-10]} | {sum(v['map_landmarks'] for v in m.values()):,} | "
                     f"{sum(v['map_tuples'] or 0 for v in m.values()):,} | {sum(v['load_s'] for v in m.values()):.1f} |")
    p = CAND / 'vmap_cost.jsonl'
    if p.exists():
        lines += ['', '| site | variant | detectors | viewpoints | virtual submaps s | all s (detectors: 3 processes) |',
                  '|---|---|---|---|---|---|']
        for x in p.read_text().splitlines():
            r = json.loads(x)
            lines.append(f"| {r['site']} | {r['variant']} | {', '.join(r['dets'])} | {r['viewpoints']} | "
                         f"{r['vscan_s']:.0f} | {r['wall_s']:.0f} |")
    (CAND / 'cost.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def cmd_timing(a):
    """Detector time per cloud (one thread; OpenCV also one thread), single scans and 1 s submaps of ``--limit``
    tuning queries spread over the set; the cloud is loaded and levelled outside the clock. 'both' = the two
    detectors one after the other on the same cloud. Load average before and after."""
    import os
    import cv2
    cv2.setNumThreads(1)
    Q = E.queries('tune')
    Q = Q.iloc[np.linspace(0, len(Q) - 1, a.limit or 40).astype(int)]
    dets = a.dets.split(',')
    load0 = os.getloadavg()
    rows = []
    for r in Q.to_dict('records'):
        for cloud in ('scan', 'sub'):
            p, R = B.load_cloud(r, cloud)
            for det in dets:
                B.run_detector(det, p, R)                     # warm-up (caches, allocations)
                t = []
                for _ in range(3):
                    t.append(B.run_detector(det, p, R)['t'])
                out = B.run_detector(det, p, R)
                rows.append(dict(uid=r['uid'], env=r['env'], cloud=cloud, det=det, n_points=len(p),
                                 t=float(np.median(t)), n=len(out['xyz'])))
    d = pd.DataFrame(rows)
    both = d.groupby(['uid', 'cloud']).agg(t=('t', 'sum'), n=('n', 'sum'), n_points=('n_points', 'first'))
    both = both.reset_index().assign(det='+'.join(dets))
    d = pd.concat([d, both])
    load1 = os.getloadavg()
    lines = [f'{len(Q)} tuning queries, one thread (OMP_NUM_THREADS={os.environ.get("OMP_NUM_THREADS")}, '
             f'cv2 threads 1), median of 3 runs per cloud after a warm-up; load average (1 min) '
             f'{load0[0]:.1f} before, {load1[0]:.1f} after, {os.cpu_count()} logical processors', '',
             '| detector | cloud | points (median) | ms median | ms p90 | landmarks (median) |', '|---|---|---|---|---|---|']
    for (det, cloud), g in d.groupby(['det', 'cloud']):
        lines.append(f'| {det} | {cloud} | {g.n_points.median():,.0f} | {1000 * g.t.median():.1f} | '
                     f'{1000 * g.t.quantile(.9):.1f} | {g.n.median():.0f} |')
    (CAND / 'timing.md').write_text('\n'.join(lines) + '\n')
    d.to_csv(CAND / 'timing.csv', index=False)
    print('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['extract', 'vmap', 'run', 'table', 'indoor', 'cost', 'timing'])
    ap.add_argument('--dets', default='objects')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--spacing', type=float, default=2.5)
    ap.add_argument('--height', type=float, default=B.VIEW_HEIGHT)
    ap.add_argument('--sites', default=','.join((B.CC, B.KC, B.OQ)))
    ap.add_argument('--spec', default='objects')
    ap.add_argument('--variant', default='v5sub')
    ap.add_argument('--method', default='tri', choices=list(METHOD))
    ap.add_argument('--groups', type=int, default=50)
    ap.add_argument('--patch', default='')
    ap.add_argument('--tag', default='')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--role', default='query', choices=['query', 'view'])
    ap.add_argument('--clouds', default='sub')
    ap.add_argument('--query-take', type=int, default=0, help='part 4: query neighbour count (0: engine.take)')
    ap.add_argument('--grow', default='', help='rolling-window vote: L_max,d (round 7: 60,10)')
    a = ap.parse_args()
    CAND.mkdir(parents=True, exist_ok=True)
    {'extract': cmd_extract, 'vmap': cmd_vmap, 'run': cmd_run, 'table': cmd_table, 'indoor': cmd_indoor, 'cost': cmd_cost, 'timing': cmd_timing}[a.cmd](a)


if __name__ == '__main__':
    main()
