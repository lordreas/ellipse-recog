"""Baselines on the Oxford Spires TLS task (docs/spires_baselines.md): one query cloud in, one place (ranked views)
and, where the method has one, one pose out. No ground truth is read here (the evaluator reads it).

  run.py --method M --split tune|val --cloud scan|sub [--control] [--limit N]

Map: the views of the 5 m grid of the query's site (virtual scans for single-scan queries, virtual 1 s submaps for
submap queries), site axes, pose T_site_view = [I | viewpoint]. Control: the map of another development site.
Query: the cached cloud, points within 1 m of the sensor removed (operator), levelled with the IMU gravity; the
answer is turned back into the scan frame. Output: RUNS/<split>/<method>_<cloud>_<own|control>.jsonl and the map
cost in RUNS/maps/<method>_<cloud>_<site>.json.

Methods (adapters below; every value is the published default unless stated in the report):
  sc        Scan Context (Kim and Kim, IROS 2018); re-implementation of the repository (methods/scan_context.py)
  std, btc  STD (ICRA 2023) and BTC (T-RO 2024): released cores of the repository (methods/native_triangle.py)
  bevplace  BEVPlace++ (T-RO 2025): official network and released KITTI weights (methods/bevplace.py)
  egonn     EgoNN (RA-L 2022): official code and released weights (MinkowskiEngine environment)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import common as C

N_CAND = 25                      # ranked views stored per query (recall@N up to 25)


def _nbytes(path: Path) -> int:
    return sum(f.stat().st_size for f in Path(path).rglob('*') if f.is_file())


# ---- Scan Context ---------------------------------------------------------------------------------------------------
class SC:
    """Paper values: 20 rings x 60 sectors, 80 m, ring key kd-tree, 10 candidates, column shift search."""
    name = 'sc'
    top_k = 10

    def build(self, views, workdir: Path):
        from ellipse_recog.methods.scan_context import scan_context
        sc = np.stack([scan_context(np.asarray(v, np.float64)) for v in views]).astype(np.float32)
        np.save(workdir / 'sc.npy', sc)

    def load(self, workdir: Path, poses):
        from scipy.spatial import cKDTree
        from ellipse_recog.methods.scan_context import ring_key
        self.sc = np.load(workdir / 'sc.npy').astype(np.float64)
        self.tree = cKDTree(np.stack([ring_key(s) for s in self.sc]))
        self.poses = poses

    def query(self, p):
        from ellipse_recog.geometry import rot_z
        from ellipse_recog.methods.scan_context import ring_key, sc_distance, scan_context
        t0 = time.perf_counter()
        q = scan_context(p)
        t1 = time.perf_counter()
        _, cand = self.tree.query(ring_key(q), k=min(self.top_k, len(self.sc)))
        cand = np.atleast_1d(cand)
        t2 = time.perf_counter()
        res = sorted((sc_distance(q, self.sc[c]) + (int(c),)) for c in cand)      # (distance, shift, view)
        t3 = time.perf_counter()
        d, s, c = res[0]
        T = self.poses[c].copy()
        T[:3, :3] = T[:3, :3] @ rot_z(s * 2 * np.pi / self.sc.shape[2])
        return dict(cand=[r[2] for r in res], cand_score=[1.0 - r[0] for r in res], T=T, score=1.0 - d,
                    t_desc=t1 - t0, t_retr=t2 - t1, t_pose=t3 - t2)


# ---- STD / BTC --------------------------------------------------------------------------------------------------------
# The other published configurations of the two releases (STD config/config_livox.yaml, BTC config/config_indoor.yaml,
# read on 2026-12-02); the default is the upstream outdoor / KITTI configuration of methods/native_triangle.py.
ALT_CONFIG = {
    'std': dict(maximum_corner_num=500, plane_detection_thre=0.01, plane_merge_normal_thre=0.1, voxel_size=1.0,
                voxel_init_num=10, proj_image_resolution=0.25, proj_dis_min=0, proj_dis_max=5, corner_thre=10,
                descriptor_near_num=15, descriptor_min_len=2, descriptor_max_len=30, non_max_suppression_radius=2,
                std_side_resolution=0.2, candidate_num=50, vertex_diff_threshold=0.8, rough_dis_threshold=0.015,
                normal_threshold=0.2, dis_threshold=0.5),
    'btc': dict(useful_corner_num=500, plane_detection_thre=0.01, plane_merge_normal_thre=0.1,
                plane_merge_dis_thre=0.3, voxel_size=0.5, voxel_init_num=10, proj_plane_num=2,
                proj_image_resolution=0.2, proj_image_high_inc=0.1, proj_dis_min=-1.0, proj_dis_max=4.0,
                summary_min_thre=6, line_filter_enable=0, descriptor_near_num=15, descriptor_min_len=1,
                descriptor_max_len=30, max_constrait_dis=1, triangle_resolution=0.2, candidate_num=50,
                similarity_threshold=0.7, rough_dis_threshold=0.01, normal_threshold=0.2, dis_threshold=0.5),
}


class Native:
    """Released cores; upstream configuration; every view is a candidate; the best candidate and its plane
    verification score are always returned (the evaluator applies the threshold); plane ICP off. ``alt``: the other
    published configuration (ALT_CONFIG)."""

    def __init__(self, kind: str, alt: bool = False, tag: str | None = None):
        self.kind = kind
        self.name = kind + ('_alt' if alt else '') + (f'@{tag}' if tag else '')
        self.config = ALT_CONFIG[kind] if alt else None
        self.ds = 0.25
        if tag:                                                      # round 2: configuration of the search
            cfg = dict(native_grid(kind)[tag])
            self.ds = cfg.pop('ds_size')
            self.config = cfg
        from ellipse_recog.methods import native_triangle as nt
        nt.NATIVE = C.MAIN / 'external'                              # built runner of the main checkout
        # input: voxel centroids at the upstream ds_size; no ego-vehicle crop (queries are cropped at 1 m for all)
        nt.prepare_cloud = lambda pts, inten, ds: _voxel4(pts, ds)
        self.nt = nt

    def _method(self):
        from ellipse_recog.api import make_method
        return make_method(self.kind, {'ds_size': self.ds, **({} if self.config is None else {'config': self.config})})

    def build(self, views, workdir: Path):
        from ellipse_recog.api import Frame, MapFrame
        m = self._method()
        frames = (MapFrame(_frame(f'v{i}', v), np.eye(4)) for i, v in enumerate(views))
        m.build_map(frames, workdir)

    def load(self, workdir: Path, poses):
        np.save(workdir / 'poses.npy', poses)                        # the runner returns the view index
        self.m = self._method()
        self.m.load_map(workdir)
        self.poses = poses
        (workdir / 'native_info.json').write_text(json.dumps(self.m.map_info))   # descriptors, native build time

    def query(self, p):
        t0 = time.perf_counter()
        est = self.m.localize(_frame('q', p))
        t1 = time.perf_counter()
        txt = est.debug.get('text', '')
        cand = [int(txt.split()[1])] if txt.startswith('keyframe') else []
        return dict(cand=cand, cand_score=[float(est.score)] if cand else [],
                    T=est.T_map_lidar, score=float(est.score) if np.isfinite(est.score) else None,
                    t_desc=None, t_retr=None, t_pose=None, t_native=est.timing.get('native_s'), t_total_call=t1 - t0)

    def close(self):
        self.m.close()


def native_grid(kind: str) -> dict:
    """Round 2 search (section 2.5 item 3): tag -> configuration (upstream outdoor values with overrides, plus
    ds_size). Stage 1 (g00-g23): plane voxel 0.5 / 1 / 2 m (projection image 0.2 / 0.25 / 0.5 m and suppression radius
    1 / 2 / 2 m tied to it, as in the authors' files), ds_size 0.1 / 0.25 m, corners 100 / 500 (neighbours 10 / 15),
    side lengths 2-50 / 1-30 m. Stage 2 (s1-s3, on the stage-1 configuration in env NATIVE_BEST_<KIND>): candidate
    count 100, rough verification threshold 0.03, both."""
    import itertools
    import os
    from ellipse_recog.methods.native_triangle import UPSTREAM
    corners_key = 'maximum_corner_num' if kind == 'std' else 'useful_corner_num'
    nms_key = 'non_max_suppression_radius' if kind == 'std' else 'max_constrait_dis'
    out = {}
    grid = itertools.product((0.5, 1.0, 2.0), (0.1, 0.25), (100, 500), ((2, 50), (1, 30)))
    for i, (vox, ds, nc, (lo, hi)) in enumerate(grid):
        c = dict(UPSTREAM[kind])
        c.update(voxel_size=vox, proj_image_resolution={0.5: 0.2, 1.0: 0.25, 2.0: 0.5}[vox],
                 descriptor_near_num=10 if nc == 100 else 15, descriptor_min_len=lo, descriptor_max_len=hi)
        c[corners_key] = nc
        c[nms_key] = 1 if vox == 0.5 else 2
        out[f'g{i:02d}'] = dict(c, ds_size=ds)
    best = os.environ.get(f'NATIVE_BEST_{kind.upper()}')
    if best:
        b = out[best]
        out['s1'] = dict(b, candidate_num=100)
        out['s2'] = dict(b, rough_dis_threshold=0.03)
        out['s3'] = dict(b, candidate_num=100, rough_dis_threshold=0.03)
    return out


def _voxel4(p, ds):
    from ellipse_recog.spires_tls import voxel_thin
    v = voxel_thin(np.asarray(p, np.float64), ds)
    return np.c_[v, np.zeros(len(v))].astype(np.float32)


def _frame(uid, p):
    from ellipse_recog.api import Frame
    n = len(p)
    return Frame(uid, np.asarray(p, np.float32), np.zeros(n, np.float32), np.zeros(n, np.uint8),
                 np.zeros((1, 1, 3), np.uint8), np.eye(3), np.eye(4))


# ---- BEVPlace++ -------------------------------------------------------------------------------------------------------
class BEV:
    """Upstream values (crop 40 m, 0.4 m cells, FAST, 2-point RANSAC, first candidate only: top_k = 1)."""
    name = 'bevplace'

    def __init__(self, name: str = 'bevplace'):
        from ellipse_recog.methods import bevplace as bp
        bp.UPSTREAM = C.MAIN / 'external' / 'bevplace2'
        self.bp = bp
        self.name = name                    # round 2: 'bevplace_ft' = the weights of bev_finetune.py
        self.weights = str(C.BASE / 'bev_ft' / 'model_best.pth.tar') if name == 'bevplace_ft' else bp.WEIGHTS

    def build(self, views, workdir: Path):
        from ellipse_recog.api import MapFrame
        m = self.bp.BEVPlace(top_k=1, log_top=N_CAND, weights=self.weights)
        m.build_map((MapFrame(_frame(f'v{i}', v), np.eye(4)) for i, v in enumerate(views)), workdir)

    def load(self, workdir: Path, poses):
        z = dict(np.load(workdir / 'bevplace.npz'))
        if not np.allclose(z['poses'], poses):
            z['poses'] = poses
            np.savez(workdir / 'bevplace.npz', **z)
        self.bp._load_map.cache_clear()
        self.bp._metric_xy.cache_clear()
        self.m = self.bp.BEVPlace(top_k=1, log_top=N_CAND, weights=self.weights)
        self.m.load_map(workdir)

    def query(self, p):
        import torch
        est = self.m.localize(_frame('q', p))
        torch.cuda.synchronize()
        txt = est.debug['text']
        cand = json.loads(txt[txt.index('top ') + 4:txt.index(' sims')])
        tm = est.timing
        return dict(cand=cand, cand_score=None, T=est.T_map_lidar,
                    score=float(est.score) if np.isfinite(est.score) else None,
                    t_desc=tm['frontend_s'], t_retr=tm['retrieve_s'], t_pose=tm['verify_s'])

    def close(self):
        self.m.close()


# ---- KISS-Matcher -----------------------------------------------------------------------------------------------------
class KISS:
    """Global registration of the query against the whole site map: the views of the 5 m grid joined in the site
    frame (no viewpoint, no retrieval). Released Python package (kiss-matcher 1.0.2), default configuration
    (voxel 0.3 m; Faster-PFH, graph pruning, GNC solver). Score = number of final inliers."""
    name = 'kiss'

    def build(self, views, workdir: Path):
        from ellipse_recog.spires_tls import voxel_thin
        site = workdir.name.rsplit('_', 1)[0]
        e = C.eyes(site)
        pts = np.concatenate([voxel_thin(np.asarray(v, np.float64), 0.1) + e[i] for i, v in enumerate(views)])
        np.save(workdir / 'map.npy', voxel_thin(pts, 0.1).astype(np.float32))     # thinned; the matcher voxelises

    def load(self, workdir: Path, poses):
        import kiss_matcher as km
        self.map = np.load(workdir / 'map.npy')
        self.km = km.KISSMatcher(km.KISSMatcherConfig())

    def query(self, p):
        t0 = time.perf_counter()
        self.km.reset()
        sol = self.km.estimate(np.asarray(p, np.float32), self.map)
        t1 = time.perf_counter()
        n = int(self.km.get_num_final_inliers())
        T = None
        if sol.valid:
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = np.asarray(sol.rotation), np.asarray(sol.translation).ravel()
        # the timers of the package (seconds): features of both clouds, matching, pruning, solver
        return dict(cand=[], cand_score=[], T=T, score=float(n) if T is not None else None,
                    t_desc=None, t_retr=None, t_pose=None, t_total_call=t1 - t0,
                    t_km_extract=float(self.km.get_extraction_time()), t_km_match=float(self.km.get_matching_time()),
                    t_km_reject=float(self.km.get_rejection_time()), t_km_solve=float(self.km.get_solver_time()))


def make(name: str):
    if name == 'kiss':
        return KISS()
    if name == 'kiss_cpp':                                     # round 2: stored map features (kiss_cpp_adapter.py)
        import kiss_cpp_adapter
        return kiss_cpp_adapter.KISSCpp()
    if name == 'sc':
        return SC()
    if name in ('std', 'btc', 'std_alt', 'btc_alt'):
        return Native(name.split('_')[0], alt=name.endswith('_alt'))
    if name.split('@')[0] in ('std', 'btc'):
        return Native(name.split('@')[0], tag=name.split('@')[1])
    if name in ('bevplace', 'bevplace_ft'):
        return BEV(name)
    if name in ('egonn', 'egonn_gpu', 'egonn_ft'):          # round 2: GPU build / fine-tuned weights (env vars)
        import egonn_adapter
        return egonn_adapter.EgoNN(N_CAND, name)
    raise ValueError(name)


# ---- driver -----------------------------------------------------------------------------------------------------------
def map_dir(method: str, site: str, cloud: str) -> Path:
    return C.BASE / 'maps' / method / f'{site}_{cloud}'


def ensure_map(m, site: str, cloud: str) -> Path:
    wd = map_dir(m.name, site, cloud)
    info = C.RUNS / 'maps' / f'{m.name}_{cloud}_{site}.json'
    if (wd / '.built').exists():
        return wd
    wd.mkdir(parents=True, exist_ok=True)
    views = C.map_views(site, cloud)
    t0 = time.perf_counter()
    m.build(views, wd)
    t = time.perf_counter() - t0
    info.parent.mkdir(parents=True, exist_ok=True)
    info.write_text(json.dumps(dict(method=m.name, site=site, cloud=cloud, views=len(views), build_s=t,
                                    bytes=_nbytes(wd)), indent=1))
    (wd / '.built').write_text('ok')
    print(f'map {m.name} {site} {cloud}: {len(views)} views, {t:.1f} s, {_nbytes(wd) / 1e6:.1f} MB', flush=True)
    return wd


def run(a):
    m = make(a.method)
    Q = C.queries(a.split)
    if a.limit:
        Q = Q.groupby('site').head(a.limit).reset_index(drop=True)
    form = 'control' if a.control else 'own'
    folder = C.RUNS / ('smoke' if a.limit else a.split)
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / (f'{a.method}_{a.cloud}_{form}{"_" + a.acc if a.acc else ""}'
                    f'{"_vs_" + a.map_site if a.map_site else ""}{"_r" + str(a.rep) if a.rep else ""}.jsonl')
    if a.map_site:                                              # fair test: one map for every query (control)
        form = 'own' if all(s == a.map_site for s in Q['site']) else 'control'
    H = None
    if a.acc:                                                   # round 2: accumulated query (accum.py)
        import accum
        H = accum.horizons(a.split, a.acc)
    if out.exists() and not a.force:
        print(f'{out} exists', flush=True)
        return
    rows = []
    for site, g in Q.groupby('site'):
        msite = a.map_site or (C.OTHER[site] if a.control else site)
        wd = ensure_map(m, msite, a.cloud)
        t0 = time.perf_counter()
        m.load(wd, C.view_poses(msite))
        t_load = time.perf_counter() - t0
        for r in g.itertuples():
            extra = {}
            if H is not None:
                p, R, n_parts, t_acc = accum.accumulate(r.uid, r.sequence, H[r.uid], a.cloud)
                pl = C.level(p, R)                              # operator points removed per part
                extra = dict(acc=a.acc, n_parts=n_parts, t_acc=t_acc)
            else:
                p, R = C.query_cloud(r.uid, a.cloud)
                pl = C.level(C.min_range(p), R)
            t1 = time.perf_counter()
            try:
                res, status = m.query(pl), 'ok'
            except Exception as e:                                       # recorded per query
                res, status = dict(cand=[], T=None, score=None, error=f'{type(e).__name__}: {e}'[-300:]), 'error'
            wall = time.perf_counter() - t1
            T = res.pop('T', None)
            est = None if T is None else C.unlevel(T, R)
            rows.append(dict(method=a.method, split=a.split, cloud=a.cloud, form=form, uid=r.uid,
                             sequence=r.sequence, site=site, map_site=msite, env=r.env, status=status,
                             est=None if est is None else [float(v) for v in np.asarray(est).ravel()],
                             n_points=int(len(pl)), wall_s=wall, map_load_s=t_load, **extra,
                             **{k: (v[:N_CAND] if isinstance(v, list) else v) for k, v in res.items()}))
        if hasattr(m, 'close'):
            m.close()
        print(f'{a.split} {a.method} {a.cloud} {form} {site}: {len(g)} queries, median {1e3 * np.median([x["wall_s"] for x in rows if x["site"] == site]):.1f} ms',
              flush=True)
    with open(out, 'w') as f:
        for row in rows:
            f.write(json.dumps(row, default=_js) + '\n')
    print(f'wrote {out} ({len(rows)} rows)', flush=True)


def _js(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    raise TypeError(type(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True)
    ap.add_argument('--split', default='tune', choices=['tune', 'val', 'fair'])
    ap.add_argument('--map-site', default='', help='fair test: the map of this site for every query')
    ap.add_argument('--rep', type=int, default=0, help='repeat number of an identical run (spread)')
    ap.add_argument('--cloud', default='sub', choices=['scan', 'sub'])
    ap.add_argument('--control', action='store_true')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--acc', default='', help='round 2: accumulated query variant (accum.VARIANTS)')
    run(ap.parse_args())


if __name__ == '__main__':
    main()
