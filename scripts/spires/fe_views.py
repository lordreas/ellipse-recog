"""Front-end study on Oxford Spires: map statistics from views that represent a real hand-held query.

The accept decision reads its levels from the map's own views (ellipse_recog.core.map_statistics, used by
final_spires_eval.MapStat). In the final design a view is a noise-free copy of the merged map landmarks that one
viewpoint of the 5 m grid observed (final_spires.map_views). Here only HOW THE VIEWS ARE MADE changes (map-builder
side: reads the TLS cloud and the map, no query, no ground truth); map_statistics, the tail model, eps, the
exclusion radius and the decision are unchanged. A view becomes a virtual query: a cloud rendered from a place that
did not build the map, the same detectors as a real query, run against the map as the --acc branch of
final_spires.cmd_mapstep runs raw detections (single view: views=[(0, n)], query_views=None).

Variants (VARIANTS below; every value and its source):
  V0     stored statistics files of the final design (/media/leonard/T9/ellipse-recog/spires_final/stats).
  V1     raw detections of the map viewpoints themselves (cand_cover.tls_map(det, site, 'v5sub') per view; not
         merged, no render).
  V2     off-grid viewpoints: every grid node shifted by (2.5, 2.5) m (half a cell: the dual grid, the place farthest
         from the four nodes) where the floor rule of ellipse_recog.spires_tls.viewpoints holds (a flat floor, 2.2 m
         of free space, column radius 0.5 m, on the 0.10 m TLS cloud as the stored grid), else the next offset of
         OFFSETS; 1.6 m above the floor (stored VIEW_HEIGHT); stored renderer (virtual_scan_torch: QT64 pattern,
         64 rows over 104 deg, 0.3 deg azimuth, 60 m range, nearest point per beam cell) as virtual_submap (5 scans
         on 1 m along the site x axis, frame of the last scan).
  V3     V2 plus a sensor model:
         - height 1.85 m above the floor (sensor 1.8-1.9 m above the floor; COMMON_BRIEF / docs/spires_tls_bench.md),
         - the 1 m walk line in a random heading (uniform),
         - levelling error: the levelled virtual cloud turned by a random tilt about a random horizontal axis before
           detection; magnitude Rayleigh with median TILT_MED = 1.6 deg (IMU levelling error of real queries,
           docs/spires_final.md 6.1: median 1.4-2.1 deg over the classes; ORACLE-measured fact taken from the doc),
         - range noise: Gaussian along the beam, sigma RANGE_SIGMA = 0.03 m (Hesai QT64 specification, +-3 cm),
         - range fall-off: each virtual point kept with probability keep(r), the ratio of the real to the virtual
           range histograms of the tuning queries (no ground truth; command `measure`), scaled so that its maximum
           is 1 (only thinning),
         - blind sector behind the operator: only if the real submaps show one (command `measure`).
  V4     V3 plus hidden-point removal in the renderer (not implemented unless needed; see report).
  Suffixes: `_s1` second random seed; `_x2` two renders per node (dual-grid offset and the edge midpoint (2.5, 0) m,
  both unique per node).

The detector set is a parameter: DETECTORS[name] = function(levelled cloud (N, 3), relative to the sensor) ->
(xyz (K, 3), score (K,), size (K,), tag (K,)). Default 'C' = front-end C of the final design (objects tag 0 with the
frozen car values, topview@r03 tag 1; tls_bench.run_detector(..., side='mobile') as the stored TLS maps).

  fe_views.py measure                      real against virtual submaps: point count, range histogram, azimuth gaps
  fe_views.py render  --variant V          (GPU, shared lock) view positions and rendered clouds
  fe_views.py detect  --variant V [--workers 2] [--det C]   sensor model + detectors (processor), deletes clouds
  fe_views.py mapstep --variant V          (GPU, shared lock) every view as a query against its own map
  fe_views.py eval    --variant V          summary, calibration (ORACLE), end-to-end on tuning (ORACLE)

Outputs: /media/leonard/T9/ellipse-recog/spires_frontend/views/<variant>/ (views.npz, lm_<site>.npz,
stats/<site>_sub_single.npz in the format of final_spires.cmd_mapstep, eval.md). Tuning data only.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'src'))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'scripts' / 'study'))
import final_spires as FS  # noqa: E402
import fe_vsub_cache as VC  # noqa: E402

B, E = FS.B, FS.E
OUT = Path('/media/leonard/T9/ellipse-recog/spires_frontend/views')
DEV = FS.DEV
STORED_STATS = Path('/media/leonard/T9/ellipse-recog/spires_final/stats')
MEASURE = OUT / 'measure.json'

GRID = 5.0
VIEW_HEIGHT = 1.6               # stored viewpoints (tls_bench.VIEW_HEIGHT)
SENSOR_HEIGHT = 1.85            # hand-held sensor above the floor (1.8-1.9 m, COMMON_BRIEF)
TILT_MED = 1.6                  # deg, median IMU levelling error (docs/spires_final.md 6.1)
RANGE_SIGMA = 0.03              # m, Hesai QT64 range accuracy +-3 cm (specification)
# offsets tried in order for a view of a node (first that passes the floor rule); the first is the dual grid
OFFSETS = [(2.5, 2.5), (2.5, -2.5), (-2.5, 2.5), (-2.5, -2.5), (2.5, 0.0), (0.0, 2.5), (-2.5, 0.0), (0.0, -2.5),
           (1.25, 1.25), (1.25, -1.25), (-1.25, 1.25), (-1.25, -1.25)]
OFFSETS2 = [(2.5, 0.0), (-2.5, 0.0), (1.25, 0.0), (-1.25, 0.0), (0.0, 1.25), (0.0, -1.25)]   # second render (x2)

BASE = dict(source='render', height=VIEW_HEIGHT, heading='x', tilt_med=0.0, noise=0.0, falloff=False, blind=False,
            seed=0, per_node=1, det='C')
VARIANTS = {
    'V0r': dict(BASE, source='map'),          # check of the runner: the stored map views through this mapstep
    'V1': dict(BASE, source='raw'),
    'V2': dict(BASE),
    'V3': dict(BASE, height=SENSOR_HEIGHT, heading='random', tilt_med=TILT_MED, noise=RANGE_SIGMA, falloff=True,
               blind=True),
}
for _k in list(VARIANTS):
    if VARIANTS[_k]['source'] == 'render':
        VARIANTS[f'{_k}_s1'] = dict(VARIANTS[_k], seed=1)
        VARIANTS[f'{_k}_x2'] = dict(VARIANTS[_k], per_node=2)
# partial sensor models (V3 parts one at a time), for the attribution of the effect
VARIANTS['V3a'] = dict(BASE, height=SENSOR_HEIGHT, heading='random')
VARIANTS['V3b'] = dict(VARIANTS['V3a'], tilt_med=TILT_MED, noise=RANGE_SIGMA)
VARIANTS['V3c'] = dict(VARIANTS['V3a'], falloff=True, blind=True)


# ---- detector sets ---------------------------------------------------------------------------------------------------
def frontend_c(pl: np.ndarray):
    """Front-end C: objects (tag 0) + topview@r03 (tag 1) on a levelled cloud relative to the sensor."""
    xs, ss, zs, tg = [], [], [], []
    for tag, det in enumerate(('objects', 'topview@r03')):
        o = B.run_detector(det, pl, np.eye(3), side='mobile')
        xs.append(o['xyz']), ss.append(np.abs(o['score'])), zs.append(o['size'])
        tg.append(np.full(len(o['xyz']), tag, np.int8))
    return (np.concatenate(xs), np.concatenate(ss).astype(np.float32), np.concatenate(zs).astype(np.float32),
            np.concatenate(tg))


DETECTORS = {'C': frontend_c}


# ---- measurement on real tuning submaps (no ground truth) -------------------------------------------------------------
RBINS = np.arange(0.0, 61.0, 1.0)


def _hist(p):
    r = np.linalg.norm(p, axis=1)
    return np.histogram(r, RBINS)[0].astype(np.float64), r


def cmd_measure(a):
    """Range histogram (3D range from the sensor of the last scan, 1 m bins), points per cloud, share beyond 20 m,
    r90, and the azimuth coverage relative to the walk direction (levelled frame; walk = position of the first scan
    of the chain to the last scan, odometry of the submap chain) of real tuning submaps; the same for the stored
    virtual submaps of the grid viewpoints (fe_vsub_cache)."""
    Q = E.queries('tune')
    rng = np.random.default_rng(0)
    rows, H_real, H_virt = [], np.zeros(len(RBINS) - 1), np.zeros(len(RBINS) - 1)
    az_real = np.zeros(36)
    nper = a.n
    for site, g in Q.groupby('site'):
        sel = g.sample(n=min(nper, len(g)), random_state=0)
        for r in sel.itertuples():
            p, R = B.load_cloud(r._asdict(), 'sub')
            pl = p @ R.T
            h, rr = _hist(pl)
            H_real += h / h.sum()
            z = np.load(B.OUT / 'chain' / f'{r.uid}.npz')
            walk = (z['T'][-1][:3, 3] - z['T'][0][:3, 3]) @ R.T
            hd = np.arctan2(walk[1], walk[0]) if np.hypot(*walk[:2]) > 0.3 else np.nan
            if np.isfinite(hd):
                az = (np.degrees(np.arctan2(pl[:, 1], pl[:, 0]) - hd) + 180.0) % 360.0     # 180 = ahead
                m = (rr > 1.0) & (rr < 60.0) & (np.abs(pl[:, 2]) < 3.0)
                c = np.histogram(az[m], np.arange(0, 361, 10))[0]
                az_real += c / max(c.sum(), 1)
            rows.append(dict(kind='real', site=site, n=len(pl), f20=float((rr > 20).mean()), r50=float(np.median(rr)),
                             r90=float(np.quantile(rr, 0.9)), walk=float(np.linalg.norm(walk))))
        ey = VC.eyes(site)
        for i in rng.choice(len(ey), size=min(nper, len(ey)), replace=False):
            q = VC.vsub(site, int(i))
            h, rr = _hist(q)
            H_virt += h / h.sum()
            rows.append(dict(kind='virt', site=site, n=len(q), f20=float((rr > 20).mean()), r50=float(np.median(rr)),
                             r90=float(np.quantile(rr, 0.9)), walk=1.0))
        print(site, flush=True)
    d = pd.DataFrame(rows)
    print(d.groupby(['kind', 'site']).median().to_string())
    hr, hv = H_real / H_real.sum(), H_virt / H_virt.sum()
    ratio = np.where(hv > 0, hr / np.maximum(hv, 1e-12), 0.0)
    keep = keep_curve(ratio)
    azn = az_real / az_real.sum()
    out = dict(rbins=RBINS.tolist(), hist_real=hr.tolist(), hist_virt=hv.tolist(), ratio=ratio.tolist(),
               keep=keep.tolist(), az_real=azn.tolist(), n=nper,
               per_kind=d.groupby('kind')[['n', 'f20', 'r50', 'r90', 'walk']].median().to_dict())
    OUT.mkdir(parents=True, exist_ok=True)
    MEASURE.write_text(json.dumps(out, indent=1))
    d.to_csv(OUT / 'measure_rows.csv', index=False)
    print('keep(r) per 5 m:', np.round(keep[::5], 3).tolist())
    print('azimuth share per 10 deg bin (180 = walk direction), x36:', np.round(36 * azn, 2).tolist())


def keep_curve(ratio, k0=4, k1=30):
    """keep(r) per 1 m bin: the real / virtual ratio of the normalised range histograms, scaled to 1 at its maximum
    over the bins k0..k1 m (below 4 m: the ground ring under the sensor, which starts at 1.85 / tan 52 deg = 1.45 m,
    the operator and the 0.5 m minimum range of the renderer make the ratio meaningless), 1 below the bin of that
    maximum, non-increasing with range (a return probability; only thinning)."""
    ratio = np.asarray(ratio, float)
    imax = k0 + int(np.argmax(ratio[k0:k1]))
    keep = np.clip(ratio / ratio[imax], 0.0, 1.0)
    keep[:imax + 1] = 1.0
    return np.minimum.accumulate(keep)


def blind_sector(meas: dict) -> tuple[float, float] | None:
    """(centre deg relative to the walk direction, width deg) of the sector whose real azimuth share is below half of
    the uniform share; None if no bin is that low."""
    az = 36 * np.asarray(meas['az_real'])
    low = az < 0.5
    if not low.any():
        return None
    b = np.flatnonzero(low)
    centre = float(np.degrees(np.angle(np.exp(1j * np.radians(b * 10 + 5.0 - 180.0)).mean())))
    return centre, float(10 * len(b))


# ---- view positions --------------------------------------------------------------------------------------------------
def floor_at(p, tree, xy, z_floor_ref, radius=0.5, min_gap=2.2, flat=0.05, min_points=20):
    """Floor height at xy by the rule of spires_tls.viewpoints (closest floor to z_floor_ref within 1.5 m) or None."""
    nb = tree.query_ball_point(xy, radius)
    if len(nb) < min_points:
        return None
    nb = np.asarray(nb)
    nb = nb[np.argsort(p[nb, 2])]
    z = p[nb, 2]
    gap = np.r_[np.diff(z), np.inf]
    best = None
    for k in np.flatnonzero(gap >= min_gap):
        sel = (z <= z[k]) & (z >= z[k] - 0.15)
        if sel.sum() < min_points or z[sel].std() >= flat:
            continue
        if not (p[nb[sel], :2].std(0) >= 0.4 * radius).all():
            continue
        if abs(z[k] - z_floor_ref) < FS.NB_DZ and (best is None or abs(z[k] - z_floor_ref) < abs(best - z_floor_ref)):
            best = float(z[k])
    return best


def view_positions(site: str, cfg: dict):
    """Per view: node index, floor position (x, y, z_floor), offset index. Map-builder side (TLS cloud only)."""
    from scipy.spatial import cKDTree
    p = B.tls_cloud(site)
    tree = cKDTree(p[:, :2])
    ey = VC.eyes(site)
    out = []
    for lst in ([OFFSETS] if cfg['per_node'] == 1 else [OFFSETS, OFFSETS2]):
        for j, e in enumerate(ey):
            zf_ref = e[2] - VIEW_HEIGHT
            for oi, off in enumerate(lst):
                xy = e[:2] + np.asarray(off)
                zf = floor_at(p, tree, xy, zf_ref)
                if zf is not None:
                    out.append((j, xy[0], xy[1], zf, oi))
                    break
    return np.asarray(out, np.float64).reshape(-1, 5)


def render_views(P, floor_pos, cfg, rng):
    """Rendered virtual submaps: 5 scans on a 1 m line that ends at the eye, frame of the last position."""
    from ellipse_recog.spires_tls import virtual_scan_torch
    clouds, heads = [], []
    for x, y, zf in floor_pos:
        eye = np.array([x, y, zf + cfg['height']])
        hd = 0.0 if cfg['heading'] == 'x' else float(rng.uniform(0, 2 * np.pi))
        u = np.array([np.cos(hd), np.sin(hd), 0.0])
        parts = []
        for t in np.linspace(-1.0, 0.0, 5):
            off = u * t
            parts.append(virtual_scan_torch(P, eye + off, max_range=B.VS_RANGE) + off)
        clouds.append(np.concatenate(parts).astype(np.float32))
        heads.append(hd)
    return clouds, np.asarray(heads)


def vdir(name):
    return OUT / name


def cmd_render(a):
    import torch
    cfg = VARIANTS[a.variant]
    wd = vdir(a.variant)
    (wd / 'clouds').mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1000 + cfg['seed'])
    meta = {}
    for site in DEV:
        f = wd / f'views_{site}.npz'
        if f.exists():
            continue
        vp = view_positions(site, cfg)
        P = torch.as_tensor(B.tls_cloud(site, B.TLS_VOXEL).astype(np.float32), device='cuda')
        t0 = time.perf_counter()
        clouds, heads = render_views(P, vp[:, 1:4], cfg, rng)
        dt = time.perf_counter() - t0
        for i, c in enumerate(clouds):
            np.save(wd / 'clouds' / f'{site}_{i:05d}.npy', c)
        eye = np.c_[vp[:, 1:3], vp[:, 3] + cfg['height']]
        np.savez(f, node=vp[:, 0].astype(int), eye=eye, floor=vp[:, 3], offset=vp[:, 4].astype(int), heading=heads,
                 n_points=np.array([len(c) for c in clouds]))
        meta[site] = dict(views=len(vp), nodes=len(VC.eyes(site)), render_s=dt,
                          offsets=np.bincount(vp[:, 4].astype(int)).tolist(),
                          points_median=float(np.median([len(c) for c in clouds])))
        print(site, json.dumps(meta[site]), flush=True)
        del P
        torch.cuda.empty_cache()
    (wd / 'render.json').write_text(json.dumps(dict(cfg=cfg, sites=meta), indent=1))


# ---- sensor model and detection --------------------------------------------------------------------------------------
def rot_tilt(rng, med_deg):
    sig = np.radians(med_deg) / np.sqrt(2 * np.log(2))       # Rayleigh with median med_deg
    v = rng.normal(0, sig, 2)
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec([v[0], v[1], 0.0]).as_matrix()


def sensor_model(q, cfg, rng, heading, meas):
    q = np.asarray(q, np.float64)
    r = np.linalg.norm(q, axis=1)
    if cfg['falloff']:
        keep = np.asarray(meas['keep'])
        b = np.clip(np.floor(r).astype(int), 0, len(keep) - 1)
        m = rng.random(len(q)) < keep[b]
        q, r = q[m], r[m]
    if cfg['blind']:
        bs = blind_sector(meas)
        if bs is not None:
            c, w = bs
            az = np.degrees(np.arctan2(q[:, 1], q[:, 0]) - heading)          # 0 = walk direction
            dlt = (az - c + 180.0) % 360.0 - 180.0
            m = np.abs(dlt) > w / 2
            q, r = q[m], r[m]
    if cfg['noise'] > 0:
        q = q * (1.0 + rng.normal(0, cfg['noise'], len(q)) / np.maximum(r, 1e-6))[:, None]
    if cfg['tilt_med'] > 0:
        q = q @ rot_tilt(rng, cfg['tilt_med']).T
    return q


def _detect_job(job):
    path, cfg, seed, heading, meas = job
    q = np.load(path)
    rng = np.random.default_rng(seed)
    q = sensor_model(q, cfg, rng, heading, meas)
    t0 = time.perf_counter()
    x, s_, sz, tg = DETECTORS[cfg['det']](q)
    return x, s_, sz, tg, len(q), time.perf_counter() - t0


def cmd_detect(a):
    import multiprocessing as mp
    cfg = dict(VARIANTS[a.variant], det=a.det)
    wd = vdir(a.variant)
    wd.mkdir(parents=True, exist_ok=True)
    meas = json.loads(MEASURE.read_text()) if (cfg['falloff'] or cfg['blind']) else {}
    for site in DEV:
        f = wd / f'lm_{site}.npz'
        if f.exists():
            continue
        if cfg['source'] == 'map':
            z, Vw = FS.map_views(Path('/media/leonard/T9/ellipse-recog/spires_final/w/maps') / f'{site}-{FS.SPEC}-v5sub')
            xs, ss, zs, tg, vw = [], [], [], [], []
            for j, (idx, T) in enumerate(Vw):
                xs.append((z['xyz'][idx].astype(np.float64) - T[:3, 3]) @ T[:3, :3]), ss.append(z['saliency'][idx])
                zs.append(z['size'][idx]), tg.append(z['tag'][idx].astype(np.int8)), vw.append(np.full(len(idx), j))
            ey = z['keyframes'][:, :3, 3]
            np.savez(f, xyz=np.concatenate(xs), score=np.concatenate(ss), size=np.concatenate(zs),
                     tag=np.concatenate(tg), view=np.concatenate(vw), eye=ey, n_points=np.zeros(len(ey), int),
                     t=np.zeros(len(ey)))
            continue
        if cfg['source'] == 'raw':
            per = FS.tls_raw(site, 'sub')
            ey = VC.eyes(site)
            xs, ss, zs, tg, vw = [], [], [], [], []
            for j in range(len(ey)):
                x, s_, sz, t = FS.raw_view(per, j, ey[j])
                xs.append(x), ss.append(s_), zs.append(sz), tg.append(t), vw.append(np.full(len(x), j))
            np.savez(f, xyz=np.concatenate(xs), score=np.concatenate(ss), size=np.concatenate(zs),
                     tag=np.concatenate(tg), view=np.concatenate(vw), eye=ey, n_points=np.zeros(len(ey), int),
                     t=np.zeros(len(ey)))
            print(site, 'raw', len(ey), flush=True)
            continue
        V = np.load(wd / f'views_{site}.npz')
        jobs = [(wd / 'clouds' / f'{site}_{i:05d}.npy', cfg, 10_000 * (cfg['seed'] + 1) + 97 * DEV.index(site) * 1000
                 + i, float(V['heading'][i]), meas) for i in range(len(V['eye']))]
        t0 = time.time()
        with mp.get_context('fork').Pool(a.workers) as pool:
            res = pool.map(_detect_job, jobs, chunksize=4)
        xs, ss, zs, tg, vw = [], [], [], [], []
        for i, (x, s_, sz, t, _, _) in enumerate(res):
            xs.append(x), ss.append(s_), zs.append(sz), tg.append(t), vw.append(np.full(len(x), i))
        np.savez(f, xyz=np.concatenate(xs), score=np.concatenate(ss), size=np.concatenate(zs), tag=np.concatenate(tg),
                 view=np.concatenate(vw), eye=V['eye'], n_points=np.array([r[4] for r in res]),
                 t=np.array([r[5] for r in res]))
        print(f'{site}: {len(jobs)} views, detect median {np.median([r[5] for r in res]):.2f} s, '
              f'{time.time() - t0:.0f} s wall', flush=True)
        if not a.keep:
            for j in jobs:
                j[0].unlink(missing_ok=True)


# ---- map-only step ---------------------------------------------------------------------------------------------------
MAPS = OUT / 'w' / 'maps'      # copies of the stored engine maps (engine caches are written beside them)


def prep_maps():
    for site in DEV:
        dst = MAPS / f'{site}-{FS.SPEC}-v5sub'
        if not (dst / 'landmarks.npz').exists():
            dst.mkdir(parents=True, exist_ok=True)
            src = Path('/media/leonard/T9/ellipse-recog/spires_final/w/maps') / dst.name
            shutil.copy2(src / 'landmarks.npz', dst / 'landmarks.npz')
            shutil.copy2(src / '.built', dst / '.built')


def acc_windows(wd: Path, site: str, eye: np.ndarray):
    """Earlier views of every view for the accumulated map views: the virtual walk of final_spires.walk_windows over
    the nodes of the 5 m grid (map only), each node replaced by the view rendered for it (raw / map sources: the
    node itself). Nodes without a view are skipped."""
    f = wd / f'views_{site}.npz'
    nodes = VC.eyes(site)
    node = np.load(f)['node'] if f.exists() else np.arange(len(eye))
    of = {int(n): i for i, n in enumerate(node)}
    win_n = FS.walk_windows(nodes)
    return [[of[k] for k in win_n[int(n)] if k in of] for n in node]


def cmd_mapstep(a):
    """Every view as a query against its own map (final_spires.cmd_mapstep, raw-detection form). --acc: the view's
    landmarks (all) and those of its earlier views (objects and the 64 strongest corners, at most 2,000 landmarks),
    moved into the view frame by the difference of the eyes (site axes), as final_spires --acc."""
    prep_maps()
    FS.MAPS = MAPS
    wd = vdir(a.variant)
    st = wd / 'stats'
    st.mkdir(parents=True, exist_ok=True)
    mode = 'acc' if a.acc else 'single'
    for site in DEV:
        out = st / f'{site}_sub_{mode}.npz'
        if out.exists():
            continue
        L = np.load(wd / f'lm_{site}.npz')
        m = FS.make(top=50)
        m.load_map(FS.map_dir(site, 'sub'))
        kf = np.load(FS.map_dir(site, 'sub') / 'landmarks.npz')['keyframes'][:, :3, 3]
        eye, vw = L['eye'], L['view']
        o = np.argsort(vw, kind='stable')
        ends = np.searchsorted(vw[o], np.arange(len(eye) + 1))
        win = acc_windows(wd, site, eye) if a.acc else [[] for _ in eye]

        def part(j, ref, cap=None):
            k = o[ends[j]:ends[j + 1]]
            if cap is not None:
                c = k[L['tag'][k] == 1]
                if len(c) > cap:
                    keep = set(c[np.argsort(-L['score'][c], kind='stable')[:cap]].tolist())
                    k = np.array([i for i in k if L['tag'][i] != 1 or i in keep], int)
            return (L['xyz'][k].astype(np.float64) + (eye[j] - eye[ref]), L['score'][k], L['size'][k], L['tag'][k])
        rows = []
        t1 = time.perf_counter()
        for j in range(len(eye)):
            parts = [part(j, j)]
            for k in win[j]:
                pk = part(k, j, FS.CAP)
                if sum(len(q[0]) for q in parts) + len(pk[0]) > FS.MAXQ:
                    break
                if len(pk[0]):
                    parts.append(pk)
            parts = [q for q in parts if len(q[0])]
            if not parts or sum(len(q[0]) for q in parts) < 10:
                continue
            x, s_, sz, tg = (np.concatenate([q[i] for q in parts]) for i in range(4))
            e_ = np.cumsum([len(q[0]) for q in parts])
            views = [(int(e - len(q[0])), int(e)) for q, e in zip(parts, e_)]
            lm = FS.to_lm(x, s_, sz, tg)
            m._frame_uid = f'fev_{a.variant}_{site}_{mode}_{j}'
            m.query_views = views if len(views) > 1 else None
            try:
                d = m._localize_vote(x, lm, {}).debug
            finally:
                m.query_views = None
            if 'lm_score' not in d:
                continue
            sc, t = np.asarray(d['lm_score'], float), np.asarray(d['lm_t'], float).reshape(-1, 3)
            rows.append(dict(view=j, n=len(x), nv=len(views), pos=eye[j].copy(), score=sc, t=t,
                             obj=np.asarray(d.get('lm_obj', np.full(len(sc), np.nan)), float)))
        dt = time.perf_counter() - t1
        K = 50

        def pad(v, w=None):
            return np.pad(v, (0, K - len(v)) if w is None else ((0, K - len(v)), (0, 0)), constant_values=np.nan)
        wl = np.full((len(eye), 6), -1, int)
        for j, w in enumerate(win):
            wl[j, :len(w)] = w[:6]
        np.savez(out, n_views=len(eye), view=np.array([r['view'] for r in rows], int),
                 n=np.array([r['n'] for r in rows], int), nv=np.array([r['nv'] for r in rows], int),
                 pos=np.array([r['pos'] for r in rows]).reshape(-1, 3),
                 score=np.array([pad(r['score']) for r in rows]).reshape(-1, K),
                 obj=np.array([pad(r['obj']) for r in rows]).reshape(-1, K),
                 t=np.array([pad(r['t'], 3) for r in rows]).reshape(-1, K, 3), kf=eye if a.acc else kf, window=wl)
        print(json.dumps(dict(site=site, variant=a.variant, mode=mode, views=len(eye), run=len(rows), query_s=dt,
                              earlier_median=float(np.median([len(w) for w in win])))), flush=True)
        del m
        import gc
        gc.collect()


# ---- evaluation (ORACLE: calibration and end-to-end read the ground truth) ---------------------------------------------
def lm_stats(variant):
    """Landmarks per view (median, objects / corners) of a variant; V0: the map views (final_spires.map_views)."""
    out = {}
    for site in DEV:
        if variant == 'V0':
            z, V = FS.map_views(Path('/media/leonard/T9/ellipse-recog/spires_final/w/maps') / f'{site}-{FS.SPEC}-v5sub')
            tg = z['tag']
            n0 = [int((tg[idx] == 0).sum()) for idx, _ in V]
            n1 = [int((tg[idx] == 1).sum()) for idx, _ in V]
        else:
            L = np.load(vdir(variant) / f'lm_{site}.npz')
            nv = len(L['eye'])
            n0 = np.bincount(L['view'][L['tag'] == 0], minlength=nv)
            n1 = np.bincount(L['view'][L['tag'] == 1], minlength=nv)
        out[site] = (float(np.median(n0)), float(np.median(n1)))
    return out


def far_negatives(d, EV):
    """ORACLE. Within-site real negatives: for every own query with a pick, the best count among its top-5 candidates
    that lie more than EXCLUSION_RADIUS (30 m) horizontally from the truth (the statistic of a view: best count of a
    hypothesis outside the 30 m around the true place; the query's list holds fewer far candidates than the view's,
    so this is a lower bound of the comparable value). Also the control queries and the own wrong picks (> 15 m)."""
    from ellipse_recog.core import map_statistics as MS
    T = EV.truth()
    rows = []
    for r in d[d['own'] & np.isfinite(d['s'])].itertuples():
        t, sc, p = np.asarray(r.lm_t), np.asarray(r.lm_score, float), T[r.uid][:3, 3]
        k = np.hypot(*(t[:, :2] - p[:2]).T) > MS.EXCLUSION_RADIUS
        if k.any():
            rows.append(dict(map_site=r.map_site, kind='own far hypothesis', s=float(sc[k].max())))
    for r in d[np.isfinite(d['s']) & (~d['own'])].itertuples():
        rows.append(dict(map_site=r.map_site, kind='control', s=float(r.s)))
    for r in d[np.isfinite(d['s']) & d['own'] & (d['te'] > EV.WRONG_M)].itertuples():
        rows.append(dict(map_site=r.map_site, kind='own wrong pick', s=float(r.s)))
    return pd.DataFrame(rows)


def calibration2(d, EV, mode='single') -> list[str]:
    neg = far_negatives(d, EV)
    q = lambda x: ' / '.join(f'{v:.1f}' for v in (*np.quantile(x, [0.5, 0.9, 0.99]), np.max(x)))  # noqa: E731
    L = ['| map | negatives | n | s at 50 / 90 / 99 % / max | views b at 50 / 90 / 99 % / max | share above views\' 90 % '
         'value (nominal 0.10) | share S >= 2 (0.01) | share S >= 3 (0.001) |', '|---|---|---|---|---|---|---|---|']
    for site in DEV:
        st = EV.mapstat(site, 'sub', mode)
        for kind, g in neg[neg.map_site == site].groupby('kind'):
            S = st.S(g['s'].to_numpy())
            L.append(f"| {EV.SITE_NAME[site]} | {kind} | {len(g)} | {q(g['s'])} | {q(st.tb['smp'])} | "
                     f"{(g['s'] > st.tb['u']).mean():.3f} | {(S >= 2).mean():.4f} | {(S >= 3).mean():.4f} |")
    return L


def cmd_eval(a):
    import final_spires_eval as EV
    EV.OUT = vdir(a.variant) if a.variant != 'V0' else OUT / 'V0'
    EV.OUT.mkdir(parents=True, exist_ok=True)
    FS.STATS = STORED_STATS if a.variant == 'V0' else vdir(a.variant) / 'stats'
    EV._MS.clear()
    mode = 'acc' if a.acc else 'single'
    d = EV.load('tune', 'sub', mode)            # stored engine run; decision with the new statistics
    L = [f'# variant {a.variant} {mode}', '', '```', json.dumps(VARIANTS.get(a.variant, {})), '```', '']
    lms = lm_stats(a.variant)
    own = d[d['own']]
    L += ['| map | views | objects / corners per view (median) | real tuning queries: objects / corners (median) | '
          'level s | level g | level F | u_b |', '|---|---|---|---|---|---|---|---|']
    for site in DEV:
        x = EV.mapstat(site, 'sub', mode).summary()
        q = own[own['site'] == site]
        L.append(f"| {EV.SITE_NAME[site]} | {x['views']} | {lms[site][0]:.0f} / {lms[site][1]:.0f} | "
                 f"{q.n_obj.median():.0f} / {q.n_cor.median():.0f} | {x['level_s']} | {x['level_g']} | {x['level_F']} | "
                 f"{x['u_b']} |")
    L += ['', '## calibration against the real negatives of tuning (ORACLE)', '']
    L += EV.calibration({('tune', 'sub', mode): d}) + ['']
    L += ['## within-site negatives (ORACLE): own far hypotheses (> 30 m from the truth), controls, own wrong picks', '']
    L += calibration2(d, EV, mode) + ['']
    L += ['## end to end, tuning (stored engine run, new decision; ORACLE)', '', EV.HDR]
    L += EV.ours_table(d, a.variant)
    a2 = own['ans'] & own['tp_pose']
    L += ['', f"- TP indoor {int((a2 & (own.env == 'indoor')).sum())} of {int((own.env == 'indoor').sum())}, outdoor "
          f"{int((a2 & (own.env == 'outdoor')).sum())} of {int((own.env == 'outdoor').sum())}",
          f"- {EV.refusing_tests(d)}", '']
    if a.diag:
        L += EV.diagnosis(d, f'{a.variant}_{mode} tuning') + ['']
    txt = '\n'.join(L)
    (EV.OUT / f'eval_{mode}.md').write_text(txt)
    print(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['measure', 'render', 'detect', 'mapstep', 'eval'])
    ap.add_argument('--variant', default='V2')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--det', default='C')
    ap.add_argument('--keep', action='store_true')
    ap.add_argument('--diag', action='store_true')
    ap.add_argument('--acc', action='store_true')
    ap.add_argument('--n', type=int, default=40)
    a = ap.parse_args()
    {'measure': cmd_measure, 'render': cmd_render, 'detect': cmd_detect, 'mapstep': cmd_mapstep,
     'eval': cmd_eval}[a.cmd](a)


if __name__ == '__main__':
    main()
