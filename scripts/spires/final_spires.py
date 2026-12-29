"""Final design on Oxford Spires (docs/spires_final.md): hand-held Hesai QT64 against the TLS map of virtual 1 s
submaps on the 5 m grid. Engine and decision of the cars (ours_uf_car of configs/lidar_benchmarks/unified.toml: U +
finer index; count check test2 at 0.3 m, pick among 5; decision S >= 3, G >= 3 and the calibrated third test
Fc >= 3 from the map's own views). Loaders and the map-only step on the TLS map only; no engine change.

Split: tuning (Christ Church 02, 03, Keble College 02, 03, 04, Observatory Quarter 01), validation (Christ Church
05, Keble College 05, Observatory Quarter 02), Bodleian Library 02 (opened site, scored once, nothing chosen on it).
Blenheim Palace and New College are never read.

  prep                         copy the stored TLS landmark maps into the work folder (engine caches go there)
  mapstep --cloud sub|scan     map-only step: every viewpoint of the TLS map as a query against its own map
          [--acc]              accumulated views (virtual walk on the grid, docs/spires_final.md section 3)
  queries --split tune|val|bod --cloud sub|scan [--acc]    engine on every query (own map and control maps)
  timing                       full chain on a sample of tuning queries (exclusive GPU lock)

Every result goes to /media/leonard/T9/ellipse-recog/spires_final/. The ground truth is read only by
final_spires_eval.py (evaluation, diagnosis), never here.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import shutil
import sys
import time
import tomllib
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
os.environ.setdefault('OMP_NUM_THREADS', '4')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / 'scripts' / 'study'))
import tls_bench as B  # noqa: E402
import tls_e2e as E  # noqa: E402

SF = Path('/media/leonard/T9/ellipse-recog/spires_final')
MAPS = SF / 'w' / 'maps'          # engine caches: MAPS.parent.parent / demos / boreas / engine (= SF/demos/...)
RES = SF / 'runs'
STATS = SF / 'stats'
SPEC = 'objects+topview@r03'      # front-end C of the stored rows: objects (tag 0) + top-view corners (tag 1)
BL, SEQB = 'bodleian-library', '2024-05-20-bodleian-library-02'
DEV = (B.CC, B.KC, B.OQ)
OTHER2 = {B.CC: B.OQ, B.KC: B.CC, B.OQ: B.KC}     # tls_dense.OTHER2: the remaining development site
FAIR = B.OUT / 'fair'
# accumulated query and accumulated map views: the car values (ellipse_recog.core.map_statistics)
from ellipse_recog.core.map_statistics import (WINDOW_CORNERS as CAP, WINDOW_LENGTH as LMAX,  # noqa: E402
                                               WINDOW_MAX as MAXQ, WINDOW_STEP as STEP)
GRID = 5.0          # spacing of the TLS viewpoint grid (stored maps, docs/spires_tls_bench.md 11.1)
NB_DZ = 1.5         # same floor: height difference of two viewpoints below this (cand_cover.NB_DZ)


# ---- method --------------------------------------------------------------------------------------------------------
def method_params() -> dict:
    """ours_uf_car as on the cars. The landmarks come from the bench caches (the extractor is replaced per query), so
    the extractor named here is never run; the engine, lookup, list, count check and rule options are those of the
    cars unchanged."""
    U = tomllib.loads((REPO / 'configs' / 'lidar_benchmarks' / 'unified.toml').read_text())['methods']['ours_uf_car']
    p = copy.deepcopy(U)
    p['landmarks'] = 'objects'
    p['landmark_params'] = dict(B.OBJECTS_FROZEN)
    return p


def make(top: int | None = None):
    from ellipse_recog.api import make_method
    p = method_params()
    if top:
        p['lmrule'] = dict(p['lmrule'], top=top)
    return make_method(p.pop('method'), p)


def map_dir(site: str, cloud: str) -> Path:
    return MAPS / f'{site}-{SPEC}-v5{cloud}'


def cmd_prep(a):
    import cand_cover as CC
    for cloud in ('sub', 'scan'):
        for site in (*DEV, BL):
            if site == BL and cloud == 'scan':
                continue                       # no virtual-scan map and no single-scan landmarks at Bodleian
            src = CC.map_dir(SPEC, site, f'v5{cloud}')
            dst = map_dir(site, cloud)
            if not (src / 'landmarks.npz').exists():
                raise FileNotFoundError(src)
            dst.mkdir(parents=True, exist_ok=True)
            if not (dst / 'landmarks.npz').exists():
                shutil.copy2(src / 'landmarks.npz', dst / 'landmarks.npz')
                (dst / '.built').write_text((src / '.built').read_text())
            print(dst, flush=True)


# ---- landmarks -----------------------------------------------------------------------------------------------------
def lm_raw(cloud: str, uid: str, cap_corners: int | None = None):
    """Query landmarks of front-end C in the scan frame (not levelled): xyz, |score|, size, tag. cap_corners: keep the
    objects and the strongest cap_corners corners (earlier views of the accumulated query)."""
    xs, ss, zs, tg = [], [], [], []
    for tag, det in enumerate(('objects', 'topview@r03')):
        z = B.load_lm(det, cloud, uid)
        if z is None:
            raise FileNotFoundError(f'{det} {cloud} {uid}')
        x, s_, sz = np.asarray(z['xyz'], np.float64).reshape(-1, 3), np.abs(z['score']), np.asarray(z['size'])
        if tag == 1 and cap_corners is not None and len(x) > cap_corners:
            k = np.sort(np.argsort(-s_, kind='stable')[:cap_corners])
            x, s_, sz = x[k], s_[k], sz[k]
        xs.append(x), ss.append(s_), zs.append(sz), tg.append(np.full(len(x), tag, np.int8))
    return np.concatenate(xs), np.concatenate(ss).astype(np.float32), np.concatenate(zs).astype(np.float32), \
        np.concatenate(tg)


def to_lm(x, s_, sz, tg):
    from ellipse_recog.landmarks.base import Landmarks
    return Landmarks(np.asarray(x, np.float32), np.asarray(s_, np.float32), np.asarray(sz, np.float32), {}, SPEC, 0.0,
                     np.asarray(tg, np.int8))


def up_rotation(uid: str) -> np.ndarray:
    return B.level_rotation(np.load(B.OUT / 'chain' / f'{uid}.npz')['up'])


# ---- map-only step on the TLS map -----------------------------------------------------------------------------------
def map_views(wd: Path):
    """Single views: the map landmarks that each viewpoint's virtual submap observed (stored observations), as the
    car map keyframes (place_bg.views)."""
    z = np.load(wd / 'landmarks.npz')
    kf, ok, ow = z['keyframes'], z['obs_kf'], z['obs_owner']
    o = np.argsort(ok, kind='stable')
    ends = np.searchsorted(ok[o], np.arange(len(kf) + 1))
    return z, [(np.unique(ow[o[ends[j]:ends[j + 1]]]), kf[j]) for j in range(len(kf))]


def walk_windows(eyes: np.ndarray):
    """Earlier views of each viewpoint for the accumulated map views (design decision, docs/spires_final.md 3.2): a
    virtual walk back from the viewpoint over the nodes of the 5 m grid on the same floor (a node = a viewpoint: a
    free floor with 2.2 m above it; height step below NB_DZ). The walk goes straight while the next node exists and
    turns left or right (left first) when it does not; it never visits a node twice and ends at LMAX of path or
    where no node is left. Of the four start directions (-x, -y, +x, +y) the longest walk is kept (first on ties).
    The earlier views are the nodes at STEP, 2 STEP, ... of path (10, 20, ..., 60 m), as the car window. Map only:
    no query, no trajectory, no ground truth."""
    from scipy.spatial import cKDTree
    tr = cKDTree(eyes[:, :2])
    nmax = int(round(LMAX / GRID))
    every = int(round(STEP / GRID))

    def node(cur, d):
        tgt = eyes[cur, :2] + GRID * np.asarray(d, float)
        cand = [i for i in tr.query_ball_point(tgt, 1.0) if abs(eyes[i, 2] - eyes[cur, 2]) < NB_DZ]
        return min(cand, key=lambda i: abs(eyes[i, 2] - eyes[cur, 2])) if cand else None

    out = []
    for j in range(len(eyes)):
        best = []
        for d0 in ((-1, 0), (0, -1), (1, 0), (0, 1)):
            cur, d, seen, path = j, d0, {j}, []
            for _ in range(nmax):
                nxt = None
                for dd in (d, (-d[1], d[0]), (d[1], -d[0])):        # straight, left, right
                    c = node(cur, dd)
                    if c is not None and c not in seen:
                        nxt, d = c, dd
                        break
                if nxt is None:
                    break
                seen.add(nxt)
                path.append(nxt)
                cur = nxt
            chain = path[every - 1::every]
            if len(chain) > len(best):
                best = chain
        out.append(best)
    return out


def tls_raw(site: str, cloud: str):
    """Raw detections of every viewpoint (the virtual submaps / scans that built the map), site frame, per view."""
    import cand_cover as CC
    per = []
    for tag, det in enumerate(('objects', 'topview@r03')):
        z = CC.tls_map(det, site, f'v5{cloud}')
        per.append((z['xyz'].astype(np.float64), np.abs(z['score']).astype(np.float32),
                    np.asarray(z['size'], np.float32), z['view'].astype(np.int64), tag))
    return per


def raw_view(per, j, eye, cap=None):
    xs, ss, zs, tg = [], [], [], []
    for x, s_, sz, v, tag in per:
        k = np.flatnonzero(v == j)
        if tag == 1 and cap is not None and len(k) > cap:
            k = np.sort(k[np.argsort(-s_[k], kind='stable')[:cap]])
        xs.append(x[k] - eye), ss.append(s_[k]), zs.append(sz[k]), tg.append(np.full(len(k), tag, np.int8))
    return np.concatenate(xs), np.concatenate(ss), np.concatenate(zs), np.concatenate(tg)


def cmd_mapstep(a):
    sites = (*DEV, BL) if a.cloud == 'sub' else DEV
    for site in sites:
        mode = 'acc' if a.acc else 'single'
        out = STATS / f'{site}_{a.cloud}_{mode}.npz'
        if out.exists():
            continue
        wd = map_dir(site, a.cloud)
        m = make(top=50)
        t0 = time.perf_counter()
        m.load_map(wd)
        t_load = time.perf_counter() - t0
        z, V = map_views(wd)
        eyes = z['keyframes'][:, :3, 3]
        win = walk_windows(eyes) if a.acc else [[] for _ in V]
        per = tls_raw(site, a.cloud) if a.acc else None
        rows = []
        t1 = time.perf_counter()
        for j, (idx, T) in enumerate(V):
            if a.acc:      # the raw detections of the viewpoint (all) and of its earlier views (objects + 64 corners)
                parts = [raw_view(per, j, eyes[j])]
                for k in win[j]:
                    pk = raw_view(per, k, eyes[j], CAP)
                    if sum(len(q[0]) for q in parts) + len(pk[0]) > MAXQ:
                        break
                    if len(pk[0]):
                        parts.append(pk)
                parts = [q for q in parts if len(q[0])]
                if not parts or sum(len(q[0]) for q in parts) < 10:
                    continue
                x, s_, sz, tg = (np.concatenate([q[i] for q in parts]) for i in range(4))
                ends = np.cumsum([len(q[0]) for q in parts])
                views = [(int(e - len(q[0])), int(e)) for q, e in zip(parts, ends)]
            else:
                if len(idx) < 10:
                    continue
                x = (z['xyz'][idx].astype(np.float64) - T[:3, 3]) @ T[:3, :3]
                s_, sz, tg = z['saliency'][idx], z['size'][idx], z['tag'][idx].astype(np.int8)
                views = [(0, len(x))]
            lm = to_lm(x, s_, sz, tg)
            m._frame_uid = f'sf_{site}_{a.cloud}_{mode}_{j}'
            m.query_views = views if len(views) > 1 else None
            try:
                d = m._localize_vote(np.asarray(x, np.float64), lm, {}).debug
            finally:
                m.query_views = None
            if 'lm_score' not in d:
                continue
            sc, t = np.asarray(d['lm_score'], float), np.asarray(d['lm_t'], float).reshape(-1, 3)
            rows.append(dict(view=j, n=len(x), nv=len(views), pos=eyes[j].copy(), score=sc, t=t,
                             obj=np.asarray(d.get('lm_obj', np.full(len(sc), np.nan)), float)))
        dt = time.perf_counter() - t1
        k = 50

        def pad(v, w=None):
            return np.pad(v, (0, k - len(v)) if w is None else ((0, k - len(v)), (0, 0)), constant_values=np.nan)
        STATS.mkdir(parents=True, exist_ok=True)
        wl = np.full((len(V), int(LMAX / STEP)), -1, int)
        for j, w in enumerate(win):
            wl[j, :len(w)] = w
        np.savez(out, n_views=len(V), view=np.array([r['view'] for r in rows], int),
                 n=np.array([r['n'] for r in rows], int), nv=np.array([r['nv'] for r in rows], int),
                 pos=np.array([r['pos'] for r in rows]).reshape(-1, 3),
                 score=np.array([pad(r['score']) for r in rows]).reshape(-1, k),
                 obj=np.array([pad(r['obj']) for r in rows]).reshape(-1, k),
                 t=np.array([pad(r['t'], 3) for r in rows]).reshape(-1, k, 3), kf=eyes, window=wl)
        log = dict(site=site, cloud=a.cloud, mode=mode, views=len(V), run=len(rows), load_s=t_load, query_s=dt,
                   walk_views_median=float(np.median([len(w) for w in win])) if a.acc else 0.0)
        with open(STATS / 'mapstep_log.jsonl', 'a') as f:
            f.write(json.dumps(log) + '\n')
        print(json.dumps(log), flush=True)
        del m
        gc.collect()


# ---- queries -------------------------------------------------------------------------------------------------------
def queries(split: str) -> pd.DataFrame:
    """Query rows (uid, sequence, site, scan, env); 'bod' = Bodleian Library 02 (opened site)."""
    if split == 'bod':
        d = pd.read_csv(FAIR / 'items.csv')
        lab = pd.read_csv(FAIR / 'labels.csv')[['uid', 'env']]
        return d.merge(lab, on='uid', how='left').reset_index(drop=True)
    return E.queries(split)


def views_table(split: str) -> pd.DataFrame:
    return pd.read_csv(FAIR / 'items_views.csv') if split == 'bod' else B.views_items(split)


def jobs(split: str, Q: pd.DataFrame):
    """(form, map site, query rows): own map and control maps. tune / val: both other development sites (Bc = the
    control of the stored rows, tls_e2e.OTHER; Bc2 the remaining site). bod: own map, the three development maps;
    the development tuning queries against the Bodleian map are the split 'tune_on_bod'."""
    out = []
    if split == 'bod':
        out.append(('own', BL, Q))
        out += [(f'on_{s}', s, Q) for s in DEV]
        return out
    for site, g in Q.groupby('site'):
        out.append(('own', site, g))
        out.append(('Bc', E.OTHER[site], g))
        out.append(('Bc2', OTHER2[site], g))
    return out


def cmd_queries(a):
    import torch
    from spires_e2e import _frame
    split = 'tune' if a.split == 'tune_on_bod' else a.split
    Q = queries(split)
    if a.limit:
        Q = Q.groupby('site', group_keys=False).head(a.limit)
    mode = 'acc' if a.acc else 'single'
    out = RES / f'{a.split}_{a.cloud}_{mode}.pkl'
    if out.exists() and not a.limit:
        print('exists', out)
        return
    hz = {}
    if a.acc:
        if a.cloud != 'sub':
            raise ValueError('the accumulated query uses the 1 s submaps')
        hz = E._horizon_grow(Q, views_table(split), LMAX, STEP)
        odo = {s: B.odometry(s) for s in Q['sequence'].unique()}
    J = [('on_bl', BL, Q)] if a.split == 'tune_on_bod' else jobs(split, Q)
    rows = []
    for form, ms, g in J:
        m = make()
        m.load_map(map_dir(ms, a.cloud))
        provider = {}
        m.extract = lambda frame: provider[frame.uid]
        for r in g.itertuples():
            Rq = up_rotation(r.uid)
            parts = [lm_raw(a.cloud, r.uid)]
            used = 1
            if a.acc:
                Tq = odo[r.sequence]['T'][int(r.scan)]
                for vu, vs in hz[r.uid][1]:
                    Tqv = np.linalg.inv(Tq) @ odo[r.sequence]['T'][vs]
                    x, s_, sz, tg = lm_raw('sub', vu, CAP)
                    if sum(len(p[0]) for p in parts) + len(x) > MAXQ:
                        break                   # room of the group kernel: older views dropped (as lc.Accum)
                    if len(x):
                        parts.append((x @ Tqv[:3, :3].T + Tqv[:3, 3], s_, sz, tg))
                        used += 1
            x, s_, sz, tg = (np.concatenate([p[i] for p in parts]) for i in range(4))
            x = x @ Rq.T
            provider[r.uid] = to_lm(x, s_, sz, tg)
            ends = np.cumsum([len(p[0]) for p in parts])
            views = [(int(e - len(p[0])), int(e)) for p, e in zip(parts, ends) if len(p[0])]
            m.query_views = views if len(views) > 1 else None
            t0 = time.perf_counter()
            est = m.localize(_frame(r.uid), None)
            dt = time.perf_counter() - t0
            m.query_views = None
            d = est.debug
            has = 'lm_score' in d and est.T_map_lidar is not None
            pick = int(d['lm_pick']) if has else None
            T = None
            if has:
                L4 = np.eye(4)
                L4[:3, :3] = Rq
                T = np.asarray(est.T_map_lidar) @ L4          # pose of the scan frame in the map
            rows.append(dict(
                split=a.split, cloud=a.cloud, mode=mode, form=form, map_site=ms, uid=r.uid, sequence=r.sequence,
                site=r.site, env=r.env, n=len(x), n_obj=int((tg == 0).sum()), n_cor=int((tg == 1).sum()),
                n_views=len(views),
                s=float(np.asarray(d['lm_score'])[pick]) if has else np.nan,
                g=float(d['lm_margin']) if has else np.nan,
                o=float(np.asarray(d['lm_obj'])[pick]) if has and 'lm_obj' in d else np.nan,
                pick=pick, T=T, lm_t=np.asarray(d['lm_t']) if has else None,
                lm_score=np.asarray(d['lm_score']) if has else None,
                lm_obj=np.asarray(d['lm_obj']) if has and 'lm_obj' in d else None,
                group_t=np.asarray(d['group_t']) if 'group_t' in d else None,
                group_count=np.asarray(d['group_count']) if 'group_count' in d else None,
                t_wall=dt, t_backend=est.timing.get('backend_s'), t_lm=est.timing.get('lmrule_s')))
        print(f'{a.split} {a.cloud} {mode} {form} on {ms}: {len(g)} queries', flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()
    RES.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_pickle(out if not a.limit else RES / f'smoke_{a.split}_{a.cloud}_{mode}.pkl')
    print(f'{len(df)} rows, wall median {1e3 * df.t_wall.median():.2f} ms', flush=True)


# ---- full chain run time --------------------------------------------------------------------------------------------
def cmd_timing(a):
    """Full chain per query on a sample of tuning queries (scans read from the dataset, 1 s submap by the scan-to-scan
    GICP chain, levelling with the IMU, objects + top-view corners with the bench detectors, engine and the count
    check, decision): wall time per stage. Answers are not used."""
    import small_gicp
    import torch
    from spires_e2e import _frame
    from ellipse_recog.spires_submap import DOWNSAMPLE, MAX_CORR, imu_rotation
    Q = queries('tune').sample(n=a.n, random_state=0).reset_index(drop=True)
    items = B.items().drop_duplicates('uid').set_index('uid')
    rows = []
    for site, g in Q.groupby('site'):
        m = make()
        m.load_map(map_dir(site, 'sub'))
        provider = {}
        m.extract = lambda frame: provider[frame.uid]
        det_o = B.detector('objects', 'mobile')[1]
        det_t = B.detector('topview@r03', 'mobile')[1]
        from ellipse_recog.landmarks.frontend_cuda import FrontendCuda
        fe = FrontendCuda(objects=dict(B.OBJECTS_FROZEN), topview=dict(B.VARIANTS['topview@r03']))
        fe.run([np.random.default_rng(0).uniform(-30, 30, (50000, 3)).astype(np.float32)])     # warm-up
        for r in g.itertuples():
            row = dict(items.loc[r.uid])
            s = B.seq(row['sequence'])
            k = int(row['scan'])
            st_ = s.times
            idx = [j for j in range(k, -1, -1) if st_[k] - st_[j] <= B.SUB_SPAN_S + 1e-6][::-1]
            t0 = time.perf_counter()
            pts = {j: s.points(j).astype(np.float64) for j in idx}          # reading the scans (I/O, not counted)
            up = s.up_lidar(st_[k])
            t1 = time.perf_counter()
            # 1 s submap: scan-to-scan GICP over the window (as spires_submap.chain), joined, levelled with the IMU
            T, t_prev = {k: np.eye(4)}, np.zeros(3)
            steps = []
            for j in idx[::-1][1:]:
                nxt = idx[idx.index(j) + 1]
                init = np.eye(4)
                init[:3, :3] = imu_rotation(s, st_[j], st_[nxt])
                init[:3, 3] = t_prev
                ts = time.perf_counter()
                rr = small_gicp.align(pts[nxt], pts[j], init, registration_type='GICP',
                                      downsampling_resolution=DOWNSAMPLE, max_correspondence_distance=MAX_CORR,
                                      num_threads=2, max_iterations=30)
                steps.append(time.perf_counter() - ts)
                rel = np.asarray(rr.T_target_source)
                t_prev = rel[:3, 3]
                T[j] = T[nxt] @ rel
            p = np.concatenate([pts[j] @ T[j][:3, :3].T + T[j][:3, 3] for j in idx])
            R = B.level_rotation(up)
            pl = p @ R.T
            t2 = time.perf_counter()
            xo, so, zo, _ = det_o(pl)
            t3 = time.perf_counter()
            xt, st, _, _ = det_t(pl)
            t4 = time.perf_counter()
            x = np.concatenate([xo, xt])
            tg = np.r_[np.zeros(len(xo), np.int8), np.ones(len(xt), np.int8)]
            provider[r.uid] = to_lm(x, np.abs(np.r_[so, st]), np.r_[zo, np.zeros(len(xt))], tg)
            est = m.localize(_frame(r.uid), None)
            t5 = time.perf_counter()
            # the GPU front-end of the cars (frontend_cuda) on the same levelled submap, same detector values (the
            # answers above use the bench detectors; the GPU landmarks are only counted and timed)
            tg0 = time.perf_counter()
            og = fe.run([np.ascontiguousarray(pl, np.float32)])
            tg1 = time.perf_counter()
            rows.append(dict(gpu_frontend_s=tg1 - tg0, n_obj_gpu=len(og['objects'][0]), n_cor_gpu=len(og['topview'][0]),
                             n_obj=len(xo), n_cor=len(xt),
                             uid=r.uid, site=site, n_scans=len(idx), n_points=len(p), read_s=t1 - t0,
                             submap_s=t2 - t1, gicp_step_s=float(np.mean(steps)) if steps else 0.0,
                             objects_s=t3 - t2, topview_s=t4 - t3, engine_decision_s=t5 - t4,
                             backend_s=est.timing.get('backend_s'), lm_s=est.timing.get('lmrule_s'),
                             n_lm=len(x)))
        del m
        gc.collect()
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    (SF / 'timing').mkdir(parents=True, exist_ok=True)
    df.to_csv(SF / 'timing' / 'chain.csv', index=False)
    print(df.describe().to_string(), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['prep', 'mapstep', 'queries', 'timing'])
    ap.add_argument('--cloud', default='sub', choices=['sub', 'scan'])
    ap.add_argument('--acc', action='store_true')
    ap.add_argument('--split', default='tune', choices=['tune', 'val', 'bod', 'tune_on_bod'])
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--n', type=int, default=150)
    a = ap.parse_args()
    {'prep': cmd_prep, 'mapstep': cmd_mapstep, 'queries': cmd_queries, 'timing': cmd_timing}[a.cmd](a)


if __name__ == '__main__':
    main()
