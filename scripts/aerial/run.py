"""Place recognition of drone images in the map with the shared engine (one run = one result file).

    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python \
        scripts/aerial/run.py --run-id aerial-msb-known-tune --map msb --half 400 --variant seg_roof \
        --config configs/aerial/e2d_known.toml --part tune [--strip 3] [--exclude-flight]

The query is the landmark set of one image (or of a strip of 2 k + 1 processed images joined with the
image-to-image motion) in metres at the assumed height (config [run] height); ``scale_sigma`` from the config
(0: unknown scale). The engine never sees the truth. Found = within found_m and found_deg of the true pose
(config [run]); also reported at 5 m and 25 m; wrong place = answered more than 50 m from the truth.
``--exclude-flight`` removes the map landmarks around the whole flight: every query is then not in the map.

Output: data/work/demos/aerial/results/<run id>.csv (one row per query) and summary.json;
debug files data/work/demos/aerial/debug/<run id>/<frame>.npz for figures.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import tomllib

import numpy as np
import pandas as pd

from ellipse_recog.aerial import maps as MP
from ellipse_recog.aerial import queries as Q
from ellipse_recog.aerial.data import OUT, Frames, Mount
from ellipse_recog.core.engine import Engine, config_from_dict, limit_gpu_memory
from ellipse_recog.core.types import LandmarkSet, Result

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_config(path):
    c = tomllib.load(open(path, 'rb'))
    eng = dict(c.get('engine', {}))
    extra = eng.pop('extra', {})
    cfg = config_from_dict(eng)
    cfg.extra.update(extra)
    return cfg, c.get('run', {})


def part_frames(F, part, cache_frames):
    sp = tomllib.load(open(f'{REPO}/configs/aerial/split.toml', 'rb'))['split']
    e = F.enu[cache_frames, 0] * sp['ax'] + F.enu[cache_frames, 1] * sp['ay']
    if part == 'tune':
        return cache_frames[e < sp['line'] - sp['margin']]
    if part == 'report':
        return cache_frames[e > sp['line'] + sp['margin']]
    return cache_frames


def errors(R, t, R_true, t_true):
    te = float(np.hypot(*(np.asarray(t)[:2] - t_true)))
    a = math.atan2(R[1, 0], R[0, 0]) - math.atan2(R_true[1, 0], R_true[0, 0])
    return te, abs((math.degrees(a) + 180) % 360 - 180)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-id', required=True)
    ap.add_argument('--map', default='msb')
    ap.add_argument('--half', type=float, default=400.0)
    ap.add_argument('--variant', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--part', default='tune', choices=['tune', 'report', 'all'])
    ap.add_argument('--strip', type=int, default=0)
    ap.add_argument('--strip-oracle', action='store_true', help='ORACLE diagnosis: join the strip with the true '
                    'relative poses of its images (never a method)')
    ap.add_argument('--every', type=int, default=2)
    ap.add_argument('--exclude-flight', action='store_true')
    ap.add_argument('--notinmap-radius', type=float, default=0.0,
                    help='not-in-map test: per query, the map without the landmarks within this distance of the '
                         'nadir points of the query images (a map per query)')
    ap.add_argument('--backend', default='core', choices=['core', 'cuda_tri'],
                    help="core: core/engine.py; cuda_tri: the CUDA triple reference (aerial/tri_gpu.py)")
    ap.add_argument('--map-select', default=None, help='stop list of cuda_tri, e.g. cap_random:0.2')
    ap.add_argument('--count-variant', default=None, help='a det variant counted instead of the triple landmarks '
                    '(query and map; its own detector gives the map directions; option of 2026-11-23)')
    ap.add_argument('--count-map-variant', default=None, help='map side of the count set (default: --count-variant)')
    ap.add_argument('--map-take', type=int, default=0, help='neighbours of the map pool (default: the query take)')
    ap.add_argument('--map-dir', default=None, help='detector whose dir1 gives the map directions (same points; options dir_filter_deg / dir_count_deg of cuda_tri)')
    ap.add_argument('--distractors', type=float, default=0.0,
                    help='km2 of map: the real satellite landmarks plus mirrored, turned copies (aerial/distractors.py; '
                         'cost and chance answers only)')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--gpu-gb', type=float, default=8.0)
    ap.add_argument('--debug', type=int, default=40)
    a = ap.parse_args()
    if not a.run_id.startswith(('aerial-', 'ft-', 'ob-')):  # ft-: night 2026-11-23 (features); ob-: 2026-11-24 (objects)
        raise SystemExit('run ids start with aerial- or ft-')
    limit_gpu_memory(a.gpu_gb)
    cfg, run = load_config(a.config)
    height = float(run.get('height', 80.0))
    scale_sigma = float(run.get('scale_sigma', 0.0))
    found_m, found_deg = float(run.get('found_m', 10.0)), float(run.get('found_deg', 5.0))
    wrong_m = float(run.get('wrong_m', 50.0))
    jitter = run.get('scale_jitter')                 # [lo, hi]: query multiplied by a log-uniform factor
    height_source = run.get('height_source', 'nominal')   # 'nominal': the assumed height; 'rangefinder': measured
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    var = V[a.variant]
    F, M = Frames(), Mount.load()
    cf = Q.cached_frames()
    frames = part_frames(F, a.part, cf)[::a.every]
    if a.limit:
        frames = frames[:a.limit]
    allf = list(cf)
    motion = Q.motion_table() if a.strip else None
    mp = MP.build_map(a.map, a.half, V)
    if a.exclude_flight:
        fl = F.enu[cf, :2]
        lo, hi = fl.min(0) - 150, fl.max(0) + 150
        keep = ~((mp.x[:, 0] > lo[0]) & (mp.x[:, 0] < hi[0]) & (mp.x[:, 1] > lo[1]) & (mp.x[:, 1] < hi[1]))
        mp = LandmarkSet(mp.x[keep], meta={**mp.meta, 'excluded_flight_box': [*lo, *hi]})
    t0 = time.time()
    from ellipse_recog.core.engine import map_key
    import hashlib
    lift3 = cfg.dim == 3                              # triples with gravity: 3D points with z = 0 (levelled image)
    if lift3:
        mp = LandmarkSet(np.c_[mp.x, np.zeros(len(mp))], kind=mp.kind, meta=mp.meta)
    sel = None
    if a.map_select:
        rule, drop = a.map_select.split(':')
        sel = dict(rule=rule, drop=float(drop))

    mdir = None
    use_dir = float(cfg.extra.get('dir_filter_deg', 0) or 0) > 0 or float(cfg.extra.get('dir_count_deg', 0) or 0) > 0
    if a.map_dir:                                     # directions of the map landmarks (option of 2026-11-23)
        from ellipse_recog.aerial.satmap import map_dirs
        mdir = map_dirs(a.map, a.half, a.map_dir)
        assert len(mdir) == len(mp), 'map directions must match the map points'

    cmap = cdir = cvar = None
    if a.count_variant:                               # the count set: map points of the same box, their directions
        from ellipse_recog.aerial.satmap import map_dirs
        cvar = V[a.count_variant]
        cmv = a.count_map_variant or a.count_variant  # the map side of the count set (default: the same variant)
        cname = ('sat_' if a.map.startswith('sat_') else 'big_') + cmv
        cm = MP.build_map(cname, a.half, V)
        cmap = cm.x
        cdir = map_dirs(cname, a.half, V[cmv].get('det', 'self')) if use_dir else None   # union: its own

    def make_engine(m, tuples=None, hashes=None, md=None, cx=None, cd=None):
        if a.backend == 'cuda_tri':
            from ellipse_recog.aerial.tri_gpu import TriGpuEngine
            return TriGpuEngine(m.x, cfg, map_select=sel, tuples=tuples, hashes=hashes,
                                map_dir=mdir if md is None else md, count_x=cmap if cx is None else cx,
                                count_dir=cdir if cd is None else cd)
        return Engine(m, cfg, tuples=tuples, hashes=hashes)
    part = centres = cell = None
    if a.distractors:                                 # the real part plus mirrored copies (chance answers only)
        from ellipse_recog.aerial import distractors as DS
        box = mp.meta['box']
        xu, part, centres, cell = DS.copies(mp.x, box, a.distractors)
        dkey = hashlib.sha1(json.dumps([a.map, a.distractors, map_key(cfg)], sort_keys=True,
                                       default=str).encode()).hexdigest()[:12]
        dpath = f'{OUT}/maps/distract_{a.map}_{int(a.distractors)}_{dkey}.npz'
        if os.path.exists(dpath):
            z = np.load(dpath)
            tu, hu = z['tuples'], z['hashes']
        else:
            tu, hu = DS.union_tuples(xu, part, cfg)
            os.makedirs(os.path.dirname(dpath), exist_ok=True)
            np.savez(dpath, tuples=tu, hashes=hu)
        km2_real = mp.meta['km2']
        mp = LandmarkSet(xu, meta={**mp.meta, 'km2': len(centres) * cell[0] * cell[1] / 1e6, 'copies': len(centres) - 1,
                                   'km2_real': km2_real})
        eng = make_engine(mp, tu, hu)
        del tu, hu
    cfg_map = cfg                                     # map tuples: --map-take builds them with more neighbours than
    if a.map_take:                                    # the query pool uses (option of 2026-11-23; cuda_tri)
        import copy
        cfg_map = copy.deepcopy(cfg)
        cfg_map.take = int(a.map_take)
    key = hashlib.sha1(json.dumps([a.map, a.half, a.exclude_flight, map_key(cfg_map)], sort_keys=True,
                                  default=str).encode()).hexdigest()[:12]
    mpath = f'{OUT}/maps/{a.map}_h{int(a.half)}_{key}.npz'
    if a.distractors:
        pass
    elif a.map.startswith('big_') and a.backend == 'cuda_tri':
        # real larger map: tuples built block by block (aerial/blocktuples.py), cached per map, box and rule
        bpath = f'{OUT}/maps/{a.map}_h{int(a.half)}_{key}_blocks.npz'
        if os.path.exists(bpath):
            z = np.load(bpath)
            tu, hu = z['tuples'], z['hashes']
        else:
            from ellipse_recog.aerial.blocktuples import block_tuples
            tu, hu = block_tuples(mp.x, cfg_map, log=lambda s: print(s, flush=True))
            os.makedirs(os.path.dirname(bpath), exist_ok=True)
            np.savez(bpath, tuples=tu, hashes=hu)
        eng = make_engine(mp, tu, hu)
        del tu, hu
    elif a.backend == 'core' and os.path.exists(mpath) and len(mp) > 20000:   # large maps: tuples built once
        eng = Engine.load(mpath, cfg)
    elif a.map_take and a.backend == 'cuda_tri':
        from ellipse_recog.core.tuples import map_tuples
        tu, hu = map_tuples(np.asarray(mp.x, np.float64), None, cfg_map)
        eng = make_engine(mp, tu, hu)
        del tu, hu
    else:
        eng = make_engine(mp)
        if a.backend == 'core' and len(mp) > 20000 and not a.distractors:
            eng.save(mpath)
    build_s = time.time() - t0
    if a.backend == 'core':
        eng.warmup()
        map_bytes = int(eng.map_tuples.nbytes + eng.map_hashes.nbytes + mp.x.nbytes)
        n_tuples = len(eng.map_tuples)
    else:
        map_bytes, n_tuples = eng.map_bytes, eng.n_tuples
    print(f'{a.run_id}: map {len(mp)} landmarks, {n_tuples} tuples, {map_bytes / 1e6:.1f} MB '
          f'({map_bytes / 1e6 / mp.meta["km2"]:.3f} MB/km2), build {build_s:.1f} s; {len(frames)} queries', flush=True)
    dbg_dir = f'{OUT}/debug/{a.run_id}'
    os.makedirs(dbg_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    dbg = set(rng.choice(len(frames), size=min(a.debug, len(frames)), replace=False).tolist())
    rows = []
    in_map = not a.exclude_flight and not a.notinmap_radius
    from scipy.spatial import cKDTree
    mtree = cKDTree(mp.x[:, :2]) if a.notinmap_radius else None
    ctree = cKDTree(cmap[:, :2]) if (a.notinmap_radius and cmap is not None) else None
    for k, i in enumerate(frames):
        tq = time.perf_counter()
        if a.strip:
            j = allf.index(i)
            fs = allf[max(0, j - a.strip):j + a.strip + 1]
            if a.strip_oracle:                       # ORACLE: the true relative poses join the strip
                r_ = Q.strip_points_oracle(fs, int(i), var, F, M, with_dir=use_dir)
                q, sc, kind, nf = r_[:4]
                qdir = r_[4] if use_dir else None
            elif use_dir:
                q, sc, kind, nf, qdir = Q.strip_points(fs, int(i), var, motion, with_dir=True)
            else:
                q, sc, kind, nf = Q.strip_points(fs, int(i), var, motion)
        else:
            q, sc, kind = Q.frame_points(int(i), var)
            qdir = Q.frame_dirs(int(i), var) if use_dir else None
            nf = 1
            fs = [int(i)]
        cq = cqd = None
        if cvar is not None:                          # the count set of the query (same frames, same scaling below)
            if a.strip:
                r_ = (Q.strip_points_oracle(fs, int(i), cvar, F, M, with_dir=use_dir) if a.strip_oracle else
                      Q.strip_points(fs, int(i), cvar, motion, with_dir=use_dir))
                cq, cqd = r_[0], (r_[4] if use_dir else None)
            else:
                cq = Q.frame_points(int(i), cvar)[0]
                cqd = Q.frame_dirs(int(i), cvar) if use_dir else None
        t_front = time.perf_counter() - tq
        R_true, t_true, s_true = F.true_similarity(int(i), M, height)
        q_factor = 1.0                                # metres at the assumed height -> query units (figures only)
        if height_source == 'rangefinder':           # height above ground measured on board (LiDAR range)
            f = float(F.agl[i]) / height
            q = q * f
            s_true = s_true / f
            q_factor *= f
            if cq is not None:
                cq = cq * f
        if jitter is not None:                       # unknown scale: the query in arbitrary units
            f = float(np.exp(np.random.default_rng(int(i)).uniform(np.log(jitter[0]), np.log(jitter[1]))))
            q = q * f
            s_true = s_true / f
            q_factor *= f
            if cq is not None:
                cq = cq * f
        if lift3:
            q = np.c_[q, np.zeros(len(q))] if len(q) else np.zeros((0, 3))
        qs = LandmarkSet(q if len(q) else np.zeros((0, cfg.dim)), scale_sigma=scale_sigma)
        if use_dir:
            qs.meta['dir'] = np.asarray(qdir, np.float64) if len(q) else np.zeros(0)
        if cq is not None:
            qs.meta['count_x'] = np.c_[cq, np.zeros(len(cq))] if lift3 else cq
            qs.meta['count_dir'] = np.asarray(cqd, np.float64) if cqd is not None else np.full(len(cq), np.nan)
        e = eng
        if a.notinmap_radius:                        # the map without the place of this query
            near = set()
            for f_ in fs:
                near.update(mtree.query_ball_point(F.enu[f_, :2], a.notinmap_radius))
            keep = np.setdiff1d(np.arange(len(mp)), np.fromiter(near, int, len(near)))
            cx = cd = None
            if cmap is not None:                     # the count set without the place as well
                cnear = set()
                for f_ in fs:
                    cnear.update(ctree.query_ball_point(F.enu[f_, :2], a.notinmap_radius))
                ck = np.setdiff1d(np.arange(len(cmap)), np.fromiter(cnear, int, len(cnear)))
                cx, cd = cmap[ck], (None if cdir is None else cdir[ck])
            e = make_engine(LandmarkSet(mp.x[keep], meta=mp.meta), md=None if mdir is None else mdir[keep], cx=cx,
                            cd=cd) if len(keep) >= 4 else None
        t1 = time.perf_counter()
        if len(q) < 4 or e is None:
            res = Result(n=len(q))
        else:
            res = e.localize(qs)
        t_eng = time.perf_counter() - t1
        answered = bool(res.accepted and res.R is not None)
        te = re = np.nan
        if answered:
            te, re = errors(res.R, res.t, R_true, t_true)
        g = res.groups or {}
        gc = np.asarray(g.get('count', []))
        gcg = np.asarray(g.get('count_geo', gc))
        true_rank = -1
        true_count = wrong_count = true_count_geo = wrong_count_geo = 0   # diagnosis (truth): per-group counts
        if len(gc):
            for jg in range(len(gc)):
                tj, rj = errors(g['R'][jg], g['t'][jg], R_true, t_true)
                if tj <= found_m and rj <= found_deg and true_rank < 0:
                    true_rank = jg
                    true_count, true_count_geo = int(gc[jg]), int(gcg[jg])
                if tj > wrong_m:
                    wrong_count, wrong_count_geo = max(wrong_count, int(gc[jg])), max(wrong_count_geo, int(gcg[jg]))
        row = dict(run=a.run_id, frame=int(i), part=a.part, in_map=in_map, n=len(q), frames=nf, answered=answered,
                   te=te, re=re, s_est=float(res.s) if answered else np.nan, s_true=s_true,
                   found=bool(in_map and answered and te <= found_m and re <= found_deg),
                   found_5=bool(in_map and answered and te <= 5 and re <= found_deg),
                   found_25=bool(in_map and answered and te <= 25 and re <= found_deg),
                   wrong_place=bool(answered and (not in_map or te > wrong_m)),
                   count=res.count, score=res.score, count_other=res.stats.get('count_other', np.nan),
                   candidates=res.stats.get('candidates', 0), fits=res.stats.get('fits', 0),
                   groups=res.stats.get('groups', 0), true_rank=true_rank,
                   best_count=int(gc[0]) if len(gc) else 0, log10_nfa=res.stats.get('log10_nfa', np.nan),
                   true_count=true_count, wrong_count=wrong_count, true_count_geo=true_count_geo,
                   wrong_count_geo=wrong_count_geo, candidates_dir=res.stats.get('candidates_dir', -1),
                   count_check=res.stats.get('count_check', -1),
                   engine_ms=t_eng * 1e3, front_ms=t_front * 1e3, e=F.enu[i, 0], n_=F.enu[i, 1])
        row['near'] = bool(answered and in_map and not row['found'] and not row['wrong_place'])
        if centres is not None:                       # distractor map: in which part does the answer fall?
            row['answer_part'] = DS.part_of(res.t, centres, cell) if answered else -2
            row['in_copy'] = bool(answered and row['answer_part'] != 0)
        rows.append(row)
        if k in dbg or answered:
            v = res.votes or {}
            vR = np.asarray(v.get('R', np.zeros((0, 3, 3))))
            np.savez(f'{dbg_dir}/{int(i):06d}.npz', q_x=q, q_kind=kind, frame=int(i),
                     est_R=res.R if res.R is not None else np.full((2, 2), np.nan),
                     est_t=np.asarray(res.t)[:2] if res.t is not None else np.full(2, np.nan), est_s=res.s,
                     accepted=answered, true_R=R_true, true_t=t_true, true_s=s_true,
                     matches=res.matches if res.matches is not None else np.zeros((0, 2), int),
                     group_t=np.asarray(g.get('t', np.zeros((0, 2))))[:, :2] if len(gc) else np.zeros((0, 2)),
                     group_R=np.asarray(g.get('R', np.zeros((0, 2, 2))))[:, :2, :2] if len(gc) else np.zeros((0, 2, 2)),
                     group_s=np.asarray(g.get('s', np.zeros(0))), group_count=gc,
                     vote_t=np.asarray(v.get('t', np.zeros((0, 2))))[:, :2],
                     vote_yaw=np.arctan2(vR[:, 1, 0], vR[:, 0, 0]) if len(vR) else np.zeros(0),
                     vote_group=np.asarray(v.get('group', np.zeros(0))), strip=a.strip, height=height,
                     q_factor=q_factor)
        if k % 25 == 0:
            df = pd.DataFrame(rows)
            print(f'{k}/{len(frames)} found {df.found.sum()} near {df.near.sum()} wrong {df.wrong_place.sum()} '
                  f'{time.time() - t0:.0f} s', flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(f'{OUT}/results', exist_ok=True)
    df.to_csv(f'{OUT}/results/{a.run_id}.csv', index=False)
    s = dict(run=a.run_id, map=a.map, half_m=a.half, km2=mp.meta['km2'], map_landmarks=len(mp),
             map_tuples=int(n_tuples), map_mb=map_bytes / 1e6, backend=a.backend, map_mb_per_km2=map_bytes / 1e6 / mp.meta['km2'],
             variant=a.variant, config=os.path.basename(a.config), part=a.part, strip=a.strip, in_map=in_map,
             queries=len(df), found=int(df.found.sum()), found_5=int(df.found_5.sum()), found_25=int(df.found_25.sum()),
             near=int(df.near.sum()), wrong_place=int(df.wrong_place.sum()), answered=int(df.answered.sum()),
             refused=int((~df.answered).sum()), landmarks_median=float(df.n.median()),
             candidates_median=float(df.candidates.median()), engine_ms_median=float(df.engine_ms.median()),
             true_group_top=int((df.true_rank == 0).sum()), true_group_any=int((df.true_rank >= 0).sum()),
             te_median_found=float(df.te[df.found].median()) if df.found.any() else None, timing='under load',
             scale_sigma=scale_sigma, height=height,
             copies=mp.meta.get('copies', 0), in_copy=int(df['in_copy'].sum()) if 'in_copy' in df else 0)
    if 'torch' in sys.modules and sys.modules['torch'].cuda.is_initialized():   # PyTorch allocator peak (map + queries)
        s['gpu_peak_mb'] = sys.modules['torch'].cuda.max_memory_allocated() / 2 ** 20
    import resource
    s['host_peak_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024      # largest resident set (Linux: kB)
    json.dump(s, open(f'{OUT}/results/{a.run_id}.json', 'w'), indent=1)     # one file per run (parallel runs)
    import fcntl
    sp = f'{OUT}/results/summary.json'
    with open(f'{OUT}/results/summary.lock', 'w') as lk:          # several runs write the summary at the same time
        fcntl.flock(lk, fcntl.LOCK_EX)
        allsum = json.load(open(sp)) if os.path.exists(sp) else {}
        allsum[a.run_id] = s
        json.dump(allsum, open(sp + '.tmp', 'w'), indent=1)
        os.replace(sp + '.tmp', sp)
    print(json.dumps(s, indent=1))


if __name__ == '__main__':
    main()
