"""Vote with ALL candidates on a map cut into square pieces (brief "pieces", docs/sat_pieces.md).

    M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"
    /home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh shared $M scripts/aerial/pc_run.py --tag t5km_p5 \
        --half 5000 --size 5000 --B 512 --strips 0 3 [--single] [--order topk] [--build-only --pieces 0,1]

Order of work: piece by piece (load one piece, run every query of every strip mode on it, save, free). The time of a
query is the sum of its times on all pieces; the load of a piece is reported apart (with all pieces resident on the
GPU it is paid once). ``--single``: one piece = the whole map from the cached block tuples of ``scripts/aerial/run.py``
(identity control). Ground truth enters only the oracle numbers (votes and rank of the true bin, count of the fit
started from the true pose), never a step of the method. Output per piece and strip mode:
data/work/demos/aerial/pieces_runs/<tag>/s<strip>/<piece>.npz; ``scripts/aerial/pc_eval.py`` makes the per-query CSV.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import REPO, load_config, part_frames  # noqa: E402

from ellipse_recog.aerial import mapdef as MD  # noqa: E402
from ellipse_recog.aerial import pieces as PC  # noqa: E402
from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial.data import OUT, Frames, Mount  # noqa: E402

PREFIXES = (8, 32, 128, 512, 2048)                 # bins of the evaluated prefixes (those up to B are used)
EXTERNAL_QUERIES = False   # True: a driver replaced ``queries`` with the reader of another flight (dv_run.py); then a run
                           # on another map area is allowed (the query tables are no longer those of AMtown01)


def single_noflight(a, cfg, log=print):
    """The single map without the landmarks within 150 m of the flight box (run.py --exclude-flight): landmarks,
    triples (piece builder, one piece over the whole box, cached), the kept rows of the box landmarks."""
    from ellipse_recog.core.engine import map_key
    import hashlib
    x = PC.box_landmarks(a.map, a.half)
    F = Frames()
    fl = F.enu[Q.cached_frames(), :2]
    flo, fhi = fl.min(0) - 150, fl.max(0) + 150
    keep = np.flatnonzero(~((x[:, 0] > flo[0]) & (x[:, 0] < fhi[0]) & (x[:, 1] > flo[1]) & (x[:, 1] < fhi[1])))
    key = hashlib.sha1(json.dumps([a.map, float(a.half), map_key(cfg)], sort_keys=True,
                                  default=str).encode()).hexdigest()[:12]
    path = f'{PC.PIECES}/single_{a.map}_h{int(a.half)}_noflight_{key}.npz'
    if not os.path.exists(path):
        lo, hi = PC.box_of(a.map, a.half)
        x3 = PC.lift(x[keep])
        t0 = time.time()
        tu, hs = PC.piece_tuples(x3, np.zeros(len(x3), np.int64), 0, lo, hi, cfg)
        np.savez(path, tuples=tu, hashes=hs)
        log(f'map without the flight area: {len(keep)} of {len(x)} landmarks, {len(tu)} triples, {time.time() - t0:.0f} s')
    z = np.load(path)
    return x[keep], z['tuples'], z['hashes'], keep


def single_key(a, cfg):
    """Key of the cached block tuples of the single map (scripts/aerial/run.py)."""
    import hashlib
    from ellipse_recog.core.engine import map_key
    return hashlib.sha1(json.dumps([a.map, a.half, False, map_key(cfg)], sort_keys=True,
                                   default=str).encode()).hexdigest()[:12]


def queries(part: str, strips, var, height: float, height_source: str, every: int = 1, limit: int = 0,
            with_dir: bool = False, cvar: dict | None = None):
    """Query landmarks (metres, query frame) and truth of every frame and strip mode (as scripts/aerial/run.py)."""
    F, M = Frames(), Mount.load()
    cf = Q.cached_frames()
    frames = part_frames(F, part, cf)[::every]
    if limit:
        frames = frames[:limit]
    allf = list(cf)
    motion = Q.motion_table() if any(strips) else None
    out = {}
    for st in strips:
        rows = []
        for i in frames:
            qdir = None
            if st:
                j = allf.index(i)
                fs = allf[max(0, j - st):j + st + 1]
                if with_dir:
                    q, _, _, nf, qdir = Q.strip_points(fs, int(i), var, motion, with_dir=True)
                else:
                    q, _, _, nf = Q.strip_points(fs, int(i), var, motion)
            else:
                q, _, _ = Q.frame_points(int(i), var)
                qdir = Q.frame_dirs(int(i), var) if with_dir else None
                nf = 1
            cq = cqd = None
            if cvar is not None:                        # the count set of the query (option of the features work)
                if st:
                    r_ = Q.strip_points(fs, int(i), cvar, motion, with_dir=True)
                    cq, cqd = r_[0], r_[4]
                else:
                    cq, _, _ = Q.frame_points(int(i), cvar)
                    cqd = Q.frame_dirs(int(i), cvar)
                cq = np.asarray(cq, np.float64).reshape(-1, 2)
            R_true, t_true, s_true = F.true_similarity(int(i), M, height)
            if height_source == 'rangefinder':
                f = float(F.agl[i]) / height
                q = q * f
                s_true = s_true / f
                if cq is not None:
                    cq = cq * f
            rows.append(dict(frame=int(i), q=np.asarray(q, np.float64).reshape(-1, 2), frames=nf, R=np.asarray(R_true),
                             qdir=None if qdir is None else np.asarray(qdir, np.float64), cq=cq,
                             cqd=None if cqd is None else np.asarray(cqd, np.float64),
                             t=np.asarray(t_true, np.float64), s=float(s_true), e=float(F.enu[i, 0]),
                             n_=float(F.enu[i, 1])))
        out[st] = rows
    return out


def pack(results: list[dict], B: int) -> dict:
    """Per-query results of one piece as arrays (groups padded to B; count -1 = no group)."""
    Qn = len(results)
    a = dict(g_count=np.full((Qn, B), -1, np.int16), g_votes=np.zeros((Qn, B), np.int32),
             g_pairs=np.zeros((Qn, B), np.int16), g_t=np.full((Qn, B, 3), np.nan), g_head=np.full((Qn, B), np.nan,
                                                                                                    np.float32),
             g_bvotes=np.zeros((Qn, B), np.int32), g_key=np.full((Qn, B), -1, np.int64),
             g_count_geo=np.full((Qn, B), -1, np.int16))
    for k, r in enumerate(results):
        m = len(r['g_count'])
        for key in a:
            a[key][k, :m] = r[key][:B]
    for key in ('n', 'candidates', 'fits', 'bins', 'chosen', 'ms', 'ms_vote', 'ms_choose', 'ms_verify', 'gpu_peak',
                'votes_true', 'n_more', 'rank_chosen', 'oc_pairs', 'oc_count', 'oc_head', 'count_at_true',
                'n_members_list', 'n_regroup_list', 'candidates_dir'):
        a[key] = np.array([r[key] for r in results])
    for key in ('top', 'top_p', 'top_shc', 'oc_t', 'rt_idx', 'rt_p', 'rt_shc'):
        a[key] = np.stack([r[key] for r in results])
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--map', default='big_d_harris05_d5k_z19')
    ap.add_argument('--variant', default='d_harris05_d5k_z19')
    ap.add_argument('--count-variant', default=None,
                    help='count set (features work): a denser det variant with directions used only in the count, e.g. '
                         'd_harris05_d12k_ow4_z19; map and query points of that variant')
    ap.add_argument('--qvariant', default=None, help='variant of the query points (default --variant; with directions: '
                                                     'd_harris05_d5k_ow4_z19, the same points with dir1)')
    ap.add_argument('--area', default='amtown',
                    help='map definition (aerial/mapdef.py): ' + ', '.join(MD.MAPS) + '; other areas: --build-only '
                         '(the query tables of this script are those of AMtown01)')
    ap.add_argument('--half', type=float, default=None,
                    help='half width of the square map box (m); required for AMtown; none: the fixed box of the area')
    ap.add_argument('--size', type=float, default=5000.0)
    ap.add_argument('--margin', type=float, default=400.0, help='landmarks kept around a piece core (m)')
    ap.add_argument('--piece-dirs', action='store_true',
                    help='map directions per piece from the chunk files (pieces whose chunks are not all there yet are '
                         'skipped; run again later); pieces nearest the centre first')
    ap.add_argument('--overlap', type=float, default=0.0,
                    help='pieces own the triples whose first landmark lies in the core widened by this (m)')
    ap.add_argument('--config', default='configs/aerial/p3_final/tri_harris5k_cap64m.toml')
    ap.add_argument('--map-select', default='cap_random:0.2')
    ap.add_argument('--part', default='tune', choices=['tune', 'report'])   # report part: only with the lead's go
    ap.add_argument('--strips', type=int, nargs='+', default=[0, 3])
    ap.add_argument('--B', type=int, default=512)
    ap.add_argument('--order', default='stable', choices=['stable', 'topk'])
    ap.add_argument('--single', action='store_true', help='one piece = the whole map (cached block tuples)')
    ap.add_argument('--pieces', default='', help='comma list of piece ids (default: all)')
    ap.add_argument('--build-only', action='store_true')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--gpu-gb', type=float, default=16.0)
    ap.add_argument('--no-compact', action='store_true', help='verification on all candidates (check of the compaction)')
    ap.add_argument('--chooser', default='lattice', choices=['lattice', 'kernel', 'check'])
    ap.add_argument('--batch', type=int, default=64, help='groups per verification batch (at most 255)')
    ap.add_argument('--exclude-flight', action='store_true',
                    help='with --single: the map without the landmarks within 150 m of the flight box (as run.py '
                         '--exclude-flight; not-in-map control); the triples are rebuilt and cached')
    ap.add_argument('--map-dir', default=None, help='detector whose dir1 gives the map directions (features work), '
                                                    'e.g. harris05_d5k_ow4; needed by the dir_* options of the config')
    ap.add_argument('--split-single', action='store_true',
                    help='pieces from the cached triples of the single map, split by the piece of the first landmark '
                         '(check: the same triples as the single map; only the stop list and the borders differ)')
    # exact speed options (agent "speed", 2026-11-26, docs/sat_scaling.md section 9; off by default, same groups)
    ap.add_argument('--no-terms', action='store_true',
                    help='no decision terms of today\'s rule (run_piece terms=False) and no chance table per piece '
                         '(PieceEngine chance=False): the tail order of the lists reads neither; top* and rt_* are empty')
    ap.add_argument('--shared-query', action='store_true',
                    help='the query side (query triples, descriptors, key ranges, count-set tensors) once per query '
                         '(pieces.QuerySide, kept on the GPU for the run), not once per piece; its time per query is '
                         'stored as ms_query in s<strip>/queries.npz')
    a = ap.parse_args()
    area = MD.get(a.area)
    if area is MD.AMTOWN:
        if a.half is None:
            raise SystemExit('AMtown: --half is required')
        area = None                                    # AMtown: the old folders and names
    elif not a.build_only and not EXTERNAL_QUERIES:
        raise SystemExit(f'map {area.name}: only --build-only (the query tables of pc_run are those of AMtown01)')
    elif a.single or a.split_single or a.exclude_flight:
        raise SystemExit('--single, --split-single, --exclude-flight: AMtown only')
    cfg, run = load_config(a.config)
    sel = None
    if a.map_select:
        rule, drop = a.map_select.split(':')
        sel = dict(rule=rule, drop=float(drop))
    lo, hi = PC.box_of(a.map, a.half, area)
    t_start = time.time()
    log = lambda s: print(f'[{time.time() - t_start:7.1f} s] {s}', flush=True)  # noqa: E731
    if a.single:
        grid = PC.PieceGrid(lo, hi, 2 * a.half + 1.0)
        pieces = [0]
        mdir = None
    else:
        grid = PC.PieceGrid(lo, hi, a.size)
        mdir = PC.map_dir(a.map, a.half, a.size, a.margin, cfg, area) + ('_split' if a.split_single else '') \
            + (f'_o{int(a.overlap)}' if a.overlap else '')
        os.makedirs(mdir, exist_ok=True)
        pieces = [int(p) for p in a.pieces.split(',')] if a.pieces else list(range(len(grid)))
        todo = [p for p in pieces if not os.path.exists(f'{mdir}/{p:04d}.npz')]
        if todo:
            x3 = PC.lift(PC.box_landmarks(a.map, a.half, area))
            pid = grid.index(x3)
            log(f'building {len(todo)} pieces of {len(grid)} ({grid.n[0]} x {grid.n[1]}), {len(x3)} landmarks')
            single = None
            if a.split_single:
                z = np.load(f'{OUT}/maps/{a.map}_h{int(a.half)}_{single_key(a, cfg)}_blocks.npz')
                single = (z['tuples'], z['hashes'])
            for p in todo:
                PC.build_piece(x3, grid, pid, p, cfg, a.margin, f'{mdir}/{p:04d}.npz', log=log, single=single,
                               overlap=a.overlap)
            del x3, pid, single
        gj = dict(map=a.map, half=a.half, size=a.size, margin=a.margin, n=grid.n.tolist(), lo=grid.lo.tolist(),
                  hi=grid.hi.tolist(), config=a.config)
        if area is not None:
            gj.update(area=area.name, overlap=a.overlap, map_select=a.map_select)
        json.dump(gj, open(f'{mdir}/grid.json', 'w'))
    if a.build_only:
        log(f'host peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} GB')
        return
    import tomllib
    from ellipse_recog.core.engine import limit_gpu_memory
    limit_gpu_memory(a.gpu_gb)
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    height = float(run.get('height', 80.0))
    use_dir = float(cfg.extra.get('dir_filter_deg', 0) or 0) > 0 or float(cfg.extra.get('dir_count_deg', 0) or 0) > 0
    mdir_all = None
    if use_dir:
        if not a.map_dir:
            raise SystemExit('the dir_* options of the config need --map-dir')
        mdir_all = None if a.piece_dirs else PC.box_dirs(a.map, a.half, a.map_dir, area)
    Qs = queries(a.part, a.strips, V[a.qvariant or a.variant], height, run.get('height_source', 'nominal'), limit=a.limit,
                 with_dir=use_dir, cvar=V[a.count_variant] if a.count_variant else None)
    rdir = f'{OUT}/pieces_runs/{a.tag}'
    for st in a.strips:
        os.makedirs(f'{rdir}/s{st}', exist_ok=True)
    meta = dict(tag=a.tag, map=a.map, half=a.half, size=a.size, margin=a.margin, config=a.config, map_select=a.map_select,
                qvariant=a.qvariant, count_variant=a.count_variant, B=a.B, order=a.order, overlap=a.overlap,
                exclude_flight=a.exclude_flight, single=a.single, part=a.part, strips=a.strips, n=grid.n.tolist(), map_dir=a.map_dir,
                lo=grid.lo.tolist(), hi=grid.hi.tolist(), map_dir_pieces=mdir, area=a.area,
                prefixes=[p for p in PREFIXES if p <= a.B])
    json.dump(meta, open(f'{rdir}/meta.json', 'w'), indent=1)
    meta.update(no_terms=a.no_terms, shared_query=a.shared_query)
    json.dump(meta, open(f'{rdir}/meta.json', 'w'), indent=1)
    first = True
    shared = {}                                        # --shared-query: strip -> list of QuerySide (built once)
    ms_query = {st: np.zeros(len(Qs[st])) for st in a.strips}
    if a.piece_dirs:                                   # nearest the centre first (the extraction runs outward)
        cen = (grid.lo + grid.hi) / 2
        pieces = sorted(pieces, key=lambda p: float(np.abs((grid.box(p)[0] + grid.box(p)[1]) / 2 - cen).max()))
    skipped = []
    for p in pieces:
        if all(os.path.exists(f'{rdir}/s{st}/{p:04d}.npz') for st in a.strips):
            continue
        count = None
        if a.count_variant:                            # the count set of this piece (core plus margin)
            if a.single:
                count = PC.piece_count_set(lo, hi, 0.0, a.half, a.count_variant)
                if a.exclude_flight:                   # the place is removed from the count set too
                    F = Frames()
                    fl = F.enu[Q.cached_frames(), :2]
                    flo, fhi = fl.min(0) - 150, fl.max(0) + 150
                    k = ~((count[0][:, 0] > flo[0]) & (count[0][:, 0] < fhi[0]) & (count[0][:, 1] > flo[1]) &
                          (count[0][:, 1] < fhi[1]))
                    count = (count[0][k], count[1][k])
            else:
                zc = np.load(f'{mdir}/{p:04d}.npz')
                count = PC.piece_count_set(zc['c0'], zc['c1'], a.margin, a.half, a.count_variant, area)
            if count is None:
                skipped.append(p)
                log(f'piece {p}: count set not complete yet, skipped')
                continue
        if a.single and a.exclude_flight:
            x, tu, hs, keep = single_noflight(a, cfg, log)
            pe = PC.PieceEngine(x, tu, hs, cfg, sel, warmup=first, mdir=None if mdir_all is None else mdir_all[keep],
                                count_x=None if count is None else count[0],
                                count_dir=None if count is None else count[1])
            pe.c0, pe.c1, pe.p = lo, hi, 0
            del tu, hs
        elif a.single:
            z = np.load(f'{OUT}/maps/{a.map}_h{int(a.half)}_{single_key(a, cfg)}_blocks.npz')
            x = PC.box_landmarks(a.map, a.half)
            pe = PC.PieceEngine(x, z['tuples'], z['hashes'], cfg, sel, warmup=first, mdir=mdir_all,
                                count_x=None if count is None else count[0],
                                count_dir=None if count is None else count[1])
            pe.c0, pe.c1, pe.p = lo, hi, 0
            del z
        else:
            md = None
            if len(np.load(f'{mdir}/{p:04d}.npz')['x']) == 0:     # a piece without landmarks (open sea): nothing to vote
                log(f'piece {p}: no landmarks, skipped')
                continue
            if use_dir and a.piece_dirs:
                md = PC.piece_dirs(np.load(f'{mdir}/{p:04d}.npz')['x'], a.map, a.half, a.map_dir, area)
                if md is None:
                    skipped.append(p)
                    log(f'piece {p}: map directions not complete yet, skipped')
                    continue
            pe = PC.PieceEngine.from_file(f'{mdir}/{p:04d}.npz', cfg, sel, warmup=first, mdir_all=mdir_all,
                                          mdir_piece=md, count=count, chance=not a.no_terms)
        first = False
        info = dict(p=p, load_s=pe.load_s, n_tuples=pe.n_tuples, n_landmarks=len(pe.xm), map_bytes=pe.map_bytes,
                    select=pe.select, c0=np.asarray(pe.c0).tolist(), c1=np.asarray(pe.c1).tolist())
        log(f'piece {p}: {len(pe.xm)} landmarks, {pe.n_tuples} triples, load {pe.load_s:.1f} s')
        for st in a.strips:
            if a.shared_query and st not in shared and pe.backend.T > 0:   # the query side once per query
                shared[st] = []
                for qi, r in enumerate(Qs[st]):
                    qs = PC.QuerySide(pe.backend, PC.lift(r['q']), r['qdir'] if use_dir else None,
                                      (r['cq'], r['cqd']) if a.count_variant else None)
                    ms_query[st][qi] = qs.ms
                    shared[st].append(qs)
                log(f's{st}: query side of {len(Qs[st])} queries made once: median {np.median(ms_query[st]):.2f} ms, '
                    f'GPU {sum(q.nbytes() for q in shared[st]) / 2 ** 20:.0f} MB')
            res = []
            tq = time.perf_counter()
            for qi, r in enumerate(Qs[st]):
                inside = bool(grid.index(r['t'][None])[0] == p)
                res.append(PC.run_piece(pe, PC.lift(r["q"]), a.B, a.order, tuple(p for p in PREFIXES if p <= a.B),
                                        truth=(r["R"], r["t"]),
                                        oracle_count=inside or a.single, compact=not a.no_compact, chooser=a.chooser,
                                        qdir=r['qdir'], count_q=(r['cq'], r['cqd']) if a.count_variant else None,
                                        batch=a.batch, terms=not a.no_terms,
                                        query=shared[st][qi] if st in shared else None))
            arr = pack(res, a.B)
            arr['frame'] = np.array([r['frame'] for r in Qs[st]])
            np.savez(f'{rdir}/s{st}/{p:04d}.tmp.npz', info=json.dumps(info, default=float), **arr)
            os.replace(f'{rdir}/s{st}/{p:04d}.tmp.npz', f'{rdir}/s{st}/{p:04d}.npz')
            log(f'piece {p} s{st}: {len(res)} queries {time.perf_counter() - tq:.1f} s, candidates median '
                f'{np.median(arr["candidates"]):.0f} (after the direction filter {np.median(arr["candidates_dir"]):.0f}), '
                f'ms median {np.median(arr["ms"]):.1f}, '
                f'gpu peak {arr["gpu_peak"].max():.0f} MB, host peak '
                f'{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} GB')
        pe.free()
        del pe
    # query table (truth for the evaluation)
    for st in a.strips:
        np.savez(f'{rdir}/s{st}/queries.npz', frame=np.array([r['frame'] for r in Qs[st]]),
                 n=np.array([len(r['q']) for r in Qs[st]]), frames=np.array([r['frames'] for r in Qs[st]]),
                 n_count=np.array([len(r['cq']) if r['cq'] is not None else len(r['q']) for r in Qs[st]]),
                 R=np.stack([r['R'] for r in Qs[st]]), t=np.stack([r['t'] for r in Qs[st]]),
                 s=np.array([r['s'] for r in Qs[st]]), e=np.array([r['e'] for r in Qs[st]]),
                 n_=np.array([r['n_'] for r in Qs[st]]),
                 extent=np.array([np.abs(r['q']).max() if len(r['q']) else 0.0 for r in Qs[st]]),
                 ms_query=ms_query[st])
    log(f'done; {len(skipped)} pieces skipped (directions not complete): {skipped}; host peak '
        f'{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} GB')


if __name__ == '__main__':
    main()
