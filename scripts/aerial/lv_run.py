"""Level 2 of the hash levels on the satellite map (brief "levels", docs/sat_levels.md), single map or pieces.

    M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"
    /home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh shared $M scripts/aerial/lv_run.py --tag lv_h5000_c3t16 \
        --half 5000 --single --rule compact3 --take2 16 [--exclude-flight]

Output in the format of ``scripts/aerial/pc_run.py`` (data/work/demos/aerial/pieces_runs/<tag>/s0/<piece>.npz,
queries.npz, meta.json), so ``scripts/aerial/pc_eval.py`` makes the per-query CSV and the hypothesis lists. Ground
truth enters only the oracle numbers (votes of the true bin, count at the true pose), never a step of the method.
Pieces (``--size``, ``--overlap``): the level-2 map of each piece is built from the corners of the piece file of
``pc_run.py`` (core plus 400 m); the piece owns the level-2 triples whose first object lies in its core widened by
the overlap.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pc_run import pack, queries  # noqa: E402
from run import REPO, load_config  # noqa: E402

from ellipse_recog.aerial import levels as AL  # noqa: E402
from ellipse_recog.aerial import pieces as PC  # noqa: E402
from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial.data import OUT, Frames  # noqa: E402

PREFIXES = (8, 32, 128, 512, 2048)
EXTRA = ('n_obj', 'n_l2', 'candidates_shape', 'ms_front')


def flight_box():
    F = Frames()
    fl = F.enu[Q.cached_frames(), :2]
    return fl.min(0) - 150, fl.max(0) + 150


def level_key(a, lv, cfg) -> str:
    from ellipse_recog.core.engine import map_key
    # only the values the level-2 map depends on
    keys = ('rule', 'take', 'radius', 'min_span', 'max_span', 'min_dist', 'key_z')
    if lv['form'] != 'triples':                        # pairs: the stored key depends on the tolerances too
        keys += ('form', 'key_tol', 'orient_deg')
    return hashlib.sha1(json.dumps([a.map, float(a.half), map_key(cfg), {k: lv[k] for k in keys},
                                    bool(a.exclude_flight)], sort_keys=True, default=str).encode()).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--map', default='big_d_harris05_d5k_z19')
    ap.add_argument('--qvariant', default='d_harris05_d5k_ow4_z19')
    ap.add_argument('--count-variant', default='d_harris05_d12k_ow4_z19')
    ap.add_argument('--config', default='configs/aerial/ft/c64_h25_f10n10.toml')
    ap.add_argument('--half', type=float, required=True)
    ap.add_argument('--single', action='store_true')
    ap.add_argument('--size', type=float, default=5000.0)
    ap.add_argument('--overlap', type=float, default=0.0)
    ap.add_argument('--margin', type=float, default=400.0)
    ap.add_argument('--pieces', default='')
    ap.add_argument('--exclude-flight', action='store_true', help='single map without the flight area (control)')
    ap.add_argument('--part', default='tune', choices=['tune'])          # no report part in this work
    ap.add_argument('--B', type=int, default=512)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--every', type=int, default=1, help='every n-th tune frame (quick tests)')
    ap.add_argument('--gpu-gb', type=float, default=4.0)
    ap.add_argument('--build-only', action='store_true')
    for k, v in AL.LEVEL_DEFAULTS.items():
        ap.add_argument('--' + k.replace('_', '-') + ('2' if k in ('take', 'radius', 'min_span', 'max_span', 'min_dist',
                                                                    'cap') else ''),
                        dest=k, type=type(v), default=v)
    a = ap.parse_args()
    lv = {k: getattr(a, k) for k in AL.LEVEL_DEFAULTS}
    pairs = lv['form'] == 'pairs'
    run_fn = AL.run_pairs if pairs else AL.run_level
    cfg, run = load_config(a.config)
    t_start = time.time()
    log = lambda s: print(f'[{time.time() - t_start:7.1f} s] {s}', flush=True)  # noqa: E731
    lo, hi = PC.box_of(a.map, a.half)
    key = level_key(a, lv, cfg)
    if a.single:
        grid = PC.PieceGrid(lo, hi, 2 * a.half + 1.0)
        pieces = [0]
        ldir = f'{PC.PIECES}/levels_{a.map}_h{int(a.half)}_single_{key}'
    else:
        grid = PC.PieceGrid(lo, hi, a.size)
        pieces = [int(p) for p in a.pieces.split(',')] if a.pieces else list(range(len(grid)))
        ldir = f'{PC.PIECES}/levels_{a.map}_h{int(a.half)}_s{int(a.size)}_o{int(a.overlap)}_{key}'
    os.makedirs(ldir, exist_ok=True)
    json.dump(dict(lv=lv, map=a.map, half=a.half, config=a.config, exclude_flight=a.exclude_flight, single=a.single,
                   size=a.size, overlap=a.overlap), open(f'{ldir}/level.json', 'w'), indent=1)
    flo, fhi = flight_box()
    # ---- build (cached per piece)
    for p in pieces:
        path = f'{ldir}/{p:04d}.npz'
        if os.path.exists(path):
            continue
        t0 = time.time()
        if a.single:
            x = PC.box_landmarks(a.map, a.half)
            if a.exclude_flight:
                x = x[~((x[:, 0] > flo[0]) & (x[:, 0] < fhi[0]) & (x[:, 1] > flo[1]) & (x[:, 1] < fhi[1]))]
            owner = None
        else:
            pdir = PC.map_dir(a.map, a.half, a.size, a.margin, cfg) + (f'_o{int(a.overlap)}' if a.overlap else '')
            z = np.load(f'{pdir}/{p:04d}.npz')
            x = z['x']
            c0, c1 = z['c0'], z['c1']
            owner = (np.asarray(c0) - a.overlap, np.asarray(c1) + a.overlap)
        lm = (AL.build_pairs if pairs else AL.build_level)(x, cfg, lv, owner=owner)
        np.savez(path + '.tmp.npz', **lm)
        os.replace(path + '.tmp.npz', path)
        log(f'level-2 map {p}: {len(x)} corners, {len(lm["objs"])} objects, {len(lm["rep" if pairs else "t2"])} level-2 entries, '
            f'{time.time() - t0:.0f} s, host peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} GB')
    if a.build_only:
        return
    import tomllib
    from ellipse_recog.core.engine import limit_gpu_memory
    limit_gpu_memory(a.gpu_gb)
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    Qs = queries(a.part, [0], V[a.qvariant], float(run.get('height', 80.0)), run.get('height_source', 'nominal'),
                 every=a.every, limit=a.limit, with_dir=True, cvar=V[a.count_variant])[0]
    rdir = f'{OUT}/pieces_runs/{a.tag}'
    os.makedirs(f'{rdir}/s0', exist_ok=True)
    B = a.B
    meta = dict(tag=a.tag, map=a.map, half=a.half, size=a.size if not a.single else 2 * a.half + 1.0, margin=a.margin,
                config=a.config, map_select=None, qvariant=a.qvariant, count_variant=a.count_variant, B=B,
                order='stable', overlap=a.overlap, exclude_flight=a.exclude_flight, single=a.single, part=a.part,
                strips=[0], n=grid.n.tolist(), lo=grid.lo.tolist(), hi=grid.hi.tolist(), level=2, lv=lv,
                level_dir=ldir, prefixes=[p for p in PREFIXES if p <= B])
    json.dump(meta, open(f'{rdir}/meta.json', 'w'), indent=1)
    first = True
    for p in pieces:
        if os.path.exists(f'{rdir}/s0/{p:04d}.npz'):
            continue
        lm = dict(np.load(f'{ldir}/{p:04d}.npz'))
        if a.single:
            count = PC.piece_count_set(lo, hi, 0.0, a.half, a.count_variant)
            if a.exclude_flight:
                k = ~((count[0][:, 0] > flo[0]) & (count[0][:, 0] < fhi[0]) & (count[0][:, 1] > flo[1]) &
                      (count[0][:, 1] < fhi[1]))
                count = (count[0][k], count[1][k])
        else:
            pdir = PC.map_dir(a.map, a.half, a.size, a.margin, cfg) + (f'_o{int(a.overlap)}' if a.overlap else '')
            zc = np.load(f'{pdir}/{p:04d}.npz')
            count = PC.piece_count_set(zc['c0'], zc['c1'], a.margin, a.half, a.count_variant)
        if count is None:
            log(f'piece {p}: count set missing, skipped')
            continue
        if not len(lm['rep' if pairs else 't2']):
            log(f'piece {p}: no level-2 triples, skipped')
            continue
        pe = (AL.PairEngine if pairs else AL.LevelEngine)(lm, cfg, lv, count[0], count[1], warmup=False)
        if first and len(Qs):                          # warm-up (kernel compilation): the first query, not kept
            r = Qs[0]
            run_fn(pe, r['q'], r['qdir'], r['cq'], r['cqd'], B, tuple(x for x in PREFIXES if x <= B), cfg1=cfg)
        first = False
        info = dict(p=p, load_s=pe.load_s, n_tuples=pe.n_tuples, n_landmarks=len(pe.xm), n_objects=pe.n_objects,
                    n_count=len(count[0]))
        log(f'piece {p}: {pe.n_objects} objects, {pe.n_tuples} level-2 triples, {len(count[0])} count corners, '
            f'load {pe.load_s:.1f} s')
        res = []
        tq = time.perf_counter()
        for r in Qs:
            res.append(run_fn(pe, r['q'], r['qdir'], r['cq'], r['cqd'], B,
                                    tuple(x for x in PREFIXES if x <= B), truth=(r['R'], r['t']), cfg1=cfg))
        arr = pack(res, B)
        for k in EXTRA:
            arr[k] = np.array([r_[k] for r_ in res])
        arr['frame'] = np.array([r['frame'] for r in Qs])
        np.savez(f'{rdir}/s0/{p:04d}.tmp.npz', info=json.dumps(info, default=float), **arr)
        os.replace(f'{rdir}/s0/{p:04d}.tmp.npz', f'{rdir}/s0/{p:04d}.npz')
        log(f'piece {p}: {len(res)} queries {time.perf_counter() - tq:.1f} s, candidates median '
            f'{np.median(arr["candidates"]):.0f} (orientation {np.median(arr["candidates_dir"]):.0f}, shape '
            f'{np.median(arr["candidates_shape"]):.0f}), ms median {np.median(arr["ms"]):.1f}, gpu peak '
            f'{arr["gpu_peak"].max():.0f} MB, host peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} GB')
        pe.free()
        del pe
    np.savez(f'{rdir}/s0/queries.npz', frame=np.array([r['frame'] for r in Qs]), n=np.array([len(r['q']) for r in Qs]),
             frames=np.array([r['frames'] for r in Qs]), n_count=np.array([len(r['cq']) for r in Qs]),
             R=np.stack([r['R'] for r in Qs]), t=np.stack([r['t'] for r in Qs]), s=np.array([r['s'] for r in Qs]),
             e=np.array([r['e'] for r in Qs]), n_=np.array([r['n_'] for r in Qs]),
             extent=np.array([np.abs(r['q']).max() if len(r['q']) else 0.0 for r in Qs]))
    log(f'done; host peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} GB')


if __name__ == '__main__':
    main()
