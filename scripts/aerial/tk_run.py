"""Tuples of k = 2 to 5 points in the piece engine (brief "tuples", docs/sat_tuples.md; TUNE PART ONLY).

    M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"
    /home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh shared $M scripts/aerial/tk_run.py --tag <tag> \
        --form k4 --half 5000 --single [--exclude-flight] [--B 512] [--strips 0]
    ... --form k2-rel01-key --half 12500                       # 25 pieces (the piece files of scripts/aerial/pc_run.py)
    ... --form k4-rel0123 --half 24800 --overlap 200           # 100 pieces with 200 m overlap

The stages after the lookup are those of ``aerial/pieces.run_piece`` (votes, choose of B bins per piece, verification,
count with the direction test on the dense count set, decision terms, oracle numbers); the front (query tuples, map
tuples, lookup, test) is ``aerial/ktuples`` (form string: ``ktuples.parse_form``). The map tuples of a piece are built
at its load (host) from the landmarks of the piece file (core plus margin). Output as ``pc_run.py``:
data/work/demos/aerial/pieces_runs/<tag>/s<strip>/<piece>.npz, meta.json, queries.npz (``pc_eval.py``, ``pc_order.py``
and ``tk_eval.py`` read them); ``candidates`` = pairs enumerated by the lookup, ``candidates_dir`` = voting candidates
(after the test and the distinct-pair rule), extra per-query arrays k_sets, k_orderings, k_probes, k_test, q_ms.
Ground truth enters only the oracle numbers of ``run_piece`` (never a step of the method).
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
from pc_run import PREFIXES, pack, queries  # noqa: E402
from run import REPO, load_config  # noqa: E402

from ellipse_recog.aerial import ktuples as KT  # noqa: E402
from ellipse_recog.aerial import pieces as PC  # noqa: E402
from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial.data import OUT, Frames  # noqa: E402


def flight_keep(x: np.ndarray) -> np.ndarray:
    """Rows of x (N, 2) outside the flight box plus 150 m (the not-in-map control map of pc_run --exclude-flight)."""
    fl = Frames().enu[Q.cached_frames(), :2]
    flo, fhi = fl.min(0) - 150, fl.max(0) + 150
    return ~((x[:, 0] > flo[0]) & (x[:, 0] < fhi[0]) & (x[:, 1] > flo[1]) & (x[:, 1] < fhi[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--form', required=True, help='ktuples.parse_form, e.g. k4, k2-rel01-key, k4-rel0123')
    ap.add_argument('--map', default='big_d_harris05_d5k_z19')
    ap.add_argument('--qvariant', default='d_harris05_d5k_ow4_z19')
    ap.add_argument('--count-variant', default='d_harris05_d12k_ow4_z19')
    ap.add_argument('--map-dir', default='harris05_d5k_ow4')
    ap.add_argument('--half', type=float, required=True)
    ap.add_argument('--size', type=float, default=5000.0)
    ap.add_argument('--margin', type=float, default=400.0)
    ap.add_argument('--overlap', type=float, default=0.0)
    ap.add_argument('--config', default='configs/aerial/ft/c64_h25_f10n10.toml')
    ap.add_argument('--map-select', default='cap_random:0.2')
    ap.add_argument('--strips', type=int, nargs='+', default=[0])
    ap.add_argument('--B', type=int, default=512)
    ap.add_argument('--order', default='stable', choices=['stable', 'topk'])
    ap.add_argument('--single', action='store_true', help='one piece = the whole map box')
    ap.add_argument('--exclude-flight', action='store_true', help='with --single: the not-in-map control map')
    ap.add_argument('--pieces', default='')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--gpu-gb', type=float, default=7.0)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--part', default='tune', choices=['tune'])        # no report-part run this night
    a = ap.parse_args()
    cfg, run = load_config(a.config)
    form = KT.parse_form(a.form)
    sel = None
    if a.map_select:
        rule, drop = a.map_select.split(':')
        sel = dict(rule=rule, drop=float(drop))
    if a.exclude_flight and not a.single:
        raise SystemExit('--exclude-flight needs --single (piece runs use the control by omission)')
    lo, hi = PC.box_of(a.map, a.half)
    t_start = time.time()
    log = lambda s: print(f'[{time.time() - t_start:7.1f} s] {s}', flush=True)  # noqa: E731
    if a.single:
        grid = PC.PieceGrid(lo, hi, 2 * a.half + 1.0)
        pieces = [0]
        mdir_pieces = None
    else:
        grid = PC.PieceGrid(lo, hi, a.size)
        mdir_pieces = PC.map_dir(a.map, a.half, a.size, a.margin, cfg) + (f'_o{int(a.overlap)}' if a.overlap else '')
        if not os.path.exists(f'{mdir_pieces}/grid.json'):
            raise SystemExit(f'piece files missing: {mdir_pieces} (build them with pc_run.py --build-only)')
        pieces = [int(p) for p in a.pieces.split(',')] if a.pieces else list(range(len(grid)))
    from ellipse_recog.core.engine import limit_gpu_memory
    import tomllib
    limit_gpu_memory(a.gpu_gb)
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    height = float(run.get('height', 80.0))
    Qs = queries(a.part, a.strips, V[a.qvariant], height, run.get('height_source', 'nominal'), every=a.every,
                 limit=a.limit, with_dir=True, cvar=V[a.count_variant] if a.count_variant else None)
    qside = {st: [KT.query_side(r['q'], r['qdir'], form, cfg) for r in Qs[st]] for st in a.strips}
    for st in a.strips:
        ns = np.array([len(q['idx']) for q in qside[st]])
        log(f'strip {st}: {len(ns)} queries, query orderings median {np.median(ns):.0f} (max {ns.max()}), '
            f'query side {np.median([q["ms"] for q in qside[st]]):.1f} ms median')
    rdir = f'{OUT}/pieces_runs/{a.tag}'
    for st in a.strips:
        os.makedirs(f'{rdir}/s{st}', exist_ok=True)
    meta = dict(tag=a.tag, map=a.map, half=a.half, size=a.size, margin=a.margin, config=a.config, map_select=a.map_select,
                qvariant=a.qvariant, count_variant=a.count_variant, B=a.B, order=a.order, overlap=a.overlap,
                exclude_flight=a.exclude_flight, single=a.single, part=a.part, strips=a.strips, n=grid.n.tolist(),
                map_dir=a.map_dir, lo=grid.lo.tolist(), hi=grid.hi.tolist(), map_dir_pieces=mdir_pieces,
                prefixes=[p for p in PREFIXES if p <= a.B], form=a.form, form_numbers=form.numbers,
                ktuples=dict(form.__dict__), every=a.every, limit=a.limit)
    json.dump(meta, open(f'{rdir}/meta.json', 'w'), indent=1, default=str)
    first = True
    for p in pieces:
        if all(os.path.exists(f'{rdir}/s{st}/{p:04d}.npz') for st in a.strips):
            continue
        tl = time.perf_counter()
        if a.single:
            x = PC.box_landmarks(a.map, a.half)
            md = PC.box_dirs(a.map, a.half, a.map_dir)
            cnt = PC.piece_count_set(lo, hi, 0.0, a.half, a.count_variant)
            if a.exclude_flight:
                k = flight_keep(x)
                x, md = x[k], md[k]
                kc = flight_keep(cnt[0])
                cnt = (cnt[0][kc], cnt[1][kc])
            own, ids = None, None
        else:
            z = np.load(f'{mdir_pieces}/{p:04d}.npz')
            x, ids = z['x'], z['gid']
            ov = float(z['overlap']) if 'overlap' in z.files else 0.0
            own = (np.asarray(z['c0'], np.float64) - ov, np.asarray(z['c1'], np.float64) + ov)
            md = PC.piece_dirs(x, a.map, a.half, a.map_dir)
            cnt = PC.piece_count_set(z['c0'], z['c1'], a.margin, a.half, a.count_variant)
            if md is None or cnt is None:
                raise SystemExit(f'piece {p}: directions or count set not complete')
        read_s = time.perf_counter() - tl
        pe = KT.KPiece(x, md, form, cfg, select=sel, own=own, ids=ids, count_x=cnt[0], count_dir=cnt[1])
        pe.c0, pe.c1, pe.p = (lo, hi, 0) if a.single else (z['c0'], z['c1'], p)
        be = pe.backend
        info = dict(p=p, read_s=read_s, load_s=pe.load_s, gpu_s=pe.gpu_s, n_tuples=pe.n_tuples, n_landmarks=len(x),
                    map_bytes=pe.map_bytes, select=pe.select, build=pe.info, c0=np.asarray(pe.c0).tolist(),
                    c1=np.asarray(pe.c1).tolist())
        log(f'piece {p}: {len(x)} landmarks, {pe.n_tuples} map tuples ({form.k} points), read {read_s:.1f} s, '
            f'build {pe.info["build_s"]:.1f} s, load {pe.load_s:.1f} s, map on GPU {pe.map_bytes / 2 ** 20:.0f} MB')
        if first:                                        # warm-up (kernel compilation), not recorded
            st0 = a.strips[0]
            be.q = qside[st0][0]
            r = Qs[st0][0]
            PC.run_piece(pe, PC.lift(r['q']), min(a.B, 64), a.order, (8,), truth=None, qdir=r['qdir'],
                         count_q=(r['cq'], r['cqd']))
            first = False
        for st in a.strips:
            res = []
            tq = time.perf_counter()
            for r, q in zip(Qs[st], qside[st]):
                be.q = q
                be.last = dict(n_all=0, n_test=0, n_voting=0, probes=0)
                inside = bool(grid.index(r['t'][None])[0] == p)
                o = PC.run_piece(pe, PC.lift(r['q']), a.B, a.order, tuple(b for b in PREFIXES if b <= a.B),
                                 truth=(r['R'], r['t']), oracle_count=inside or a.single, compact=True,
                                 chooser='lattice', qdir=r['qdir'], count_q=(r['cq'], r['cqd']), batch=a.batch)
                o['candidates_dir'] = int(be.last['n_voting'])
                o['k_test'] = int(be.last['n_test'])
                res.append(o)
            arr = pack(res, a.B)
            arr['frame'] = np.array([r['frame'] for r in Qs[st]])
            arr['k_sets'] = np.array([q['sets'] for q in qside[st]])
            arr['k_orderings'] = np.array([len(q['idx']) for q in qside[st]])
            arr['k_probes'] = np.array([len(q['key']) for q in qside[st]])
            arr['k_test'] = np.array([o['k_test'] for o in res])
            arr['q_ms'] = np.array([q['ms'] for q in qside[st]])
            np.savez(f'{rdir}/s{st}/{p:04d}.tmp.npz', info=json.dumps(info, default=float), **arr)
            os.replace(f'{rdir}/s{st}/{p:04d}.tmp.npz', f'{rdir}/s{st}/{p:04d}.npz')
            log(f'piece {p} s{st}: {len(res)} queries {time.perf_counter() - tq:.1f} s, enumerated median '
                f'{np.median(arr["candidates"]):.0f}, voting median {np.median(arr["candidates_dir"]):.0f}, fits median '
                f'{np.median(arr["fits"]):.0f}, ms median {np.median(arr["ms"]):.1f}, gpu peak {arr["gpu_peak"].max():.0f} MB, '
                f'host peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} GB')
        pe.free()
        del pe, be
    for st in a.strips:
        np.savez(f'{rdir}/s{st}/queries.npz', frame=np.array([r['frame'] for r in Qs[st]]),
                 n=np.array([len(r['q']) for r in Qs[st]]), frames=np.array([r['frames'] for r in Qs[st]]),
                 n_count=np.array([len(r['cq']) if r['cq'] is not None else len(r['q']) for r in Qs[st]]),
                 R=np.stack([r['R'] for r in Qs[st]]), t=np.stack([r['t'] for r in Qs[st]]),
                 s=np.array([r['s'] for r in Qs[st]]), e=np.array([r['e'] for r in Qs[st]]),
                 n_=np.array([r['n_'] for r in Qs[st]]),
                 extent=np.array([np.abs(r['q']).max() if len(r['q']) else 0.0 for r in Qs[st]]))
    log(f'done; host peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} GB')


if __name__ == '__main__':
    main()
