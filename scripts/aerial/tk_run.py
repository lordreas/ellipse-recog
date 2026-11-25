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
    ap.add_argument('--offset', type=int, default=0, help='with --every: the queries offset::every of the tune part')
    ap.add_argument('--gpu-gb', type=float, default=7.0)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--part', default='tune', choices=['tune', 'report'])   # report: only the declared held-out runs
                                                                            # (user's go of 2026-11-25, run ids r3-)
    ap.add_argument('--scale-test', action='store_true',
                    help='unknown flight height: the query (and count set) coordinates are divided by a factor s, '
                         'log-uniform in --srange, fixed per frame (seed = frame); the truth scale is s')
    ap.add_argument('--qscale', type=float, default=1.0,
                    help='constant factor on the query (and count set) coordinates after the rangefinder scaling (a '
                         'calibration of the scale, lead 2026-11-25 01:40); the truth is not changed')
    ap.add_argument('--srange', type=float, nargs=2, default=[0.5, 2.0], help='prior range of the scale (free forms)')
    ap.add_argument('--swidth', type=float, default=0.1, help='width of a scale slice of the vote (log scale)')
    ap.add_argument('--no-oracle', action='store_true', help='no oracle numbers in run_piece (their bin centres of all '
                                                             'bins need much GPU memory for forms with many candidates)')
    ap.add_argument('--claim', action='store_true', help='share the pieces with other processes of the same run '
                                                         '(a claim file per piece)')
    a = ap.parse_args()
    cfg, run = load_config(a.config)
    forms = [KT.parse_form(f) for f in a.form.split('+')]   # 'A+B': one vote of several forms (KBackendMulti)
    form = forms[0]
    fspec = forms if len(forms) > 1 else form
    if len(forms) > 1 and any(f.free for f in forms):
        raise SystemExit('one vote of several forms: known scale only')

    def qsum(q, key):                                  # a query side, or the list of the forms' query sides
        qq = q if isinstance(q, list) else [q]
        return sum((len(x[key]) if key in ('idx', 'key') else x[key]) for x in qq)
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
    Qs = queries(a.part, a.strips, V[a.qvariant], height, run.get('height_source', 'nominal'),
                 every=a.every if not a.offset else 1, limit=a.limit, with_dir=True,
                 cvar=V[a.count_variant] if a.count_variant else None)
    if a.offset:                                       # the other half (or part) of the queries
        Qs = {st: v[a.offset::a.every] for st, v in Qs.items()}
    if a.scale_test:                                   # the method gets the query in units of an unknown height
        lo_s, hi_s = np.log(a.srange[0]), np.log(a.srange[1])
        for st in a.strips:
            for r in Qs[st]:
                f = float(np.exp(np.random.default_rng(int(r['frame'])).uniform(lo_s, hi_s)))
                r['q'] = r['q'] / f
                if r['cq'] is not None:
                    r['cq'] = r['cq'] / f
                r['s'] = r['s'] * f
    if a.qscale != 1.0:
        for st in a.strips:
            for r in Qs[st]:
                r['q'] = r['q'] * a.qscale
                if r['cq'] is not None:
                    r['cq'] = r['cq'] * a.qscale
    if a.scale_test and not form.free:
        raise SystemExit('--scale-test needs a scale-free form (k3f-..., k4f-...)')
    qside = {st: [KT.query_side(r['q'], r['qdir'], form, cfg) if len(forms) == 1 else
                  [KT.query_side(r['q'], r['qdir'], f, cfg) for f in forms] for r in Qs[st]] for st in a.strips}
    for st in a.strips:
        ns = np.array([qsum(q, 'idx') for q in qside[st]])
        log(f'strip {st}: {len(ns)} queries, query orderings median {np.median(ns):.0f} (max {ns.max()}), '
            f'query side {np.median([qsum(q, "ms") for q in qside[st]]):.1f} ms median')
    rdir = f'{OUT}/pieces_runs/{a.tag}'
    for st in a.strips:
        os.makedirs(f'{rdir}/s{st}', exist_ok=True)
    meta = dict(tag=a.tag, map=a.map, half=a.half, size=a.size, margin=a.margin, config=a.config, map_select=a.map_select,
                qvariant=a.qvariant, count_variant=a.count_variant, B=a.B, order=a.order, overlap=a.overlap,
                exclude_flight=a.exclude_flight, single=a.single, part=a.part, strips=a.strips, n=grid.n.tolist(),
                map_dir=a.map_dir, lo=grid.lo.tolist(), hi=grid.hi.tolist(), map_dir_pieces=mdir_pieces,
                prefixes=[p for p in PREFIXES if p <= a.B], form=a.form, form_numbers=[f.numbers for f in forms] if len(forms) > 1 else form.numbers,
                ktuples=dict(form.__dict__), every=a.every, offset=a.offset, limit=a.limit, scale_test=a.scale_test,
                srange=a.srange if form.free else None, swidth=a.swidth if form.free else None, qscale=a.qscale)
    json.dump(meta, open(f'{rdir}/meta.json', 'w'), indent=1, default=str)
    first = True

    def load(p):
        """Host part of a piece (read, directions, count set, map tuples); runs one piece ahead in a thread."""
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
            own, ids, c01 = None, None, (lo, hi, 0)
        else:
            z = np.load(f'{mdir_pieces}/{p:04d}.npz')
            x, ids = z['x'], z['gid']
            ov = float(z['overlap']) if 'overlap' in z.files else 0.0
            own = (np.asarray(z['c0'], np.float64) - ov, np.asarray(z['c1'], np.float64) + ov)
            md = PC.piece_dirs(x, a.map, a.half, a.map_dir)
            cnt = PC.piece_count_set(z['c0'], z['c1'], a.margin, a.half, a.count_variant)
            if md is None or cnt is None:
                raise SystemExit(f'piece {p}: directions or count set not complete')
            c01 = (z['c0'], z['c1'], p)
        read_s = time.perf_counter() - tl
        ms = [KT.map_side(x, md, f, cfg, own=own, ids=ids, select=sel) for f in forms] if len(forms) > 1 else \
            KT.map_side(x, md, form, cfg, own=own, ids=ids, select=sel)
        return dict(x=x, md=md, cnt=cnt, own=own, ids=ids, c01=c01, read_s=read_s, ms=ms,
                    host_s=time.perf_counter() - tl)

    from concurrent.futures import ThreadPoolExecutor
    todo = [p for p in pieces if not all(os.path.exists(f'{rdir}/s{st}/{p:04d}.npz') for st in a.strips)]
    if a.claim:                                        # several processes share the pieces: one claim file per piece
        def claimed(p):
            try:
                os.close(os.open(f'{rdir}/s{a.strips[0]}/{p:04d}.claim', os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                return False
            except FileExistsError:
                return True
        todo = (p for p in todo if not claimed(p)
                and not all(os.path.exists(f'{rdir}/s{st}/{p:04d}.npz') for st in a.strips))
    todo = iter(todo)
    ex = ThreadPoolExecutor(max_workers=1)
    nxt = next(todo, None)
    fut = ex.submit(load, nxt) if nxt is not None else None
    while fut is not None:
        p = nxt
        tw = time.perf_counter()
        L = fut.result()
        wait_s = time.perf_counter() - tw
        nxt = next(todo, None)
        fut = ex.submit(load, nxt) if nxt is not None else None
        x, md, cnt, read_s = L['x'], L['md'], L['cnt'], L['read_s']
        pe = KT.KPiece(x, md, fspec, cfg, select=sel, own=L['own'], ids=L['ids'], count_x=cnt[0], count_dir=cnt[1],
                       ms=L['ms'])
        del L['ms']
        pe.c0, pe.c1, pe.p = L['c01']
        be = pe.backend
        info = dict(p=p, read_s=read_s, load_s=pe.load_s, gpu_s=pe.gpu_s, n_tuples=pe.n_tuples, n_landmarks=len(x),
                    map_bytes=pe.map_bytes, select=pe.select, build=pe.info, c0=np.asarray(pe.c0).tolist(),
                    c1=np.asarray(pe.c1).tolist(), host_s=L['host_s'], wait_s=wait_s)
        log(f'piece {p}: {len(x)} landmarks, {pe.n_tuples} map tuples ({form.k} points), read {read_s:.1f} s, '
            f'build {pe.info["build_s"]:.1f} s (host part {L["host_s"]:.1f} s, waited {wait_s:.1f} s), '
            f'GPU load {pe.load_s:.1f} s, map on GPU {pe.map_bytes / 2 ** 20:.0f} MB')
        if first:                                        # warm-up (kernel compilation), not recorded
            st0 = a.strips[0]
            be.set_query(qside[st0][0])
            r = Qs[st0][0]
            if form.free:
                KT.run_piece_scale(pe, PC.lift(r['q']), min(a.B, 64), a.order, (8,), truth=None, qdir=r['qdir'],
                                   count_q=(r['cq'], r['cqd']), srange=a.srange, width=a.swidth)
            else:
                PC.run_piece(pe, PC.lift(r['q']), min(a.B, 64), a.order, (8,), truth=None, qdir=r['qdir'],
                             count_q=(r['cq'], r['cqd']))
            first = False
        for st in a.strips:
            res = []
            tq = time.perf_counter()
            for r, q in zip(Qs[st], qside[st]):
                be.set_query(q)
                be.last = dict(n_all=0, n_test=0, n_voting=0, probes=0)
                inside = bool(grid.index(r['t'][None])[0] == p)
                prefixes = tuple(b for b in PREFIXES if b <= a.B)
                if form.free:
                    o = KT.run_piece_scale(pe, PC.lift(r['q']), a.B, a.order, prefixes, truth=(r['R'], r['t'], r['s']),
                                           qdir=r['qdir'], count_q=(r['cq'], r['cqd']), batch=a.batch,
                                           srange=a.srange, width=a.swidth)
                else:
                    o = PC.run_piece(pe, PC.lift(r['q']), a.B, a.order, prefixes,
                                     truth=None if a.no_oracle else (r['R'], r['t']),
                                     oracle_count=inside or a.single, compact=True, chooser='lattice', qdir=r['qdir'],
                                     count_q=(r['cq'], r['cqd']), batch=a.batch)
                o['candidates_dir'] = int(be.last['n_voting'])
                o['k_test'] = int(be.last['n_test'])
                o['per_form'] = list(be.last.get('per_form', []))
                res.append(o)
            arr = pack(res, a.B)
            if form.free:
                gsc = np.full((len(res), a.B), np.nan)
                for i, o in enumerate(res):
                    gsc[i, :len(o['g_scale'])] = o['g_scale'][:a.B]
                arr['g_scale'] = gsc
                arr['slices'] = np.array([o['slices'] for o in res])
            arr['frame'] = np.array([r['frame'] for r in Qs[st]])
            arr['k_sets'] = np.array([qsum(q, 'sets') for q in qside[st]])
            arr['k_orderings'] = np.array([qsum(q, 'idx') for q in qside[st]])
            arr['k_probes'] = np.array([qsum(q, 'key') for q in qside[st]])
            if len(forms) > 1:                         # voting candidates of each form
                arr['k_voting_forms'] = np.array([o.get('per_form', [0] * len(forms)) for o in res])
            arr['k_test'] = np.array([o['k_test'] for o in res])
            arr['q_ms'] = np.array([qsum(q, 'ms') for q in qside[st]])
            np.savez(f'{rdir}/s{st}/{p:04d}.tmp.npz', info=json.dumps(info, default=float), **arr)
            os.replace(f'{rdir}/s{st}/{p:04d}.tmp.npz', f'{rdir}/s{st}/{p:04d}.npz')
            log(f'piece {p} s{st}: {len(res)} queries {time.perf_counter() - tq:.1f} s, enumerated median '
                f'{np.median(arr["candidates"]):.0f}, voting median {np.median(arr["candidates_dir"]):.0f}, fits median '
                f'{np.median(arr["fits"]):.0f}, ms median {np.median(arr["ms"]):.1f}, gpu peak {arr["gpu_peak"].max():.0f} MB, '
                f'host peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} GB')
        pe.free()
        del pe, be
    for st in a.strips:
        np.savez(f'{rdir}/s{st}/queries.{os.getpid()}.tmp.npz', frame=np.array([r['frame'] for r in Qs[st]]),
                 n=np.array([len(r['q']) for r in Qs[st]]), frames=np.array([r['frames'] for r in Qs[st]]),
                 n_count=np.array([len(r['cq']) if r['cq'] is not None else len(r['q']) for r in Qs[st]]),
                 R=np.stack([r['R'] for r in Qs[st]]), t=np.stack([r['t'] for r in Qs[st]]),
                 s=np.array([r['s'] for r in Qs[st]]), e=np.array([r['e'] for r in Qs[st]]),
                 n_=np.array([r['n_'] for r in Qs[st]]),
                 extent=np.array([np.abs(r['q']).max() if len(r['q']) else 0.0 for r in Qs[st]]))
        os.replace(f'{rdir}/s{st}/queries.{os.getpid()}.tmp.npz', f'{rdir}/s{st}/queries.npz')
    log(f'done; host peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} GB')


if __name__ == '__main__':
    main()
