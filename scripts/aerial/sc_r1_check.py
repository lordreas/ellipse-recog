"""Recall and false answers per map size, part 1: the lists and the second check (agent "scaling",
docs/sat_scaling.md section 8; TUNE PART ONLY; CPU).

Per map size (nested squares of 1 to 100 pieces, ``sc_global.nested``) and bins per piece (512 = the declared
variant; 256 and 128 = lists rebuilt from the stored groups, the prefix property of the choice):
- the merged list in tail order of the map (``pc_order.merged_rank``, 1,000 kept), from the verified groups of
  ``sc_groups.py`` (the stored tune run);
- its not-in-map control: a map of the same number of pieces that does not touch the flight area (the P pieces
  nearest the flight area outside the 4 flight pieces; at 100 pieces these are the 96 other pieces, the control of
  the 2,460 km2 runs);
- the second geometric check (``check2.check2``, ``check2.DEFAULTS``) of the best 300 hypotheses of every list. A
  hypothesis is checked once and its statistics are shared by every list that holds it (the check is a function of
  the query and the pose only). The check reads the dense corners of the map of the list: a hypothesis whose crop
  window reaches outside the pieces of that map (core plus 400 m, the count set of a piece) is checked again on the
  corners of that map alone.
Output (results/): lists ``sc-r1-hyp-<v>-P<P>[-nim].npz`` (format of ``pc_order --write``) and statistics
``g2-stats-sc-r1-<v>-P<P>-s0[-nim]-rts.npz`` (format of ``g2_check.py``), v = b512 / b256 / b128. No truth is read.

    scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=1 uv run python scripts/aerial/sc_r1_check.py
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g2_check import load_queries  # noqa: E402
from g2_mapcache import path_for  # noqa: E402
from pc_order import merged_rank  # noqa: E402
from sc_global import FLIGHT, load_groups, nested, query_groups  # noqa: E402

from ellipse_recog.aerial import check2 as C2  # noqa: E402
from ellipse_recog.aerial import pieces as PC  # noqa: E402
from ellipse_recog.aerial.data import OUT  # noqa: E402

RES = f'{OUT}/results'
SIZES = (1, 4, 9, 16, 25, 49, 100)
N = 300
MARGIN = 400.0                                       # count set of a piece: its core plus this margin
# pieces by their distance from the corner of pieces 44, 45, 54, 55 (the order of scripts/aerial/sc_chain.sh)
ORDER = [44, 45, 54, 55, 34, 35, 43, 46, 53, 56, 64, 65, 33, 36, 63, 66, 24, 25, 42, 47, 52, 57, 74, 75, 23,
         26, 32, 37, 62, 67, 73, 76, 22, 27, 72, 77, 14, 15, 41, 48, 51, 58, 84, 85, 13, 16, 31, 38, 61, 68,
         83, 86, 12, 17, 21, 28, 71, 78, 82, 87, 11, 18, 81, 88, 4, 5, 40, 49, 50, 59, 94, 95, 3, 6, 30,
         39, 60, 69, 93, 96, 2, 7, 20, 29, 70, 79, 92, 97, 1, 8, 10, 19, 80, 89, 91, 98, 0, 9, 90, 99]
_G = {}


def control_pieces(P: int):
    return [p for p in ORDER if p not in FLIGHT][:P]


def piece_boxes(pieces):
    """(n, 4) boxes x0, y0, x1, y1 of the count sets of the pieces (core plus MARGIN), as piece_count_set."""
    import json
    from sc_run import REF
    meta = json.load(open(f'{OUT}/pieces_runs/{REF}/meta.json'))
    grid = PC.PieceGrid(meta['lo'], meta['hi'], meta['size'])
    out = []
    for p in pieces:
        c0, c1 = grid.box(p)
        out.append(np.r_[np.asarray(c0) - MARGIN, np.asarray(c1) + MARGIN])
    return np.array(out)


def window(q, head, t, s=1.03, pad=10.0):
    """The crop box of check2 for a pose (placed query box plus the margin; scale up to s, refit moves of pad)."""
    p = (C2.rot(head) @ (s * q).T).T + t
    m = C2.DEFAULTS['margin'] + pad
    return p.min(0) - m, p.max(0) + m


def inside(lo, hi, boxes) -> bool:
    """The box [lo, hi] lies in the union of the boxes (tested on a 6 x 6 grid of points)."""
    xs, ys = np.linspace(lo[0], hi[0], 6), np.linspace(lo[1], hi[1], 6)
    P = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
    ok = np.zeros(len(P), bool)
    for b in boxes:
        ok |= (P[:, 0] >= b[0]) & (P[:, 0] < b[2]) & (P[:, 1] >= b[1]) & (P[:, 1] < b[3])
    return bool(ok.all())


def work(job):
    q, items = job
    cmap, Qs = _G['cmap'], _G['Qs']
    p, pd_, ps = Qs[q]
    out = []
    for key, head, t in items:
        t0 = time.perf_counter()
        out.append((key, C2.check2(p, pd_, ps, cmap, float(head), np.asarray(t), 1.0, {}), time.perf_counter() - t0))
    return q, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--bins', type=int, nargs='+', default=[512, 256, 128])
    ap.add_argument('--sizes', type=int, nargs='+', default=list(SIZES))
    a = ap.parse_args()
    t_start = time.time()
    log = lambda s: print(f'[{time.time() - t_start:7.1f} s] {s}', flush=True)  # noqa: E731
    G = load_groups()
    frames = np.load(f'{OUT}/scaling/sc-groups/0044.npz')['frame']
    nq = len(frames)
    # ---- the lists (no truth): per (bins, size, control) the kept groups of every query
    lists = {}
    for P in a.sizes:
        for ctrl in (False, True):
            pieces = control_pieces(P) if ctrl else nested(P)
            pieces = sorted(pieces)                    # the concatenation order of pc_order (piece ids ascending)
            for q in range(nq):
                g = query_groups(G, pieces, q)
                for B in a.bins:
                    sel = np.flatnonzero(g['pos'] < B)
                    _, kk = merged_rank(g['tail'][sel], g['count'][sel], g['votes'][sel], g['t'][sel],
                                        g['head'][sel], np.zeros(len(sel), bool))
                    k = sel[kk][:1000]
                    lists.setdefault((B, P, ctrl), [None] * nq)[q] = {f: g[f][k] for f in
                                                                       ('piece', 'pos', 't', 'head', 'count', 'votes',
                                                                        'tail')}
        log(f'lists of {P} pieces')
    # ---- hypotheses to check: the best N of every list; those whose window leaves the map get their own check
    Qs = load_queries(frames, 0)
    boxes = {}
    todo = {}                                          # (q, piece, pos) -> (head, t), checked on the whole map
    border = {}                                        # (map, q, piece, pos) -> (head, t), checked on that map only
    use_border = {}                                    # (B, P, ctrl, q, k) -> True when the list entry is a border one
    for (B, P, ctrl), per in lists.items():
        mk = (P, ctrl)
        if mk not in boxes:
            boxes[mk] = piece_boxes(control_pieces(P) if ctrl else nested(P))
        for q, L in enumerate(per):
            for k in range(min(N, len(L['piece']))):
                key = (q, int(L['piece'][k]), int(L['pos'][k]))
                lo, hi = window(Qs[q][0], L['head'][k], L['t'][k])
                if inside(lo, hi, boxes[mk]):
                    todo[key] = (L['head'][k], L['t'][k])
                else:
                    border[(mk,) + key] = (L['head'][k], L['t'][k])
                    use_border[(B, P, ctrl, q, k)] = True
    log(f'{len(todo)} hypotheses to check on the whole map, {len(border)} near a map border; lists {len(lists)}')
    t0 = time.time()
    cmap = C2.CornerMap.load(path_for('harris05_d12k_ow4', 24800.0))
    log(f'map corners {len(cmap.x)} loaded in {time.time() - t0:.0f} s')
    _G.update(cmap=cmap, Qs=Qs)
    jobs = {}
    for key, (h, t) in todo.items():
        jobs.setdefault(key[0], []).append((key, h, t))
    res, ms = {}, []
    import multiprocessing as mp
    with mp.get_context('fork').Pool(a.workers) as pool:
        for n_done, (q, out) in enumerate(pool.imap_unordered(work, sorted(jobs.items()), chunksize=1)):
            for key, r, dt in out:
                res[key] = r
                ms.append(dt * 1e3)
            if n_done % 25 == 0:
                log(f'query {n_done + 1}/{len(jobs)} checked')
    log(f'{len(res)} checks, {np.median(ms):.2f} ms median per hypothesis (one worker)')
    # border hypotheses: on the corners of their map only
    bres = {}
    for mk in sorted({k[0] for k in border}):
        idx = np.unique(np.concatenate([cmap.crop(b[:2], b[2:]) for b in boxes[mk]]))
        sub = C2.CornerMap(cmap.x[idx], cmap.d[idx], cmap.s[idx], cmap.cell, cmap.origin)
        n = 0
        for key, (h, t) in border.items():
            if key[0] != mk:
                continue
            q = key[1]
            bres[key] = C2.check2(Qs[q][0], Qs[q][1], Qs[q][2], sub, float(h), np.asarray(t), 1.0, {})
            n += 1
        log(f'map {mk}: {len(idx)} corners, {n} border hypotheses checked')
        del sub
    # ---- write the lists and the statistics
    n_q = np.array([len(x[0]) for x in Qs])
    for (B, P, ctrl), per in lists.items():
        v = f'b{B}'
        lname = f'sc-r1-hyp-{v}-P{P}{"-nim" if ctrl else ""}'
        out = dict(count=np.full((nq, 1000), -1, np.int32), votes=np.zeros((nq, 1000), np.int32),
                   t=np.full((nq, 1000, 3), np.nan), head=np.full((nq, 1000), np.nan),
                   piece=np.full((nq, 1000), -1, np.int32), score=np.full((nq, 1000), np.nan))
        rows = [[None] * N for _ in range(nq)]
        nb = 0
        for q, L in enumerate(per):
            m = len(L['piece'])
            out['count'][q, :m] = L['count']
            out['votes'][q, :m] = L['votes']
            out['t'][q, :m, :2] = L['t']
            out['t'][q, :m, 2] = 0.0
            out['head'][q, :m] = L['head']
            out['piece'][q, :m] = L['piece']
            out['score'][q, :m] = L['tail']
            for k in range(min(N, m)):
                key = (q, int(L['piece'][k]), int(L['pos'][k]))
                if use_border.get((B, P, ctrl, q, k)):
                    rows[q][k] = bres[((P, ctrl),) + key]
                    nb += 1
                else:
                    rows[q][k] = res[key]
        np.savez(f'{RES}/{lname}.npz', frame=frames, **out)
        keys = sorted({k for rr in rows for r in rr if r for k in r})
        S = {k: np.full((nq, N), np.nan) for k in keys}
        for q, rr in enumerate(rows):
            for k_, r in enumerate(rr):
                if r:
                    for k in keys:
                        S[k][q, k_] = r.get(k, np.nan)
        sname = f'sc-r1-{v}-P{P}-s0{"-nim" if ctrl else ""}-rts'
        np.savez(f'{RES}/g2-stats-{sname}.npz', frame=frames, n_query=n_q, list=lname, N=N, strip=0, ms=np.array(ms),
                 prm=repr(dict(C2.DEFAULTS)), border=nb, **S)
    log(f'wrote {len(lists)} lists and statistics')


if __name__ == '__main__':
    main()
