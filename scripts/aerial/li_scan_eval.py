"""L1 evaluation (agent "litideas"): the exhaustive pose scan merged over map areas, against the hash vote lists of
the same map size. The truth enters only here (labels) and in the ORACLE file of ``li_scan.py --oracle``.

Areas (pieces of the 5 km grid of the 2,460 km2 map; the control leaves the flight pieces 44, 45, 54, 55 out):
- ``a100``: the 4 flight pieces (100 km2); control: pieces 24, 25, 34, 35 (100 km2, west of them);
- ``a625``: the box of +-12.5 km around the map centre (the map of the 625 km2 hash list); control: the 25
  non-flight pieces nearest the flight pieces (625 km2);
- ``a2460``: all 100 pieces; control: the 96 non-flight pieces (2,360 km2, as the control of the hash lists).

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/li_scan_eval.py --tag c1h15 \
        --areas a100 a625 a2460 [--write-lists]

Writes results/li-scan-<tag>-<area>.csv (one row per query), results/li-scan-<tag>.json (counts), and with
``--write-lists`` the best 300 local maxima of each query as hypothesis lists for the second check
(results/li-scan-<tag>-<area>-s0.npz and the control's -s0-nim.npz, the keys of the hash lists).
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import pandas as pd

import li_common as LC

SCAN = f'{LC.CACHE}/scan'
NONFLIGHT = [p for p in range(LC.n_pieces()) if p not in LC.FLIGHT_PIECES]


def _near_nonflight(k: int):
    c = LC.piece_box(44)[1]                            # the corner shared by the 4 flight pieces
    d = [(float(np.hypot(*(0.5 * (LC.piece_box(p)[0] + LC.piece_box(p)[1]) - c))), p) for p in NONFLIGHT]
    return [p for _, p in sorted(d)[:k]]


def _box_pieces(lo, hi):
    out = []
    for p in range(LC.n_pieces()):
        a, b = LC.piece_box(p)
        if np.all(a < hi) and np.all(b > lo):
            out.append(p)
    return out


B625 = (LC.CENTRE - 12500.0, LC.CENTRE + 12500.0)
AREAS = {
    'a100': dict(pieces=list(LC.FLIGHT_PIECES), box=None, ctrl=[24, 25, 34, 35], km2=100.0, ckm2=100.0),
    'a625': dict(pieces=_box_pieces(*B625), box=B625, ctrl=_near_nonflight(25), km2=625.0, ckm2=625.0),
    'a2460': dict(pieces=list(range(LC.n_pieces())), box=None, ctrl=NONFLIGHT, km2=2460.0, ckm2=2360.0),
}
HASH = {'a100': (LC.LIST[0], (LC.piece_box(44)[0], LC.piece_box(55)[1])), 'a625': (LC.LIST['625'], None),
        'a2460': (LC.LIST[0], None)}
# the rank merge of the pair list and the triple list (fixed pair key; docs/scale_plan.md 10.22): 186 of 204 in 300
HASH_MERGED = {'a625': 'pc-hyp1000-pc-tk625-mrrk2t12fix-g512-s0-ordnfa',
               'a2460': 'pc-hyp1000-pc-tk2460-mrrk2t12fix-g512-s0-ordnfa'}


def load_piece(tag, p):
    return np.load(f'{SCAN}/{tag}/piece_{p}.npz')


def merged(tag, pieces, box, nq, keep=1000, cache=None):
    """Per query: maxima of the pieces (score desc; ties: piece order, then rank in the piece), restricted to the
    box; and the histogram of all maxima scores (pieces fully inside the box only, else from the kept maxima)."""
    S, X, Y, H, PC = [], [], [], [], []
    z0 = cache[pieces[0]] if cache is not None else load_piece(tag, pieces[0])
    hbin = float(z0['hbin']) if 'hbin' in z0 else 1.0
    hn = z0['hist'].shape[1]
    hist = np.zeros((nq, hn), np.int64)
    ms = np.zeros(nq)
    msq = np.zeros(nq)
    exact = True
    for p in pieces:
        z = cache[p] if cache is not None else load_piece(tag, p)
        s, x, y, h = z['score'][:nq].astype(np.float64), z['tx'][:nq], z['ty'][:nq], z['head'][:nq]
        a, b = LC.piece_box(p)
        inside = box is None or (np.all(a >= box[0]) and np.all(b <= box[1]))
        if inside:
            hist += z['hist'][:nq]
        else:
            ok = (x >= box[0][0]) & (x < box[1][0]) & (y >= box[0][1]) & (y < box[1][1]) & (s >= 0)
            s = np.where(ok, s, -1)
            exact = False                              # the histogram of a cut piece holds only its kept maxima
            for qi in range(nq):
                v = s[qi][s[qi] >= 0]
                hist[qi] += np.bincount(np.minimum((v / hbin).astype(np.int64), hn - 1), minlength=hn)[:hn]
        S.append(s), X.append(x), Y.append(y), H.append(h), PC.append(np.full(s.shape, p))
        ms += z['ms_kernel'][:nq]
        msq += z['ms_query'][:nq]
    S, X, Y, H, PC = (np.concatenate(v, 1) for v in (S, X, Y, H, PC))
    o = np.argsort(-S, axis=1, kind='stable')[:, :keep]
    g = lambda a: np.take_along_axis(a, o, 1)  # noqa: E731
    return dict(score=g(S), tx=g(X), ty=g(Y), head=g(H), piece=g(PC), hist=hist, ms=ms, msq=msq, hist_exact=exact,
                hbin=hbin)


def ranks(hist, s, hbin=1.0):
    """Rank of a score among the maxima: 1 + number in higher histogram bins (optimistic) and the number in its bin
    or higher (pessimistic, includes the maximum itself). Integer scores (bins of 1): exact up to ties."""
    b = np.minimum(np.floor(np.asarray(s, np.float64) / hbin + 1e-9).astype(np.int64), hist.shape[1] - 1)
    above = np.array([hist[q, b[q] + 1:].sum() if s[q] >= 0 else -1 for q in range(len(s))])
    ateq = np.array([hist[q, b[q]:].sum() if s[q] >= 0 else -1 for q in range(len(s))])
    return np.where(s >= 0, above + 1, -1), np.where(s >= 0, ateq, -1)


def hash_rank(name, box, frames, tt, th):
    z = np.load(f'{LC.RES}/{name}.npz')
    pos = {int(f): k for k, f in enumerate(z['frame'])}
    idx = np.array([pos[int(f)] for f in frames])     # some lists hold the frames in another order
    t, h = z['t'][idx, :, :2], z['head'][idx]
    ok = np.isfinite(h) & (z['count'][idx] >= 0)
    if box is not None:
        ok &= (t[..., 0] >= box[0][0]) & (t[..., 0] < box[1][0]) & (t[..., 1] >= box[0][1]) & (t[..., 1] < box[1][1])
    out = np.full(len(frames), -1)
    for q in range(len(frames)):
        idx = np.flatnonzero(ok[q])                    # the list order restricted to the area
        te = np.hypot(*(t[q, idx] - tt[q]).T)
        re = LC.ang_deg(h[q, idx], th[q])
        tr = np.flatnonzero(LC.is_true(te, re))
        out[q] = int(tr[0]) + 1 if len(tr) else -1
    return out


def write_list(path, frames, m, N=300):
    nq = len(frames)
    s = m['score'][:, :N]
    valid = s >= 0
    t = np.concatenate([np.stack([m['tx'][:, :N], m['ty'][:, :N]], -1), np.zeros((nq, N, 1))], -1)
    np.savez(path + '.tmp.npz', frame=frames, count=np.where(valid, s, -1).astype(np.int32),
             votes=np.zeros((nq, N), np.int32), t=np.where(valid[..., None], t, np.nan),
             head=np.where(valid, m['head'][:, :N], np.nan), piece=m['piece'][:, :N].astype(np.int32),
             score=np.where(valid, s, np.nan).astype(np.float64))
    os.replace(path + '.tmp.npz', path)
    print('wrote', path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--areas', nargs='+', default=['a100'])
    ap.add_argument('--write-lists', action='store_true')
    ap.add_argument('--nq', type=int, default=204)
    ap.add_argument('--null', action='store_true', help='also the best wrong score per piece (all 100 pieces)')
    a = ap.parse_args()
    params = json.load(open(f'{SCAN}/{a.tag}/params.json'))
    tt, th = LC.truth(0)
    tt, th = tt[:a.nq], th[:a.nq]
    frames = LC.tune_frames(0)[:a.nq]
    orc = pd.read_csv(f'{LC.RES}/li-scan-oracle-{a.tag}.csv').set_index('q')
    allp = sorted({p for ar in a.areas for p in AREAS[ar]['pieces'] + AREAS[ar]['ctrl']})
    cache = {p: dict(np.load(f'{SCAN}/{a.tag}/piece_{p}.npz')) for p in allp}
    summ = dict(params=params)
    for ar in a.areas:
        A = AREAS[ar]
        m = merged(a.tag, A['pieces'], A['box'], a.nq, cache=cache)
        c = merged(a.tag, A['ctrl'], None, a.nq, cache=cache)
        te = np.hypot(m['tx'] - tt[:, :1], m['ty'] - tt[:, 1:])
        re = LC.ang_deg(m['head'], th[:, None])
        val = m['score'] >= 0
        tru = LC.is_true(te, re) & val
        wrong = (te > LC.WRONG_M) & val
        first_true = np.array([int(np.flatnonzero(tru[q])[0]) + 1 if tru[q].any() else -1 for q in range(a.nq)])
        best_false = np.array([m['score'][q, np.flatnonzero(wrong[q])[0]] if wrong[q].any() else -1
                               for q in range(a.nq)])
        s_tm = orc.loc[np.arange(a.nq), 's_truemax'].to_numpy().astype(np.float64)
        r_lo, r_hi = ranks(m['hist'], s_tm, m['hbin'])
        hname, hbox = HASH[ar]
        hr = hash_rank(hname, hbox, frames, tt, th)
        hm = hash_rank(HASH_MERGED[ar], None, frames, tt, th) if ar in HASH_MERGED else np.full(a.nq, -2)
        df = pd.DataFrame(dict(
            frame=frames, qidx=np.arange(a.nq), half=np.where(np.arange(a.nq) % 2, 'odd', 'even'),
            s_truepose=orc.loc[np.arange(a.nq), 's_truepose'].to_numpy(),
            s_truepose_nb=orc.loc[np.arange(a.nq), 's_truepose_nb'].to_numpy(), s_truemax=s_tm,
            rank_lo=r_lo, rank_hi=r_hi, first_true_in_list=first_true,
            best_score=m['score'][:, 0], best_te=te[:, 0], best_re=re[:, 0], best_found=tru[:, 0],
            best_false=best_false, n_maxima=m['hist'].sum(1), ctrl_best=c['score'][:, 0],
            hash_rank=hr, hash_rank_merged=hm, ms_kernel=m['ms'], ms_query=m['msq'], ms_kernel_ctrl=c['ms']))
        # one-view decision on the scan score: threshold = the largest control best score (all queries, in-sample;
        # and from the other half)
        thr_all = float(df.ctrl_best.max())
        thr_h = {h: float(df.ctrl_best[df.half == h].max()) for h in ('even', 'odd')}
        df['thr_halves'] = np.where(df.half == 'even', thr_h['odd'], thr_h['even'])
        df['acc_all'] = df.best_score > thr_all
        df['acc_halves'] = df.best_score > df.thr_halves
        df['ctrl_acc_halves'] = df.ctrl_best > df.thr_halves
        out = f'{LC.RES}/li-scan-{a.tag}-{ar}.csv'
        df.to_csv(out, index=False)
        print('wrote', out, flush=True)

        def cnt(acc):
            return dict(found=int((acc & df.best_found).sum()),
                        near=int((acc & ~df.best_found & (df.best_te <= LC.WRONG_M)).sum()),
                        wrong=int((acc & (df.best_te > LC.WRONG_M)).sum()))
        has = df.s_truemax >= 0
        s = dict(km2=A['km2'], ctrl_km2=A['ckm2'], n_pieces=len(A['pieces']), hist_exact=m['hist_exact'],
                 true_max_exists=int(has.sum()),
                 scan_rank1=int((has & (df.rank_hi == 1)).sum()), scan_rank1_opt=int((has & (df.rank_lo == 1)).sum()),
                 scan_in10=int((has & (df.rank_hi <= 10)).sum()), scan_in300=int((has & (df.rank_hi <= 300)).sum()),
                 scan_in300_opt=int((has & (df.rank_lo <= 300)).sum()),
                 list_first_true1=int((df.first_true_in_list == 1).sum()),
                 list_in300=int(((df.first_true_in_list >= 1) & (df.first_true_in_list <= 300)).sum()),
                 hash_rank1=int((df.hash_rank == 1).sum()), hash_in10=int(((df.hash_rank >= 1) & (df.hash_rank <= 10)).sum()),
                 hash_in300=int(((df.hash_rank >= 1) & (df.hash_rank <= 300)).sum()),
                 hashm_rank1=int((df.hash_rank_merged == 1).sum()),
                 hashm_in300=int(((df.hash_rank_merged >= 1) & (df.hash_rank_merged <= 300)).sum()),
                 scan_not_hashm_300=int(((df.first_true_in_list >= 1) & (df.first_true_in_list <= 300) &
                                         ~((df.hash_rank_merged >= 1) & (df.hash_rank_merged <= 300))).sum()),
                 scan_not_hash_300=int(((df.first_true_in_list >= 1) & (df.first_true_in_list <= 300) &
                                        ~((df.hash_rank >= 1) & (df.hash_rank <= 300))).sum()),
                 hash_not_scan_300=int(((df.hash_rank >= 1) & (df.hash_rank <= 300) &
                                        ~((df.first_true_in_list >= 1) & (df.first_true_in_list <= 300))).sum()),
                 median_best_false=float(np.median(df.best_false)), median_ctrl_best=float(np.median(df.ctrl_best)),
                 median_true_max=float(np.median(df.s_truemax[has])), thr_all=thr_all, thr_halves=thr_h,
                 decision_all=cnt(df.acc_all), decision_halves=cnt(df.acc_halves),
                 ctrl_acc_halves=int(df.ctrl_acc_halves.sum()),
                 ms_kernel_per_query=float(df.ms_kernel.median()), ms_per_query=float(df.ms_query.median()),
                 ms_kernel_per_km2=float(df.ms_kernel.median() / A['km2']))
        summ[ar] = s
        print(ar, json.dumps(s), flush=True)
        if a.write_lists:
            write_list(f'{LC.RES}/li-scan-{a.tag}-{ar}-s0.npz', frames, m)
            write_list(f'{LC.RES}/li-scan-{a.tag}-{ar}-s0-nim.npz', frames, c)
    json.dump(summ, open(f'{LC.RES}/li-scan-{a.tag}.json', 'w'), indent=1, default=float)
    if a.null:
        null_by_area(a.tag, a.nq, tt, th, frames)


def null_by_area(tag, nq, tt, th, frames):
    """Empirical null: per query and piece the best score of a wrong place (beyond 50 m) and the best score; the
    pieces in the order of their distance to the flight pieces (results/li-scan-<tag>-null.npz)."""
    c = LC.piece_box(44)[1]
    order = sorted(range(LC.n_pieces()), key=lambda p: (float(np.hypot(*(0.5 * (LC.piece_box(p)[0] +
                                                                              LC.piece_box(p)[1]) - c))), p))
    bf = np.full((nq, len(order)), -1.0)
    km2 = np.zeros(len(order))
    for k, p in enumerate(order):
        z = np.load(f'{SCAN}/{tag}/piece_{p}.npz')
        a_, b_ = LC.piece_box(p)
        km2[k] = float(np.prod(b_ - a_)) / 1e6
        s = z['score'][:nq]
        te = np.hypot(z['tx'][:nq] - tt[:, :1], z['ty'][:nq] - tt[:, 1:])
        w = (te > LC.WRONG_M) & (s >= 0)
        bf[:, k] = np.where(w.any(1), np.where(w, s, -1).max(1), -1)
    path = f'{LC.RES}/li-scan-{tag}-null.npz'
    np.savez(path, frame=frames, order=np.array(order), km2=km2, best_false=bf,
             flight=np.isin(np.array(order), LC.FLIGHT_PIECES))
    print('wrote', path, flush=True)


if __name__ == '__main__':
    main()
