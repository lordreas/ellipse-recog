"""L3 evaluation (agent "litideas"): sequential log-odds verification as the one-view score, on the vectors of
``li_l3.py`` (matched or not, chance of a match; query corners in the order of strength) at the refined poses of
the second check. The truth enters only here (labels, and the fitted variant of q, which is fitted on the true
hypotheses of the other half of the queries).

Log odds per corner: matched log((q + (1 - q) p) / p), unmatched log(1 - q); the score is their sum.
- ``q048``: q = 0.48 for every corner (the measured repeatability of the brief);
- ``qfit``: q per strength third (strongest, middle, weakest third of the corners of the query), fitted on the true
  hypotheses of the other half (method of moments: q = (matched - p) / (1 - p), summed over the corners).
Decisions (found / near / wrong place / control acceptances):
- ``full``: the 300 hypotheses ordered by the full sum; the first is accepted if its sum passes the tail rule 1e-3
  (thresholds from the other half, the larger of the in-map and control values; and frozen from all queries);
- ``seq``: Astrometry.net form: the hypotheses in the order of the vote list; each is tested corner by corner
  (strongest first) until its running sum passes the accept bound A or falls to the reject bound B; the answer is
  the first accepted hypothesis. A is the tail rule 1e-3 on the statistic of the test (the largest running sum
  before B is reached) of the wrong hypotheses and of the control (other half); reported: mean corners tested.

    scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/li_l3_eval.py --r 2
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import g2_eval as G
import li_common as LC
import li_eval as LE

RES = LC.RES


def load_vec(stats: str, r: float):
    z = np.load(f'{LC.CACHE}/l3-{stats}-r{r:g}.npz')
    off = z['off']
    out = []
    for i in range(len(z['n'])):
        out.append((z['matched'][:, off[i]:off[i + 1]], z['pb'][:, off[i]:off[i + 1]].astype(np.float64)))
    return out, z['ms']


def terc(n):
    """Strength third of each corner of a query (corners are in strength order): 0 strongest ... 2 weakest."""
    return np.minimum((3 * np.arange(n)) // max(n, 1), 2)


def lo_matrix(M, PB, qv):
    """Log odds per hypothesis and corner (N, n); qv per corner."""
    qv = np.broadcast_to(qv, M.shape[1:])
    pm = qv + (1 - qv) * PB
    lo = np.where(M, np.log(pm / PB), np.log(1 - qv))
    return np.where(np.isfinite(PB), lo, np.nan)


def fit_q(V, d, rows):
    """q per strength third from the true hypotheses of the queries ``rows`` (ORACLE fit on one half): for each
    query the true hypothesis nearest to the truth (refined pose)."""
    m = np.zeros(3)
    p = np.zeros(3)
    n = np.zeros(3)
    for qi in rows:
        tr = np.flatnonzero(d['rtrue'][qi] & d['valid'][qi])
        if not len(tr):
            continue
        k = tr[np.argmin(d['rdist'][qi, tr])]
        M, PB = V[qi]
        t = terc(M.shape[1])
        for c in range(3):
            s = t == c
            m[c] += M[k, s].sum()
            p[c] += PB[k, s].sum()
            n[c] += (1 - PB[k, s]).sum()
    return np.clip((m - p) / np.maximum(n, 1e-9), 0.02, 0.98)


def scores(V, qmode, qfits=None):
    """Full sums (Q, N) and the per-hypothesis LO matrices."""
    S, LOs = [], []
    for qi, (M, PB) in enumerate(V):
        if qmode == 'q048':
            qv = np.full(M.shape[1], 0.48)
        else:
            qv = qfits['odd' if qi % 2 == 0 else 'even'][terc(M.shape[1])]   # parameters of the other half
        L = lo_matrix(M, PB, qv)
        LOs.append(L)
        S.append(np.nansum(L, 1) if np.isfinite(PB).any() else np.full(M.shape[0], np.nan))
    S = np.array(S)
    valid = np.array([np.isfinite(PB).all(1) for _, PB in V])
    return np.where(valid, S, np.nan), LOs


def seq_stat(L, B):
    """For each hypothesis (rows of L): the running sums; the statistic of the sequential test = the largest running
    sum before the sum first falls to B; and the index where it falls (n if never)."""
    cs = np.cumsum(np.nan_to_num(L), 1)
    below = cs <= B
    stopB = np.where(below.any(1), below.argmax(1), cs.shape[1])
    idx = np.arange(cs.shape[1])[None, :]
    stat = np.where(idx < stopB[:, None], cs, -np.inf).max(1)
    stat = np.where(stopB == 0, cs[:, 0], stat)
    return cs, stat, stopB


def seq_decide(LOs, d, c, LOc, B, valid_d, valid_c, rows_cal):
    """Thresholds per half, then the sequential procedure on the counted half. Returns per-query rows and counts."""
    st_d, st_c, cs_d, cs_c, sb_d, sb_c = [], [], [], [], [], []
    for L in LOs:
        cs, st, sb = seq_stat(L, B)
        cs_d.append(cs), st_d.append(st), sb_d.append(sb)
    for L in LOc:
        cs, st, sb = seq_stat(L, B)
        cs_c.append(cs), st_c.append(st), sb_c.append(sb)
    Sd = np.where(valid_d, np.array(st_d), -np.inf)
    Sc = np.where(valid_c, np.array(st_c), -np.inf)
    N = Sd.shape[1]
    thr = {}
    for h, rows in rows_cal.items():
        thr[h] = max(G.tail_threshold(Sd, d, rows, N), G.tail_threshold(Sc, c, rows, N))
    out, cout, ncorn, nhyp = [], [], [], []
    for side, S, CS, SB, dd, lst in ((0, Sd, cs_d, sb_d, d, out), (1, Sc, cs_c, sb_c, c, cout)):
        for qi in range(S.shape[0]):
            A = thr['odd' if qi % 2 == 0 else 'even']
            acc = np.flatnonzero(S[qi] > A)
            k = int(acc[0]) if len(acc) else -1                  # first accepted in the order of the vote list
            last = k if k >= 0 else N - 1
            # corners tested: for each hypothesis tested, up to the first crossing of A or B
            for kk in range(last + 1):
                if not np.isfinite(S[qi, kk]):
                    continue
                cs = CS[qi][kk]
                hitA = np.flatnonzero(cs > A)
                stop = min(int(hitA[0]) if len(hitA) else len(cs), int(SB[qi][kk]))
                ncorn.append(min(stop + 1, len(cs)))
            nhyp.append(last + 1)
            o = G.outcome(dd, qi, k, in_map=(side == 0)) if k >= 0 else 'none'
            lst.append(dict(frame=int(dd['frame'][qi]), half='even' if qi % 2 == 0 else 'odd', B=B, thr=A, chosen=k,
                            accepted=k >= 0, te=dd['rdist'][qi, k] if k >= 0 else np.nan,
                            re=dd['rdang'][qi, k] if k >= 0 else np.nan, found=o == 'found', near=o == 'near',
                            wrong_place=o == 'wrong_place',
                            true_in_N=bool(dd['ltrue'][qi].any()) if side == 0 else False))
    return pd.DataFrame(out), pd.DataFrame(cout), thr, float(np.mean(ncorn)), float(np.mean(nhyp))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--r', type=float, default=2.0)
    ap.add_argument('--B', type=float, nargs='+', default=[-10.0, -20.0, -1e9])
    a = ap.parse_args()
    name = LC.STATS[0]
    cname = name.replace('-s0-', '-s0-nim-')
    d, c = G.load(name), G.load(cname)
    V, ms = load_vec(name, a.r)
    Vc, _ = load_vec(cname, a.r)
    halves = {'even': np.arange(0, len(V), 2), 'odd': np.arange(1, len(V), 2)}
    qfits = {h: fit_q(V, d, rows) for h, rows in halves.items()}
    print('q fitted per strength third (strongest first): even half', np.round(qfits['even'], 3), 'odd half',
          np.round(qfits['odd'], 3), flush=True)
    summary = dict(qfits={h: v.tolist() for h, v in qfits.items()}, ms_vectors_median=float(np.nanmedian(ms)))
    for qmode in ('q048', 'qfit'):
        S, LOs = scores(V, qmode, qfits)
        Sc, LOc = scores(Vc, qmode, qfits)
        key = f'l3_{qmode}'
        d[key], c[key] = S, Sc
        out = LE.report(f'l3-r{a.r:g}', d, c, [key], 300, None)
        summary.update(out)
        for B in a.B:
            df, cf, thr, nc, nh = seq_decide(LOs, d, c, LOc, B, np.isfinite(S), np.isfinite(Sc), halves)
            s = dict(found=int(df.found.sum()), near=int(df.near.sum()), wrong=int(df.wrong_place.sum()),
                     ctrl=int(cf.accepted.sum()), thr_even_cal=thr['even'], thr_odd_cal=thr['odd'],
                     corners_per_hyp=nc, hyps_per_query=nh)
            summary[f'{key}|seq|B{B:g}'] = s
            tagB = 'none' if B < -1e8 else f'{-B:g}'
            df.to_csv(f'{RES}/li-l3-r{a.r:g}-{qmode}-seqB{tagB}.csv', index=False)
            cf.to_csv(f'{RES}/li-l3-r{a.r:g}-nim-{qmode}-seqB{tagB}.csv', index=False)
            print(f'  {key} sequential B={B:g}: {s["found"]}/{s["near"]}/{s["wrong"]}/{s["ctrl"]} (A {thr["even"]:.1f} / '
                  f'{thr["odd"]:.1f}); corners per hypothesis {nc:.1f}; hypotheses per query {nh:.1f}', flush=True)
    json.dump(summary, open(f'{RES}/li-l3-r{a.r:g}.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
