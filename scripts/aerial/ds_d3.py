"""D3 (agent "desc"): prediction with the vote model of docs/sat_dims.md, thinned by the descriptor test.

The model of the agent "dims" (``dm_study.py`` passes, ``dm_vote.py`` rule): per query the votes of the true bin
(ORACLE true pass) and the chance bins of 1 km2 sample blocks (each query against 4 blocks), scaled to a piece of
5.4 x 5.4 km; the true bin is "verified" if fewer than 512 chosen chance bins of its piece have at least as many
votes. The descriptor test (every corner pair of a candidate must pass; per pair the true share kept s_t and the
chance share kept s_c of ``ds_thr.py``, after the direction test) thins the votes:
- true bin: votes V -> V s_t^k (k corners per tuple; expectation, rounded down);
- chance bins, two models (the truth lies between them):
  ``indep``: every candidate passes alone with s_c^k: the bins with >= x votes after the test =
  sum over bins of P(Binomial(v, s_c^k) >= x), from the histogram of ALL bins of the block (no suppression: more
  chance bins than the engine verifies, so this side is pessimistic on the bins and optimistic on the independence);
  ``clump``: a chance bin of v votes is a clump of m corners with C(m, k) >= v (every k-subset of m coincident corners
  votes); each corner passes with s_c; votes after = min(v, C(m', k)), m' ~ Binomial(m, s_c) (exact expectation of the
  count of bins with >= x votes); from the chosen bins (with the engine's suppression) of the stored best 300 per
  block and query.
Predicted: queries with the true bin verified (of 204) at 512 bins per piece, and the 512th chance bin.

    env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_d3.py
Output: results/ds-d3-model.csv (one row per construction, tolerance, test and model) and ds-d3-queries.csv.
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.special import comb
from scipy.stats import binom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_lib as D  # noqa: E402

DIAG = f'{D.OUT}/diag'
A_PIECE = 5.4 * 5.4
B = 512
# construction: (true tag, chance tag, variant, r, a, corners per tuple, label)
CONS = [('a_own', 'a_own', 'k3_fit', 2.5, 10.0, 3, 'triples, take 8, cap 1,024 (today), 2.5 m 10 deg'),
        ('a_own', 'a_own', 'k3_fit', 3.0, 15.0, 3, 'triples, take 8, cap 1,024, 3.0 m 15 deg'),
        ('tl_k3', 'tl_k3', 'k3_d3', 3.5, 10.0, 3, 'triples, take 8, cap 1,024, 3.5 m 10 deg'),
        ('tk_q12m12c0', 'v_q12c0', 'k3_d3', 2.5, 10.0, 3, 'triples, take 12, no cap, 2.5 m 10 deg'),
        ('tk_q16m16c0', 'v_q16c0', 'k3_d3', 2.5, 10.0, 3, 'triples, take 16, no cap, 2.5 m 10 deg'),
        ('a_own', 'a_own', 'k2_d2', 2.5, 10.0, 2, 'pairs + 2 directions, 2.5 m 10 deg'),
        ('a_own', 'a_own', 'k2_d2', 3.0, 15.0, 2, 'pairs + 2 directions, 3.0 m 15 deg')]


def load_chance(tag):
    return [np.load(f, allow_pickle=True)['res'][0] for f in sorted(glob.glob(f'{DIAG}/dm_chance_{tag}/b*.npz'))]


def bins_at_least_indep(hists, q, xs):
    """Expected chance bins per piece with >= x votes after independent thinning (q per candidate)."""
    tot = np.zeros(len(xs))
    for h in hists:
        v = np.arange(len(h))
        for i, x in enumerate(xs):
            tot[i] += float(np.sum(h * binom.sf(x - 1, v, q)))
    return tot * A_PIECE / len(hists)


def bins_at_least_clump(chosen, s_c, k, xs):
    tot = np.zeros(len(xs))
    for vs in chosen:
        for v in vs:
            m = k
            while comb(m, k) < v:
                m += 1
            mp = np.arange(m + 1)
            pm = binom.pmf(mp, m, s_c)
            vv = np.minimum(v, comb(mp, k))
            for i, x in enumerate(xs):
                tot[i] += float(np.sum(pm[vv >= x]))
    return tot * A_PIECE / len(chosen)


def threshold(counts, xs):
    """Votes of the 512th chance bin: the largest x with at least B bins >= x (0 if none)."""
    ok = np.flatnonzero(counts >= B)
    return int(xs[ok].max()) if len(ok) else 0


def main():
    thr = json.load(open(f'{D.DESC}/thr_sp50_m32.json'))
    tests = [('none', 1.0, 1.0)] + [(f'1/{k}', thr[f'h5k/1/{k}']['true_kept'], 1.0 / k) for k in (4, 8, 16, 32)]
    xs = np.arange(1, 80)
    rows, qrows = [], []
    for ttag, ctag, v, r, a, k, label in CONS:
        T = pd.read_csv(f'{DIAG}/dm_true_{ttag}.csv')
        T = T[(T.variant == v) & (T.r == r) & (T.a == a)].set_index('frame')
        R = load_chance(ctag)
        qids = sorted({kk[-1] for res in R for kk in res if kk[0] == 'cand'})
        if not len(T) or not any(('hist', v, r, a, qids[0]) in res for res in R):
            print('missing', ttag, ctag, v, r, a)
            continue
        frames = T.index.to_numpy()
        cand = np.array([[res.get(('cand', v, r, a, q), np.nan) for res in R] for q in qids], float)
        cand_2460 = float(np.median(np.nanmean(cand, 1))) * 2460
        for name, s_t, s_c in tests:
            for model in ('indep', 'clump'):
                if name == 'none' and model == 'clump':
                    continue
                ver, t512 = [], []
                cache = {}
                for qi, fr in enumerate(frames):
                    qs = qids[int(np.argmin(np.abs(np.array(qids) - qi)))]
                    if qs not in cache:
                        if model == 'indep':
                            hists = [res[('hist', v, r, a, qs)] for res in R if ('hist', v, r, a, qs) in res]
                            cnt = bins_at_least_indep(hists, s_c ** k, xs)
                        else:
                            ch = [res[('chosen', v, r, a, qs)][0] for res in R if ('chosen', v, r, a, qs) in res]
                            cnt = bins_at_least_clump(ch, s_c, k, xs)
                        cache[qs] = cnt
                    cnt = cache[qs]
                    tv = int(math.floor(T.loc[fr, 'votes_true'] * s_t ** k))
                    th = threshold(cnt, xs)
                    ver.append(tv > th and tv > 0)
                    t512.append(th)
                    qrows.append(dict(cons=label, test=name, model=model, frame=int(fr), votes_true_before=int(
                        T.loc[fr, 'votes_true']), votes_true_after=tv, t512=th, verified=bool(ver[-1])))
                rows.append(dict(cons=label, variant=v, r=r, a=a, corners=k, test=name, model=model, s_t_pair=s_t,
                                 s_c_pair=s_c, true_kept_tuple=s_t ** k, chance_kept_cand=s_c ** k,
                                 bits_added=-k * math.log2(s_c) if s_c < 1 else 0.0,
                                 cand_2460_before=cand_2460, cand_2460_after=cand_2460 * s_c ** k,
                                 votes_true_med=float(np.median(T.votes_true)) * s_t ** k,
                                 t512_med=float(np.median(t512)), verified=int(np.sum(ver))))
                print(f'{label:48s} {name:5s} {model:5s}: verified {int(np.sum(ver)):3d}, 512th chance bin '
                      f'{np.median(t512):.0f}, true votes {np.median(T.votes_true) * s_t ** k:.1f}', flush=True)
    pd.DataFrame(rows).to_csv(f'{D.RES}/ds-d3-model.csv', index=False)
    pd.DataFrame(qrows).to_csv(f'{D.RES}/ds-d3-queries.csv', index=False)


if __name__ == '__main__':
    main()
