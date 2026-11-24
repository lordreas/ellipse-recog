"""Tables of the hash dimensionality study (brief "dims"; docs/sat_dims.md) from the passes of ``dm_study.py``.

Vote test: the true bin of a query is verified if fewer than B chosen chance bins of its piece have at least as many
votes as the true bin (the engine verifies the best B = 512 chosen bins per piece; "votes of the true bin > votes of
the 512th chosen bin" gives the measured 181 of 204 exactly). The chosen chance bins per km2 come from the sample
blocks (each query against every block), scaled to the map area of one piece (5.4 km x 5.4 km with the overlap).

    env -u PYTHONPATH uv run python scripts/aerial/dm_vote.py --true val_engine --chance val_engine --validate
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dm_study import REF, VARIANTS, VOTE_TOLS  # noqa: E402

from ellipse_recog.aerial.data import OUT  # noqa: E402

A_PIECE = 5.4 * 5.4          # km2 of map triples per piece (5 km core + 200 m overlap on each side)
RUNS = f'{OUT}/pieces_runs/h24800_p5o200_dircd12k_h25_b512/s0'


def load_chance(tag):
    files = sorted(glob.glob(f'{OUT}/diag/dm_chance_{tag}/b*.npz'))
    return [np.load(f, allow_pickle=True)['res'][0] for f in files], files


CH = ['chosen']                                     # result key of the vote rule (option --rule)
VT = ['votes_true']


def tail_counts(R, v, r, a, q, B_list=(128, 512, 2048)):
    """(n_blocks, vmin, counts) : chosen chance bins with votes >= x summed over the blocks, for x > vmin."""
    ch = [res.get((CH[0], v, r, a, q)) for res in R]
    ch = [c for c in ch if c is not None]
    if not ch:
        return 0, 0, None
    vmin = max(c[1] for c in ch)
    allv = np.concatenate([c[0] for c in ch]) if ch else np.zeros(0)
    return len(ch), vmin, allv


def verified(tv, n_blocks, vmin, allv, B=512, area=A_PIECE):
    """True bin verified: the expected chosen chance bins of a piece with votes >= tv is below B."""
    if n_blocks == 0 or tv <= 0:
        return False, np.nan
    if tv <= vmin:
        return False, np.inf
    n = float(np.sum(allv >= tv)) * area / n_blocks
    return n < B, n


def threshold(n_blocks, vmin, allv, B=512, area=A_PIECE):
    """Votes of the B-th chosen chance bin of a piece (largest x with expected count >= B); vmin if below range."""
    if n_blocks == 0:
        return np.nan
    for x in range(int(allv.max()) if len(allv) else vmin + 1, vmin, -1):
        if np.sum(allv >= x) * area / n_blocks >= B:
            return x
    return vmin


def measured_ref():
    """Per query of the reference run: votes of the true bin, votes of the 512th chosen bin of the true piece,
    candidates after the direction test in that piece, verified."""
    fs = sorted(f for f in glob.glob(RUNS + '/[0-9]*.npz'))
    vt, t512, cd, rc = [], [], [], []
    for f in fs:
        z = np.load(f)
        vt.append(z['votes_true'])
        t512.append(np.where(z['chosen'] >= 512, z['g_bvotes'][:, -1], 0))
        cd.append(z['candidates_dir'])
        rc.append(z['rank_chosen'])
        fr = z['frame']
    vt, t512, cd, rc = (np.stack(x, 1) for x in (vt, t512, cd, rc))
    tp = np.argmax(vt, 1)
    q = np.arange(len(tp))
    return pd.DataFrame(dict(frame=fr, m_votes=vt[q, tp], m_t512=t512[q, tp], m_cand_dir=cd[q, tp],
                             m_verified=(rc >= 0).any(1))).set_index('frame')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--true', required=True)
    ap.add_argument('--chance', required=True)
    ap.add_argument('--validate', action='store_true')
    ap.add_argument('--out', default='')
    ap.add_argument('--rule', default='', help='a, b or c: the corner vote rules (default: tuple votes)')
    a = ap.parse_args()
    if a.rule:
        CH[0], VT[0] = 'chosen_' + a.rule, 'votes_' + a.rule
    T = pd.read_csv(f'{OUT}/diag/dm_true_{a.true}.csv')
    R, files = load_chance(a.chance)
    print(f'{len(R)} sample blocks: {[os.path.basename(f) for f in files]}')
    qids = sorted({k[-1] for res in R for k in res if k[0] == 'cand'})
    frames = pd.read_csv(f'{OUT}/results/{REF}.csv').frame.astype(int).to_numpy()
    rows = []
    for v in VARIANTS:
        fam = VARIANTS[v][0]
        if not any(('cand', v, 2.5, 10.0, qids[0]) in res for res in R):
            continue
        for (r, an) in sorted({(k[2], k[3]) for res in R for k in res if k[0] == 'cand' and k[1] == v}):
            cand = np.array([[res.get(('cand', v, r, an, q), np.nan) for res in R] for q in qids], float)
            nq = np.array([[res.get(('nq', fam, q), np.nan) for res in R] for q in qids], float)
            nm = np.array([res.get(('ntup_core', fam), np.nan) for res in R], float)
            p = np.nansum(cand) / np.nansum(nq * nm[None])
            cpk = np.nanmean(cand, 1)                     # candidates per query and km2 (mean over the blocks)
            tt = T[(T.variant == v) & (T.r == r) & (T.a == an)].set_index('frame')
            row = dict(variant=v, numbers=VARIANTS[v][2], r=r, a=an, bits=-math.log2(p) if p > 0 else np.inf,
                       pairs_tested=float(np.nansum(nq * nm[None])), cand_km2=float(np.median(cpk)),
                       cand_100=float(np.median(cpk)) * 100, cand_625=float(np.median(cpk)) * 625,
                       cand_2460=float(np.median(cpk)) * 2460, map_tuples_km2=float(np.nanmean(nm)),
                       query_tuples=float(np.nanmedian(nq[:, 0])))
            if len(tt):
                for lab, sel in (('found', tt.in300), ('lost', ~tt.in300)):
                    x = tt[sel]
                    row[f'true_{lab}_q25'], row[f'true_{lab}_med'], row[f'true_{lab}_q75'] = \
                        np.percentile(x.in_tol, [25, 50, 75])
                    row[f'votes_{lab}_med'] = float(np.median(x[VT[0]]))
                row['true_all_found'] = float(tt.found.sum())
                row['true_all_pool'] = float(tt.in_pool.sum())
                row['true_all_tol'] = float(tt.in_tol.sum())
                row['kept_share'] = row['true_all_tol'] / max(row['true_all_found'], 1)
            if any((CH[0], v, r, an, qids[0]) in res for res in R) and len(tt) and VT[0] in tt:
                ver = {B: [] for B in (128, 512, 2048)}
                thr = []
                for qi, fr in enumerate(frames):
                    if fr not in tt.index:
                        continue
                    qs = qids[int(np.argmin(np.abs(np.array(qids) - qi)))]   # nearest sampled query
                    nb, vmin, allv = tail_counts(R, v, r, an, qs)
                    tv = int(tt.loc[fr, VT[0]])
                    for B in ver:
                        ver[B].append(verified(tv, nb, vmin, allv, B)[0])
                    thr.append(threshold(nb, vmin, allv))
                for B in ver:
                    row[f'verified_B{B}'] = int(np.sum(ver[B]))
                row['t512_med'] = float(np.nanmedian(thr))
            rows.append(row)
    df = pd.DataFrame(rows)
    out = a.out or f'{OUT}/diag/dm_table_{a.true}_{a.chance}{"_" + a.rule if a.rule else ""}.csv'
    df.to_csv(out, index=False)
    pd.set_option('display.width', 250)
    cols = ['variant', 'numbers', 'r', 'a', 'bits', 'cand_km2', 'cand_2460', 'map_tuples_km2', 'query_tuples',
            'true_found_med', 'true_lost_med', 'votes_found_med', 'votes_lost_med', 'kept_share', 't512_med',
            'verified_B128', 'verified_B512', 'verified_B2048']
    print(df[[c for c in cols if c in df]].round(2).to_string(index=False))
    print(out)
    if a.validate:
        m = measured_ref()
        v, r, an = 'k3_fit', 2.5, 10.0
        tt = T[(T.variant == v) & (T.r == r) & (T.a == an)].set_index('frame').join(m)
        pred_v, pred_t = [], []
        for qi, fr in enumerate(tt.index):
            qs = qids[int(np.argmin(np.abs(np.array(qids) - qi)))]
            nb, vmin, allv = tail_counts(R, v, r, an, qs)
            pred_v.append(verified(int(tt.loc[fr, 'votes_true']), nb, vmin, allv)[0])
            pred_t.append(threshold(nb, vmin, allv))
        tt['p_verified'] = pred_v
        tt['p_t512'] = pred_t
        print('\nVALIDATION (today: 3 points + 3 directions under the fit heading, 2.5 m, 10 deg; engine triples with '
              'the stop list)')
        print(f"votes of the true bin: model median {tt.votes_true.median():.1f} (q25 {tt.votes_true.quantile(.25):.0f}, "
              f"q75 {tt.votes_true.quantile(.75):.0f}), measured median {tt.m_votes.median():.1f} (q25 "
              f"{tt.m_votes.quantile(.25):.0f}, q75 {tt.m_votes.quantile(.75):.0f}); per query: model - measured "
              f"median {np.median(tt.votes_true - tt.m_votes):.1f}, |diff| <= 2 in {int(np.sum(np.abs(tt.votes_true - tt.m_votes) <= 2))}"
              f" of {len(tt)}, correlation {np.corrcoef(tt.votes_true, tt.m_votes)[0, 1]:.3f}")
        print(f"512th chosen bin of the true piece: model median {np.nanmedian(tt.p_t512):.1f}, measured median "
              f"{tt.m_t512.median():.1f}; per query model - measured median {np.nanmedian(tt.p_t512 - tt.m_t512):.1f}")
        print(f"verified: model {int(tt.p_verified.sum())}, measured {int(tt.m_verified.sum())}; both "
              f"{int((tt.p_verified & tt.m_verified).sum())}, model only {int((tt.p_verified & ~tt.m_verified).sum())}, "
              f"measured only {int((~tt.p_verified & tt.m_verified).sum())}")
        # measured votes with the modelled threshold, and modelled votes with the measured threshold
        print(f"measured votes > model threshold: {int(np.sum(tt.m_votes > tt.p_t512))}; model votes > measured "
              f"threshold: {int(np.sum(tt.votes_true > tt.m_t512))}")
        tt.to_csv(f'{OUT}/diag/dm_validation_{a.true}_{a.chance}.csv')


if __name__ == '__main__':
    main()
