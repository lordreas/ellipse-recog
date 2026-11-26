"""Evaluation of the Terlizzi-Fathian baseline runs (agent "tfbase", docs/sat_baseline_tf.md; TUNE PART ONLY).

Per map size and grid point (k_top, m_min, tau): per-query labels of the answer (the candidate with the largest
MNN-Jaccard score, refined; also the coarse candidate before the refinement), the rank of the first true candidate in
the list (the K = 20 rescored candidates by J, then the others by vote weight), and the answers on the not-in-map
control. Our criteria: found = within 10 m and 5 deg, wrong place = more than 50 m; their criterion: within 100 m
(position only). Adapted decision (not in the paper): answer only if J > threshold, the threshold of each query =
the largest control J of the other half of the queries (even / odd index).

    env -u PYTHONPATH uv run python scripts/aerial/tf_eval.py --tag grid [--grid-table] [--csv k m tau]

Output: data/work/demos/aerial/results/tf-<tag>-s<P>-k<k>-m<m>-t<tau>.csv (per query) and
results/tf-<tag>-summary.csv (one row per map size and grid point).
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np
import pandas as pd

from ellipse_recog.aerial.data import OUT

BASE = f'{OUT}/baselines/tf'
AREA = {1: 25, 4: 100, 9: 225, 16: 400, 25: 625, 49: 1225, 100: 2460}


def load(path):
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def angd(a, b):
    return np.degrees(np.abs((np.asarray(a, np.float64) - b + np.pi) % (2 * np.pi) - np.pi))


def first_rank(lp, lh, t, h, m, deg):
    te = np.hypot(lp[..., 0] - t[0], lp[..., 1] - t[1])
    ok = (te <= m) & ((angd(lh, h) <= deg) if deg is not None else True) & np.isfinite(te)
    w = np.flatnonzero(ok)
    return int(w[0]) + 1 if len(w) else -1


def per_query(z, zq, g, zc=None):
    T, R = zq['t'][:, :2], zq['R']
    hq = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    rows = []
    for i in range(len(T)):
        r = dict(frame=int(zq['frame'][i]), qidx=i, n_corners=int(z['n_corners'][i]), n_qstars=int(z['n_qstars'][i]),
                 n_pass=int(z['n_pass'][i]), n_kept=int(z['n_kept'][i]), n_cands=int(z['n_cands'][i, g]),
                 J=float(z['J1'][i, g]), M=int(z['M1'][i, g]), nR=int(z['nR1'][i, g]), best=int(z['best'][i, g]),
                 npair=int(z['npair'][i, g]), time_s=float(z['time_total'][i]))
        for tag, tk, hk in (('c', 't0', 'head0'), ('', 't1', 'head1')):
            te = float(np.hypot(*(z[tk][i, g] - T[i])))
            re = float(angd(z[hk][i, g], hq[i]))
            r[f'te{tag}'], r[f're{tag}'] = te, re
            r[f'found{tag}'] = bool(te <= 10 and re <= 5)
            r[f'wrong{tag}'] = bool(not te <= 50)
            r[f'within100{tag}'] = bool(te <= 100)
        lp, lh = z['list_pos'][i, g], z['list_head'][i, g]
        r['rank_true'] = first_rank(lp, lh, T[i], hq[i], 10.0, 5.0)
        r['rank_100'] = first_rank(lp, lh, T[i], hq[i], 100.0, None)
        if zc is not None:
            r['J_control'] = float(zc['J1'][i, g])
            r['control_answer'] = bool(zc['best'][i, g] >= 0)
        rows.append(r)
    d = pd.DataFrame(rows)
    if zc is not None:
        thr = np.zeros(len(d))
        half = d['qidx'].values % 2
        for h in (0, 1):
            other = d['J_control'].values[half != h]
            thr[half == h] = np.nanmax(other) if len(other) else np.inf
        d['thr_half'] = thr
        d['acc'] = d['J'] > d['thr_half']
        d['acc_control'] = d['J_control'] > d['thr_half']
    return d


def summarise(d, P, key, z, control):
    s = dict(P=P, area_km2=AREA[P], k_top=int(key[0]), m_min=int(key[1]), tau=float(key[2]), n=len(d),
             recall1=int(d['found'].sum()), recall1_coarse=int(d['foundc'].sum()),
             within100=int(d['within100'].sum()), within100_coarse=int(d['within100c'].sum()),
             wrong=int(d['wrong'].sum()), true_in_20=int(((d['rank_true'] > 0) & (d['rank_true'] <= 20)).sum()),
             true_in_300=int((d['rank_true'] > 0).sum()),
             in100_in_20=int(((d['rank_100'] > 0) & (d['rank_100'] <= 20)).sum()),
             in100_in_300=int((d['rank_100'] > 0).sum()),
             time_median_s=float(d['time_s'].median()), gpu_peak_gb=float(z['gpu_peak']) / 1e9,
             map_stars=int(z['n_stars']), map_gpu_gb=float(z['map_bytes']) / 1e9,
             kept_median=float(d['n_kept'].median()), pass_median=float(d['n_pass'].median()))
    if control:
        s.update(control_answers=int(d['control_answer'].sum()), acc_found=int((d['acc'] & d['found']).sum()),
                 acc_wrong=int((d['acc'] & d['wrong']).sum()), acc_near=int((d['acc'] & ~d['found'] & ~d['wrong']).sum()),
                 acc_control=int(d['acc_control'].sum()))
    return s


def oracle_rows(z, P):
    """ORACLE chain per map size and (k_top, m_min): repeated corners, query stars with their true central triangle /
    whole star in the map, true matches kept, hypotheses within 10 m and 5 deg, the vote of the true bin."""
    out = []
    ks = [int(v) for v in np.unique(z['grid'][:, 0])]
    order = list(dict.fromkeys(int(v) for v in z['grid'][:, 0]))
    for g, (k, m) in enumerate(z['grid_km']):
        j = order.index(int(k))
        r = z['rank_true_bin'][:, g]
        r3 = z['rank_true_bin3'][:, g]
        out.append(dict(P=P, area_km2=AREA[P], k_top=int(k), m_min=int(m),
                        corners_mean=float(z['n_corners'].mean()), repeated_mean=float(z['rep_corners'].mean()),
                        qstars_mean=float(z['n_qstars'].mean()), true_central_mean=float(z['q_true_central'].mean()),
                        true_star_mean=float(z['q_true_full'].mean()),
                        queries_no_true_central=int((z['q_true_central'] == 0).sum()),
                        pass_median=float(np.median(z['n_pass'])), kept_median=float(np.median(z['H'][:, g])),
                        true_kept_mean=float(z['true_hyp'][:, j].mean()),
                        queries_true_kept=int((z['true_hyp'][:, j] > 0).sum()),
                        good_kept_mean=float(z['true_hyp_good'][:, j].mean()),
                        queries_good_kept=int((z['true_hyp_good'][:, j] > 0).sum()),
                        bins_median=float(np.median(z['bins'][:, g])),
                        V_true_median=float(np.nanmedian(z['V_true'][:, g])),
                        V_mean_median=float(np.nanmedian(z['V_mean'][:, g])),
                        V_max_median=float(np.nanmedian(z['V_max'][:, g])),
                        true_bin_voted=int((r > 0).sum()), true_bin_rank1=int((r == 1).sum()),
                        true_bin_rank_le20=int(((r > 0) & (r <= 20)).sum()),
                        true_bin_rank_median=float(np.median(np.where(r > 0, r, np.inf))),
                        true_bin3_rank1=int((r3 == 1).sum())))
    del ks
    return out


def timing(tag):
    """Per-query stage times of a timing run (``tf_run.py --every 4 --reps 3``; the run with the smallest total of
    each query is kept): results/tf-<tag>-times.csv, and the medians per map size."""
    rdir = f'{BASE}/runs/{tag}'
    zq = load(f'{rdir}/queries.npz')
    rows, summ = [], []
    for P in sorted(AREA):
        if not os.path.exists(f'{rdir}/s{P}.npz'):
            continue
        z = load(f'{rdir}/s{P}.npz')
        names = [str(n) for n in z['stage_names']]
        st = z['stage_times']
        for i in range(len(st)):
            rows.append(dict(area_km2=AREA[P], frame=int(zq['frame'][i]), total_s=float(z['time_total'][i]),
                             **{n: float(st[i, j]) for j, n in enumerate(names)}))
        d = pd.DataFrame([r for r in rows if r['area_km2'] == AREA[P]])
        summ.append(dict(area_km2=AREA[P], n=len(d), total_median_s=float(d['total_s'].median()),
                         **{f'{n}_median_s': float(d[n].median()) for n in names if n in d},
                         gpu_peak_gb=float(z['gpu_peak']) / 1e9, map_gpu_gb=float(z['map_bytes']) / 1e9,
                         map_stars=int(z['n_stars']), host_peak_gb=float(z['host_peak_gb'])))
    pd.DataFrame(rows).to_csv(f'{OUT}/results/tf-{tag}-times.csv', index=False, float_format='%.5f')
    S = pd.DataFrame(summ)
    S.to_csv(f'{OUT}/results/tf-{tag}-times-summary.csv', index=False, float_format='%.5f')
    with pd.option_context('display.width', 250, 'display.max_columns', 40):
        print(S.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--timing', action='store_true', help='stage times of a timing run only')
    ap.add_argument('--csv', nargs=3, type=float, action='append', default=[],
                    help='write the per-query CSV of this grid point (k m tau)')
    a = ap.parse_args()
    if a.timing:
        timing(a.tag)
        return
    rdir = f'{BASE}/runs/{a.tag}'
    zq = load(f'{rdir}/queries.npz')
    os.makedirs(f'{OUT}/results', exist_ok=True)
    rows, orows = [], []
    for P in sorted(AREA):
        if not os.path.exists(f'{rdir}/s{P}.npz'):
            continue
        z = load(f'{rdir}/s{P}.npz')
        zc = load(f'{rdir}/s{P}-nim.npz') if os.path.exists(f'{rdir}/s{P}-nim.npz') else None
        orows += oracle_rows(z, P)
        for g, key in enumerate(z['grid']):
            d = per_query(z, zq, g, zc)
            rows.append(summarise(d, P, key, z, zc is not None))
            if any(np.allclose(key, c) for c in a.csv):
                name = f'tf-{a.tag}-s{P}-k{int(key[0])}-m{int(key[1])}-t{key[2]:g}'
                d.to_csv(f'{OUT}/results/{name}.csv', index=False, float_format='%.4f')
    S = pd.DataFrame(rows)
    O = pd.DataFrame(orows)
    O.to_csv(f'{OUT}/results/tf-{a.tag}-oracle.csv', index=False, float_format='%.4f')
    with pd.option_context('display.width', 250, 'display.max_columns', 40, 'display.max_rows', 2000):
        print(O.to_string(index=False))
    S.to_csv(f'{OUT}/results/tf-{a.tag}-summary.csv', index=False, float_format='%.4f')
    cols = [c for c in ('area_km2', 'k_top', 'm_min', 'tau', 'recall1', 'recall1_coarse', 'within100', 'wrong',
                        'true_in_20', 'true_in_300', 'in100_in_20', 'in100_in_300', 'control_answers', 'acc_found',
                        'acc_near', 'acc_wrong', 'acc_control', 'time_median_s') if c in S]
    with pd.option_context('display.width', 250, 'display.max_columns', 40, 'display.max_rows', 2000):
        print(S[cols].to_string(index=False))


if __name__ == '__main__':
    main()
