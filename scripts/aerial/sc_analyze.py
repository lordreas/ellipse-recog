"""Tables, fits and plots of the scaling study (agent "scaling", docs/sat_scaling.md; TUNE PART ONLY).

    env -u PYTHONPATH uv run python scripts/aerial/sc_analyze.py s1      # costs per map size, exponents, plots
    env -u PYTHONPATH uv run python scripts/aerial/sc_analyze.py s2      # time per piece-query, first call, outliers
    env -u PYTHONPATH uv run python scripts/aerial/sc_analyze.py s3      # ORACLE: rank of the true bin, model

Reads data/work/demos/aerial/scaling/sc-time/<piece>.npz (``sc_run.py``); writes results/sc-*.csv and
fig/scaling/*.png. Nested maps: ``sc_global.nested`` (squares of 1 to 100 pieces around piece 44).
Times: per query the sum over the pieces of the map. "min" / "med" = the sum over the pieces of the per-piece minimum
/ median of the 3 timed runs (timing subset: every 4th tune query, 51); "A" = the one run of pass A (all 204).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sc_global import SIZES, nested  # noqa: E402

from ellipse_recog.aerial.data import OUT  # noqa: E402

TAG = os.environ.get('SC_TAG', 'sc-time')
RES = f'{OUT}/results'
FIG = f'{OUT}/fig/scaling'
COUNTS = ('examined', 'kept', 'voting', 'fits', 'bins', 'chosen', 'members_list', 'regroup_list')
QCOUNTS = ('n', 'ntup', 'probes')
GROUPS = {'query side': ('pool', 'desc', 'ranges', 'cupload'), 'lookup': ('lookup',), 'direction test': ('dirfilter',),
          'fit and vote': ('vote0', 'vote1'), 'choice of bins': ('choose',), 'member lists': ('memlist',),
          'verification': ('v_members', 'v_select', 'v_regroup', 'v_solve'), 'dense count': ('count',),
          'decision terms': ('tops',)}


def piece_area(p: int) -> float:
    i, j = divmod(p, 10)
    w = lambda k: 4.6 if k == 9 else 5.0  # noqa: E731
    return w(i) * w(j)


def map_area(P: int) -> float:
    return sum(piece_area(p) for p in nested(P))


def load_all(tag=TAG):
    d = f'{OUT}/scaling/{tag}'
    meta = json.load(open(f'{d}/meta.json'))
    Z = {}
    for p in range(100):
        f = f'{d}/{p:04d}.npz'
        if os.path.exists(f):
            z = np.load(f)
            Z[p] = {k: z[k] for k in z.files}
            Z[p]['L'] = json.loads(str(z['load']))
    return meta, Z


def fit_exp(A, y):
    """log-log slope and the line a + b A (least squares); R2 of the line."""
    A, y = np.asarray(A, float), np.asarray(y, float)
    ok = (y > 0) & np.isfinite(y)
    slope = np.polyfit(np.log(A[ok]), np.log(y[ok]), 1)[0] if ok.sum() >= 2 else np.nan
    b, a = np.polyfit(A, y, 1)
    r2 = 1 - ((y - (a + b * A)) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-300)
    return slope, a, b, r2


def s1():
    meta, Z = load_all()
    stages = list(Z[44]['stages'])
    sub = np.array(meta['subset'])
    frames = np.array(meta['frames'])
    nq = len(frames)
    rows, maps = [], []
    for P, (lo_, hi_) in SIZES.items():
        ps = nested(P)
        if not all(p in Z for p in ps):
            print(f'P={P}: pieces missing, skipped')
            continue
        area = sum(piece_area(p) for p in ps)
        L = [Z[p]['L'] for p in ps]
        mp = dict(P=P, area_km2=area, map_triples=sum(x['n_tuples'] for x in L),
                  map_triples_file=sum(x['n_tuples_file'] for x in L), landmarks=sum(x['n_landmarks'] for x in L),
                  count_points=sum(x['n_count_points'] for x in L), disk_bytes=sum(x['disk_bytes'] for x in L),
                  gpu_bytes=sum(x['gpu_alloc_bytes'] for x in L))
        for k in ('read_s', 'dirs_s', 'countset_read_s', 'stoplist_s', 'layout_s', 'chance_s', 'dirkey_s',
                  'countgrid_s'):
            mp['load_' + k] = sum(x[k] for x in L)
        mp['load_s'] = sum(mp['load_' + k] for k in ('read_s', 'dirs_s', 'countset_read_s', 'stoplist_s', 'layout_s',
                                                     'chance_s', 'dirkey_s', 'countgrid_s'))
        for name in L[0]['bytes']:
            mp['gpu_' + name] = sum(x['bytes'][name] for x in L)
        maps.append(mp)
        T = np.stack([Z[p]['T'] for p in ps])             # (pieces, queries, reps, stages)
        tA = T[:, :, 0].sum(0)                            # (queries, stages)
        tmin = np.nanmin(T, 2).sum(0)
        tmed = np.nanmedian(T, 2).sum(0)
        orig = np.stack([Z[p]['orig_ms'] for p in ps]).sum(0)
        for q in range(nq):
            r = dict(P=P, area_km2=area, map_triples=mp['map_triples'], q=q, frame=int(frames[q]),
                     timing_subset=int(q in sub))
            for k in QCOUNTS:
                r[k] = int(Z[44]['c_' + k][q])
            for k in COUNTS:
                r[k] = float(sum(Z[p]['c_' + k][q] for p in ps))
            r['regrow'] = float(sum(Z[p]['c_regrow_members'][q] + Z[p]['c_regrow_regroup'][q] for p in ps))
            r['gpu_work_mb_max'] = float(max(Z[p]['c_gpu_work_mb'][q] for p in ps))
            for gname, ss in GROUPS.items():
                idx = [stages.index(s) for s in ss]
                key = gname.replace(' ', '_')
                r[f'tA_{key}_ms'] = 1e3 * tA[q, idx].sum()
                if q in sub:
                    r[f'tmin_{key}_ms'] = 1e3 * tmin[q, idx].sum()
                    r[f'tmed_{key}_ms'] = 1e3 * tmed[q, idx].sum()
            r['tA_total_ms'] = 1e3 * tA[q].sum()
            if q in sub:
                r['tmin_total_ms'] = 1e3 * tmin[q].sum()
                r['tmed_total_ms'] = 1e3 * tmed[q].sum()
                r['t_run_piece_ms'] = float(orig[q])
            rows.append(r)
    D = pd.DataFrame(rows)
    M = pd.DataFrame(maps)
    D.to_csv(f'{RES}/sc-s1-queries.csv', index=False)
    M.to_csv(f'{RES}/sc-s1-maps.csv', index=False)
    # medians over the queries per map size, then exponents
    S = D[D.timing_subset == 1].groupby('P').median(numeric_only=True)
    SA = D.groupby('P').median(numeric_only=True)
    A = M.set_index('P').loc[S.index, 'area_km2'].values
    fits = []
    for k in ('map_triples',) + COUNTS:
        y = SA[k].values if k != 'map_triples' else M.set_index('P').loc[SA.index, 'map_triples'].values
        fits.append(dict(quantity=k, kind='count (median of 204)', **dict(zip(('slope', 'a', 'b_per_km2', 'r2'),
                                                                           fit_exp(A, y))), at_25=y[0], at_2460=y[-1]))
    for gname in list(GROUPS) + ['total']:
        key = gname.replace(' ', '_')
        for kind in ('tmin', 'tmed'):
            y = S[f'{kind}_{key}_ms'].values
            fits.append(dict(quantity=f'{kind} {gname} (ms)', kind='time (median of 51)',
                             **dict(zip(('slope', 'a', 'b_per_km2', 'r2'), fit_exp(A, y))), at_25=y[0], at_2460=y[-1]))
    y = S['t_run_piece_ms'].values
    fits.append(dict(quantity='run_piece total (ms)', kind='time (median of 51)',
                     **dict(zip(('slope', 'a', 'b_per_km2', 'r2'), fit_exp(A, y))), at_25=y[0], at_2460=y[-1]))
    for k in ('load_s', 'gpu_bytes', 'disk_bytes', 'landmarks', 'count_points'):
        y = M[k].values
        fits.append(dict(quantity=k, kind='map', **dict(zip(('slope', 'a', 'b_per_km2', 'r2'), fit_exp(M.area_km2, y))),
                         at_25=y[0], at_2460=y[-1]))
    F = pd.DataFrame(fits)
    F.to_csv(f'{RES}/sc-s1-fits.csv', index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print(M.to_string())
    print(F.to_string(float_format=lambda v: f'{v:.4g}'))
    cols = ['area_km2'] + [c for c in S.columns if c.startswith('tmin_')] + ['t_run_piece_ms']
    print(S[cols].round(1).to_string())
    print(SA[['area_km2'] + list(COUNTS)].to_string(float_format=lambda v: f'{v:.4g}'))
    plots_s1(D, M, S, SA)


def plots_s1(D, M, S, SA):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    A = M.area_km2.values
    fig, ax = plt.subplots(figsize=(7, 5))
    for k, lab in (('map_triples', 'map triples'), ('examined', 'map entries read by the lookup'),
                   ('kept', 'candidates of the lookup'), ('voting', 'candidates after the direction test'),
                   ('bins', 'occupied vote bins'), ('chosen', 'bins verified'), ('regroup_list', 'regroup list')):
        y = M.map_triples.values if k == 'map_triples' else SA[k].values
        ax.loglog(A, y, 'o-', label=lab)
    ax.set_xlabel('map area (km2)')
    ax.set_ylabel('count per query (median of 204 tune queries)')
    ax.set_title('Counts per query against the map area')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f'{FIG}/s1_counts.png', dpi=120)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 5))
    for gname in list(GROUPS) + ['total']:
        key = gname.replace(' ', '_')
        ax.loglog(A, S[f'tmin_{key}_ms'].values / 1e3, 'o-' if gname != 'total' else 'ks-', label=gname)
    ax.set_xlabel('map area (km2)')
    ax.set_ylabel('time per query (s; median of 51 queries, minimum of 3 runs)')
    ax.set_title('Time per query by stage against the map area')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f'{FIG}/s1_times.png', dpi=120)
    plt.close(fig)


def s1base():
    """s1_times.png with the retrieval of the learned baseline (results/lr-timing-megaloc.json, GPU;
    results/lr-index-timing.json, processor) and the baseline total with K = 100 (crops + descriptors + exhaustive
    GPU retrieval + 100 tiles of SuperPoint + LightGlue at 38 ms). Equal aspect: one decade has the same length on
    both axes."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    D = pd.read_csv(f'{RES}/sc-s1-queries.csv')
    M = pd.read_csv(f'{RES}/sc-s1-maps.csv').set_index('P')
    S = D[D.timing_subset == 1].groupby('P').median(numeric_only=True)
    A = M.loc[S.index, 'area_km2'].values
    g = json.load(open(f'{RES}/lr-timing-megaloc.json'))
    ix = json.load(open(f'{RES}/lr-index-timing.json'))
    sizes = [1, 4, 9, 16, 25, 49, 100]
    Ab = np.array([int(k) for k in ix['sizes']], float)
    gpu = np.array([g['ms_median'][f'ret_{P}'] for P in sizes]) / 1e3
    kd = np.array([v['ms_median']['kd128'] for v in ix['sizes'].values()]) / 1e3
    hn = np.array([v['ms_median']['hnsw256'] for v in ix['sizes'].values()]) / 1e3
    tot = gpu + (g['ms_median']['crop'] + g['ms_median']['desc'] + 100 * 38.0) / 1e3
    fig, ax = plt.subplots(figsize=(9, 11))
    for gname in list(GROUPS) + ['total']:
        key = gname.replace(' ', '_')
        ax.loglog(A, S[f'tmin_{key}_ms'].values / 1e3, 'o-' if gname != 'total' else 'ks-', label=gname)
    ax.loglog(Ab, gpu, 'v--', color='tab:cyan', label='baseline: retrieval, exhaustive (GPU)')
    ax.loglog(Ab, kd, '^--', color='darkred', label='baseline: retrieval, KD tree, 128 dim. (1 thread)')
    ax.loglog(Ab, hn, 'D--', color='navy', label='baseline: retrieval, HNSW, 256 dim. (1 thread)')
    ax.loglog(Ab, tot, 'ks--', mfc='none', label='baseline: total, K = 100')
    ax.set_aspect('equal')
    ax.set_xlabel('map area (km2)')
    ax.set_ylabel('time per query (s)')
    ax.set_title('Time per query against the map area: our method and the learned baseline')
    ax.legend(fontsize=8, loc='upper left', bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    fig.savefig(f'{FIG}/s1_times_baseline.png', dpi=120, bbox_inches='tight')
    plt.close(fig)


def s2():
    meta, Z = load_all()
    stages = list(Z[44]['stages'])
    rows = []
    for p, z in Z.items():
        T = z['T']
        for q in range(T.shape[0]):
            for rep in range(T.shape[1]):
                if np.isnan(T[q, rep, 0]):
                    continue
                r = dict(piece=p, q=q, rep=rep, call=int(z['order'][q, rep]), total_ms=1e3 * T[q, rep].sum())
                for k in ('kept', 'voting', 'examined', 'bins', 'regroup_list', 'members_list', 'gpu_work_mb',
                          'reserved0_mb', 'reserved1_mb', 'regrow_members', 'regrow_regroup', 'ntup'):
                    r[k] = z['c_' + k][q]
                for s in stages:
                    r[s + '_ms'] = 1e3 * T[q, rep, stages.index(s)]
                r['loadavg'] = z['L']['loadavg'][0]
                rows.append(r)
    D = pd.DataFrame(rows)
    D.to_csv(f'{RES}/sc-s2-piecequeries.csv', index=False)
    A0 = D[D.rep == 0]
    # linear model of the time of a piece-query
    X = np.c_[np.ones(len(A0)), A0.examined / 1e6, A0.voting / 1e6, A0.regroup_list / 1e6]
    coef, *_ = np.linalg.lstsq(X, A0.total_ms.values, rcond=None)
    pred = X @ coef
    print(f'time per piece-query (pass A, {len(A0)}): {coef[0]:.2f} ms + {coef[1]:.3f} ms per M examined + '
          f'{coef[2]:.3f} ms per M voting + {coef[3]:.3f} ms per M in the regroup list; '
          f'R2 {1 - ((A0.total_ms - pred) ** 2).sum() / ((A0.total_ms - A0.total_ms.mean()) ** 2).sum():.3f}')
    for s in stages:
        c, *_ = np.linalg.lstsq(X, A0[s + '_ms'].values, rcond=None)
        print(f'  {s:10s} {c[0]:7.3f} ms + {c[1]:.4f} / M examined + {c[2]:.4f} / M voting + {c[3]:.4f} / M regroup')
    res = A0.total_ms.values - pred
    print('residual quantiles (ms) 50/90/99/99.9/max:', np.round(np.quantile(res, [.5, .9, .99, .999, 1]), 2))
    first = D[D.call == 0]
    later = D[(D.call > 0) & (D.rep == 0)]
    print(f'first call per piece: median {first.total_ms.median():.1f} ms against {later.total_ms.median():.1f} ms')
    print('pass A: reserved memory changes inside a query:', int((A0.reserved1_mb != A0.reserved0_mb).sum()),
          'of', len(A0), '; member table regrowths', int(A0.regrow_members.sum()), 'regroup regrowths',
          int(A0.regrow_regroup.sum()), '; reserved MB per piece (max over its queries) median / max',
          A0.groupby('piece').reserved1_mb.max().median(), A0.reserved1_mb.max())
    X0 = A0.assign(pred=pred, res=res, grew=(A0.reserved1_mb != A0.reserved0_mb),
                   regrow=(A0.regrow_members + A0.regrow_regroup) > 0, first=A0.call == 0)
    top = X0[X0.res > X0.res.quantile(0.99)]
    for k in ('grew', 'regrow', 'first'):
        print(f'outliers (top 1% of residuals, {len(top)}): share with {k} {top[k].mean():.3f} against '
              f'{X0[k].mean():.3f} in all; median residual with {k} {X0[X0[k]].res.median():.2f} ms')
    big = X0[X0.res > 10]
    print(f'piece-queries more than 10 ms above the model: {len(big)} of {len(X0)}; the stage that exceeds its own '
          f'median the most:', big[[s + '_ms' for s in stages]].sub(X0[[s + '_ms' for s in stages]].median())
          .idxmax(axis=1).value_counts().to_dict())
    out = X0.sort_values('res', ascending=False).head(15)
    print(out[['piece', 'q', 'call', 'total_ms', 'pred', 'kept', 'voting', 'loadavg', 'reserved0_mb', 'reserved1_mb'] +
              [s + '_ms' for s in stages]].round(2).to_string())
    # processor load: residual of the linear model per piece against the load average at the start of the piece
    Rp = A0.assign(res=res).groupby('piece').agg(res=('res', 'median'), loadavg=('loadavg', 'first'),
                                                  pool=('pool_ms', 'median'), tops=('tops_ms', 'median'))
    lo, hi = Rp[Rp.loadavg < 3], Rp[Rp.loadavg >= 3]
    print(f'pieces timed at load average < 3: {len(lo)} (residual median {lo.res.median():.2f} ms, query triples on the '
          f'host {lo.pool.median():.2f} ms, decision terms {lo.tops.median():.2f} ms); >= 3: {len(hi)} (residual '
          f'{hi.res.median() if len(hi) else float("nan"):.2f} ms, host {hi.pool.median() if len(hi) else float("nan"):.2f}'
          f' ms, terms {hi.tops.median() if len(hi) else float("nan"):.2f} ms); load average range '
          f'{Rp.loadavg.min():.2f}-{Rp.loadavg.max():.2f}')
    Rp.to_csv(f'{RES}/sc-s2-pieces.csv')
    # repeat spread of the timing subset: (max - min) / min of the 3 runs per piece-query
    S = D[D.q.isin(meta['subset'])].groupby(['piece', 'q']).total_ms.agg(['min', 'median', 'max'])
    sp = (S['max'] - S['min']) / S['min']
    print('spread of 3 runs per piece-query (max - min) / min: median', round(float(sp.median()), 4), '95%',
          round(float(sp.quantile(.95)), 4), 'max', round(float(sp.max()), 3))
    print('working GPU memory per piece-query (MB) median / 99% / max:',
          [round(float(v), 1) for v in A0.gpu_work_mb.quantile([.5, .99, 1.0])])
    print('working GPU memory against voting candidates: MB per M voting',
          round(float(np.polyfit(A0.voting / 1e6, A0.gpu_work_mb, 1)[0]), 1), 'intercept',
          round(float(np.polyfit(A0.voting / 1e6, A0.gpu_work_mb, 1)[1]), 1))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(A0.voting / 1e6, A0.total_ms, '.', ms=2, alpha=0.3, label='piece-query (pass A)')
    xs = np.linspace(0, A0.voting.max() / 1e6, 50)
    sl, ic = np.polyfit(A0.voting / 1e6, A0.total_ms, 1)
    ax.plot(xs, ic + sl * xs, 'k-', label=f'line {ic:.1f} ms + {sl:.1f} ms per million')
    ax.set_xlabel('voting candidates of the piece (millions)')
    ax.set_ylabel('time of the piece-query (ms)')
    ax.set_title('Time per piece and query against its candidates')
    ax.legend()
    fig.tight_layout()
    fig.savefig(f'{FIG}/s2_time_vs_candidates.png', dpi=120)
    plt.close(fig)
    return D


def poisson_tail(lam, k):
    """P(Poisson(lam) >= k)."""
    from scipy.stats import poisson
    return poisson.sf(np.asarray(k) - 1, lam)


def s3():
    """ORACLE: rank of the true bin among the bins of its piece and of the map, bins to verify, model."""
    meta, Z = load_all()
    nq = len(meta['frames'])
    ps_all = sorted(Z)
    VT = np.stack([Z[p]['o_votes_true'] for p in ps_all])        # (pieces, queries)
    ip = VT.argmax(0)
    ptrue = np.array(ps_all)[ip]
    vtrue = VT.max(0)
    rows = []
    for P in SIZES:
        ps = nested(P)
        if not all(p in Z for p in ps):
            continue
        for q in range(nq):
            pt, vt = int(ptrue[q]), int(vtrue[q])
            r = dict(P=P, q=q, frame=int(meta['frames'][q]), true_piece=pt, votes_true=vt,
                     true_in_map=int(pt in ps and vt > 0))
            if r['true_in_map']:
                zt = Z[pt]
                r['raw_rank_piece'] = int(zt['o_n_more'][q])
                r['raw_equal_piece'] = int(zt['o_n_equal'][q])
                r['chosen_rank_piece'] = int(zt['o_rank_chosenL'][q])
                above = eq = 0
                cabove = ceq = 0
                cens = 0
                for p in ps:
                    hb = Z[p]['hist_bins'][q]
                    hc = Z[p]['hist_chosen'][q]
                    if p != pt:
                        above += int(hb[vt + 1:].sum())
                        eq += int(hb[vt])
                        cabove += int(hc[vt + 1:].sum())
                        ceq += int(hc[vt])
                        # censored if the piece's 2,048th chosen bin still has more votes than the true bin
                        cens += int(Z[p]['o_n_chosenL'][q] >= 2048 and hc[:vt + 1].sum() == 0)
                r['raw_rank_map'] = r['raw_rank_piece'] + above
                r['raw_rank_map_ties'] = r['raw_rank_map'] + eq + r['raw_equal_piece'] - 1
                r['chosen_rank_map'] = (r['chosen_rank_piece'] + cabove) if r['chosen_rank_piece'] >= 0 else -1
                r['chosen_rank_map_ties'] = (r['chosen_rank_map'] + ceq) if r['chosen_rank_piece'] >= 0 else -1
                r['censored_pieces'] = cens
                # model: Poisson chance votes per bin from the candidate count of each piece
                exp_above = 0.0
                for p in ps:
                    F = float(Z[p]['c_fits'][q])
                    nb = float(Z[p]['c_bins'][q]) / 2                # occupied bins of one grid
                    if F <= 0 or nb <= 0:
                        continue
                    m = F / nb                                       # mean votes per occupied bin = lam / (1 - e^-lam)
                    lam = _lam_from_mean(m)
                    Nb = F / lam                                     # bins of the vote space reached
                    exp_above += 2 * Nb * float(poisson_tail(lam, vt + 1))
                r['model_poisson_rank_map'] = exp_above
            rows.append(r)
    D = pd.DataFrame(rows)
    D.to_csv(f'{RES}/sc-s3-ranks.csv', index=False)
    pd.set_option('display.width', 250)
    print('true piece:', np.unique(ptrue, return_counts=True), 'queries with a true bin:', int((vtrue > 0).sum()))
    out = []
    for P, g in D.groupby('P'):
        g = g[g.true_in_map == 1]
        have = g[g.chosen_rank_piece >= 0]
        rr = dict(P=P, queries_true_bin=len(g), have_in_2048=len(have))
        for k in ('raw_rank_piece', 'raw_rank_map', 'chosen_rank_piece', 'chosen_rank_map', 'model_poisson_rank_map'):
            rr[k + '_med'] = float(g[k].median()) if k.startswith('raw') or k.startswith('model') else \
                float(have[k].median())
        for f in (0.9, 0.95, 1.0):
            rr[f'B_piece_{int(f * 100)}'] = int(np.ceil(np.quantile(have.chosen_rank_piece + 1, f, method='higher')))
            rr[f'K_global_{int(f * 100)}'] = int(np.ceil(np.quantile(have.chosen_rank_map_ties + 1, f, method='higher')))
        rr['censored_queries'] = int((g.censored_pieces > 0).sum())
        out.append(rr)
    O = pd.DataFrame(out)
    O.to_csv(f'{RES}/sc-s3-summary.csv', index=False)
    print(O.to_string())
    # model against the measured histogram (per piece, pooled): bins with at least v votes
    rows = []
    for p in ps_all:
        z = Z[p]
        for q in range(0, nq, 4):
            F = float(z['c_fits'][q])
            nb = float(z['c_bins'][q]) / 2
            if F <= 0:
                continue
            lam = _lam_from_mean(F / nb)
            Nb = F / lam
            hb = z['hist_bins'][q]
            for v in (2, 5, 8, 10, 15, 20, 30):
                rows.append(dict(piece=p, q=q, v=v, measured=int(hb[v:].sum()), poisson=2 * Nb * float(poisson_tail(lam, v)),
                                 lam=lam, fits=F))
    Mo = pd.DataFrame(rows)
    Mo.to_csv(f'{RES}/sc-s3-model.csv', index=False)
    print(Mo.groupby('v')[['measured', 'poisson', 'lam']].median().to_string())
    plots_s3(D, O, Mo)


def _lam_from_mean(m: float) -> float:
    """lam with lam / (1 - exp(-lam)) = m (mean votes of the occupied bins of a Poisson vote space)."""
    if m <= 1.0 + 1e-9:
        return 1e-6
    lo, hi = 1e-9, max(m, 1.0) + 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if mid / (1 - np.exp(-mid)) < m:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def plots_s3(D, O, Mo):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    A = np.array([map_area(P) for P in O.P])
    fig, ax = plt.subplots(figsize=(7, 5))
    for k, lab in (('B_piece_90', 'per piece, 90%'), ('B_piece_95', 'per piece, 95%'),
                   ('K_global_90', 'one global list, 90%'), ('K_global_95', 'one global list, 95%')):
        y = O[k].values * (O.P.values if k.startswith('B_') else 1)
        ax.loglog(A, y, 'o-', label=lab)
    ax.set_xlabel('map area (km2)')
    ax.set_ylabel('bins verified per query')
    ax.set_title('Bins to verify to keep the true bin')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f'{FIG}/s3_bins_to_verify.png', dpi=120)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 5))
    g = Mo.groupby('v')[['measured', 'poisson']].median()
    ax.semilogy(g.index, g.measured, 'o-', label='measured')
    ax.semilogy(g.index, np.maximum(g.poisson, 1e-12), 's--', label='Poisson model')
    ax.set_xlabel('votes v')
    ax.set_ylabel('bins with at least v votes in a piece (median)')
    ax.set_title('Chance bins of a piece against the Poisson model')
    ax.legend()
    fig.tight_layout()
    fig.savefig(f'{FIG}/s3_model.png', dpi=120)
    plt.close(fig)


def s3lists():
    """ORACLE: rank of the first true hypothesis in the merged list (tail order) per map size and list variant
    (results/sc-s3-lists.csv of sc_global.py)."""
    name = sys.argv[2] if len(sys.argv) > 2 else 'sc-s3-lists'
    D = pd.read_csv(f'{RES}/{name}.csv')
    cols = [c for c in D.columns if c.startswith('rank_')]
    out = []
    for P, g in D.groupby('P'):
        for c in cols:
            rk = g[c].values
            r = dict(P=P, area_km2=map_area(P), list=c[5:])
            for k in (1, 5, 20, 100, 300, 1000):
                r[f'in{k}'] = int(((rk >= 0) & (rk < k)).sum())
            have = rk[rk >= 0]
            for f in (0.9, 0.95, 1.0):
                r[f'N{int(f * 100)}_of_listed'] = int(np.quantile(have + 1, f, method='higher')) if len(have) else -1
            r['true_verified'] = int(g.true_verified.sum())
            r['merge_ms_med'] = float(g.merge_ms.median())
            out.append(r)
    O = pd.DataFrame(out)
    O.to_csv(f'{RES}/{name}-summary.csv', index=False)
    pd.set_option('display.width', 250)
    print(O[O.list == 'ref'].to_string())
    print(O[O.list != 'ref'].pivot(index='list', columns='P', values='in300').to_string())
    print(O[O.list != 'ref'].pivot(index='list', columns='P', values='in100').to_string())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5))
    R = O[O.list == 'ref']
    for k in (1, 20, 100, 300, 1000):
        ax.semilogx(R.area_km2, R[f'in{k}'], 'o-', label=f'true place in the best {k}')
    ax.plot(R.area_km2, R.true_verified, 'k--', label='true place among the verified groups')
    ax.set_xlabel('map area (km2)')
    ax.set_ylabel('tune queries (of 204)')
    ax.set_title('True place in the merged list against the map area')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f'{FIG}/s3_list_rank.png', dpi=120)
    plt.close(fig)


def p4():
    """Plot: true place in the best 300 against the map area for the list variants (S4)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    O = pd.concat([pd.read_csv(f'{RES}/sc-s3-lists-summary.csv'), pd.read_csv(f'{RES}/sc-s3-perpiece-summary.csv')])
    O = O.drop_duplicates(['P', 'list'])
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, lab, sty in (('ref', '512 bins per piece (today)', 'ks-'), ('perpiece256', '256 bins per piece', 'o-'),
                           ('perpiece128', '128 bins per piece', 'o-'), ('perpiece64', '64 bins per piece', 'o-'),
                           ('global16384', 'one global list of 16,384 bins', 'v--'),
                           ('global4096', 'one global list of 4,096 bins', 'v--'),
                           ('pieces16', 'the 16 pieces with the best bin', 'x:')):
        g = O[O.list == name].sort_values('P')
        ax.semilogx(g.area_km2, g.in300, sty, label=lab)
    ax.set_xlabel('map area (km2)')
    ax.set_ylabel('true place in the best 300 (tune queries of 204)')
    ax.set_title('List variants against the map area')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f'{FIG}/s4_list_variants.png', dpi=120)
    plt.close(fig)


def s4b():
    """Query triples by rarity (offline): per map size and budget of voting candidates, the triples kept (fewest
    candidates in the map first) and the ORACLE true triples among them (a candidate in a bin near the truth)."""
    meta, Z = load_all()
    nq = len(meta['frames'])
    ps_all = sorted(Z)
    VT = np.stack([Z[p]['o_votes_true'] for p in ps_all])
    ptrue = np.array(ps_all)[VT.argmax(0)]
    budgets = (1e6, 2e6, 5e6, 1e7, 2e7, 5e7)
    rows = []
    for P in SIZES:
        ps = nested(P)
        if not all(p in Z for p in ps):
            continue
        for q in range(nq):
            nt = int(Z[44]['c_ntup'][q])
            cv = np.zeros(nt)
            ck = np.zeros(nt)
            for p in ps:
                cv += Z[p]['tri_voting'][q, :nt]
                ck += Z[p]['tri_kept'][q, :nt]
            pt = int(ptrue[q])
            tt = Z[pt]['tri_true'][q, :nt] if pt in ps else np.zeros(nt, bool)
            o = np.argsort(cv, kind='stable')
            cum = np.cumsum(cv[o])
            r = dict(P=P, q=q, ntup=nt, voting=cv.sum(), kept=ck.sum(), true_triples=int(tt.sum()))
            for b in budgets:
                m = int(np.searchsorted(cum, b, side='right'))
                sel = o[:m]
                r[f'b{b:.0e}_triples'] = m
                r[f'b{b:.0e}_voting'] = float(cv[sel].sum())
                r[f'b{b:.0e}_kept'] = float(ck[sel].sum())
                r[f'b{b:.0e}_true'] = int(tt[sel].sum())
            # the same share of triples taken at random (seeded): the reference for the rarity order
            rng = np.random.default_rng(q)
            for b in budgets:
                m = r[f'b{b:.0e}_triples']
                sel = rng.permutation(nt)[:m]
                r[f'b{b:.0e}_true_random'] = int(tt[sel].sum())
                r[f'b{b:.0e}_voting_random'] = float(cv[sel].sum())
            rows.append(r)
    D = pd.DataFrame(rows)
    D.to_csv(f'{RES}/sc-s4b-rarity.csv', index=False)
    pd.set_option('display.width', 250)
    g = D.groupby('P').median(numeric_only=True)
    print(g[['ntup', 'voting', 'kept', 'true_triples'] + [c for c in g.columns if c.endswith('_true') or
                                                          c.endswith('_triples') and c.startswith('b')]].round(1)
          .to_string())


def s4():
    """Batches of 255 (S4e), resident pieces and the shared query side, the vote with a budget (S4b)."""
    meta, Z = load_all()
    stages = list(Z[44]['stages'])
    sub = np.array(meta['subset'])
    pd.set_option('display.width', 250)
    out = {}
    # ---- batches of 255 groups against 64 (same pieces, same queries)
    if os.path.exists(f'{OUT}/scaling/sc-b255/0044.npz'):
        _, Zb = load_all('sc-b255')
        rows = []
        for p in sorted(Zb):
            Za = load_all('sc-b64again')[1] if os.path.exists(f'{OUT}/scaling/sc-b64again/0055.npz') else {}
            for name, z in (('64', Z[p]), ('64 again', Za.get(p)), ('255', Zb[p])):
                if z is None:
                    continue
                T = z['T']
                tmin = np.nanmin(T[sub], 1) * 1e3
                r = dict(piece=p, batch=name, same_as_stored=int(z['same'].sum()), loadavg=z['L']['loadavg'][0])
                for s in stages:
                    r[s] = float(np.median(tmin[:, stages.index(s)]))
                r['verification'] = sum(r[s] for s in ('v_members', 'v_select', 'v_regroup', 'v_solve'))
                r['total'] = float(np.median(tmin.sum(1)))
                rows.append(r)
        B = pd.DataFrame(rows)
        B.to_csv(f'{RES}/sc-s4e-batch.csv', index=False)
        print(B[['piece', 'batch', 'same_as_stored', 'loadavg', 'v_members', 'v_select', 'v_regroup', 'v_solve',
                 'verification', 'count', 'total']].round(2).to_string())
    # ---- resident pieces (query-major) against pieces loaded in turn (piece-major), the same 25 pieces
    for tag in ('sc-res25', 'sc-res25-shared'):
        f = f'{OUT}/scaling/{tag}/resident.npz'
        if not os.path.exists(f):
            continue
        r = np.load(f)
        ps = list(r['pieces'])
        Tres = r['T']                                         # (subset queries, reps, pieces, stages)
        res_min = np.nanmin(Tres.sum(3).sum(2), 1) * 1e3     # per query: min over reps of the sum over pieces
        res_stage = np.nanmin(Tres, 1).sum(1) * 1e3          # per query and stage: sum over pieces of the per-piece min
        turn = np.stack([np.nanmin(Z[p]['T'][r['sub']], 1) for p in ps]).sum(0) * 1e3   # (queries, stages)
        wall = np.nanmin(r['tot'], 1) * 1e3
        shared = np.nanmin(r['shared_s'], 1) * 1e3 if bool(r['shared_query']) else np.zeros(len(wall))
        o = dict(tag=tag, pieces=len(ps), resident_gb=float(r['resident_bytes']) / 2 ** 30,
                 turn_ms=float(np.median(turn.sum(1))), resident_ms=float(np.median(res_stage.sum(1) + shared)),
                 resident_wall_ms=float(np.median(wall)), shared_query_ms=float(np.median(shared)),
                 reserved_mb=float(r['reserved_mb'].max()), cupy_pool=r['cupy_pool'].tolist(),
                 loadavg_end=float(r['loadavg'][0]))
        for s in stages:
            o['turn_' + s] = float(np.median(turn[:, stages.index(s)]))
            o['res_' + s] = float(np.median(res_stage[:, stages.index(s)]))
        out[tag] = o
        print(tag, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in o.items() if not k.startswith(('turn_', 'res_'))})
        print('  per stage, in turn / resident (ms):', '; '.join(f'{s} {o["turn_" + s]:.1f} / {o["res_" + s]:.1f}'
                                                         for s in stages))
    if out:
        pd.DataFrame(out.values()).to_csv(f'{RES}/sc-s1-resident.csv', index=False)
    # ---- the vote with a budget of candidates (rarest triples first, or at random)
    VT = np.stack([Z[p]['o_votes_true'] for p in sorted(Z)])
    rows = []
    for tag in ('sc-budget', 'sc-budget-random'):
        d = f'{OUT}/scaling/{tag}'
        if not os.path.exists(f'{d}/meta.json'):
            continue
        files = {int(f[:4]): np.load(f'{d}/{f}') for f in os.listdir(d) if f[:4].isdigit()}
        keys = sorted({k[:-2] for z in files.values() for k in z.files if k.startswith('P')})
        for key in keys:
            P = int(key.split('_')[0][1:])
            ps = nested(P)
            if not all(p in files and key + '_O' in files[p].files for p in ps):
                print(tag, key, 'incomplete')
                continue
            O44 = files[44][key + '_O']                       # ORACLE: votes and rank of the true bin in piece 44
            for q in range(O44.shape[0]):
                vt = int(O44[q, 0])
                above = sum(int(files[p][key + '_H'][q, vt + 1:].sum()) for p in ps if p != 44) if vt > 0 else -1
                rk = int(O44[q, 1])
                rows.append(dict(tag=tag, key=key, P=P, q=q, votes_true=vt, rank_piece=rk,
                                 rank_global=(rk + above) if rk >= 0 else -1,
                                 voting=int(sum(files[p][key + '_C'][q, 1] for p in ps)),
                                 kept=int(sum(files[p][key + '_C'][q, 0] for p in ps)),
                                 triples=int(files[44][key + '_C'][q, 2]),
                                 vote_ms=1e3 * float(sum(files[p][key + '_T'][q, :5].sum() for p in ps))))   # without the choice (2,048 here)
    for P in (4, 25, 100):                                   # the full vote of sc-time on the same maps
        ps = nested(P)
        if not all(p in Z for p in ps):
            continue
        for q in range(VT.shape[1]):
            z = Z[44]
            vt = int(z['o_votes_true'][q])
            above = sum(int(Z[p]['hist_chosen'][q, vt + 1:].sum()) for p in ps if p != 44)
            rk = int(z['o_rank_chosenL'][q])
            vote_stages = [stages.index(s) for s in ('pool', 'desc', 'ranges', 'lookup', 'dirfilter', 'vote0', 'vote1',
                                                     )]                       # the choice apart (512 there)
            rows.append(dict(tag='full', key=f'P{P}_full', P=P, q=q, votes_true=vt, rank_piece=rk,
                             rank_global=(rk + above) if rk >= 0 else -1,
                             voting=int(sum(Z[p]['c_voting'][q] for p in ps)),
                             kept=int(sum(Z[p]['c_kept'][q] for p in ps)), triples=int(z['c_ntup'][q]),
                             vote_ms=1e3 * float(sum(Z[p]['T'][q, 0, vote_stages].sum() for p in ps))))
    if rows:
        D = pd.DataFrame(rows)
        D.to_csv(f'{RES}/sc-s4b-budget.csv', index=False)
        S = []
        for (tag, key), g in D.groupby(['tag', 'key']):
            rk = g.rank_global.values
            S.append(dict(tag=tag, key=key, P=int(g.P.iloc[0]), voting_med=float(g.voting.median()),
                          triples_med=float(g.triples.median()), votes_true_med=float(g.votes_true.median()),
                          true_in_512_of_piece=int(((g.rank_piece >= 0) & (g.rank_piece < 512)).sum()),
                          global_rank_med=float(np.median(np.where(rk >= 0, rk, 10 ** 9))),
                          **{f'global_lt_{k}': int(((rk >= 0) & (rk < k)).sum()) for k in (512, 4096, 16384)},
                          vote_ms_med=float(g.vote_ms.median())))
        S = pd.DataFrame(S).sort_values(['P', 'tag', 'key'])
        S.to_csv(f'{RES}/sc-s4b-budget-summary.csv', index=False)
        print(S.to_string())


if __name__ == '__main__':
    {'s1': s1, 's1base': s1base, 's2': s2, 's3': s3, 's3lists': s3lists, 's4b': s4b, 's4': s4, 'p4': p4}[sys.argv[1]]()
