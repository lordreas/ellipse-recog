"""Tables of the calibration measurement (docs/calibration.md) from the stored rows (rows.py, hard.py). Evaluation only.

  analyze.py e1 | e2 | e3 | e4 | e5 | e6 | e7 | e8 | all      writes OUT/<exp>.json and prints markdown tables
"""
from __future__ import annotations

import argparse
import json

import common as C
import numpy as np
import pandas as pd

R = C.BIG / 'rows'
A = -np.log10(np.asarray(C.EPS))
OUT_R = {'ours_uf': 50.0, 'ours_ufa': 120.0}   # car sets: own query this far from every map entry = out of the map
#                                        (accumulation: its window reaches 60 m back, right answers seen up to 73 m)
RT_R = 200.0          # Road Trip: more than 200 m (as docs/boreas_rt.md)
SETN = {'kgl': 'KITTI global loc.', 'klc': 'KITTI loop closure', 'mlc': 'MulRan loop closure',
        'mxs': 'MulRan across sessions', 'nclt': 'NCLT', 'sejong': 'MulRan Sejong'}


def fmt(x, k=2):
    return '-' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:.{k}g}'


def per(x):
    """Rate per 1,000."""
    return '-' if x is None or not np.isfinite(x) else f'{1e3 * x:.2f}'


# ---- the out-of-map lines of experiment 1 -------------------------------------------------------------------------
def lines(method='ours_uf'):
    """{line: DataFrame of out-of-map rows}: every answer of these rows is false."""
    out = {}
    for s in SETN:
        d = pd.read_parquet(R / f'car_{s}_{method}.parquet')
        d['group'] = d['set'] + '/' + d['seq']                     # frame of the true positions (one per drive)
        out[f'car control: {SETN[s]}'] = d[d['kind'] == 'control']
        o = d[(d['kind'] == 'own') & (d['dmin'] > OUT_R[method])]
        if len(o):
            out[f'car outside the map: {SETN[s]}'] = o
    if method == 'ours_uf':
        d = pd.read_parquet(R / 'rt.parquet')
        d['group'] = 'boreas'
        out['Road Trip city route (Glen Shields), > 200 m'] = d[(d['mkey'] == 'rt_glen_map') & (d['dmin'] > RT_R)]
        out['Road Trip farm drives on the freeway map, > 200 m'] = d[(d['kind'] == 'control') & (d['dmin'] > RT_R)]
        j = pd.read_parquet(R / 'joint.parquet')
        j['group'] = j['qset']
        j['block'] = j['qset']                                     # the same scans at every step: one block per set
        out['joint maps without the own map, development (k13, n0526)'] = j[j['dev']]
        out['joint maps without the own map, test (kitti00, dcc02, nclt0204)'] = j[~j['dev']]
    return out


def right(d):
    """Own out-of-map rows whose answer is within 15 m of the truth (not false; counted apart, should be none)."""
    return ((d['kind'] != 'control') & (pd.to_numeric(d['te'], errors='coerce') <= 15.0)).to_numpy()


POOL = {'all car control': 'car control', 'all car outside the map': 'car outside the map'}


def rate_table(L, score_fn=None):
    """Per line and eps: n, false answers k, rate, exact interval, block-bootstrap interval, places, drives."""
    res = []
    for name, d in L.items():
        acc_all = (score_fn(d) if score_fn else np.minimum(d['S'], d['G']).to_numpy())
        has = d['has'].to_numpy(bool) & ~right(d)
        for e, a in zip(C.EPS, A):
            acc = has & (acc_all >= a - 1e-12)
            k, n = int(acc.sum()), len(d)
            blk = d.assign(acc=acc).groupby('block')['acc'].agg(['sum', 'count'])
            pl = sum(C.places(g[['x', 'y']].to_numpy()[g['acc'].to_numpy()]) for _, g in d.assign(acc=acc).groupby('group'))
            lo, hi = C.cp(k, n)
            blo, bhi = C.block_boot(blk['sum'].to_numpy(), blk['count'].to_numpy())
            res.append(dict(line=name, eps=e, n=n, k=k, rate=k / max(n, 1), cp_lo=lo, cp_hi=hi, boot_lo=blo, boot_hi=bhi,
                            places=int(pl), drives=int((blk['sum'] > 0).sum()), blocks=int(len(blk))))
    return pd.DataFrame(res)


def pooled(L):
    out = {}
    for p, pre in POOL.items():
        ds = [d for k, d in L.items() if k.startswith(pre)]
        out[p] = pd.concat(ds, ignore_index=True)
    return out


def cmd_e1(a):
    res = {}
    for method in ('ours_uf', 'ours_ufa'):
        L = lines(method)
        L.update(pooled(L))
        t = rate_table(L)
        res[method] = t.to_dict('records')
        print(f'\n### Experiment 1, {method}: false answers k of n out-of-map queries (rate per 1,000; exact 95% '
              'interval; interval by drive)\n')
        print('| Line | n | ' + ' | '.join(f'{e:g}' for e in C.EPS) + ' |')
        print('|---|---|' + '---|' * len(C.EPS))
        for name, g in t.groupby('line', sort=False):
            cells = [f"{r.k}" + (f" ({r.places} pl.)" if r.k else '') for r in g.itertuples()]
            print(f'| {name} | {g.n.iloc[0]:,} | ' + ' | '.join(cells) + ' |')
        print('\nRates per 1,000 at the set rate 1e-3 and 1e-2 (exact interval; drive interval):\n')
        for name, g in t.groupby('line', sort=False):
            r3 = g[g.eps == 1e-3].iloc[0]
            r2 = g[g.eps == 1e-2].iloc[0]
            print(f'- {name}: 1e-3: {per(r3.rate)} [{per(r3.cp_lo)}, {per(r3.cp_hi)}; {per(r3.boot_lo)}, {per(r3.boot_hi)}]'
                  f'; 1e-2: {per(r2.rate)} [{per(r2.cp_lo)}, {per(r2.cp_hi)}; {per(r2.boot_lo)}, {per(r2.boot_hi)}]'
                  f'; blocks {r3.blocks}')
    C.OUT.mkdir(parents=True, exist_ok=True)
    (C.OUT / 'e1.json').write_text(json.dumps(res, indent=1, default=float))


def cmd_e4(a):
    """Joint rate: how often the count test alone, the lead test alone and both pass on the out-of-map rows."""
    L = lines('ours_uf')
    L.update(pooled(L))
    res = []
    for name, d in L.items():
        has = d['has'].to_numpy(bool)
        S, G = d['S'].to_numpy(), d['G'].to_numpy()
        for e, a_ in zip(C.EPS, A):
            s_, g_ = has & (S >= a_), has & (G >= a_)
            n = len(d)
            res.append(dict(line=name, eps=e, n=n, s=int(s_.sum()), g=int(g_.sum()), both=int((s_ & g_).sum()),
                            ratio=float((s_ & g_).sum() * n / max(s_.sum() * g_.sum(), 1))))
    t = pd.DataFrame(res)
    print('\n### Experiment 4: count test alone / lead test alone / both (out-of-map rows)\n')
    print('| Line | n | ' + ' | '.join(f'{e:g}' for e in C.EPS) + ' |')
    print('|---|---|' + '---|' * len(C.EPS))
    for name, g in t.groupby('line', sort=False):
        print(f'| {name} | {g.n.iloc[0]:,} | ' + ' | '.join(f'{r.s} / {r.g} / {r.both}' for r in g.itertuples()) + ' |')
    (C.OUT / 'e4.json').write_text(json.dumps(t.to_dict('records'), indent=1, default=float))


# ---- views of a map (frozen simulated rule on every map view) --------------------------------------------------------
_V = {}


def views(stat, data, mkey):
    k = (stat, data, mkey)
    if k not in _V:
        f = C.BIG / 'views' / stat / data / f'{mkey}.npz'
        if not f.exists() and stat == 'final_20':        # a map without stored rows (last block maps of hard.py)
            import map_null as M
            M.set_mode('final')
            b = M.bg(data, mkey)
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez(f, best=np.asarray(b['best'], float), lead=np.asarray(b['lead'], float))
        z = np.load(f)
        _V[k] = (z['best'], z['lead'])
    return _V[k]


def minv(stat):
    return int(stat.rsplit('_', 1)[1])


def rank_scores(d):
    """-log10 of the larger of the two rank p-values (no tail fit), per row; 0 where the map has too few views."""
    out = np.zeros(len(d))
    for (stat, data, mkey), idx in d.groupby(['stat', 'data', 'mkey']).groups.items():
        b, l = views(stat, data, mkey)
        if len(b) < minv(stat):
            continue
        ii = d.index.get_indexer(idx)
        ps = C.p_rank(d.loc[idx, 's'].to_numpy(float), b)
        pg = C.p_rank(d.loc[idx, 'g'].to_numpy(float), l)
        out[ii] = -np.log10(np.maximum(ps, pg))
    return out


def vcount(d):
    """Number of map views behind each row's map."""
    out = np.zeros(len(d), int)
    for (stat, data, mkey), idx in d.groupby(['stat', 'data', 'mkey']).groups.items():
        out[d.index.get_indexer(idx)] = len(views(stat, data, mkey)[0])
    return out


def cmd_e3(a):
    """Rank-based p-value (no tail fit) against the tail fit: false answers on the out-of-map rows; found answers and
    false answers on all queries of the six car sets."""
    L = lines('ours_uf')
    L.update(pooled(L))
    L = {k: v.reset_index(drop=True) for k, v in L.items()}
    t_rank = rate_table(L, rank_scores)
    out = dict(rank=t_rank.to_dict('records'))
    print('\n### Experiment 3a: false answers, tail fit / rank form (out-of-map rows); share of rows whose map can '
          'reach the level with ranks\n')
    print('| Line | n | ' + ' | '.join(f'{e:g}' for e in C.EPS) + ' |')
    print('|---|---|' + '---|' * len(C.EPS))
    t_tail = rate_table(L)
    for name, d in L.items():
        V = vcount(d)
        gt, gr = t_tail[t_tail.line == name], t_rank[t_rank.line == name]
        cells = [f'{rt.k} / {rr.k} ({100 * np.mean(V + 1 >= 1 / e):.0f}%)' for e, rt, rr in
                 zip(C.EPS, gt.itertuples(), gr.itertuples())]
        print(f'| {name} | {len(d):,} | ' + ' | '.join(cells) + ' |')
    # found and false on all queries of the six car sets
    res = []
    for s in SETN:
        d = pd.read_parquet(R / f'car_{s}_ours_uf.parquet').reset_index(drop=True)
        own = (d['kind'] == 'own').to_numpy()
        pose = own & (d['te'] <= 2.0).to_numpy() & (d['re'] <= 5.0).to_numpy()
        bad = ~own | (d['te'] > 15.0).to_numpy()
        tl = np.minimum(d['S'], d['G']).to_numpy()
        rk = rank_scores(d)
        has = d['has'].to_numpy(bool)
        for e, a_ in zip(C.EPS, A):
            for form, sc in (('tail', tl), ('rank', rk)):
                acc = has & (sc >= a_ - 1e-12)
                res.append(dict(set=s, eps=e, form=form, found=int((acc & pose).sum()), false=int((acc & bad).sum()),
                                queries=int(own.sum())))
    r = pd.DataFrame(res)
    out['found'] = r.to_dict('records')
    print('\n### Experiment 3b: found / false answers (wrong + control) on all queries of the six car sets, tail fit '
          'against rank form\n')
    print('| Set | form | ' + ' | '.join(f'{e:g}' for e in C.EPS) + ' |')
    print('|---|---|' + '---|' * len(C.EPS))
    for (s, form), g in r.groupby(['set', 'form'], sort=False):
        print(f'| {SETN[s]} | {form} | ' + ' | '.join(f'{x.found:,} / {x.false}' for x in g.itertuples()) + ' |')
    (C.OUT / 'e3.json').write_text(json.dumps(out, indent=1, default=float))


def cmd_e6(a):
    """Do the map views stand for real out-of-map queries? Rank p-value of each query's best wrong-place count and
    lead among the views of its map: if views and queries come from one distribution, the share at or below q is q."""
    L = lines('ours_uf')
    L.update(pooled(L))
    qs = (0.5, 0.1, 0.01)
    res = []
    for name, d in L.items():
        d = d.reset_index(drop=True)
        d = d[d['has'].to_numpy(bool) & np.isfinite(d['s'].to_numpy(float))].reset_index(drop=True)
        rec = dict(line=name, n=len(d))
        for stat_, col in (('count', 's'), ('lead', 'g')):
            p = np.ones(len(d))
            top = np.zeros(len(d), bool)
            qv = []
            for (stat, data, mkey), idx in d.groupby(['stat', 'data', 'mkey']).groups.items():
                b, l = views(stat, data, mkey)
                v = b if col == 's' else l
                ii = d.index.get_indexer(idx)
                x = d.loc[idx, col].to_numpy(float)
                p[ii] = C.p_rank(x, v)
                top[ii] = x > np.nanmax(v)
                qv.append(np.quantile(v, [0.5, 0.9, 0.99]))
            for q in qs:
                rec[f'{stat_}_le{q:g}'] = float(np.mean(p <= q))
            rec[f'{stat_}_above_max'] = int(top.sum())
            rec[f'{stat_}_q'] = np.quantile(d[col].to_numpy(float), [0.5, 0.9, 0.99]).tolist() if len(d) else None
            rec[f'{stat_}_views_q_median'] = np.median(np.array(qv), axis=0).tolist() if qv else None
        res.append(rec)
    t = pd.DataFrame(res)
    print('\n### Experiment 6: share of out-of-map queries at or below the rank p-value 0.5 / 0.1 / 0.01 of their '
          'map views (expected 0.5 / 0.1 / 0.01), and queries above the largest view value; count | lead\n')
    print('| Line | n | count: <=0.5 / <=0.1 / <=0.01, above max | lead: same | count 50/90/99% queries (views) |')
    print('|---|---|---|---|---|')
    for r in t.to_dict('records'):
        cq = '-' if r['count_q'] is None else ' / '.join(f'{x:.1f}' for x in r['count_q'])
        cv = '-' if r['count_views_q_median'] is None else ' / '.join(f'{x:.1f}' for x in r['count_views_q_median'])
        print(f"| {r['line']} | {r['n']:,} | {r['count_le0.5']:.3f} / {r['count_le0.1']:.3f} / {r['count_le0.01']:.4f}, "
              f"{r['count_above_max']} | {r['lead_le0.5']:.3f} / {r['lead_le0.1']:.3f} / {r['lead_le0.01']:.4f}, "
              f"{r['lead_above_max']} | {cq} ({cv}) |")
    (C.OUT / 'e6.json').write_text(json.dumps(t.to_dict('records'), indent=1, default=float))


def cmd_e5(a):
    """Fit quality of the tail per map and the threshold against the number of views."""
    from scipy import stats as SS
    import map_null as M
    res = []
    for f in sorted((C.BIG / 'views').glob('*/*/*.npz')):
        stat, data, mkey = f.parts[-3], f.parts[-2], f.stem
        if stat.startswith('final_accrw'):
            continue
        b, l = views(stat, data, mkey)
        if len(b) < minv(stat):
            continue
        for st, v in (('count', b), ('lead', l)):
            t = C.tail(v)
            ex = v[v > t['u']] - t['u']
            rec = dict(stat=stat, data=data, mkey=mkey, statistic=st, V=len(v), u=t['u'], sigma=t['sigma'], m=t['m'],
                       theta=float(M.level(t)))
            if len(ex) >= 10:
                rec['ks_D'] = float(SS.kstest(ex, 'expon', args=(0, t['sigma'])).statistic)
                rec['ks_p'] = float(SS.kstest(ex, 'expon', args=(0, t['sigma'])).pvalue)
                try:
                    xi, _, sc = SS.genpareto.fit(ex, floc=0)
                except Exception:          # noqa: BLE001
                    xi = np.nan
                rec['xi'] = float(xi)
            for q in (0.99, 0.999):
                if len(v) >= 2 / (1 - q):
                    xq = float(np.quantile(v, q))
                    rec[f'ratio{q:g}'] = float(C.p_tail(np.array([xq]), t)[0] / (np.mean(v >= xq)))
            rec['top_expected'] = float(len(v) * C.p_tail(np.array([np.max(v)]), t)[0])   # views at or above the max
            res.append(rec)
    t = pd.DataFrame(res)
    out = dict(maps=t.to_dict('records'))
    print('\n### Experiment 5a: fit of the tail per map (KS test of the excesses against the exponential of the fit, maps with m >= 10; xi = shape of a free generalised Pareto fit; ratio = model / empirical exceedance at the 99% value)\n')
    print('| Map group | statistic | maps | V median | m median | KS p < 0.05 (of maps with m >= 10) | xi 10 / 50 / 90% | '
          'ratio at 99%: 10 / 50 / 90% | expected views above the max: 10 / 50 / 90% |')
    print('|---|---|---|---|---|---|---|---|---|')
    t['group'] = t['stat'] + ':' + t['data'] + np.where(t['mkey'].str.contains('_b\\d\\d\\d', regex=True), ' block maps', '')
    for (gname, st), g in t.groupby(['group', 'statistic']):
        k = g.dropna(subset=['ks_p'])
        def q3(c):
            x = g[c].dropna()
            return ' / '.join(f'{v:.2f}' for v in np.quantile(x, [0.1, 0.5, 0.9])) if len(x) else '-'
        print(f'| {gname} | {st} | {len(g)} | {g.V.median():.0f} | {g.m.median():.0f} | '
              f'{int((k.ks_p < 0.05).sum())} of {len(k)} | {q3("xi")} | {q3("ratio0.99")} | {q3("top_expected")} |')
    worst = t.dropna(subset=['ks_D']).sort_values('ks_D', ascending=False).head(8)
    print('\nWorst maps by KS distance:\n')
    for r in worst.itertuples():
        print(f'- {r.data} {r.mkey} {r.statistic}: V {r.V}, m {r.m}, u {r.u:.1f}, sigma {r.sigma:.2f}, D {r.ks_D:.3f} '
              f'(p {r.ks_p:.2g}), xi {r.xi:.2f}')
    # threshold against the number of views (random and contiguous sub-samples of large maps)
    rng = np.random.default_rng(0)
    sub = []
    big = [(r.stat, r.data, r.mkey) for r in t[(t.statistic == 'count') & (t.V >= 1500) &
           ~t.mkey.str.contains('_b\\d\\d\\d', regex=True)].itertuples()]
    for stat, data, mkey in big:
        b, l = views(stat, data, mkey)
        for n in (20, 50, 100, 300, 1000, len(b)):
            for how in ('random', 'contiguous'):
                th, dl = [], []
                for _ in range(200 if n < len(b) else 1):
                    if how == 'random':
                        i = rng.choice(len(b), n, replace=False)
                    else:
                        s0 = rng.integers(0, len(b) - n + 1)
                        i = np.arange(s0, s0 + n)
                    th.append(M.level(C.tail(b[i])))
                    dl.append(M.level(C.tail(l[i])))
                sub.append(dict(mkey=mkey, data=data, V=len(b), n=n, how=how, theta=np.quantile(th, [0.05, 0.5, 0.95]).tolist(),
                                delta=np.quantile(dl, [0.05, 0.5, 0.95]).tolist(), theta_all=float(M.level(C.tail(b)))))
    out['subsample'] = sub
    print('\n### Experiment 5b: count threshold theta at 1e-3 against the number of views (median and 5-95% of 200 '
          'sub-samples; random views / one contiguous run of views)\n')
    print('| Map | V | theta (all) | ' + ' | '.join(f'n = {n}' for n in (20, 50, 100, 300, 1000)) + ' |')
    print('|---|---|---|' + '---|' * 5)
    S = pd.DataFrame(sub)
    for mk, g in S.groupby('mkey', sort=False):
        cells = []
        for n in (20, 50, 100, 300, 1000):
            r1 = g[(g.n == n) & (g.how == 'random')].iloc[0]
            r2 = g[(g.n == n) & (g.how == 'contiguous')].iloc[0]
            cells.append(f'{r1.theta[1]:.1f} ({r1.theta[0]:.1f}-{r1.theta[2]:.1f}); {r2.theta[1]:.1f} '
                         f'({r2.theta[0]:.1f}-{r2.theta[2]:.1f})')
        print(f'| {g.data.iloc[0]} {mk} | {g.V.iloc[0]} | {g.theta_all.iloc[0]:.1f} | ' + ' | '.join(cells) + ' |')
    # realised rate on the city route against the number of views of its map (random sub-samples)
    d = pd.read_parquet(R / 'rt.parquet')
    d = d[(d['mkey'] == 'rt_glen_map') & (d['dmin'] > RT_R)]
    b, l = views('rt_final_20', 'boreas', 'rt_glen_map')
    real = []
    for n in (20, 50, 100, 300, 1000, len(b)):
        ks = []
        for _ in range(100 if n < len(b) else 1):
            i = rng.choice(len(b), n, replace=False)
            tb, tl = C.tail(b[i]), C.tail(l[i])
            S_ = -np.log10(C.p_tail(d['s'].to_numpy(float), tb))
            G_ = -np.log10(C.p_tail(d['g'].to_numpy(float), tl))
            ks.append(int((d['has'].to_numpy(bool) & (S_ >= 3) & (G_ >= 3)).sum()))
        real.append(dict(n=n, mean=float(np.mean(ks)), q=np.quantile(ks, [0.05, 0.5, 0.95]).tolist()))
    out['glen_subsample'] = real
    print('\nCity route, 10,066 out-of-map queries, false answers at 1e-3 when the map statistics come from n random '
          'views (mean; 5 / 50 / 95% of 100 sub-samples):\n')
    for r in real:
        print(f"- n = {r['n']}: mean {r['mean']:.1f}; {r['q'][0]:.0f} / {r['q'][1]:.0f} / {r['q'][2]:.0f}")
    (C.OUT / 'e5.json').write_text(json.dumps(out, indent=1, default=float))


# ---- experiment 2: hard out-of-map queries (hard.py rows) -------------------------------------------------------------
HARD = C.BIG / 'hard'
HSETS = ('kgl', 'klc', 'mlc', 'mxs', 'nclt', 'sejong', 'rt_farm', 'rt_short', 'rt_l0806', 'rt_l1204', 'rt_l0718',
         'rt_glen')
HNAME = dict(SETN, rt_farm='Road Trip farm loop', rt_short='Road Trip short road', rt_l0806='Road Trip loop 2025-08-06',
             rt_l1204='Road Trip loop 2024-12-04', rt_l0718='Road Trip loop 2025-07-18',
             rt_glen='Road Trip city route (development area)')


def hard_rows(name):
    f = HARD / 'rows' / f'{name}.jsonl'
    if not f.exists():
        return None
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    rows = [r for r in rows if r['h'] is not None]
    K = 50

    def pad(v):
        v = np.asarray(v, float)
        return np.pad(v, ((0, K - len(v)),) + (((0, 0),) if v.ndim == 2 else ()), constant_values=np.nan)
    T = np.array([np.asarray(r['T']).reshape(4, 4) for r in rows])
    return dict(rows=rows, T=T, pos=T[:, :3, 3], yaw=np.arctan2(T[:, 1, 0], T[:, 0, 0]),
                score=np.array([pad(r['h']['score']) for r in rows]), t=np.array([pad(r['h']['t']) for r in rows]),
                hyaw=np.array([pad(r['h']['yaw']) for r in rows]), votes=np.array([pad(r['h']['votes']) for r in rows]),
                mkey=np.array([r['mkey'] for r in rows]), stat=rows[0]['stat'], data=rows[0]['data'],
                seq=np.array([r['seq'] for r in rows]))


def raw_files(stat, data, mkey):
    """The map-only files (every view, all 50 hypotheses) behind the statistics of a map."""
    if stat.startswith('rt_'):
        return [C.ROOT / 'data' / 'work' / 'demos' / 'boreas_rt' / 'stats' / f'{mkey}_final.npz']
    import map_null as M
    M.set_mode('final')
    g = next(g for g in M.groups(data) if mkey in g)
    return [M.src(data, k) for k in g[:g.index(mkey) + 1]]


_RAW = {}


def raw_views(stat, data, mkey):
    k = (stat, data, mkey)
    if k not in _RAW:
        zs = [np.load(f) for f in raw_files(stat, data, mkey)]
        _RAW[k] = dict(score=np.concatenate([z['score'] for z in zs]), t=np.concatenate([z['t'] for z in zs]),
                       pos=np.concatenate([z['pos'] for z in zs]))
    return _RAW[k]


def found_of(H, pick):
    i = np.clip(pick, 0, None)
    tp = H['t'][np.arange(len(pick)), i]
    te = np.hypot(tp[:, 0] - H['pos'][:, 0], tp[:, 1] - H['pos'][:, 1])
    dy = np.degrees(np.abs((H['hyaw'][np.arange(len(pick)), i] - H['yaw'] + np.pi) % (2 * np.pi) - np.pi))
    return (pick >= 0) & (te <= 2.0) & (dy <= 5.0)


def hard_scores(H):
    """Deployed (first 5, nothing dropped) and hard (hypotheses within 30 m of the truth dropped) count and lead;
    S and G with the map statistics as deployed (A) and measured again on the map without the views and places
    within 30 m of the query (B)."""
    n = len(H['rows'])
    far = np.full_like(H['pos'], 1e12)
    b0, l0, p0 = C.rule_vec(H['score'], H['t'], far, drop=-1)
    b, l, p = C.rule_vec(H['score'], H['t'], H['pos'])
    out = dict(b0=b0, l0=l0, p0=p0, b=b, l=l, p=p, found0=found_of(H, p0))
    for k in ('S0', 'G0', 'SA', 'GA', 'SB', 'GB', 'rank0', 'rankA'):
        out[k] = np.zeros(n)
    for mk in np.unique(H['mkey']):
        ii = np.flatnonzero(H['mkey'] == mk)
        vb, vl = views(H['stat'], H['data'], mk)
        if len(vb) < minv(H['stat']):
            continue
        tb, tl = C.tail(vb), C.tail(vl)
        with np.errstate(all='ignore'):
            out['S0'][ii] = -np.log10(C.p_tail(np.nan_to_num(b0[ii], nan=-np.inf), tb))
            out['G0'][ii] = -np.log10(C.p_tail(np.nan_to_num(l0[ii], nan=-np.inf), tl))
            out['SA'][ii] = -np.log10(C.p_tail(np.nan_to_num(b[ii], nan=-np.inf), tb))
            out['GA'][ii] = -np.log10(C.p_tail(np.nan_to_num(l[ii], nan=-np.inf), tl))
            out['rank0'][ii] = -np.log10(np.maximum(C.p_rank(np.nan_to_num(b0[ii], nan=-np.inf), vb),
                                                    C.p_rank(np.nan_to_num(l0[ii], nan=-np.inf), vl)))
            out['rankA'][ii] = -np.log10(np.maximum(C.p_rank(np.nan_to_num(b[ii], nan=-np.inf), vb),
                                                    C.p_rank(np.nan_to_num(l[ii], nan=-np.inf), vl)))
        Rw = raw_views(H['stat'], H['data'], mk)
        for i in ii:
            h = H['pos'][i:i + 1, :2]
            keep = np.hypot(Rw['pos'][:, 0] - h[0, 0], Rw['pos'][:, 1] - h[0, 1]) > C.DROP
            vb2, vl2, _ = C.rule_vec(Rw['score'][keep], Rw['t'][keep], Rw['pos'][keep], holes=h)
            ok = np.isfinite(vb2)
            if ok.sum() < minv(H['stat']):
                continue
            with np.errstate(all='ignore'):
                out['SB'][i] = -np.log10(C.p_tail(np.array([np.nan_to_num(b[i], nan=-np.inf)]), C.tail(vb2[ok]))[0])
                out['GB'][i] = -np.log10(C.p_tail(np.array([np.nan_to_num(l[i], nan=-np.inf)]), C.tail(vl2[ok]))[0])
    return out


def cmd_e2(a):
    res, keep = [], {}
    for name in HSETS:
        H = hard_rows(name)
        if H is None:
            continue
        f = C.BIG / 'hard' / f'scores_{name}.npz'
        if f.exists() and not getattr(a, 'force', False):
            o = dict(np.load(f))
        else:
            o = hard_scores(H)
            np.savez(f, **o)
        keep[name] = (H, o)
        has = np.isfinite(o['b'])
        xy = H['pos'][:, :2]
        for e, a_ in zip(C.EPS, A):
            rec = dict(set=name, eps=e, n=len(has), n_hyp=int(has.sum()),
                       found0=int((o['found0'] & (np.minimum(o['S0'], o['G0']) >= a_)).sum()))
            for v in ('A', 'B', 'rank'):
                sc = o['rankA'] if v == 'rank' else np.minimum(o['S' + v], o['G' + v])
                acc = has & (sc >= a_ - 1e-12)
                k = int(acc.sum())
                blk = pd.DataFrame(dict(b=H['seq'], acc=acc)).groupby('b')['acc'].agg(['sum', 'count'])
                rec[f'k{v}'] = k
                rec[f'places{v}'] = C.places(xy[acc]) if name.startswith('rt_') else int(sum(
                    C.places(xy[acc & (H['seq'] == s)]) for s in np.unique(H['seq'])))
                rec[f'cp{v}'] = C.cp(k, len(has))
                rec[f'boot{v}'] = C.block_boot(blk['sum'].to_numpy(), blk['count'].to_numpy())
            res.append(rec)
    t = pd.DataFrame(res)
    (C.OUT / 'e2.json').write_text(json.dumps(t.to_dict('records'), indent=1, default=float))
    print('\n### Experiment 2: hard out-of-map queries, false answers: statistics of the full map (A) / measured again '
          'on the reduced map (B) / rank form with A\n')
    print('| Set | queries | ' + ' | '.join(f'{e:g}' for e in C.EPS) + ' |')
    print('|---|---|' + '---|' * len(C.EPS))
    for name, g in t.groupby('set', sort=False):
        print(f'| {HNAME[name]} | {g.n.iloc[0]:,} | ' + ' | '.join(f'{r.kA} / {r.kB} / {r.krank}' for r in g.itertuples()) + ' |')
    for grp, names in (('six car sets', [s for s in SETN]), ('Road Trip, other than the city route',
                                                             ['rt_farm', 'rt_short', 'rt_l0806', 'rt_l1204', 'rt_l0718'])):
        g = t[t.set.isin(names)]
        if not len(g):
            continue
        print(f'\nPooled, {grp}:')
        for e, gg in g.groupby('eps', sort=False):
            n, kA, kB = int(gg.n.sum()), int(gg.kA.sum()), int(gg.kB.sum())
            lo, hi = C.cp(kA, n)
            print(f'- {e:g}: n {n:,}, A {kA} ({per(kA / n)} per 1,000, exact [{per(lo)}, {per(hi)}], places '
                  f'{int(gg.placesA.sum())}), B {kB} (places {int(gg.placesB.sum())}), found at the deployed answer '
                  f'{int(gg.found0.sum()):,}')


def cmd_e8(a):
    """Raw vote peak as the decision (vote count of the top hypothesis and its lead, threshold from the map views in the
    same way) beside the count check; both from the same sample of map views (hard.py views)."""
    res = []
    for name in HSETS:
        H = hard_rows(name)
        if H is None:
            continue
        far = np.full_like(H['pos'], 1e12)
        forms = {}
        for form, arr in (('count', H['score']), ('votes', H['votes'])):
            b0, l0, p0 = C.rule_vec(arr, H['t'], far, drop=-1)
            b, l, p = C.rule_vec(arr, H['t'], H['pos'])
            S0, G0, SA, GA = (np.zeros(len(b)) for _ in range(4))
            for mk in np.unique(H['mkey']):
                f = HARD / 'views' / f'{mk}.npz'
                if not f.exists():
                    continue
                z = np.load(f)
                vb, vl, _ = C.rule_vec(z['score'] if form == 'count' else z['votes'], z['t'], z['pos'])
                ok = np.isfinite(vb)
                tb, tl = C.tail(vb[ok]), C.tail(vl[ok])
                ii = np.flatnonzero(H['mkey'] == mk)
                with np.errstate(all='ignore'):
                    S0[ii] = -np.log10(C.p_tail(np.nan_to_num(b0[ii], nan=-np.inf), tb))
                    G0[ii] = -np.log10(C.p_tail(np.nan_to_num(l0[ii], nan=-np.inf), tl))
                    SA[ii] = -np.log10(C.p_tail(np.nan_to_num(b[ii], nan=-np.inf), tb))
                    GA[ii] = -np.log10(C.p_tail(np.nan_to_num(l[ii], nan=-np.inf), tl))
            forms[form] = (found_of(H, p0), np.minimum(S0, G0), np.isfinite(b), np.minimum(SA, GA))
        for e, a_ in zip(C.EPS, A):
            rec = dict(set=name, eps=e, n=len(H['rows']))
            for form, (fd, s0, has, sA) in forms.items():
                rec[f'{form}_found'] = int((fd & (s0 >= a_)).sum())
                rec[f'{form}_false'] = int((has & (sA >= a_)).sum())
            res.append(rec)
    t = pd.DataFrame(res)
    (C.OUT / 'e8.json').write_text(json.dumps(t.to_dict('records'), indent=1, default=float))
    print('\n### Experiment 8: count check against the raw vote peak (statistics of each from the same 1,000 map '
          'views); found at the deployed answer / false on the hard out-of-map query\n')
    print('| Set | queries | form | ' + ' | '.join(f'{e:g}' for e in C.EPS) + ' |')
    print('|---|---|---|' + '---|' * len(C.EPS))
    for name, g in t.groupby('set', sort=False):
        for form in ('count', 'votes'):
            print(f'| {HNAME[name]} | {g.n.iloc[0]:,} | {form} | ' +
                  ' | '.join(f"{r[f'{form}_found']:,} / {r[f'{form}_false']}" for r in g.to_dict('records')) + ' |')


def cmd_e7(a):
    """Analytic chance model (uniform matching, as Lowe 2001 / Gehrig et al. 2017): a query landmark meets a map
    landmark within r = 0.3 m by chance with p = 1 - exp(-rho pi r^2), rho = map landmarks per m^2 within 30 m of the
    hypothesis (2-D); raw matches of n query landmarks ~ Binomial(n, p). The count check subtracts the matches of shifted
    copies (about n p), so a count x of the check is taken as n p + x raw matches. Threshold: the smallest x with
    5 * P(Bin >= n p + x) <= eps (5 candidates tested). Count only (the model has no lead). Rows: experiment 2."""
    from scipy.spatial import cKDTree
    from scipy.stats import binom
    plan = json.loads((HARD / 'plan.json').read_text())
    res = []
    for name in HSETS:
        H = hard_rows(name)
        if H is None:
            continue
        n_lm = np.array([r['n_lm'] for r in H['rows']], float)
        far = np.full_like(H['pos'], 1e12)
        b0, _, p0 = C.rule_vec(H['score'], H['t'], far, drop=-1)
        b, _, p = C.rule_vec(H['score'], H['t'], H['pos'])
        found0 = found_of(H, p0)
        rho0, rho = np.zeros(len(b)), np.zeros(len(b))
        for job in plan[name]:
            from pathlib import Path
            xyz = np.load(Path(job['wd']) / 'landmarks.npz')['xyz'][:, :2]
            tree = cKDTree(xyz)
            ii = np.flatnonzero(H['mkey'] == job['mkey'])
            for arr, pk in ((rho0, p0), (rho, p)):
                tp = H['t'][ii, np.clip(pk[ii], 0, None), :2]
                cnt = np.array([len(x) for x in tree.query_ball_point(tp, 30.0)])
                arr[ii] = cnt / (np.pi * 30.0 ** 2)
        r = 0.3
        q0, q = 1 - np.exp(-rho0 * np.pi * r * r), 1 - np.exp(-rho * np.pi * r * r)
        for e in C.EPS:
            # smallest raw count k with 5 * P(X >= k) <= e; threshold of the check: k - n p
            def thr(n, pp):
                k = binom.isf(e / 5, n.astype(int), pp) + 1
                return k - n * pp
            th0, th = thr(n_lm, q0), thr(n_lm, q)
            res.append(dict(set=name, eps=e, n=len(b), found=int((found0 & (b0 >= th0)).sum()),
                            false=int((np.isfinite(b) & (b >= th)).sum()), thr_median=float(np.nanmedian(th)),
                            rho_median=float(np.median(rho)), n_lm_median=float(np.median(n_lm))))
    t = pd.DataFrame(res)
    (C.OUT / 'e7.json').write_text(json.dumps(t.to_dict('records'), indent=1, default=float))
    print('\n### Experiment 7: analytic binomial model of the count: found at the deployed answer / false on the hard '
          'out-of-map query (threshold median in counts)\n')
    print('| Set | queries | landmarks per m^2 (median) | ' + ' | '.join(f'{e:g}' for e in C.EPS) + ' |')
    print('|---|---|---|' + '---|' * len(C.EPS))
    for name, g in t.groupby('set', sort=False):
        print(f'| {HNAME[name]} | {g.n.iloc[0]:,} | {g.rho_median.iloc[0]:.3f} | ' +
              ' | '.join(f'{r.found:,} / {r.false} ({r.thr_median:.1f})' for r in g.itertuples()) + ' |')


def cmd_fig(a):
    """Plain check figure: set rate against measured rate (exact 95% interval), one line per data set group; a
    group with no false answer at a level is drawn at the upper end of its interval (open marker)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    e1 = pd.DataFrame(json.loads((C.OUT / 'e1.json').read_text())['ours_uf'])
    groups = {'car sets, control queries': e1[e1.line == 'all car control'],
              'car sets, own queries > 50 m from the map': e1[e1.line == 'all car outside the map'],
              'Road Trip city route, > 200 m': e1[e1.line.str.startswith('Road Trip city')],
              'Road Trip farm on the freeway map': e1[e1.line.str.startswith('Road Trip farm')],
              'joint maps without the own map (test)': e1[e1.line.str.startswith('joint maps without the own map, test')]}
    rows = {}
    if (C.OUT / 'e2.json').exists():
        e2 = pd.DataFrame(json.loads((C.OUT / 'e2.json').read_text()))
        for nm, sets in (('hard queries, six car sets', list(SETN)),
                         ('hard queries, Road Trip (not city)', ['rt_farm', 'rt_short', 'rt_l0806', 'rt_l1204', 'rt_l0718'])):
            g = e2[e2.set.isin(sets)].groupby('eps', sort=False).agg(n=('n', 'sum'), k=('kA', 'sum')).reset_index()
            g['cp_lo'] = [C.cp(int(k), int(n))[0] for k, n in zip(g.k, g.n)]
            g['cp_hi'] = [C.cp(int(k), int(n))[1] for k, n in zip(g.k, g.n)]
            g['rate'] = g.k / g.n
            groups[nm] = g
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for i, (nm, g) in enumerate(groups.items()):
        x = g['eps'].to_numpy(float) * (1.06 ** (i - 3))
        r, lo, hi, k = g['rate'].to_numpy(float), g['cp_lo'].to_numpy(float), g['cp_hi'].to_numpy(float), g['k'].to_numpy()
        c = f'C{i}'
        pos = k > 0
        ax.errorbar(x[pos], r[pos], yerr=[r[pos] - lo[pos], hi[pos] - r[pos]], fmt='o-', color=c, ms=4, capsize=2,
                    label=nm)
        ax.plot(x[~pos], hi[~pos], 'v', mfc='none', color=c, ms=5)
        rows[nm] = g[['eps', 'k', 'rate', 'cp_lo', 'cp_hi']].to_dict('records') if 'n' not in g else \
            g[['eps', 'n', 'k', 'rate', 'cp_lo', 'cp_hi']].to_dict('records')
    ax.plot([1e-4, 1e-1], [1e-4, 1e-1], 'k--', lw=1, label='measured = set')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_ylim(1e-5, 0.2)
    ax.set_xlabel('set false-answer rate eps (per statistic)')
    ax.set_ylabel('measured false-answer rate on out-of-map queries')
    ax.set_title('Set rate against measured rate')
    ax.legend(fontsize=7, loc='upper left')
    fig.tight_layout()
    fig.savefig(C.OUT / 'calibration_check.png', dpi=130)
    (C.OUT / 'figure_rows.json').write_text(json.dumps(rows, indent=1, default=float))
    print('figure', C.OUT / 'calibration_check.png')


def cmd_sel(a):
    """Queries for the reduced-map check (hard.py reduced): every hard query with min(S, G) >= 2 (statistics of the
    full map) and 6 others per set (fixed seed)."""
    rng = np.random.default_rng(0)
    sel = []
    for name in HSETS:
        H = hard_rows(name)
        if H is None:
            continue
        o = dict(np.load(HARD / f'scores_{name}.npz'))
        sc = np.where(np.isfinite(o['b']), np.minimum(o['SA'], o['GA']), -np.inf)
        hi = np.flatnonzero(sc >= 2)
        rest = np.setdiff1d(np.flatnonzero(np.isfinite(o['b'])), hi)
        pick = np.r_[hi, rng.choice(rest, min(6, len(rest)), replace=False)]
        for i in pick:
            r = H['rows'][i]
            sel.append(dict(set=name, mkey=r['mkey'], seq=r['seq'], frame=r['frame'], high=bool(sc[i] >= 2)))
    (HARD / 'reduced_sel.json').write_text(json.dumps(sel))
    print(len(sel), 'queries,', sum(x['high'] for x in sel), 'with min(S, G) >= 2')


def cmd_red(a):
    """Reduced-map check: count and lead of the deployed rule on the map without the keyframes within 30 m of the
    query, against the hard query of experiment 2 (hypotheses within 30 m dropped on the full map)."""
    f = HARD / 'rows' / 'reduced.jsonl'
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    res = []
    for name in HSETS:
        rr = [r for r in rows if r['set'] == name and r['h'] is not None]
        if not rr:
            continue
        H = hard_rows(name)
        o = dict(np.load(HARD / f'scores_{name}.npz'))
        idx = {(r['seq'], r['frame']): i for i, r in enumerate(H['rows'])}
        for r in rr:
            i = idx[(r['seq'], r['frame'])]
            sc = np.asarray(r['h']['score'], float)[None]
            t = np.asarray(r['h']['t'], float)[None]
            b0, l0, p0 = C.rule_vec(sc, t, np.full((1, 3), 1e12), drop=-1)
            vb, vl = views(H['stat'], H['data'], r['mkey'])
            tb, tl = C.tail(vb), C.tail(vl)
            S = float(-np.log10(C.p_tail(np.nan_to_num(b0, nan=-np.inf), tb))[0])
            G = float(-np.log10(C.p_tail(np.nan_to_num(l0, nan=-np.inf), tl))[0])
            tp = t[0, max(p0[0], 0)]
            d = float(np.hypot(*(tp[:2] - H['pos'][i, :2])))
            res.append(dict(set=name, seq=r['seq'], frame=r['frame'], b_red=float(b0[0]), l_red=float(l0[0]),
                            S_red=S, G_red=G, d_red=d, b_hard=float(o['b'][i]), l_hard=float(o['l'][i]),
                            S_hard=float(o['SA'][i]), G_hard=float(o['GA'][i]), SB=float(o['SB'][i]), GB=float(o['GB'][i]),
                            kept=r['kf_kept'], full=r['kf_full']))
    t = pd.DataFrame(res)
    (C.OUT / 'e2_reduced.json').write_text(json.dumps(t.to_dict('records'), indent=1, default=float))
    t['m_red'] = np.minimum(t.S_red, t.G_red)
    t['m_hard'] = np.minimum(t.S_hard, t.G_hard)
    print('\n### Experiment 2, check on rebuilt reduced maps\n')
    print(f'{len(t)} queries; count: reduced - hard median {np.median(t.b_red - t.b_hard):.2f}, '
          f'10/90% {np.quantile(t.b_red - t.b_hard, 0.1):.2f} / {np.quantile(t.b_red - t.b_hard, 0.9):.2f}; '
          f'lead median {np.median(t.l_red - t.l_hard):.2f}')
    for th in (2, 2.5, 3):
        print(f'- min(S, G) >= {th}: hard (hypotheses dropped) {int((t.m_hard >= th).sum())}, reduced map '
              f'{int((t.m_red >= th).sum())}; reduced-map answers within 15 m of the truth: '
              f'{int(((t.m_red >= th) & (t.d_red <= 15)).sum())}')
    hi = t[t.m_hard >= 2].sort_values('m_hard', ascending=False)
    for r in hi.itertuples():
        print(f'  {r.set} {r.seq} {r.frame}: hard S/G {r.S_hard:.2f}/{r.G_hard:.2f} (count {r.b_hard:.1f}) -> reduced '
              f'{r.S_red:.2f}/{r.G_red:.2f} (count {r.b_red:.1f}, answer {r.d_red:.0f} m from the truth)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('exp')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    for e in (('e1', 'e4', 'e3', 'e5', 'e6', 'e2', 'e8', 'e7') if a.exp == 'all' else a.exp.split(',')):
        globals()[f'cmd_{e}'](a)


if __name__ == '__main__':
    main()
