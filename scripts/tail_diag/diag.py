"""Tail diagnostics of the map-null decision rule (docs/tail_diagnostics.md). Measurement only, stored rows only.

The rule (docs/map_null.md sections 5, 13, 17; src/ellipse_recog/core/map_statistics.py): per map and statistic
(count b, lead l of the map views at a wrong place) u = 90 % value, sigma = mean excess, m = views above u;
P(x) = 0.1 (1 + (x - u) / (m sigma))^-m above u. Nothing here changes a value of the design.

Inputs (read only): views and rows of the calibration study (docs/calibration.md, /media/leonard/T9/ellipse-recog/
calibration/), development block maps of the map-null step (data/work/demos/lidar_benchmarks/map_null/bg_final/),
object counts of the map views (map_null/src_f3/).

  diag.py maps | shape | sens | rank | size | shift | mult | extra | all
Output: data/work/demos/tail_diag/<cmd>.json and .md (markdown tables for the document).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'calibration'))
sys.path.insert(0, str(ROOT / 'src'))
import common as C  # noqa: E402
import importlib.util as _ilu  # noqa: E402
_sp = _ilu.spec_from_file_location('cal_analyze', ROOT / 'scripts' / 'calibration' / 'analyze.py')
AN = _ilu.module_from_spec(_sp)
_sp.loader.exec_module(AN)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SIGMA_MIN_OLD = 0.25    # floor of the tail scale of map_statistics until 2026-12-31 (removed there)
from scipy import optimize as SO  # noqa: E402
from scipy import stats as SS  # noqa: E402

from ellipse_recog.core import map_statistics as MS  # noqa: E402

OUT = ROOT / 'data' / 'work' / 'demos' / 'tail_diag'
FIG = ROOT / 'docs' / 'figures' / 'tail_diag'
MN = ROOT / 'data' / 'work' / 'demos' / 'lidar_benchmarks' / 'map_null'
EPS = 1e-3
QS = (0.8, 0.9, 0.95)
DEV_KITTI = ('03', '04', '07', '09', '10', '13', '15', '16', '18')
_MD = []


def md(s=''):
    _MD.append(s)
    print(s, flush=True)


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{name}.json').write_text(json.dumps(obj, indent=1, default=float))
    (OUT / f'{name}.md').write_text('\n'.join(_MD) + '\n')
    _MD.clear()


# ---- catalogue of maps --------------------------------------------------------------------------------------------
def set_of(stat, data, key):
    """Data set line of a map key."""
    if stat.startswith('rt_'):
        return {'rt_glen_map': 'RT city route (dev)', 'rt_short_map': 'RT short road (dev)',
                'rt_farm_control': 'RT freeway (farm control)'}.get(key, 'RT ' + key.replace('rt_', '').replace('_map', ''))
    if stat.startswith('joint'):
        return 'joint own-map ' + key
    if key.startswith('kgl_u_'):
        return 'KITTI global loc. ' + key[-2:]
    if key == 'lm_test2':
        return 'NCLT'
    if key.startswith('control_'):
        return 'NCLT control map (KITTI 00)'
    if 'Sejong' in key:
        return 'MulRan Sejong'
    if key in ('ours_u_DCC01', 'ours_u_Riverside01'):
        return 'MulRan across sessions'
    if data == 'kitti':
        s = key.split('_')[2]
        return ('KITTI lc dev ' if s in DEV_KITTI else 'KITTI loop closure ') + s
    if 'Riverside03' in key:
        return 'MulRan lc dev Riverside03'
    return 'MulRan loop closure ' + key.split('_')[2]


def group_of(stat, s):
    if stat.startswith('final_accrw'):
        return 'car accumulated'
    if stat.startswith('rt_'):
        return 'Road Trip'
    if stat.startswith('joint'):
        return 'joint (own-map statistics)'
    if 'dev' in s:
        return 'car development'
    return 'car test'


def catalogue():
    """[(stat, data, key, best, lead)] of every map with stored map-only scores."""
    out = []
    for f in sorted((C.BIG / 'views').glob('*/*/*.npz')):
        z = np.load(f)
        out.append((f.parts[-3], f.parts[-2], f.stem, z['best'], z['lead']))
    have = {(d, k) for s, d, k, _, _ in out if s == 'final_20'}
    for f in sorted((MN / 'bg_final').glob('*/*_d30_t5.npz')):
        data, key = f.parts[-2], f.name[:-len('_d30_t5.npz')]
        if (data, key) in have:
            continue
        z = np.load(f)
        ok = np.isfinite(z['best'])
        out.append(('final_20', data, key, z['best'][ok], z['lead'][ok]))
    return out


def last_blocks(cat):
    """Main maps: own maps, the last block map of every loop-closure drive, Road Trip and joint maps."""
    keep, lastb = [], {}
    for i, (stat, data, key, b, l) in enumerate(cat):
        if '_b' in key and stat in ('final_20', 'final_accrw_100'):
            base = (stat, data, key.rsplit('_b', 1)[0])
            if base not in lastb or key > cat[lastb[base]][2]:
                lastb[base] = i
        else:
            keep.append(i)
    return sorted(keep + list(lastb.values()))


# ---- generalised Pareto fit with profile likelihood --------------------------------------------------------------
def _nll(xi, ls, x):
    s = np.exp(ls)
    if abs(xi) < 1e-7:
        return len(x) * ls + x.sum() / s
    z = 1 + xi * x / s
    if np.any(z <= 0):
        return np.inf
    return len(x) * ls + (1 + 1 / xi) * np.log(z).sum()


def _prof(xi, x):
    """min over the scale of the negative log-likelihood at shape xi; returns (nll, log scale)."""
    mx, mean = x.max(), x.mean()
    lo = np.log(max(-xi * mx * (1 + 1e-9), 1e-3 * mean, 1e-6))
    hi = np.log(100 * mean + 1)
    r = SO.minimize_scalar(lambda ls: _nll(xi, ls, x), bounds=(lo, hi), method='bounded',
                           options=dict(xatol=1e-5))
    return float(r.fun), float(r.x)


def gpd_profile(x, grid=np.arange(-0.95, 2.0001, 0.025)):
    """MLE of shape xi and scale sigma, 95 % profile-likelihood interval of xi (chi2(1) / 2 = 1.921)."""
    x = np.asarray(x, float)
    x = x[x > 0]
    if len(x) < 10:
        return dict(xi=np.nan, sigma=np.nan, lo=np.nan, hi=np.nan, n=len(x))
    pr = np.array([_prof(g, x) for g in grid])
    j = int(np.nanargmin(pr[:, 0]))
    a, b = grid[max(j - 1, 0)], grid[min(j + 1, len(grid) - 1)]
    r = SO.minimize_scalar(lambda g: _prof(g, x)[0], bounds=(a, b), method='bounded', options=dict(xatol=1e-4))
    xi, (nmin, ls) = float(r.x), _prof(float(r.x), x)
    nmin = min(nmin, float(np.nanmin(pr[:, 0])))
    ok = pr[:, 0] - nmin <= 1.921
    idx = np.flatnonzero(ok)
    if not len(idx) or not np.isfinite(nmin):
        return dict(xi=xi, sigma=float(np.exp(ls)), lo=np.nan, hi=np.nan, n=len(x), sigma_hi=np.nan)

    def edge(i0, i1):
        # linear interpolation of the crossing between two grid points
        f0, f1 = pr[i0, 0] - nmin - 1.921, pr[i1, 0] - nmin - 1.921
        return float(grid[i0] + (grid[i1] - grid[i0]) * f0 / (f0 - f1)) if np.isfinite(f0) and f0 != f1 else float(grid[i1])
    lo = edge(idx[0] - 1, idx[0]) if idx[0] > 0 else -np.inf
    hi = edge(idx[-1] + 1, idx[-1]) if idx[-1] < len(grid) - 1 else np.inf
    return dict(xi=xi, sigma=float(np.exp(ls)), lo=lo, hi=hi, n=len(x),
                sigma_hi=float(np.exp(_prof(min(hi, grid[-1]), x)[1])) if np.isfinite(hi) else np.nan)


def gpd_sf(y, xi, s):
    """P(excess > y) of a GPD."""
    if not np.isfinite(xi):
        return np.nan
    if abs(xi) < 1e-7:
        return float(np.exp(-y / s))
    z = 1 + xi * y / s
    return float(z ** (-1 / xi)) if z > 0 else 0.0


# ---- check 1: shape ------------------------------------------------------------------------------------------------
def shape_one(v, minv, boot=400, seed=0):
    rng = np.random.default_rng(seed)
    v = np.sort(v[np.isfinite(v)])
    V = len(v)
    t = MS.tail_model(v)
    u, m, sg = t['u'], t['m'], t['sigma']
    ex = v[v > u] - u
    rec = dict(V=V, u=u, m=int(m), sigma=sg, answers=V >= minv)
    if len(ex) < 10:
        return rec
    theta = float(MS.level(t))
    rec['theta'] = theta
    # Balkema-de Haan corollary p. 804: Var / mean^2 of the excesses (1 for an exponential tail)
    cv2 = float(ex.var(ddof=1) / ex.mean() ** 2)
    bs = rng.choice(ex, (boot, len(ex)))
    bcv = bs.var(axis=1, ddof=1) / bs.mean(axis=1) ** 2
    rec.update(cv2=cv2, cv2_lo=float(np.quantile(bcv, 0.025)), cv2_hi=float(np.quantile(bcv, 0.975)))
    # Balkema-de Haan theorem 5 p. 800: R(n+1) / R(n) at unit steps of the count above u (constant = geometric)
    R = np.array([np.sum(ex > n) for n in range(int(ex.max()) + 2)], float)
    n2 = int(np.argmax(R <= len(ex) / 2))
    n4 = int(np.argmax(R <= max(len(ex) / 10, 5)))
    rec['r_fit'] = float(np.exp(-1 / sg))
    if n2 > 0:
        rec['r_near'] = float((R[n2] / R[0]) ** (1 / n2))
    if n4 > n2 and R[n4] > 0:
        rec['r_far'] = float((R[n4] / R[n2]) ** (1 / (n4 - n2)))
    # GPD fit (Pasche et al.; Scarrott and MacDonald): shape with its profile-likelihood interval
    g = gpd_profile(ex)
    rec.update(xi=g['xi'], xi_lo=g['lo'], xi_hi=g['hi'], gsigma=g['sigma'])
    # conservative or anti-conservative: GPD tail probability at the deployed level theta, against 1e-3
    pg = (1 - t['q']) * gpd_sf(theta - u, g['xi'], g['sigma'])
    rec['ratio_mle'] = pg / EPS
    if np.isfinite(g['hi']) and np.isfinite(g.get('sigma_hi', np.nan)):
        rec['ratio_hi'] = (1 - t['q']) * gpd_sf(theta - u, g['hi'], g['sigma_hi']) / EPS
    rec['emp_k'] = int(np.sum(v >= theta))          # views at or above theta
    rec['emp_exp'] = V * EPS                           # expected under the fit
    # MRL and threshold stability (Scarrott and MacDonald pp. 38-40)
    for q in (0.8, 0.9, 0.95, 0.975, 0.99):
        uq = float(np.quantile(v, q))
        e = v[v > uq] - uq
        rec[f'mrl{q:g}'] = float(e.mean()) if len(e) else np.nan
        rec[f'mrl_n{q:g}'] = int(len(e))
    for q in (0.8, 0.95):
        uq = float(np.quantile(v, q))
        e = v[v > uq] - uq
        gq = gpd_profile(e, np.arange(-0.95, 2.0001, 0.1)) if len(e) >= 10 else dict(xi=np.nan, sigma=np.nan, lo=np.nan, hi=np.nan)
        rec[f'xi{q:g}'], rec[f'xi{q:g}_lo'], rec[f'xi{q:g}_hi'] = gq['xi'], gq['lo'], gq['hi']
        rec[f'mods{q:g}'] = gq['sigma'] - gq['xi'] * uq if np.isfinite(gq['xi']) else np.nan
        tq = MS.tail_model(v, q)
        rec[f'theta{q:g}'] = float(MS.level(tq))
    rec['xi0.9'], rec['mods0.9'], rec['theta0.9'] = g['xi'], g['sigma'] - g['xi'] * u, theta
    return rec


def obj_views():
    """Object count o_view of the wrong pick of every view (third test F), maps of map_null/src_f3: own maps and the
    pooled views of the last block of the two loop-closure drives that have object counts."""
    out = []
    root = MN / 'src_f3'
    groups = {}
    for f in sorted(root.glob('*/*.npz')):
        data, key = f.parts[-2], f.stem
        groups.setdefault((data, key.rsplit('_b', 1)[0] if '_b' in key else key), []).append(f)
    for (data, base), fs in groups.items():
        o, b = [], []
        for f in fs:
            z = np.load(f)
            r = MS.view_statistics(z)
            o.append(r['obj'])
            b.append(r['best'])
        o, b = np.concatenate(o), np.concatenate(b)
        ok = np.isfinite(b) & np.isfinite(o)
        out.append(('f3_20', data, base + (' (all blocks)' if len(fs) > 1 else ''), o[ok]))
    return out


def cmd_shape(a):
    cat = catalogue()
    res = []
    for stat, data, key, b, l in cat:
        s = set_of(stat, data, key)
        minv = AN.minv(stat) if not stat.startswith('f3') else 20
        for st, v in (('count', b), ('lead', l)):
            r = shape_one(np.asarray(v, float), minv)
            r.update(stat=stat, data=data, key=key, set=s, group=group_of(stat, s), statistic=st)
            res.append(r)
    for stat, data, key, o in obj_views():
        r = shape_one(np.asarray(o, float), 20)
        r.update(stat=stat, data=data, key=key, set=key, group='object count (third test)', statistic='object')
        res.append(r)
    t = pd.DataFrame(res)
    main = set(last_blocks(cat))
    t['main'] = False
    for i in main:
        stat, data, key = cat[i][:3]
        t.loc[(t.stat == stat) & (t.data == data) & (t.key == key), 'main'] = True
    t.loc[t.group == 'object count (third test)', 'main'] = True
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / 'shape_maps.csv', index=False)
    report_shape(t)
    save('shape', dict(n_maps=int(len(t)), rows=t.to_dict('records')))


def q3(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return ' / '.join(f'{v:.2f}' for v in np.quantile(x, [0.1, 0.5, 0.9])) if len(x) else '-'


def report_shape(t):
    t = t[t.answers & t.xi.notna()]
    md('### Shape over all maps (maps that answer, m >= 10): 10 / 50 / 90 % over the maps\n')
    md('| Group | statistic | maps | Var/mean^2 | maps with CI of Var/mean^2 above 1 | r_near | r_far | maps r_far > r_near | '
       'xi (MLE) | maps xi CI above 0 | maps xi CI below 0 | GPD/fit at theta | maps ratio > 1 | maps ratio > 2 |')
    md('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for (g, st), d in t.groupby(['group', 'statistic'], sort=False):
        far = d.r_far.notna() & d.r_near.notna()
        md(f'| {g} | {st} | {len(d)} | {q3(d.cv2)} | {int((d.cv2_lo > 1).sum())} | {q3(d.r_near)} | {q3(d.r_far)} | '
           f'{int((d.r_far[far] > d.r_near[far]).sum())} of {int(far.sum())} | {q3(d.xi)} | {int((d.xi_lo > 0).sum())} | '
           f'{int((d.xi_hi < 0).sum())} | {q3(d.ratio_mle)} | {int((d.ratio_mle > 1).sum())} | '
           f'{int((d.ratio_mle > 2).sum())} |')
    md('\n### Main maps (own maps, last block map of each loop-closure drive, Road Trip, joint, object count)\n')
    md('| Map | stat. | V | m | u | sigma | theta | Var/mean^2 [95 %] | r_fit / r_near / r_far | xi [95 % profile] | '
       'GPD/fit at theta (MLE; upper xi) | views >= theta (expected) |')
    md('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for r in t[t.main].itertuples():
        md(f'| {r.set} ({r.group}) | {r.statistic} | {r.V:,} | {r.m} | {r.u:.1f} | {r.sigma:.2f} | {r.theta:.1f} | '
           f'{r.cv2:.2f} [{r.cv2_lo:.2f}, {r.cv2_hi:.2f}] | {r.r_fit:.2f} / {getattr(r, "r_near", np.nan):.2f} / '
           f'{getattr(r, "r_far", np.nan):.2f} | {r.xi:.2f} [{r.xi_lo:.2f}, {r.xi_hi:.2f}] | {r.ratio_mle:.2f}; '
           f'{getattr(r, "ratio_hi", np.nan):.2f} | {r.emp_k} ({r.emp_exp:.1f}) |')
    md('\n### Mean residual life (mean excess above the q value) and threshold stability, main maps\n')
    md('| Map | stat. | mean excess at 80 / 90 / 95 / 97.5 / 99 % (points above) | xi at 80 / 90 / 95 % | modified scale '
       'sigma - xi u at 80 / 90 / 95 % | level at 1e-3 with tail start 80 / 90 / 95 % |')
    md('|---|---|---|---|---|---|')
    for r in t[t.main].itertuples():
        mrl = ' / '.join(f"{t.loc[r.Index, f'mrl{q:g}']:.1f} ({t.loc[r.Index, f'mrl_n{q:g}']})"
                         for q in (0.8, 0.9, 0.95, 0.975, 0.99))
        xs = ' / '.join(f"{t.loc[r.Index, f'xi{q:g}']:.2f}" for q in QS)
        ms = ' / '.join(f"{t.loc[r.Index, f'mods{q:g}']:.1f}" for q in QS)
        th = ' / '.join(f"{t.loc[r.Index, f'theta{q:g}']:.1f}" for q in QS)
        md(f'| {r.set} ({r.group}) | {r.statistic} | {mrl} | {xs} | {ms} | {th} |')


# ---- check 2: sensitivity to the tail start -------------------------------------------------------------------------
def rescore(d, q):
    """S and G of every row with the tail model started at the q value of the map views (same views)."""
    S, G = np.zeros(len(d)), np.zeros(len(d))
    for (stat, data, mkey), idx in d.groupby(['stat', 'data', 'mkey']).groups.items():
        b, l = AN.views(stat, data, mkey)
        if len(b) < AN.minv(stat):
            continue
        ii = d.index.get_indexer(idx)
        s = np.nan_to_num(d.loc[idx, 's'].to_numpy(float), nan=-np.inf)
        g = np.nan_to_num(d.loc[idx, 'g'].to_numpy(float), nan=-np.inf)
        with np.errstate(all='ignore'):
            S[ii] = -np.log10(MS.tail_p(s, MS.tail_model(np.asarray(b, float), q)))
            G[ii] = -np.log10(MS.tail_p(g, MS.tail_model(np.asarray(l, float), q)))
    return S, G


LEV = (2.0, 3.0, 4.0)


def cmd_sens(a):
    res = dict(check={}, lines=[], found=[], hard=[])
    # reproduction of the stored S, G at q = 0.9
    for method in ('ours_uf', 'ours_ufa'):
        L = AN.lines(method)
        for name, d in L.items():
            d = d.reset_index(drop=True)
            has = d['has'].to_numpy(bool) & ~AN.right(d)
            out = {}
            for q in QS:
                S, G = rescore(d, q)
                if q == 0.9:
                    res['check'][f'{method}: {name}'] = float(np.nanmax(np.abs(np.r_[
                        np.minimum(S, 30) - np.minimum(d['S'].to_numpy(float), 30),
                        np.minimum(G, 30) - np.minimum(d['G'].to_numpy(float), 30)]))) if len(d) else 0.0
                mn = np.minimum(S, G)
                for lv in LEV:
                    out[(q, lv)] = int((has & (mn >= lv - 1e-12)).sum())
            res['lines'].append(dict(method=method, line=name, n=len(d), **{f'{q:g}@{lv:g}': v for (q, lv), v in out.items()}))
    # found and false on all queries of the six car sets and the Road Trip routes (single scan)
    sets = [(s, pd.read_parquet(AN.R / f'car_{s}_{m}.parquet').reset_index(drop=True), m)
            for m in ('ours_uf', 'ours_ufa') for s in AN.SETN]
    rt = pd.read_parquet(AN.R / 'rt.parquet').reset_index(drop=True)
    for mk, d in rt.groupby('mkey'):
        sets.append((mk, d.reset_index(drop=True), 'ours_uf'))
    for name, d, m in sets:
        own = (d['kind'] == 'own').to_numpy()
        te, re_ = pd.to_numeric(d['te'], errors='coerce').to_numpy(), pd.to_numeric(d['re'], errors='coerce').to_numpy()
        pose = own & (te <= 2.0) & (re_ <= 5.0)
        bad = ~own | (te > 15.0)
        has = d['has'].to_numpy(bool)
        rec = dict(set=name, method=m, queries=int(own.sum()))
        for q in QS:
            S, G = rescore(d, q)
            mn = np.minimum(S, G)
            for lv in LEV:
                acc = has & (mn >= lv - 1e-12)
                rec[f'found {q:g}@{lv:g}'] = int((acc & pose).sum())
                rec[f'false {q:g}@{lv:g}'] = int((acc & bad).sum())
        res['found'].append(rec)
    # hard out-of-map queries (experiment 2, statistics A)
    for name in AN.HSETS:
        H = AN.hard_rows(name)
        f = C.BIG / 'hard' / f'scores_{name}.npz'
        if H is None or not f.exists():
            continue
        o = dict(np.load(f))
        rec = dict(set=name, n=len(H['rows']))
        for q in QS:
            S, G, S0, G0 = (np.zeros(len(H['rows'])) for _ in range(4))
            for mk in np.unique(H['mkey']):
                ii = np.flatnonzero(H['mkey'] == mk)
                vb, vl = AN.views(H['stat'], H['data'], mk)
                if len(vb) < AN.minv(H['stat']):
                    continue
                tb, tl = MS.tail_model(np.asarray(vb, float), q), MS.tail_model(np.asarray(vl, float), q)
                with np.errstate(all='ignore'):
                    S[ii] = -np.log10(MS.tail_p(np.nan_to_num(o['b'][ii], nan=-np.inf), tb))
                    G[ii] = -np.log10(MS.tail_p(np.nan_to_num(o['l'][ii], nan=-np.inf), tl))
                    S0[ii] = -np.log10(MS.tail_p(np.nan_to_num(o['b0'][ii], nan=-np.inf), tb))
                    G0[ii] = -np.log10(MS.tail_p(np.nan_to_num(o['l0'][ii], nan=-np.inf), tl))
            if q == 0.9:
                rec['check'] = float(np.nanmax(np.abs(np.minimum(np.minimum(S, G), 30) - np.minimum(np.minimum(o['SA'], o['GA']), 30))))
            has = np.isfinite(o['b'])
            for lv in LEV:
                rec[f'false {q:g}@{lv:g}'] = int((has & (np.minimum(S, G) >= lv - 1e-12)).sum())
                rec[f'found {q:g}@{lv:g}'] = int((o['found0'] & (np.minimum(S0, G0) >= lv - 1e-12)).sum())
        res['hard'].append(rec)
    report_sens(res)
    save('sens', res)


def report_sens(res):
    md('Reproduction at tail start 90 % (largest |difference| of S and G, capped at 30, against the stored rows): '
       + ', '.join(f'{k}: {v:.2g}' for k, v in res['check'].items()))
    md('\n### False answers on the out-of-map lines, tail start 80 / 90 / 95 %, at eps 1e-2, 1e-3, 1e-4\n')
    md('| Row | Line | n | eps 1e-2 | eps 1e-3 | eps 1e-4 |')
    md('|---|---|---|---|---|---|')
    tot = {}
    for r in res['lines']:
        cells = [' / '.join(str(r[f'{q:g}@{lv:g}']) for q in QS) for lv in LEV]
        md(f"| {r['method']} | {r['line']} | {r['n']:,} | " + ' | '.join(cells) + ' |')
        for q in QS:
            for lv in LEV:
                k = (r['method'], q, lv)
                tot[k] = tot.get(k, 0) + r[f'{q:g}@{lv:g}']
    for m in ('ours_uf', 'ours_ufa'):
        n = sum(r['n'] for r in res['lines'] if r['method'] == m)
        md(f"| {m} | **all lines** | {n:,} | " + ' | '.join(' / '.join(str(tot[(m, q, lv)]) for q in QS) for lv in LEV) + ' |')
    md('\n### Hard out-of-map queries (experiment 2 of docs/calibration.md, statistics A): false answers 80 / 90 / 95 %; '
       'found at the deployed answer of the same queries 80 / 90 / 95 %\n')
    md('| Set | n | false 1e-2 | false 1e-3 | false 1e-4 | found 1e-3 | check |')
    md('|---|---|---|---|---|---|---|')
    tf = {}
    for r in res['hard']:
        md(f"| {r['set']} | {r['n']:,} | " + ' | '.join(' / '.join(str(r[f'false {q:g}@{lv:g}']) for q in QS) for lv in LEV)
           + ' | ' + ' / '.join(f"{r[f'found {q:g}@3']:,}" for q in QS) + f" | {r.get('check', np.nan):.2g} |")
        for q in QS:
            for lv in LEV:
                tf[(q, lv)] = tf.get((q, lv), 0) + r[f'false {q:g}@{lv:g}']
    md('| **all** | ' + f"{sum(r['n'] for r in res['hard']):,} | " + ' | '.join(' / '.join(str(tf[(q, lv)]) for q in QS) for lv in LEV) + ' | | |')
    md('\n### Found / false answers on all queries, tail start 80 / 90 / 95 %, eps 1e-3\n')
    md('| Set | row | queries | found 80 / 90 / 95 % | false 80 / 90 / 95 % | found 1e-4: 80 / 90 / 95 % | false 1e-4 |')
    md('|---|---|---|---|---|---|---|')
    for r in res['found']:
        md(f"| {AN.SETN.get(r['set'], r['set'])} | {r['method']} | {r['queries']:,} | "
           + ' / '.join(f"{r[f'found {q:g}@3']:,}" for q in QS) + ' | ' + ' / '.join(str(r[f'false {q:g}@3']) for q in QS)
           + ' | ' + ' / '.join(f"{r[f'found {q:g}@4']:,}" for q in QS) + ' | ' + ' / '.join(str(r[f'false {q:g}@4']) for q in QS) + ' |')


# ---- check 3: rank-based p, finite-sample bounds, spread of the realised rate -----------------------------------------
def simes_b(n, delta=0.1):
    """Generalised Simes sequence b_1..b_n with k = n/2 (Bates et al. 2023, Eq. 12)."""
    k = max(n // 2, 1)
    from scipy.special import gammaln
    i = np.arange(1, n + 1)                          # b_{n+1-i}
    lp = np.where(i >= k, (gammaln(i + 1) - gammaln(i - k + 1)) - (gammaln(n + 1) - gammaln(n - k + 1)), -np.inf)
    b_rev = 1 - delta ** (1 / k) * np.exp(lp / k)
    return b_rev[::-1]                               # b_1 .. b_n


def lomax_spread(m, V, eps=EPS, q=0.9, draws=40000, seed=0):
    """Realised false rate of the Lomax level of a map with V views and m above u, if the excesses are exactly
    exponential: R = p_u exp(-Gamma(m) c), c = (r^(-1/m) - 1), r = eps / (1 - q); p_u ~ Beta(m, V + 1 - m) (true share
    above the empirical u). Quantiles of R / eps."""
    rng = np.random.default_rng(seed)
    c = (eps / (1 - q)) ** (-1 / m) - 1
    # the level uses (1 - q) as the share above u; the realised share is p_u: R = p_u * exp(-G c)
    R =rng.beta(m, V + 1 - m, draws) * np.exp(-rng.gamma(m, 1.0, draws) * c)
    return np.quantile(R / eps, [0.05, 0.5, 0.95]), float(np.mean(R) / eps), float(np.mean(R > 2 * eps))


def cmd_rank(a):
    cat = catalogue()
    main = last_blocks(cat)
    res = dict(maps=[], measured=[])
    for i in main:
        stat, data, key, b, l = cat[i]
        s = set_of(stat, data, key)
        V = len(b)
        if V < AN.minv(stat):
            continue
        rec = dict(stat=stat, set=s, key=key, group=group_of(stat, s), V=V)
        bs = simes_b(V)
        for st, v in (('count', np.asarray(b, float)), ('lead', np.asarray(l, float))):
            t = MS.tail_model(v)
            th = float(MS.level(t))
            j = int(np.sum(v >= th))
            rec[f'{st}_theta'] = th
            rec[f'{st}_k'] = j
            rec[f'{st}_simes'] = float(bs[j]) if j < V else 1.0          # Prop. 3 upper bound on P(X >= theta)
            rec[f'{st}_m'] = int(t['m'])
            (lo, me, hi), mean, p2 = lomax_spread(int(t['m']), V)
            rec[f'{st}_lomax'] = [float(lo), float(me), float(hi)]
            rec[f'{st}_lomax_mean'] = mean
            rec[f'{st}_lomax_p2'] = p2
        lr = int(np.floor((V + 1) * EPS))
        rec['rank_beta'] = [float(SS.beta.ppf(p, lr, V + 1 - lr)) / EPS for p in (0.05, 0.5, 0.95)] if lr >= 1 else None
        rec['simes_b1'] = float(bs[0])
        res['maps'].append(rec)
    # measured false rate per map on the out-of-map rows (single scan) and the hard queries, at 1e-3 and 1e-2
    L = AN.lines('ours_uf')
    for name, d in L.items():
        has = d['has'].to_numpy(bool) & ~AN.right(d)
        mn = np.minimum(d['S'], d['G']).to_numpy()
        for mk, ii in d.groupby('mkey').indices.items():
            n = len(ii)
            for lv in (2.0, 3.0):
                k = int((has[ii] & (mn[ii] >= lv)).sum())
                res['measured'].append(dict(kind='out-of-map', line=name, mkey=mk, n=n, lv=lv, k=k, cp=C.cp(k, n)))
    for name in AN.HSETS:
        H = AN.hard_rows(name)
        f = C.BIG / 'hard' / f'scores_{name}.npz'
        if H is None or not f.exists():
            continue
        o = dict(np.load(f))
        mn = np.minimum(o['SA'], o['GA'])
        has = np.isfinite(o['b'])
        for mk in np.unique(H['mkey']):
            ii = H['mkey'] == mk
            for lv in (2.0, 3.0):
                k = int((has & ii & (mn >= lv)).sum())
                res['measured'].append(dict(kind='hard', line=name, mkey=str(mk), n=int(ii.sum()), lv=lv, k=k,
                                            cp=C.cp(k, int(ii.sum()))))
    report_rank(res)
    save('rank', res)


def report_rank(res):
    md('### Finite-sample bounds and spread of the realised rate, main maps\n')
    md('| Map | V | m count / lead | views >= theta, count / lead | Prop. 3 bound (delta 0.1) on P(b >= theta) / '
       'P(l >= theta), per 1e-3 | smallest bound b_1 per 1e-3 | rank form at 1e-3: realised rate 5 / 50 / 95 % per eps '
       '(Prop. 1) | Lomax level: realised rate 5 / 50 / 95 % per eps, count (lead) | P(realised > 2 eps), count |')
    md('|---|---|---|---|---|---|---|---|---|')
    for r in res['maps']:
        rb = ' / '.join(f'{x:.2f}' for x in r['rank_beta']) if r['rank_beta'] else 'cannot reach 1e-3'
        md(f"| {r['set']} ({r['group']}) | {r['V']:,} | {r['count_m']} / {r['lead_m']} | {r['count_k']} / {r['lead_k']} | "
           f"{r['count_simes'] / EPS:.2f} / {r['lead_simes'] / EPS:.2f} | {r['simes_b1'] / EPS:.2f} | {rb} | "
           + ' / '.join(f'{x:.2f}' for x in r['count_lomax']) + ' (' + ' / '.join(f'{x:.2f}' for x in r['lead_lomax'])
           + f") | {r['count_lomax_p2']:.3f} |")
    d = pd.DataFrame(res['measured'])
    md('\n### Measured false rate per map (single scan), maps with at least 500 out-of-map queries or hard queries\n')
    md('| Kind | Line | Map | n | false at 1e-2 | false at 1e-3 | rate at 1e-3 per eps [exact 95 %] |')
    md('|---|---|---|---|---|---|---|')
    for (kind, line, mk), g in d.groupby(['kind', 'line', 'mkey'], sort=False):
        n = int(g.n.iloc[0])
        if n < 500 and kind != 'hard':
            continue
        k2 = int(g[g.lv == 2].k.iloc[0])
        r3 = g[g.lv == 3].iloc[0]
        md(f'| {kind} | {line} | {mk} | {n:,} | {k2} | {int(r3.k)} | {r3.k / n / EPS:.2f} [{r3.cp[0] / EPS:.2f}, '
           f'{r3.cp[1] / EPS:.2f}] |')
    big = d[(d.lv == 3)]
    md(f"\nMaps whose exact lower bound at 1e-3 lies above eps: {int((big.cp.map(lambda c: c[0]) > EPS).sum())} of {len(big)}.")


# ---- check 4: tail size --------------------------------------------------------------------------------------------
def cmd_size(a):
    t = pd.read_csv(OUT / 'shape_maps.csv')
    t = t[t.statistic.isin(['count', 'lead'])]
    res = []
    md('### Tail points m per group (maps that answer)\n')
    md('| Group | statistic | maps | maps that never answer (V below minimum) | smallest m | m 10 / 50 / 90 % | maps m < 10 | '
       'm < 20 | m < 50 | m / V 10 / 50 / 90 % | smallest-m map (V) |')
    md('|---|---|---|---|---|---|---|---|---|---|---|')
    for (g, st), d in t.groupby(['group', 'statistic'], sort=False):
        da = d[d.answers]
        j = da.m.idxmin()
        rec = dict(group=g, statistic=st, maps=len(da), never=int((~d.answers).sum()), m_min=int(da.m.min()),
                   m_q=[float(x) for x in np.quantile(da.m, [0.1, 0.5, 0.9])], lt10=int((da.m < 10).sum()),
                   lt20=int((da.m < 20).sum()), lt50=int((da.m < 50).sum()),
                   mv=[float(x) for x in np.quantile(da.m / da.V, [0.1, 0.5, 0.9])], at=f"{da.loc[j, 'key']} ({da.loc[j, 'V']})")
        res.append(rec)
        md(f"| {g} | {st} | {rec['maps']} | {rec['never']} | {rec['m_min']} | " + ' / '.join(f'{x:.0f}' for x in rec['m_q'])
           + f" | {rec['lt10']} | {rec['lt20']} | {rec['lt50']} | " + ' / '.join(f'{x:.3f}' for x in rec['mv'])
           + f" | {rec['at']} |")
    # level against m: spread of the level across maps of one data set with few tail points
    da = t[t.answers & (t.statistic == 'count')]
    bins = [0, 10, 20, 50, 100, 300, 1e9]
    md('\n### Level at 1e-3 against tail size, count, all maps that answer\n')
    md('| m | maps | level - u in units of sigma: 10 / 50 / 90 % | xi 10 / 50 / 90 % | xi CI width 50 % |')
    md('|---|---|---|---|---|')
    for lo, hi in zip(bins[:-1], bins[1:]):
        d = da[(da.m >= lo) & (da.m < hi)]
        if not len(d):
            continue
        md(f'| {lo:g}-{hi:g} | {len(d)} | {q3((d.theta - d.u) / d.sigma)} | {q3(d.xi)} | '
           f'{np.nanmedian(d.xi_hi - d.xi_lo):.2f} |')
    rho = SS.spearmanr(da.V, da.m).correlation
    md(f'\nSpearman correlation of m and V over these maps: {rho:.3f}.')
    save('size', res)


# ---- check 5: map views against real out-of-map queries -----------------------------------------------------------
def tail_compare(v, x, minv):
    """Two-sample comparison of the upper tails of map views v and out-of-map query values x."""
    v = np.sort(np.asarray(v, float)[np.isfinite(v)])
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    t = MS.tail_model(v)
    u = t['u']
    n, V = len(x), len(v)
    k = int(np.sum(x > u))
    rec = dict(V=V, n=n, u=u, above_u=k, share_u=k / max(n, 1), share_u_cp=C.cp(k, n), view_share=float(np.mean(v > u)))
    xe, ve = x[x > u] - u, v[v > u] - u
    if len(xe) >= 5 and len(ve) >= 5:
        rec['ks_p'] = float(SS.ks_2samp(xe, ve).pvalue)
        try:
            rec['ad_p'] = float(SS.anderson_ksamp([xe, ve]).significance_level)
        except Exception:                       # noqa: BLE001
            rec['ad_p'] = np.nan
        rec['mean_ex_q'], rec['mean_ex_v'] = float(xe.mean()), float(ve.mean())
    # survival ratio S_q / S_v at view quantiles, with exact intervals for the query share
    for q in (0.9, 0.99, 0.999):
        if V * (1 - q) < 3:
            continue
        xv = float(np.quantile(v, q))
        sv = float(np.mean(v >= xv))
        kq = int(np.sum(x >= xv))
        lo, hi = C.cp(kq, n)
        rec[f'sr{q:g}'] = [kq / n / sv, lo / sv, hi / sv, kq]
    # single-test pass rates at the fitted levels (Sier et al. Eq. 1: drift of the error rate on the accept region)
    for e in (1e-2, 1e-3):
        th = float(MS.level(t, e))
        kq = int(np.sum(x >= th))
        rec[f'pass{e:g}'] = [kq, kq / max(n, 1), float(np.mean(v >= th))]
    # Barber et al. Theorem 6: contamination distance d_mix(views, queries) on the tail above u, binned at view
    # quantiles; miss rate at most eps / (1 - d)
    edges = np.unique(np.quantile(v, [0.9, 0.95, 0.98, 0.99, 0.995, 1.0]))
    edges[-1] = np.inf
    pv = np.histogram(v, edges)[0] / V
    pq = np.histogram(x, edges)[0] / max(n, 1)
    with np.errstate(all='ignore'):
        ratio = np.where(pq > 0, pv / pq, np.inf)
    rec['dmix_tail'] = float(max(0.0, 1 - np.min(ratio)))
    rec['dmix_bins'] = [[float(a_), float(b_), int(round(p1 * V)), int(round(p2 * n))] for a_, b_, p1, p2 in
                        zip(edges[:-1], edges[1:], pv, pq)]
    ed = np.unique(np.quantile(v, np.linspace(0, 1, 11)))
    ed[0], ed[-1] = -np.inf, np.inf
    pv2 = np.histogram(v, ed)[0] / V
    pq2 = np.histogram(x, ed)[0] / max(n, 1)
    with np.errstate(all='ignore'):
        r2 = np.where(pq2 > 0, pv2 / pq2, np.inf)
    rec['dmix_all'] = float(max(0.0, 1 - np.min(r2)))
    return rec


def shift_lines():
    """(name, rows, views key) pairs where views and real out-of-map queries of the same map exist (single scan)."""
    rt = pd.read_parquet(AN.R / 'rt.parquet')
    out = [('RT city route, > 200 m from the map', rt[(rt.mkey == 'rt_glen_map') & (rt.dmin > AN.RT_R)]),
           ('RT farm drives on the freeway map, > 200 m', rt[(rt.kind == 'control') & (rt.dmin > AN.RT_R)])]
    for s in AN.SETN:
        d = pd.read_parquet(AN.R / f'car_{s}_ours_uf.parquet')
        c = d[d.kind == 'control']
        o = d[(d.kind == 'own') & (d.dmin > AN.OUT_R['ours_uf'])]
        for mk, g in c.groupby('mkey'):
            out.append((f'car control, {AN.SETN[s]}, map {mk}', g))
        for mk, g in o.groupby('mkey'):
            out.append((f'car outside the map, {AN.SETN[s]}, map {mk}', g))
    j = pd.read_parquet(AN.R / 'joint.parquet')
    for qs, g in j.groupby('qset'):
        out.append((f'joint map without the own map, {qs}', g))
    return out


def cmd_shift(a):
    res = []
    for name, d in shift_lines():
        stat, data, mk = d['stat'].iloc[0], d['data'].iloc[0], d['mkey'].iloc[0]
        b, l = AN.views(stat, data, mk)
        if len(b) < AN.minv(stat):
            continue
        for st, v, x in (('count', b, d['s']), ('lead', l, d['g'])):
            x = np.nan_to_num(x.to_numpy(float), nan=-np.inf)
            r = tail_compare(v, x[np.isfinite(x)], AN.minv(stat))
            r.update(line=name, statistic=st, mkey=mk)
            res.append(r)
    # pooled over maps by the fitted tail probability: share of queries with P <= 1e-2, 1e-3 (expected the same)
    pooled = []
    for name, d in AN.lines('ours_uf').items():
        if not len(d):
            continue
        S, G = d['S'].to_numpy(float), d['G'].to_numpy(float)
        n = len(d)
        pooled.append(dict(line=name, n=n, **{f'{st}{lv:g}': int(np.sum(X >= lv)) for st, X in (('S', S), ('G', G))
                                              for lv in (2.0, 3.0)}))
    report_shift(res, pooled)
    w = cmd_weights(a)
    save('shift', dict(lines=res, pooled=pooled, weights=w))


def report_shift(res, pooled):
    t = pd.DataFrame(res)
    big = t[(t.n >= 300)]
    md('### Upper tails of map views against out-of-map queries (lines with at least 300 queries)\n')
    md('| Line | stat. | V / n | share of queries above the views\' 90 % value [95 %] | excesses: KS p / AD p, mean '
       'excess query / view | S_query / S_view at view 99 % [95 %] (k) | at 99.9 % | single test passes at 1e-2: query rate '
       '(views) | at 1e-3: query k, rate | d_mix tail / all | bound eps / (1 - d_mix tail) |')
    md('|---|---|---|---|---|---|---|---|---|---|---|')

    def sr(r, q):
        v = r.get(f'sr{q:g}')
        return '-' if not isinstance(v, list) else f'{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}] ({v[3]})'
    for r in big.to_dict('records'):
        lo, hi = r['share_u_cp']
        ks = f"{r.get('ks_p', np.nan):.2g} / {r.get('ad_p', np.nan):.2g}, {r.get('mean_ex_q', np.nan):.1f} / " \
             f"{r.get('mean_ex_v', np.nan):.1f}"
        d = r['dmix_tail']
        md(f"| {r['line']} | {r['statistic']} | {r['V']:,} / {r['n']:,} | {r['share_u']:.3f} [{lo:.3f}, {hi:.3f}] | {ks} | "
           f"{sr(r, 0.99)} | {sr(r, 0.999)} | {r['pass0.01'][1]:.4f} ({r['pass0.01'][2]:.4f}) | {r['pass0.001'][0]}, "
           f"{r['pass0.001'][1]:.4f} | {d:.2f} / {r['dmix_all']:.2f} | "
           f"{(EPS / (1 - d) if d < 1 else np.inf):.2g} |")
    md('\n### Pooled over maps: queries whose single test passes (expected n x eps if the views stood for the queries)\n')
    md('| Line | n | S >= 2 (expected) | S >= 3 (expected) | G >= 2 | G >= 3 |')
    md('|---|---|---|---|---|---|')
    for r in pooled:
        md(f"| {r['line']} | {r['n']:,} | {r['S2']} ({r['n'] * 1e-2:.0f}) | {r['S3']} ({r['n'] * 1e-3:.1f}) | {r['G2']} | {r['G3']} |")


def cmd_weights(a):
    """Option of Barber et al. (weights) / ATTENTION 7: weight the city-route map views by landmark count so that
    their count distribution matches the out-of-map queries (weights from landmark counts only, not from scores);
    weighted tail model; false answers on the out-of-map city-route queries. Measurement of an option; no change."""
    z = np.load(ROOT / 'data' / 'work' / 'demos' / 'boreas_rt' / 'stats' / 'rt_glen_map_final.npz')
    r = MS.view_statistics(z)
    ok = np.isfinite(r['best'])
    nv = z['n'][ok].astype(float)
    b, l = r['best'][ok], r['lead'][ok]
    vb, _ = AN.views('rt_final_20', 'boreas', 'rt_glen_map')
    rt = pd.read_parquet(AN.R / 'rt.parquet')
    d = rt[(rt.mkey == 'rt_glen_map') & (rt.dmin > AN.RT_R)]
    nq = pd.to_numeric(d['n_lm'], errors='coerce').to_numpy(float)
    out = dict(check_views=float(np.max(np.abs(np.sort(b) - np.sort(vb)))) if len(b) == len(vb) else None,
               n_view=[float(x) for x in np.nanquantile(nv, [0.1, 0.5, 0.9])],
               n_query=[float(x) for x in np.nanquantile(nq, [0.1, 0.5, 0.9])])
    edges = np.unique(np.nanquantile(np.r_[nv, nq], np.linspace(0, 1, 21)))
    edges[0], edges[-1] = -np.inf, np.inf
    hv = np.histogram(nv, edges)[0] / len(nv)
    hq = np.histogram(nq[np.isfinite(nq)], edges)[0] / np.isfinite(nq).sum()
    w = (hq / np.maximum(hv, 1e-12))[np.clip(np.searchsorted(edges, nv, 'right') - 1, 0, len(hv) - 1)]

    def wtail(v, w, q=0.9):
        o = np.argsort(v)
        v, w = v[o], w[o]
        c = np.cumsum(w) / w.sum()
        u = float(v[np.searchsorted(c, q)])
        a_ = v > u
        sg = max(float(np.sum(w[a_] * (v[a_] - u)) / np.sum(w[a_])), SIGMA_MIN_OLD)
        neff = float(np.sum(w[a_]) ** 2 / np.sum(w[a_] ** 2))      # effective number of tail points (Kish)
        return dict(u=u, sigma=sg, m=max(int(round(neff)), 1), q=q, smp=v)
    tb0, tl0 = MS.tail_model(b), MS.tail_model(l)
    tb1, tl1 = wtail(b, w), wtail(l, w)
    s = np.nan_to_num(d['s'].to_numpy(float), nan=-np.inf)
    g = np.nan_to_num(d['g'].to_numpy(float), nan=-np.inf)
    has = d['has'].to_numpy(bool)
    for tag, tb, tl in (('unweighted', tb0, tl0), ('weighted', tb1, tl1)):
        with np.errstate(all='ignore'):
            S = -np.log10(MS.tail_p(s, tb))
            G = -np.log10(MS.tail_p(g, tl))
        out[tag] = dict(theta_b=float(MS.level(tb)), theta_l=float(MS.level(tl)), m_b=tb['m'], m_l=tl['m'],
                        u_b=tb['u'], u_l=tl['u'], **{f'false{lv:g}': int((has & (np.minimum(S, G) >= lv)).sum())
                                                     for lv in (2.0, 3.0, 4.0)})
    out['ess'] = float(w.sum() ** 2 / np.sum(w ** 2))
    md('\n### Views weighted by landmark count (city route map, out-of-map city-route queries)\n')
    md(f"Landmarks per view 10 / 50 / 90 %: {' / '.join(f'{x:.0f}' for x in out['n_view'])}; per query: "
       f"{' / '.join(f'{x:.0f}' for x in out['n_query'])}; effective number of weighted views {out['ess']:.0f} of {len(b)}.\n")
    md('| Statistics | level count / lead | m count / lead (weighted: effective) | false at 1e-2 / 1e-3 / 1e-4 |')
    md('|---|---|---|---|')
    for tag in ('unweighted', 'weighted'):
        o = out[tag]
        md(f"| {tag} | {o['theta_b']:.1f} / {o['theta_l']:.1f} | {o['m_b']} / {o['m_l']} | {o['false2']} / {o['false3']} / {o['false4']} |")
    return out


# ---- check 6: effective multiplicity -------------------------------------------------------------------------------
def cmd_mult(a):
    """Why N out-of-map queries at a set rate eps give far fewer than N eps false answers: per line, the rate of each
    single test, the conditional rate of the second given the first, and the design effect of the dependence between
    queries of one drive (block bootstrap variance over the binomial variance)."""
    L = AN.lines('ours_uf')
    res = []
    rng = np.random.default_rng(0)
    for name, d in L.items():
        d = d.reset_index(drop=True)
        has = d['has'].to_numpy(bool) & ~AN.right(d)
        S, G = d['S'].to_numpy(float), d['G'].to_numpy(float)
        n = len(d)
        rec = dict(line=name, n=n, blocks=int(d['block'].nunique()))
        for lv in (2.0, 3.0):
            s_, g_ = has & (S >= lv), has & (G >= lv)
            rec[f's{lv:g}'], rec[f'g{lv:g}'], rec[f'b{lv:g}'] = int(s_.sum()), int(g_.sum()), int((s_ & g_).sum())
            # design effect of the clustering by drive on the count test (more hits per line than the joint test)
            blk = pd.DataFrame(dict(b=d['block'], x=s_)).groupby('b')['x'].agg(['sum', 'count'])
            k, nn = blk['sum'].to_numpy(float), blk['count'].to_numpy(float)
            if k.sum() >= 3 and len(k) >= 3:
                idx = rng.integers(0, len(k), (4000, len(k)))
                r = k[idx].sum(1) / nn[idx].sum(1)
                p = k.sum() / nn.sum()
                rec[f'deff{lv:g}'] = float(np.var(r) / (p * (1 - p) / n))
            # places: distinct true places among the count-test passes
            xy = d[['x', 'y']].to_numpy()
            rec[f'pl{lv:g}'] = int(sum(C.places(xy[(s_ & (d['group'] == gg)).to_numpy()]) for gg in d['group'].unique()))
        res.append(rec)
    hard = []
    for name in AN.HSETS:
        H = AN.hard_rows(name)
        f = C.BIG / 'hard' / f'scores_{name}.npz'
        if H is None or not f.exists():
            continue
        o = dict(np.load(f))
        has = np.isfinite(o['b'])
        s_, g_ = has & (o['SA'] >= 3), has & (o['GA'] >= 3)
        hard.append(dict(set=name, n=len(has), s3=int(s_.sum()), g3=int(g_.sum()), b3=int((s_ & g_).sum())))
    # number of hypotheses one query tests: list of 50 hypotheses from the vote, 5 count-checked; views per map
    report_mult(res, hard)
    save('mult', dict(lines=res, hard=hard))


def report_mult(res, hard):
    md('### Single tests, joint test and dependence at eps 1e-3 (and 1e-2), out-of-map lines, single scan\n')
    md('| Line | n | drives | expected n eps | count test alone k (rate / eps) | lead alone k | both k | P(lead passes | '
       'count passes) | count passes at 1e-2: k, places, design effect |')
    md('|---|---|---|---|---|---|---|---|---|')
    T = dict(n=0, s=0, g=0, b=0)
    for r in res:
        cond = r['b3'] / r['s3'] if r['s3'] else np.nan
        md(f"| {r['line']} | {r['n']:,} | {r['blocks']} | {r['n'] * EPS:.1f} | {r['s3']} ({r['s3'] / r['n'] / EPS:.2f}) | "
           f"{r['g3']} | {r['b3']} | {cond:.2f} | {r['s2']}, {r['pl2']}, {r.get('deff2', np.nan):.1f} |")
        for k_, v in (('n', 'n'), ('s', 's3'), ('g', 'g3'), ('b', 'b3')):
            T[k_] += r[v]
    md(f"| **all** | {T['n']:,} | | {T['n'] * EPS:.1f} | {T['s']} ({T['s'] / T['n'] / EPS:.2f}) | {T['g']} | {T['b']} | "
       f"{T['b'] / max(T['s'], 1):.2f} | |")
    md('\n### Hard out-of-map queries (statistics A) at 1e-3\n')
    md('| Set | n | count alone | lead alone | both |')
    md('|---|---|---|---|---|')
    for r in hard:
        md(f"| {r['set']} | {r['n']:,} | {r['s3']} | {r['g3']} | {r['b3']} |")
    n, s, g, b = (sum(r[k] for r in hard) for k in ('n', 's3', 'g3', 'b3'))
    md(f'| **all** | {n:,} | {s} ({s / n / EPS:.2f} eps) | {g} ({g / n / EPS:.2f} eps) | {b} ({b / n / EPS:.2f} eps) |')


# ---- check 7: other items ------------------------------------------------------------------------------------------
def cmd_extra(a):
    """FDR per data set (false share among answers; Sier et al.), gain of the lead over the count alone (Sattler et
    al.; stored rows), density bias of the map null (Zaffar et al.): tail share of views in dense map regions."""
    res = dict(fdr=[], lead=[], density=[])
    sets = [(s, pd.read_parquet(AN.R / f'car_{s}_{m}.parquet'), m) for m in ('ours_uf', 'ours_ufa') for s in AN.SETN]
    rt = pd.read_parquet(AN.R / 'rt.parquet')
    for (mk, dr), d in rt.groupby(['mkey', 'direction'], dropna=False):
        sets.append((f'{mk} ({dr})', d, 'ours_uf'))
    for name, d, m in sets:
        own = (d['kind'] == 'own').to_numpy()
        te = pd.to_numeric(d['te'], errors='coerce').to_numpy()
        re_ = pd.to_numeric(d['re'], errors='coerce').to_numpy()
        has = d['has'].to_numpy(bool)
        S, G = d['S'].to_numpy(float), d['G'].to_numpy(float)
        pose = own & (te <= 2) & (re_ <= 5)
        bad = ~own | (te > 15)
        for tag, acc in (('count and lead', has & (S >= 3) & (G >= 3)), ('count only', has & (S >= 3)),
                         ('lead only', has & (G >= 3))):
            a_, f_, fo = int(acc.sum()), int((acc & bad).sum()), int((acc & pose).sum())
            rec = dict(set=name, method=m, rule=tag, queries=int(own.sum()), answers=a_, found=fo, false=f_,
                       fdr=f_ / a_ if a_ else np.nan, fdr_cp=C.cp(f_, a_) if a_ else (np.nan, np.nan))
            (res['fdr'] if tag == 'count and lead' else res['lead']).append(rec)
            if tag == 'count and lead':
                res['lead'].append(rec)
    # density bias: views per 30 m disc around each view; share of tail views by density tercile (Road Trip maps,
    # own car maps of map_null src_final)
    files = [(k, ROOT / 'data' / 'work' / 'demos' / 'boreas_rt' / 'stats' / f'{k}_final.npz') for k in
             ('rt_glen_map', 'rt_farm_map', 'rt_l0718_map', 'rt_l0806_map', 'rt_l1204_map', 'rt_short_map',
              'rt_farm_control')]
    files += [(k, MN / 'src_final' / dset / f'{k}.npz') for dset, k in
              (('kitti', 'kgl_u_00'), ('kitti', 'kgl_u_02'), ('mulran', 'ours_u_DCC01'), ('mulran', 'ours_u_Riverside01'),
               ('mulran', 'ours_u_Sejong01'), ('nclt', 'lm_test2'))]
    from scipy.spatial import cKDTree
    for k, f in files:
        if not f.exists():
            continue
        z = np.load(f)
        r = MS.view_statistics(z)
        ok = np.isfinite(r['best'])
        pos = z['pos'][ok][:, :2]
        dens = np.array([len(x) for x in cKDTree(pos).query_ball_point(pos, 30.0)])
        rec = dict(map=k, V=int(ok.sum()), dens=[float(x) for x in np.quantile(dens, [0.1, 0.5, 0.9])])
        terc = np.quantile(dens, [1 / 3, 2 / 3])
        cls = np.digitize(dens, terc)
        for st in ('best', 'lead'):
            v = r[st][ok]
            t = MS.tail_model(v)
            tail = v > t['u']
            rec[st] = [float(np.mean(tail[cls == c])) for c in range(3)]
            # level with weights 1 / density (each map place counts once) against the plain level
            w = 1.0 / dens
            o = np.argsort(v)
            c = np.cumsum(w[o]) / w.sum()
            u = float(v[o][np.searchsorted(c, 0.9)])
            a_ = v > u
            sg = max(float(np.sum(w[a_] * (v[a_] - u)) / np.sum(w[a_])), SIGMA_MIN_OLD)
            m = max(int(round(np.sum(w[a_]) ** 2 / np.sum(w[a_] ** 2))), 1)
            rec[st + '_theta'] = [float(MS.level(t)), float(MS.level(dict(u=u, sigma=sg, m=m, q=0.9)))]
            rec[st + '_rho'] = float(SS.spearmanr(dens, v).correlation)
        res['density'].append(rec)
    report_extra(res)
    save('extra', res)


def report_extra(res):
    md('### False share among answers (FDR) at the frozen two-test rule (stored rows; F not applied)\n')
    md('| Set | row | queries | answers | found | false | FDR [exact 95 %] |')
    md('|---|---|---|---|---|---|---|')
    for r in res['fdr']:
        lo, hi = r['fdr_cp']
        md(f"| {AN.SETN.get(r['set'], r['set'])} | {r['method']} | {r['queries']:,} | {r['answers']:,} | {r['found']:,} | "
           f"{r['false']} | {r['fdr'] * 1e3:.2f}e-3 [{lo * 1e3:.2f}, {hi * 1e3:.2f}] |")
    md('\n### Gain of the lead test over the count test alone (found / false at 1e-3)\n')
    md('| Set | row | count only | lead only | count and lead |')
    md('|---|---|---|---|---|')
    d = pd.DataFrame(res['lead'])
    for (s, m), g in d.groupby(['set', 'method'], sort=False):
        c = {r.rule: f'{r.found:,} / {r.false}' for r in g.itertuples()}
        md(f"| {AN.SETN.get(s, s)} | {m} | {c.get('count only')} | {c.get('lead only')} | {c.get('count and lead')} |")
    md('\n### Density of map views and the tail (views within 30 m of a view)\n')
    md('| Map | V | views per 30 m disc 10 / 50 / 90 % | share above u by density third (low / mid / high), count | '
       'lead | Spearman(density, count) | level count: plain / weighted 1/density | level lead: plain / weighted |')
    md('|---|---|---|---|---|---|---|---|')
    for r in res['density']:
        md(f"| {r['map']} | {r['V']:,} | {' / '.join(f'{x:.0f}' for x in r['dens'])} | "
           f"{' / '.join(f'{x:.3f}' for x in r['best'])} | {' / '.join(f'{x:.3f}' for x in r['lead'])} | "
           f"{r['best_rho']:.2f} | {r['best_theta'][0]:.1f} / {r['best_theta'][1]:.1f} | "
           f"{r['lead_theta'][0]:.1f} / {r['lead_theta'][1]:.1f} |")


# ---- in-sample rate of the views themselves (single tests and joint) ------------------------------------------------
def cmd_views(a):
    """Share of the map views whose own count / lead / both pass at eps under the tail fitted on all views of the map
    (in-sample; the view itself is part of the fit). Main maps; joint maps whose views equal an own map are skipped."""
    cat = catalogue()
    res, seen = [], set()
    for i in last_blocks(cat):
        stat, data, key, b, l = cat[i]
        b, l = np.asarray(b, float), np.asarray(l, float)
        sig = (stat.split('_')[0] if not stat.startswith('joint') else 'final', len(b), round(float(np.nansum(b)), 3))
        if len(b) < AN.minv(stat) or sig in seen:
            continue
        seen.add(sig)
        s = set_of(stat, data, key)
        with np.errstate(all='ignore'):
            S = -np.log10(MS.tail_p(b, MS.tail_model(b)))
            G = -np.log10(MS.tail_p(l, MS.tail_model(l)))
        rec = dict(set=s, group=group_of(stat, s), V=len(b))
        for lv in (2.0, 3.0):
            rec[f's{lv:g}'], rec[f'g{lv:g}'] = int((S >= lv).sum()), int((G >= lv).sum())
            rec[f'b{lv:g}'] = int(((S >= lv) & (G >= lv)).sum())
        rec['rho'] = float(SS.spearmanr(b, l).correlation)
        res.append(rec)
    md('### Map views that pass at 1e-3 under their own map\'s fit (in-sample), main maps without duplicates\n')
    md('| Map | V | expected V eps | count alone | lead alone | both | count / lead / both at 1e-2 (expected V / 100) | Spearman(b, l) |')
    md('|---|---|---|---|---|---|---|---|')
    for r in res:
        md(f"| {r['set']} ({r['group']}) | {r['V']:,} | {r['V'] * EPS:.1f} | {r['s3']} | {r['g3']} | {r['b3']} | "
           f"{r['s2']} / {r['g2']} / {r['b2']} ({r['V'] / 100:.0f}) | {r['rho']:.2f} |")
    for g in ('car test', 'car accumulated', 'car development', 'Road Trip'):
        d = [r for r in res if r['group'] == g]
        V = sum(r['V'] for r in d)
        k = {x: sum(r[x] for r in d) for x in ('s3', 'g3', 'b3', 's2', 'g2', 'b2')}
        md(f"| **{g}, pooled** | {V:,} | {V * EPS:.1f} | {k['s3']} ({k['s3'] / V / EPS:.2f} eps) | {k['g3']} "
           f"({k['g3'] / V / EPS:.2f} eps) | {k['b3']} ({k['b3'] / V / EPS:.2f} eps) | {k['s2']} / {k['g2']} / {k['b2']} "
           f"({V / 100:.0f}) | |")
    save('views', res)


def cmd_tables(a):
    """Condensed per-map tables of the document from shape_maps.csv (one row per map, count and lead side by side)."""
    t = pd.read_csv(OUT / 'shape_maps.csv')
    t = t[t.main & t.xi.notna() & t.answers]
    seen = set()
    md('| Map | V | m | Var/mean^2 count / lead | r_fit / r_near / r_far, count | lead | xi count [95 %] | xi lead [95 %] | '
       'GPD / fit at theta, count / lead | views >= theta count / lead (expected) |')
    md('|---|---|---|---|---|---|---|---|---|---|')
    for (grp, st_, key), d in t.groupby(['group', 'stat', 'key'], sort=False):
        if grp == 'object count (third test)':
            continue
        c, l = d[d.statistic == 'count'], d[d.statistic == 'lead']
        if not len(c) or not len(l):
            continue
        c, l = c.iloc[0], l.iloc[0]
        sig = (grp == 'car accumulated', c.V, round(c.u, 3), round(c.sigma, 3))
        if sig in seen:
            continue
        seen.add(sig)
        f = lambda x: f'{x:.2f}'
        nm = c.set
        md(f'| {nm} ({grp}) | {c.V:,} | {c.m} | {f(c.cv2)} / {f(l.cv2)} | {f(c.r_fit)} / {f(c.r_near)} / {f(c.r_far)} | '
           f'{f(l.r_fit)} / {f(l.r_near)} / {f(l.r_far)} | {f(c.xi)} [{f(c.xi_lo)}, {f(c.xi_hi)}] | '
           f'{f(l.xi)} [{f(l.xi_lo)}, {f(l.xi_hi)}] | {f(c.ratio_mle)} / {f(l.ratio_mle)} | {int(c.emp_k)} / {int(l.emp_k)} ({c.emp_exp:.1f}) |')
    md('')
    md('| Map | stat. | mean excess above the 80 / 90 / 95 / 97.5 / 99 % value | xi with start 80 / 90 / 95 % | level at 1e-3 with start 80 / 90 / 95 % |')
    md('|---|---|---|---|---|')
    seen = set()
    for r in t.itertuples():
        if r.group not in ('car test', 'Road Trip') or (r.group, r.V, round(r.u, 3), r.statistic) in seen:
            continue
        seen.add((r.group, r.V, round(r.u, 3), r.statistic))
        g = t.loc[r.Index]
        nm = r.set
        md(f'| {nm} | {r.statistic} | ' + ' / '.join(f"{g[f'mrl{q:g}']:.1f}" for q in (0.8, 0.9, 0.95, 0.975, 0.99))
           + ' | ' + ' / '.join(f"{g[f'xi{q:g}']:.2f}" for q in QS) + ' | ' + ' / '.join(f"{g[f'theta{q:g}']:.1f}" for q in QS) + ' |')
    save('tables', {})


def cmd_fviews(a):
    """Third test F on the map views with object counts (map_null/src_f3): Spearman of b and o_view, and the
    in-sample number of views that pass F >= 3.7, S and G >= 3, all three, and F >= 3 (expected V x 1e-3)."""
    groups = {}
    for f in sorted((MN / 'src_f3').glob('*/*.npz')):
        k = f.stem
        groups.setdefault((f.parts[-2], k.rsplit('_b', 1)[0] if '_b' in k else k), []).append(f)
    out = []
    for (d, base), fs in groups.items():
        rs = [MS.view_statistics(np.load(f)) for f in fs]
        b, l, o = (np.concatenate([r[x] for r in rs]) for x in ('best', 'lead', 'obj'))
        ok = np.isfinite(b) & np.isfinite(o)
        b, l, o = b[ok], l[ok], o[ok]
        with np.errstate(all='ignore'):
            S = -np.log10(MS.tail_p(b, MS.tail_model(b)))
            G = -np.log10(MS.tail_p(l, MS.tail_model(l)))
            O = -np.log10(MS.tail_p(o, MS.tail_model(o)))
        F = MS.fisher(S, O)
        out.append(dict(map=base, V=int(len(b)), rho=float(SS.spearmanr(b, o).correlation), F37=int((F >= 3.7).sum()),
                        SG=int(((S >= 3) & (G >= 3)).sum()), SGF=int(((S >= 3) & (G >= 3) & (F >= 3.7)).sum()),
                        F3=int((F >= 3).sum())))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'fviews.json').write_text(json.dumps(out, indent=1))
    md(json.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['shape', 'sens', 'rank', 'size', 'shift', 'mult', 'extra', 'views', 'tables', 'fviews', 'all'])
    a = ap.parse_args()
    for w in (('shape', 'sens', 'rank', 'size', 'shift', 'mult', 'extra', 'views', 'fviews', 'tables') if a.what == 'all' else (a.what,)):
        md(f'## {w}\n')
        globals()[f'cmd_{w}'](a)


if __name__ == '__main__':
    main()
