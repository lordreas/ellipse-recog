"""Independent recomputation of the headline numbers of docs/tail_diagnostics.md and docs/calibration.md
(docs/proof/tail_diagnostics_proof.md). Reads the stored rows and map views only; imports nothing from
scripts/tail_diag, scripts/calibration or src/ (the rule is written again here from docs/map_null.md sections 5, 13).

  tail_proof.py shape | insample | lines | hard | simes | deff | fviews | all
Output: data/work/demos/proof/tail_diag/<cmd>.json and printed tables. Processor only, at most 2 threads.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import optimize as SO  # noqa: E402
from scipy import stats as SS  # noqa: E402
from scipy.special import gammaln  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BIG = Path('/media/leonard/T9/ellipse-recog/calibration')
MN = ROOT / 'data' / 'work' / 'demos' / 'lidar_benchmarks' / 'map_null'
OUT = ROOT / 'data' / 'work' / 'demos' / 'proof' / 'tail_diag'
EPS = 1e-3
DEV_KITTI = ('03', '04', '07', '09', '10', '13', '15', '16', '18')
SETS = ('kgl', 'klc', 'mlc', 'mxs', 'nclt', 'sejong')


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{name}.json').write_text(json.dumps(obj, indent=1, default=float))


# ---- the rule, written again ----------------------------------------------------------------------------------------
def tail(v, q=0.9):
    v = np.sort(np.asarray(v, float)[np.isfinite(v)])
    u = float(np.quantile(v, q))
    ex = v[v > u] - u
    return dict(u=u, sigma=max(float(ex.mean()) if len(ex) else 1.0, 0.25), m=max(len(ex), 1), q=q, v=v, ex=ex)


def tp(x, t):
    x = np.asarray(x, float)
    V = len(t['v'])
    rank = (V - np.searchsorted(t['v'], x, 'left') + 1) / (V + 1)
    with np.errstate(all='ignore'):
        lom = (1 - t['q']) * (1 + (x - t['u']) / (t['m'] * t['sigma'])) ** (-t['m'])
    return np.where(np.isfinite(x), np.where(x > t['u'], lom, rank), 1.0)


def level(t, eps=EPS):
    r = eps / (1 - t['q'])
    return t['u'] + t['m'] * t['sigma'] * (r ** (-1 / t['m']) - 1)


def cp(k, n, a=0.05):
    lo = 0.0 if k <= 0 else float(SS.beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k >= n else float(SS.beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


# ---- maps -----------------------------------------------------------------------------------------------------------
def group(stat, data, key):
    if stat.startswith('final_accrw'):
        return 'acc'
    if stat.startswith('rt_'):
        return 'rt'
    if stat.startswith('joint'):
        return 'joint'
    if data == 'kitti' and key.startswith('ours_u_') and key.split('_')[2] in DEV_KITTI:
        return 'dev'
    if 'Riverside03' in key:
        return 'dev'
    return 'test'


def maps():
    out = []
    for f in sorted((BIG / 'views').glob('*/*/*.npz')):
        z = np.load(f)
        out.append(dict(stat=f.parts[-3], data=f.parts[-2], key=f.stem, b=z['best'].astype(float), l=z['lead'].astype(float)))
    have = {(m['data'], m['key']) for m in out if m['stat'] == 'final_20'}
    for f in sorted((MN / 'bg_final').glob('*/*_d30_t5.npz')):
        data, key = f.parts[-2], f.name[:-len('_d30_t5.npz')]
        if (data, key) in have:
            continue
        z = np.load(f)
        ok = np.isfinite(z['best'])
        out.append(dict(stat='final_20', data=data, key=key, b=z['best'][ok].astype(float), l=z['lead'][ok].astype(float)))
    for m in out:
        m['group'] = group(m['stat'], m['data'], m['key'])
        m['minv'] = int(m['stat'].rsplit('_', 1)[1])
    return out


def main_maps(ms):
    """Own maps, last block map per loop-closure drive, Road Trip, joint; duplicates (same views) removed."""
    last, keep = {}, []
    for i, m in enumerate(ms):
        if '_b' in m['key'] and m['stat'].startswith('final'):
            base = (m['stat'], m['data'], m['key'].rsplit('_b', 1)[0])
            if base not in last or m['key'] > ms[last[base]]['key']:
                last[base] = i
        else:
            keep.append(i)
    seen, out = set(), []
    for i in sorted(keep + list(last.values())):
        m = ms[i]
        sig = ('acc' if m['group'] == 'acc' else 'ss', len(m['b']), round(float(np.sum(m['b'])), 3))
        if len(m['b']) < m['minv'] or sig in seen:
            continue
        seen.add(sig)
        out.append(m)
    return out


# ---- generalised Pareto: own maximum likelihood (two parameters, Nelder-Mead), profile interval by root finding -----
def nll(xi, sg, x):
    if sg <= 0:
        return np.inf
    if abs(xi) < 1e-8:
        return len(x) * np.log(sg) + x.sum() / sg
    z = 1 + xi * x / sg
    if z.min() <= 0:
        return np.inf
    return len(x) * np.log(sg) + (1 + 1 / xi) * np.log(z).sum()


def prof(xi, x):
    lo = max(-xi * x.max() * (1 + 1e-9), 1e-4 * x.mean())
    r = SO.minimize_scalar(lambda s: nll(xi, s, x), bounds=(lo, 200 * x.mean() + 1), method='bounded', options=dict(xatol=1e-7))
    return float(r.fun), float(r.x)


def gpd(x, ci=False, xlo=-0.95, xhi=2.0):
    x = np.asarray(x, float)
    best = (np.inf, np.nan, np.nan)
    for x0 in (-0.5, -0.2, 0.0, 0.2, 0.6):
        s0 = max(x.mean() * (1 - x0), -x0 * x.max() * 1.05, 1e-3)
        r = SO.minimize(lambda p: nll(p[0], np.exp(p[1]), x) if xlo <= p[0] <= xhi else np.inf, [x0, np.log(s0)],
                        method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-9, maxiter=4000))
        if r.fun < best[0]:
            best = (float(r.fun), float(r.x[0]), float(np.exp(r.x[1])))
    f0, _ = prof(xlo, x)                      # the likelihood can peak at the lower end (end point near the maximum)
    if f0 < best[0]:
        best = (f0, xlo, prof(xlo, x)[1])
    out = dict(xi=best[1], sigma=best[2], nll=best[0])
    if ci:
        g = lambda t: prof(t, x)[0] - best[0] - 1.9207
        out['lo'] = SO.brentq(g, xlo, best[1]) if best[1] > xlo and g(xlo) > 0 else -np.inf
        out['hi'] = SO.brentq(g, best[1], xhi) if g(xhi) > 0 else np.inf
    return out


def gpd_lattice(x, h=0.125):
    """Maximum likelihood for values on a lattice of step h: P(excess = y) = S(y - h) - S(y) of the GPD (the
    discrete generalised Pareto law of Hitz et al.; an excess y stands for a latent value in (y - h, y])."""
    x = np.asarray(x, float)

    def sf(y, xi, sg):
        if abs(xi) < 1e-8:
            return np.exp(-y / sg)
        return np.maximum(1 + xi * y / sg, 0.0) ** (-1 / xi)

    def f(p):
        xi, sg = p[0], np.exp(p[1])
        if not -0.95 <= xi <= 2:
            return np.inf
        pr = sf(np.maximum(x - h, 0), xi, sg) - sf(x, xi, sg)
        return np.inf if pr.min() <= 0 else -np.log(pr).sum()
    best = (np.inf, np.nan)
    for x0 in (-0.3, 0.0, 0.3):
        r = SO.minimize(f, [x0, np.log(max(x.mean(), 1e-3) * (1 - x0) + max(0, -x0) * x.max())], method='Nelder-Mead',
                        options=dict(xatol=1e-6, fatol=1e-9, maxiter=4000))
        if r.fun < best[0]:
            best = (float(r.fun), float(r.x[0]))
    return best[1]


def extremal_index(v, u):
    """Intervals estimator (Ferro and Segers 2003) of the extremal index of the exceedances of u in view order:
    1 = independent tail points; theta < 1: tail points come in runs of mean length 1 / theta."""
    t = np.flatnonzero(v > u)
    if len(t) < 10:
        return np.nan
    T = np.diff(t).astype(float)
    if T.max() <= 2:
        th = 2 * T.sum() ** 2 / (len(T) * (T ** 2).sum())
    else:
        th = 2 * (T - 1).sum() ** 2 / (len(T) * ((T - 1) * (T - 2)).sum())
    return float(min(1.0, th))


def cmd_shape():
    ms = maps()
    mm = {(m['stat'], m['data'], m['key']) for m in main_maps(ms)}
    rows = []
    for m in ms:
        ismain = (m['stat'], m['data'], m['key']) in mm
        for st in ('b', 'l'):
            v = m[st]
            V = len(v)
            t = tail(v)
            rec = dict(stat=m['stat'], data=m['data'], key=m['key'], group=m['group'], st=st, V=V, m=len(t['ex']), u=t['u'],
                       sigma=t['sigma'], answers=V >= m['minv'], main=ismain)
            if len(t['ex']) >= 10:
                g = gpd(t['ex'], ci=ismain or os.environ.get('PROOF_ALLCI') == '1')
                th = level(t)
                y = th - t['u']
                pg = 0.1 * (np.exp(-y / g['sigma']) if abs(g['xi']) < 1e-8 else max(1 + g['xi'] * y / g['sigma'], 0.0) ** (-1 / g['xi']))
                rec.update(xi=g['xi'], xi_lo=g.get('lo'), xi_hi=g.get('hi'), theta=th, ratio=pg / EPS,
                           cv2=float(t['ex'].var(ddof=1) / t['ex'].mean() ** 2), k=int(np.sum(v >= th)))
                if ismain:
                    rec['xi_lat'] = gpd_lattice(t['ex'])
                    rec['on_lattice'] = float(np.mean(np.abs(v * 8 - np.round(v * 8)) < 1e-9))
                    rec['u_on_lattice'] = bool(abs(t['u'] * 8 - round(t['u'] * 8)) < 1e-9)
                    rec['ext'] = extremal_index(v, t['u'])
            rows.append(rec)
    d = pd.DataFrame(rows)
    save('shape', d.to_dict('records'))
    a = d[d.answers & d.xi.notna()]
    print('group st maps | xi 10/50/90 | xi>0 share | ratio>1 | ratio>2 | cv2 median')
    for (g, st), x in a.groupby(['group', 'st']):
        print(g, st, len(x), np.round(np.quantile(x.xi, [.1, .5, .9]), 2), round(float((x.xi > 0).mean()), 2),
              int((x.ratio > 1).sum()), int((x.ratio > 2).sum()), round(float(x.cv2.median()), 2))
    print('all groups pooled:', {st: round(float(a[a.st == st].xi.median()), 3) for st in ('b', 'l')})
    mn = a[a.main]
    print('\nmain maps: xi [profile 95 %], lattice fit, extremal index')
    for r in mn.itertuples():
        print(f'{r.group:5s} {r.key:28s} {r.st} V {int(r.V):6d} m {int(r.m):5d} xi {r.xi:6.2f} [{r.xi_lo:6.2f}, {r.xi_hi:6.2f}] lattice {r.xi_lat:6.2f} '
              f'ratio {r.ratio:5.2f} k {int(r.k):3d} ({r.V * EPS:.1f}) ext {r.ext:.2f} u_on_lattice {r.u_on_lattice}')
    print('largest |xi lattice - xi|:', float(np.nanmax(np.abs(mn.xi_lat - mn.xi)[mn.xi > -0.9])))
    print('extremal index 10/50/90 % over main maps, count:', np.round(np.nanquantile(mn[mn.st == 'b'].ext, [.1, .5, .9]), 2),
          'lead:', np.round(np.nanquantile(mn[mn.st == 'l'].ext, [.1, .5, .9]), 2))
    if os.environ.get('PROOF_ALLCI') == '1':
        for (g, st), x in a.groupby(['group', 'st']):
            print(f'all maps {g} {st}: {len(x)} maps, xi interval above 0: {int((x.xi_lo > 0).sum())}, below 0: {int((x.xi_hi < 0).sum())}')
    print('main maps: profile interval above 0:', {st: int((mn[mn.st == st].xi_lo > 0).sum()) for st in ('b', 'l')},
          'of', {st: int((mn.st == st).sum()) for st in ('b', 'l')})


# ---- in-sample rate of the views, and the same with the view left out of its own fit --------------------------------
def cmd_insample():
    ms = main_maps(maps())
    rows = []
    for m in ms:
        b, l = m['b'], m['l']
        tb, tl = tail(b), tail(l)
        thb, thl = level(tb), level(tl)
        sb, sl = b >= thb, l >= thl
        rec = dict(group=m['group'], key=m['key'], V=len(b), s=int(sb.sum()), g=int(sl.sum()), both=int((sb & sl).sum()))
        # leave one view out of both fits (only views near a level can change)
        cand = np.flatnonzero((b >= 0.75 * thb) | (l >= 0.75 * thl))
        s1 = g1 = b1 = 0
        for i in cand:
            keep = np.ones(len(b), bool)
            keep[i] = False
            p, q = b[i] >= level(tail(b[keep])), l[i] >= level(tail(l[keep]))
            s1 += p
            g1 += q
            b1 += p and q
        rec.update(s_loo=int(s1), g_loo=int(g1), both_loo=int(b1))
        rows.append(rec)
    d = pd.DataFrame(rows)
    save('insample', d.to_dict('records'))
    print(d.to_string())
    for g, x in d.groupby('group'):
        V = x.V.sum()
        print(f'{g}: maps {len(x)} V {V} count {x.s.sum()} ({x.s.sum() / V / EPS:.2f}) lead {x.g.sum()} ({x.g.sum() / V / EPS:.2f}) '
              f'both {x.both.sum()} ({x.both.sum() / V / EPS:.2f}) | leave-one-out: count {x.s_loo.sum()} ({x.s_loo.sum() / V / EPS:.2f}) '
              f'lead {x.g_loo.sum()} ({x.g_loo.sum() / V / EPS:.2f}) both {x.both_loo.sum()} ({x.both_loo.sum() / V / EPS:.2f})')
        k = x.both.sum()
        print('   both, exact 95 % per eps:', np.round(np.array(cp(k, V)) / EPS, 2), ' without NCLT:',
              x[x.key != 'lm_test2'].both.sum(), 'of', x[x.key != 'lm_test2'].V.sum())


# ---- out-of-map lines ------------------------------------------------------------------------------------------------
def lines(method='ours_uf'):
    out = {}
    for s in SETS:
        d = pd.read_parquet(BIG / 'rows' / f'car_{s}_{method}.parquet')
        d['grp'] = d['set'] + '/' + d['seq']
        out[f'control {s}'] = d[d.kind == 'control']
        o = d[(d.kind == 'own') & (d.dmin > (50.0 if method == 'ours_uf' else 120.0))]
        if len(o):
            out[f'outside {s}'] = o
    if method == 'ours_uf':
        d = pd.read_parquet(BIG / 'rows' / 'rt.parquet')
        d['grp'] = 'rt'
        out['rt city'] = d[(d.mkey == 'rt_glen_map') & (d.dmin > 200)]
        out['rt farm on freeway'] = d[(d.kind == 'control') & (d.dmin > 200)]
        j = pd.read_parquet(BIG / 'rows' / 'joint.parquet')
        j['grp'] = j['qset']
        out['joint dev'] = j[j.dev]
        out['joint test'] = j[~j.dev]
    return {k: v.reset_index(drop=True) for k, v in out.items()}


def false_mask(d):
    """Rows that can be a false answer: an answer exists and it is not an own-query answer within 15 m of the truth."""
    te = pd.to_numeric(d['te'], errors='coerce').to_numpy(float)
    return d['has'].to_numpy(bool) & ~((d['kind'] != 'control').to_numpy() & (te <= 15.0))


_VW = {}


def views(stat, data, key):
    k = (stat, data, key)
    if k not in _VW:
        z = np.load(BIG / 'views' / stat / data / f'{key}.npz')
        _VW[k] = (z['best'].astype(float), z['lead'].astype(float))
    return _VW[k]


def rescore(d, q=0.9, form='tail'):
    S, G = np.zeros(len(d)), np.zeros(len(d))
    for (stat, data, key), ii in d.groupby(['stat', 'data', 'mkey']).indices.items():
        b, l = views(stat, data, key)
        if len(b) < int(stat.rsplit('_', 1)[1]):
            continue
        s = np.nan_to_num(d['s'].to_numpy(float)[ii], nan=-np.inf)
        g = np.nan_to_num(d['g'].to_numpy(float)[ii], nan=-np.inf)
        if form == 'tail':
            ps, pg = tp(s, tail(b, q)), tp(g, tail(l, q))
        else:                                            # rank form: (1 + views at or above x) / (V + 1)
            vb, vl = np.sort(b[np.isfinite(b)]), np.sort(l[np.isfinite(l)])
            ps = np.where(np.isfinite(s), (len(vb) - np.searchsorted(vb, s, 'left') + 1) / (len(vb) + 1), 1.0)
            pg = np.where(np.isfinite(g), (len(vl) - np.searchsorted(vl, g, 'left') + 1) / (len(vl) + 1), 1.0)
        with np.errstate(all='ignore'):
            S[ii], G[ii] = -np.log10(ps), -np.log10(pg)
    return S, G


def places(xy, r=50.0):
    """Sizes of the single-linkage groups (links shorter than r) of the points."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    if len(xy) == 0:
        return []
    from scipy.cluster.hierarchy import fcluster, linkage
    if len(xy) == 1:
        return [1]
    lab = fcluster(linkage(xy, 'single'), r, 'distance')
    return sorted(np.bincount(lab)[1:].tolist(), reverse=True)


def place_sizes(d, acc):
    out = []
    for _, ii in d.groupby('grp').indices.items():
        a = acc[ii]
        out += places(d[['x', 'y']].to_numpy(float)[ii][a])
    return sorted(out, reverse=True)


def cluster_ci(k_sizes, n, a=0.05):
    """Interval of a rate when the events come in places: design effect = sum(size^2) / sum(size) (variance of a
    compound Poisson count over the Poisson variance); exact interval on k / deff events in n / deff trials."""
    k = int(np.sum(k_sizes))
    if k == 0:
        return 1.0, (0.0, float(1 - (a / 2) ** (1 / n)))
    de = float(np.sum(np.square(k_sizes)) / k)
    ke, ne = k / de, n / de
    lo = float(SS.beta.ppf(a / 2, ke, ne - ke + 1))
    hi = float(SS.beta.ppf(1 - a / 2, ke + 1, ne - ke))
    return de, (lo, hi)


LEV = {0.1: 1.0, 0.03: -np.log10(0.03), 0.01: 2.0, 0.003: -np.log10(0.003), 0.001: 3.0, 0.0003: -np.log10(0.0003), 0.0001: 4.0}


def cmd_lines():
    res = dict(lines=[], sens=[], dup=[])
    for method in ('ours_uf', 'ours_ufa'):
        L = lines(method)
        tot = {}
        for name, d in L.items():
            fm = false_mask(d)
            S0, G0 = d['S'].to_numpy(float), d['G'].to_numpy(float)
            n = len(d)
            # the stored S, G against the rule written again (tail start 90 %)
            Sq = {q: rescore(d, q) for q in (0.8, 0.9, 0.95)}
            dev = float(np.nanmax(np.abs(np.r_[np.minimum(Sq[0.9][0], 30) - np.minimum(S0, 30), np.minimum(Sq[0.9][1], 30) - np.minimum(G0, 30)]))) if n else 0.0
            Sr, Gr = rescore(d, form='rank')
            rec = dict(method=method, line=name, n=n, drives=int(d['block'].nunique()), repro=dev,
                       dup_rows=int(d.duplicated(['set', 'seq', 'frame', 'mkey'] + (['step'] if 'step' in d else [])).sum()),
                       scans=int(d[['seq', 'frame']].drop_duplicates().shape[0]),
                       right_at_1e3=int((d['has'].to_numpy(bool) & ~fm & (np.minimum(S0, G0) >= 3)).sum()))
            for e, lv in LEV.items():
                acc = fm & (np.minimum(S0, G0) >= lv - 1e-12)
                sz = place_sizes(d, acc)
                de, ci = cluster_ci(sz, n)
                blk = pd.DataFrame(dict(b=d['block'], a=acc)).groupby('b')['a'].agg(['sum', 'count'])
                kb, nb = blk['sum'].to_numpy(float), blk['count'].to_numpy(float)
                Gn = len(kb)
                p = kb.sum() / nb.sum()
                # linearised variance of the ratio over drives, against the binomial variance
                de_lin = float(Gn / (Gn - 1) * np.sum((kb - p * nb) ** 2) / n ** 2 / (p * (1 - p) / n)) if Gn > 1 and kb.sum() > 0 else np.nan
                rec[f'{e:g}'] = dict(k=int(acc.sum()), places=len(sz), sizes=sz[:12], cp=cp(int(acc.sum()), n), deff_places=de,
                                     ci_places=ci, deff_drives=de_lin, drives_with=int((kb > 0).sum()),
                                     s=int((fm & (S0 >= lv)).sum()), g=int((fm & (G0 >= lv)).sum()),
                                     rank=int((fm & (np.minimum(Sr, Gr) >= lv - 1e-12)).sum()))
            for q in (0.8, 0.9, 0.95):
                for lv in (2.0, 3.0, 4.0):
                    k = int((fm & (np.minimum(*Sq[q]) >= lv - 1e-12)).sum())
                    rec[f'q{q:g}@{lv:g}'] = k
                    tot[(q, lv)] = tot.get((q, lv), 0) + k
            res['lines'].append(rec)
        n = sum(r['n'] for r in res['lines'] if r['method'] == method)
        res['sens'].append(dict(method=method, n=n, **{f'q{q:g}@{lv:g}': v for (q, lv), v in tot.items()}))
        print(f'\n== {method}: {n} out-of-map rows; false answers with tail start 80 / 90 / 95 %: 1e-2 '
              f"{tot[(0.8, 2.0)]} / {tot[(0.9, 2.0)]} / {tot[(0.95, 2.0)]}; 1e-3 {tot[(0.8, 3.0)]} / {tot[(0.9, 3.0)]} / {tot[(0.95, 3.0)]}; "
              f"1e-4 {tot[(0.8, 4.0)]} / {tot[(0.9, 4.0)]} / {tot[(0.95, 4.0)]}")
        for r in res['lines']:
            if r['method'] != method:
                continue
            print(f"{r['line']:22s} n {r['n']:6d} scans {r['scans']:6d} drives {r['drives']:2d} dup {r['dup_rows']} repro {r['repro']:.1e} | k: "
                  + ' '.join(f"{r[f'{e:g}']['k']}({r[f'{e:g}']['places']})" for e in LEV)
                  + ' | rank: ' + ' '.join(str(r[f'{e:g}']['rank']) for e in LEV)
                  + f" | 1e-3 s/g/both {r['0.001']['s']}/{r['0.001']['g']}/{r['0.001']['k']} sizes {r['0.001']['sizes']}"
                  + f" | 1e-2 s/g/both {r['0.01']['s']}/{r['0.01']['g']}/{r['0.01']['k']}")
    save('lines', res)
    # pooled lines of the headline table of calibration.md, with the interval by places
    L = lines('ours_uf')
    pools = {'all car control': [k for k in L if k.startswith('control')], 'all car outside': [k for k in L if k.startswith('outside')],
             'rt city': ['rt city'], 'rt farm on freeway': ['rt farm on freeway'], 'joint test': ['joint test'], 'joint dev': ['joint dev'],
             'all': list(L), 'all without the city route': [k for k in L if k != 'rt city']}
    print('\npooled: rate per 1,000 [exact] -> [by places] (design effect by places; by drives)')
    pooled = []
    for pn, ks in pools.items():
        d = pd.concat([L[k] for k in ks], ignore_index=True)
        fm = false_mask(d)
        mn = np.minimum(d['S'].to_numpy(float), d['G'].to_numpy(float))
        n = len(d)
        line = f'{pn:28s} n {n:6d}'
        for e in (0.1, 0.03, 0.01, 0.003, 0.001):
            acc = fm & (mn >= LEV[e] - 1e-12)
            sz = place_sizes(d, acc)
            de, ci = cluster_ci(sz, n)
            c = cp(int(acc.sum()), n)
            blk = pd.DataFrame(dict(b=d['block'], a=acc)).groupby('b')['a'].agg(['sum', 'count'])
            kb, nb = blk['sum'].to_numpy(float), blk['count'].to_numpy(float)
            p = kb.sum() / nb.sum()
            dl = float(len(kb) / (len(kb) - 1) * np.sum((kb - p * nb) ** 2) / n ** 2 / (p * (1 - p) / n)) if kb.sum() else np.nan
            pooled.append(dict(pool=pn, eps=e, n=n, k=int(acc.sum()), places=len(sz), cp=c, deff=de, ci=ci, deff_drives=dl))
            line += f' | {e:g}: {int(acc.sum())} ({len(sz)} pl) {1e3 * acc.sum() / n:.2f} [{1e3 * c[0]:.2f}, {1e3 * c[1]:.2f}] -> [{1e3 * ci[0]:.2f}, {1e3 * ci[1]:.2f}] (deff {de:.1f}; {dl:.1f})'
        print(line)
    save('pooled', pooled)
    # multiplicity totals
    T = dict(n=0, s=0, g=0, b=0)
    for r in res['lines']:
        if r['method'] == 'ours_uf':
            T['n'] += r['n']
            T['s'] += r['0.001']['s']
            T['g'] += r['0.001']['g']
            T['b'] += r['0.001']['k']
    print('\nmultiplicity, single scan:', T, 'expected', T['n'] * EPS, 'P(lead | count)', T['b'] / T['s'],
          'exact 95 % of 10/27:', np.round(cp(T['b'], T['s']), 2))
    scans = sum(r['scans'] for r in res['lines'] if r['method'] == 'ours_uf')
    print('distinct (drive, scan) pairs summed over lines:', scans)


# ---- hard out-of-map queries -------------------------------------------------------------------------------------------
def cmd_hard():
    res = []
    for f in sorted((BIG / 'hard').glob('scores_*.npz')):
        name = f.stem[len('scores_'):]
        rows = [json.loads(x) for x in (BIG / 'hard' / 'rows' / f'{name}.jsonl').read_text().splitlines()]
        rows = [r for r in rows if r['h'] is not None]
        o = np.load(f)
        n = len(rows)
        pos = np.array([np.asarray(r['T']).reshape(4, 4)[:3, 3] for r in rows])
        mkey = np.array([r['mkey'] for r in rows])
        uid = [r.get('uid', (r['seq'], r['frame'])) for r in rows]
        # the rule written again on the 50 hypotheses: drop those within 30 m of the truth, first 5 of the rest
        b, l = np.full(n, np.nan), np.full(n, np.nan)
        for i, r in enumerate(rows):
            sc, t = np.asarray(r['h']['score'], float), np.asarray(r['h']['t'], float).reshape(-1, 3)
            ok = np.isfinite(sc) & (np.hypot(t[:, 0] - pos[i, 0], t[:, 1] - pos[i, 1]) > 30.0)
            s, tt = sc[ok][:5], t[ok][:5]
            if len(s):
                j = int(np.argmax(s))
                oth = np.hypot(tt[:, 0] - tt[j, 0], tt[:, 1] - tt[j, 1]) > 5.0
                b[i], l[i] = s[j], s[j] - (s[oth].max() if oth.any() else 0.0)
        S, G = np.zeros(n), np.zeros(n)
        stat, data = rows[0]['stat'], rows[0]['data']
        for mk in np.unique(mkey):
            ii = np.flatnonzero(mkey == mk)
            vb, vl = views(stat, data, mk)
            with np.errstate(all='ignore'):
                S[ii] = -np.log10(tp(np.nan_to_num(b[ii], nan=-np.inf), tail(vb)))
                G[ii] = -np.log10(tp(np.nan_to_num(l[ii], nan=-np.inf), tail(vl)))
        has = np.isfinite(b)
        rec = dict(set=name, n=n, distinct=len(set(map(str, uid))),
                   diff_b=float(np.nanmax(np.abs(b - o['b']))), diff_S=float(np.nanmax(np.abs(np.minimum(S, 30) - np.minimum(o['SA'], 30)))))
        for e in (0.01, 0.001, 0.0001):
            acc = has & (np.minimum(S, G) >= LEV[e] - 1e-12)
            rec[f'{e:g}'] = dict(k=int(acc.sum()), s=int((has & (S >= LEV[e])).sum()), g=int((has & (G >= LEV[e])).sum()),
                                 sizes=places(pos[acc, :2]))
        rec['maps'] = {mk: dict(n=int((mkey == mk).sum()), k=int((has & (mkey == mk) & (np.minimum(S, G) >= 3)).sum())) for mk in np.unique(mkey)}
        res.append(rec)
        print(f"{name:10s} n {n} distinct {rec['distinct']} diff b {rec['diff_b']:.1e} S {rec['diff_S']:.1e} | 1e-2 {rec['0.01']['k']} | 1e-3 count "
              f"{rec['0.001']['s']} lead {rec['0.001']['g']} both {rec['0.001']['k']} sizes {rec['0.001']['sizes']} | 1e-4 {rec['0.0001']['k']}")
        for mk, v in rec['maps'].items():
            if v['k']:
                c = cp(v['k'], v['n'])
                print(f"     {mk}: {v['k']} of {v['n']}: {v['k'] / v['n'] / EPS:.2f} eps [{c[0] / EPS:.2f}, {c[1] / EPS:.2f}]")
    save('hard', res)
    for nm, sel in (('all', lambda s: True), ('car', lambda s: not s.startswith('rt_')), ('rt', lambda s: s.startswith('rt_'))):
        x = [r for r in res if sel(r['set'])]
        n = sum(r['n'] for r in x)
        k = sum(r['0.001']['k'] for r in x)
        sz = sum((r['0.001']['sizes'] for r in x), [])
        de, ci = cluster_ci(sz, n)
        c = cp(k, n)
        print(f"{nm}: n {n} 1e-3: count {sum(r['0.001']['s'] for r in x)} lead {sum(r['0.001']['g'] for r in x)} both {k} "
              f"({k / n / EPS:.2f} eps) exact [{c[0] / EPS:.2f}, {c[1] / EPS:.2f}] by places {len(sz)} [{ci[0] / EPS:.2f}, {ci[1] / EPS:.2f}] deff {de:.2f}")


# ---- Bates et al. 2023, Proposition 3 with the generalised Simes sequence (Eq. 12) ---------------------------------
def simes(n, j, delta=0.1, k=None):
    """b_(j+1): the bound on P(Z >= z) when j of n calibration values are at or above z."""
    k = max(n // 2, 1) if k is None else k
    i = n - j                                   # b_(n+1-i)
    if i < k:
        return 1.0
    lp = (gammaln(i + 1) - gammaln(i - k + 1)) - (gammaln(n + 1) - gammaln(n - k + 1))
    return float(1 - delta ** (1 / k) * np.exp(lp / k))


def cmd_simes():
    for delta in (0.1, 0.05):
        n = 2
        while simes(n, 0, delta) > EPS:
            n += 1
        n1 = 2
        while 1 - delta ** (1 / n1) > EPS:
            n1 += 1
        print(f'delta {delta}: smallest n with b_1 <= 1e-3, k = n/2: {n}; with k = n (only the largest value is used): {n1}; '
              f'2 ln(1/delta) / 1e-3 = {2 * np.log(1 / delta) / EPS:.1f}')
    # Monte Carlo check of the sequence: coverage of F(Z_(i)) <= b_i for all i, uniform samples
    rng = np.random.default_rng(0)
    n = 400
    b = np.array([simes(n, j) for j in range(n)])
    U = np.sort(rng.random((20000, n)), axis=1)          # lower tail: F(Z_(i)) = U_(i)
    print('Monte Carlo, n 400, delta 0.1: share of samples with F(Z_(i)) <= b_i for all i:', float(np.mean(np.all(U <= b, axis=1))))
    ms = main_maps(maps())
    res = []
    for m in ms:
        V = len(m['b'])
        rec = dict(group=m['group'], key=m['key'], V=V)
        for st in ('b', 'l'):
            t = tail(m[st])
            j = int(np.sum(m[st] >= level(t)))
            rec[st + '_k'] = j
            rec[st + '_half'] = simes(V, j) / EPS
            rec[st + '_full'] = (1 - 0.1 ** (1 / V)) / EPS if j == 0 else np.nan
        res.append(rec)
    d = pd.DataFrame(res)
    save('simes', d.to_dict('records'))
    ss = d[d.group != 'acc']
    print('single scan, Road Trip, development, joint main maps:', len(ss))
    print(' count level certified (k = n/2):', ss[ss.b_half <= 1].key.tolist(), '; lead:', ss[ss.l_half <= 1].key.tolist())
    print(' lowest lead bound per 1e-3:', round(float(ss.l_half.min()), 2), ss.loc[ss.l_half.idxmin(), 'key'])
    print(' with k = n and no view at or above the level: count', ss[ss.b_full <= 1].key.tolist(), '; lead', ss[ss.l_full <= 1].key.tolist())
    ac = d[d.group == 'acc']
    print('accumulated main maps: count certified', ac[ac.b_half <= 1].key.tolist(), 'lead', ac[ac.l_half <= 1].key.tolist(),
          'lowest lead', round(float(ac.l_half.min()), 2))
    print(ss[['key', 'V', 'b_k', 'l_k', 'b_half', 'l_half']].sort_values('V', ascending=False).head(12).to_string())


# ---- design effect as in the document, and its spread -----------------------------------------------------------------
def cmd_deff():
    L = lines('ours_uf')
    rng = np.random.default_rng(0)
    for name, d in L.items():
        fm = false_mask(d)
        s2 = fm & (d['S'].to_numpy(float) >= 2)
        n = len(d)
        blk = pd.DataFrame(dict(b=d['block'], a=s2)).groupby('b')['a'].agg(['sum', 'count'])
        k, nn = blk['sum'].to_numpy(float), blk['count'].to_numpy(float)
        if k.sum() < 3 or len(k) < 3:
            print(f'{name:22s} k {int(k.sum())} drives {len(k)}: not computed')
            continue
        p = k.sum() / nn.sum()
        reps = []
        for _ in range(20):                               # 20 bootstraps of 4,000 draws: Monte Carlo error of the estimate
            idx = rng.integers(0, len(k), (4000, len(k)))
            reps.append(np.var(k[idx].sum(1) / nn[idx].sum(1)) / (p * (1 - p) / n))
        # jackknife spread of the estimate over drives: how much one drive moves it
        jk = []
        for g in range(len(k)):
            kk, n2 = np.delete(k, g), np.delete(nn, g)
            pp = kk.sum() / n2.sum()
            if kk.sum() == 0 or len(kk) < 2:
                continue
            jk.append(len(kk) / (len(kk) - 1) * np.sum((kk - pp * n2) ** 2) / n2.sum() ** 2 / (pp * (1 - pp) / n2.sum()))
        sz = place_sizes(d, s2)
        print(f'{name:22s} k {int(k.sum()):3d} in {int((k > 0).sum())} of {len(k)} drives; per drive {k.astype(int).tolist()}; bootstrap deff {np.mean(reps):.1f}; '
              f'leave one drive out {min(jk):.1f} to {max(jk):.1f}; by places {np.sum(np.square(sz)) / np.sum(sz):.1f} ({len(sz)} places)')


# ---- third test F on the map views -------------------------------------------------------------------------------------
def view_stats(z):
    sc, t, p, ob = z['score'].astype(float), z['t'].astype(float), z['pos'].astype(float), z['obj'].astype(float)
    n = len(sc)
    b, l, o = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n):
        ok = np.isfinite(sc[i]) & (np.hypot(t[i, :, 0] - p[i, 0], t[i, :, 1] - p[i, 1]) > 30.0)
        s, tt, oo = sc[i][ok][:5], t[i][ok][:5], ob[i][ok][:5]
        if not len(s):
            continue
        j = int(np.argmax(s))
        oth = np.hypot(tt[:, 0] - tt[j, 0], tt[:, 1] - tt[j, 1]) > 5.0
        b[i], l[i], o[i] = s[j], s[j] - (s[oth].max() if oth.any() else 0.0), oo[j]
    return b, l, o


def fisher2(S, O):
    x = (S + O) * np.log(10)
    return -np.log10(np.exp(-x) * (1 + x))


def cmd_fviews():
    cut = pd.Timestamp('2026-12-25 01:50').timestamp()      # the files that existed when the document was written
    groups = {}
    for f in sorted((MN / 'src_f3').glob('*/*.npz')):
        if f.stat().st_mtime > cut:
            continue
        k = f.stem
        groups.setdefault(k.rsplit('_b', 1)[0] if '_b' in k else k, []).append(f)
    rng = np.random.default_rng(0)
    tot = dict(V=0, F3=0, perm=0.0, F37=0, SG=0, SGF=0)
    res = []
    for base, fs in groups.items():
        parts = [view_stats(np.load(f)) for f in fs]
        b, l, o = (np.concatenate([p[i] for p in parts]) for i in range(3))
        ok = np.isfinite(b) & np.isfinite(o)
        b, l, o = b[ok], l[ok], o[ok]
        with np.errstate(all='ignore'):
            S, G, O = (-np.log10(tp(x, tail(x))) for x in (b, l, o))
        F = fisher2(S, O)
        perm = float(np.mean([np.sum(fisher2(S, rng.permutation(O)) >= 3) for _ in range(400)]))
        rec = dict(map=base, files=len(fs), V=len(b), rho=float(SS.spearmanr(b, o).correlation), F3=int((F >= 3).sum()), F3_perm=perm,
                   F37=int((F >= 3.7).sum()), SG=int(((S >= 3) & (G >= 3)).sum()), SGF=int(((S >= 3) & (G >= 3) & (F >= 3.7)).sum()),
                   S3=int((S >= 3).sum()), O3=int((O >= 3).sum()),
                   rho_tail=float(SS.spearmanr(b[(S >= 1) | (O >= 1)], o[(S >= 1) | (O >= 1)]).correlation))
        res.append(rec)
        for k in ('V', 'F3', 'F37', 'SG', 'SGF'):
            tot[k] += rec[k]
        tot['perm'] += perm
        print(f"{base:20s} files {len(fs):3d} V {rec['V']:5d} rho {rec['rho']:5.2f} (tail {rec['rho_tail']:5.2f}) F>=3 {rec['F3']:3d} expected {rec['V'] * EPS:.1f}, "
              f"with O permuted {perm:.1f} | S>=3 {rec['S3']} O>=3 {rec['O3']} | F>=3.7 {rec['F37']} SG {rec['SG']} SGF {rec['SGF']}")
    print('all:', tot, 'expected', tot['V'] * EPS)
    save('fviews', res)


# ---- intervals of xi that respect the runs of tail views: moving-block bootstrap of the views in keyframe order ---------
def cmd_boot(draws=300, block=100):
    ms = {(m['group'], m['key']): m for m in main_maps(maps())}
    sel = [('test', 'lm_test2', 'b'), ('test', 'lm_test2', 'l'), ('rt', 'rt_l0806_map', 'b'), ('test', 'ours_u_KAIST03_b085', 'b'),
           ('test', 'ours_u_KAIST03_b085', 'l'), ('test', 'ours_u_KAIST01_b081', 'l'), ('test', 'ours_u_KAIST02_b088', 'l'),
           ('test', 'ours_u_Sejong01', 'l'), ('rt', 'rt_farm_control', 'l'), ('rt', 'rt_glen_map', 'b'), ('rt', 'rt_glen_map', 'l'),
           ('test', 'kgl_u_00', 'b'), ('test', 'ours_u_Sejong01', 'b'), ('rt', 'rt_l0718_map', 'b')]
    if os.environ.get('PROOF_BOOT_ALL') == '1':
        sel = [(g, k, st) for (g, k) in ms for st in ('b', 'l')]
    rng = np.random.default_rng(0)
    res = []
    for g, key, st in sel:
        v = ms[(g, key)][st]
        V = len(v)
        t = tail(v)
        if len(t['ex']) < 20 or V < 2 * block:
            continue
        xi0 = gpd(t['ex'], ci=True)
        nb = int(np.ceil(V / block))
        xs, ths = [], []
        for _ in range(draws):
            st0 = rng.integers(0, V - block + 1, nb)
            idx = (st0[:, None] + np.arange(block)[None, :]).ravel()[:V]
            tb = tail(v[idx])
            if len(tb['ex']) >= 10:
                xs.append(gpd(tb['ex'])['xi'])
                ths.append(level(tb))
        lo, hi = np.quantile(xs, [0.025, 0.975])
        rec = dict(group=g, key=key, st=st, V=V, xi=xi0['xi'], lo=xi0['lo'], hi=xi0['hi'], boot_lo=float(lo), boot_hi=float(hi),
                   theta=float(level(t)), theta_lo=float(np.quantile(ths, 0.025)), theta_hi=float(np.quantile(ths, 0.975)))
        res.append(rec)
        print(f"{key:24s} {st} xi {rec['xi']:.2f} profile [{rec['lo']:.2f}, {rec['hi']:.2f}] block bootstrap [{lo:.2f}, {hi:.2f}] "
              f"(width ratio {(hi - lo) / (rec['hi'] - rec['lo']):.1f}); level {rec['theta']:.1f} [{rec['theta_lo']:.1f}, {rec['theta_hi']:.1f}]", flush=True)
    save('boot_all' if os.environ.get('PROOF_BOOT_ALL') == '1' else 'boot', res)
    d = pd.DataFrame(res)
    d['grp'] = np.where(d.group == 'acc', 'accumulated', 'single scan')
    for (gg, st), x in d.groupby(['grp', 'st']):
        print(f'{gg} {st}: {len(x)} main maps; profile interval above 0: {int((x.lo > 0).sum())}, below 0: {int((x.hi < 0).sum())}; '
              f'block bootstrap above 0: {int((x.boot_lo > 0).sum())} {x[x.boot_lo > 0].key.tolist()}, below 0: {int((x.boot_hi < 0).sum())}; '
              f'width ratio 10 / 50 / 90 %: ' + ' / '.join(f'{q:.1f}' for q in np.quantile(((x.boot_hi - x.boot_lo) / (x.hi - x.lo)).replace([np.inf, -np.inf], np.nan).dropna(), [0.1, 0.5, 0.9]))
              + '; level, half width of the 95 % range over the level, median: ' + f'{np.median((x.theta_hi - x.theta_lo) / 2 / x.theta):.2f}')


# ---- further tables: FDR, gain of the lead, bounds per map, right answers in the out-of-map lines, calibration e3b / e5 / e6
def cmd_extra():
    rt = pd.read_parquet(BIG / 'rows' / 'rt.parquet')
    sets = [(f'{s} {m}', pd.read_parquet(BIG / 'rows' / f'car_{s}_{m}.parquet')) for m in ('ours_uf', 'ours_ufa') for s in SETS]
    sets += [(f'{mk} ({dr})', d) for (mk, dr), d in rt.groupby(['mkey', 'direction'], dropna=False) if mk != 'rt_farm_control']
    print('FDR and gain of the lead at 1e-3: set | queries | answers found false | count only found/false | lead only found/false')
    for name, d in sets:
        own = (d['kind'] == 'own').to_numpy()
        te, re_ = (pd.to_numeric(d[c], errors='coerce').to_numpy(float) for c in ('te', 're'))
        has, S, G = d['has'].to_numpy(bool), d['S'].to_numpy(float), d['G'].to_numpy(float)
        pose, bad = own & (te <= 2) & (re_ <= 5), ~own | (te > 15)
        a = has & (S >= 3) & (G >= 3)
        c, l = has & (S >= 3), has & (G >= 3)
        ci = cp(int((a & bad).sum()), int(a.sum())) if a.sum() else (np.nan, np.nan)
        print(f'{name:28s} {int(own.sum()):6d} | {int(a.sum()):6d} {int((a & pose).sum()):6d} {int((a & bad).sum()):3d} FDR {1e3 * (a & bad).sum() / max(a.sum(), 1):.2f}e-3 '
              f'[{1e3 * ci[0]:.2f}, {1e3 * ci[1]:.2f}] | {int((c & pose).sum())} / {int((c & bad).sum())} | {int((l & pose).sum())} / {int((l & bad).sum())}')
    # rank form on all queries of the six car sets (calibration.md experiment 3, second table)
    print('\nrank form, found / false on all queries, tail | rank at 1e-2, 3e-3, 1e-3')
    for s in SETS:
        d = pd.read_parquet(BIG / 'rows' / f'car_{s}_ours_uf.parquet').reset_index(drop=True)
        own = (d['kind'] == 'own').to_numpy()
        te, re_ = (pd.to_numeric(d[c], errors='coerce').to_numpy(float) for c in ('te', 're'))
        pose, bad, has = own & (te <= 2) & (re_ <= 5), ~own | (te > 15), d['has'].to_numpy(bool)
        tl = np.minimum(d['S'].to_numpy(float), d['G'].to_numpy(float))
        rk = np.minimum(*rescore(d, form='rank'))
        print(s, ' ; '.join(f"{int((has & (tl >= LEV[e] - 1e-12) & pose).sum())} / {int((has & (tl >= LEV[e] - 1e-12) & bad).sum())} | "
                            f"{int((has & (rk >= LEV[e] - 1e-12) & pose).sum())} / {int((has & (rk >= LEV[e] - 1e-12) & bad).sum())}" for e in (0.01, 0.003, 0.001)))
    # bounds per map and right answers inside the out-of-map lines
    L = lines('ours_uf')
    nmap = above = 0
    print('\nout-of-map lines: rows with an answer within 15 m of the truth (not false, kept in n)')
    for name, d in L.items():
        fm = false_mask(d)
        mn = np.minimum(d['S'].to_numpy(float), d['G'].to_numpy(float))
        for mk, ii in d.groupby('mkey').indices.items():
            k = int((fm[ii] & (mn[ii] >= 3)).sum())
            nmap += 1
            above += cp(k, len(ii))[0] > EPS
        r = d['has'].to_numpy(bool) & ~fm
        if r.sum():
            print(f'{name:22s} n {len(d):6d} rows with a right answer {int(r.sum()):4d} ({100 * r.sum() / len(d):.1f} %); of them min(S, G) >= 1: {int((r & (mn >= 1)).sum())}, >= 2: {int((r & (mn >= 2)).sum())}, >= 3: {int((r & (mn >= 3)).sum())}; dmin of them 10/50/90 %: '
                  + ' / '.join(f'{x:.0f}' for x in np.quantile(d['dmin'].to_numpy(float)[r], [0.1, 0.5, 0.9])))
    hs = 0
    for f in sorted((BIG / 'hard').glob('scores_*.npz')):
        o = np.load(f)
        rows = [json.loads(x) for x in (BIG / 'hard' / 'rows' / f"{f.stem[7:]}.jsonl").read_text().splitlines()]
        mkey = np.array([r['mkey'] for r in rows if r['h'] is not None])
        acc = np.isfinite(o['b']) & (np.minimum(o['SA'], o['GA']) >= 3)
        for mk in np.unique(mkey):
            nmap += 1
            hs += 1
            above += cp(int(acc[mkey == mk].sum()), int((mkey == mk).sum()))[0] > EPS
    print(f'maps (line, map) with the exact lower bound above eps at 1e-3: {above} of {nmap} ({hs} of them hard-query maps)')
    # calibration.md experiment 6 on the city route and experiment 5 (KS test of the excesses)
    d = L['rt city']
    b, l = views('rt_final_20', 'boreas', 'rt_glen_map')
    for nm, x, v in (('count', d['s'], b), ('lead', d['g'], l)):
        x = x.to_numpy(float)
        ok = d['has'].to_numpy(bool) & np.isfinite(x)
        vs = np.sort(v)
        p = (len(vs) - np.searchsorted(vs, x[ok], 'left') + 1) / (len(vs) + 1)
        print(f'city route, {nm}: share of queries with rank share <= 0.5 / 0.1 / 0.01: ' + ' / '.join(f'{np.mean(p <= q):.4f}' for q in (0.5, 0.1, 0.01)),
              'above the largest view:', int((x[ok] > vs[-1]).sum()))
    print('\nKS test of the excesses against the exponential with the fitted scale (single-scan, Road Trip, joint maps of the T9 views)')
    for st in ('b', 'l'):
        n = ks = lf = xp = 0
        for m in maps():
            if m['group'] == 'acc' or len(m['b']) < m['minv'] or not (BIG / 'views' / m['stat'] / m['data'] / f"{m['key']}.npz").exists():
                continue
            t = tail(m[st])
            ex = t['ex']
            if len(ex) < 10:
                continue
            n += 1
            D = SS.kstest(ex, 'expon', args=(0, t['sigma']))
            ks += D.pvalue < 0.05
            # scale estimated from the same excesses: Stephens (1974) form of the statistic, 5 % point 1.094
            k = len(ex)
            lf += (D.statistic - 0.2 / k) * (np.sqrt(k) + 0.26 + 0.5 / np.sqrt(k)) > 1.094
        print(f'{st}: maps {n}; KS p < 0.05 (scale taken as known): {ks}; with the 5 % point for an estimated scale: {lf}')
    # hard queries by places at every eps
    print('\nhard queries: false answers, places, interval by places per 1,000')
    for nm, sel in (('car', lambda s: not s.startswith('rt_')), ('rt', lambda s: s.startswith('rt_'))):
        acc_all = {e: [] for e in LEV}
        n = 0
        for f in sorted((BIG / 'hard').glob('scores_*.npz')):
            if not sel(f.stem[7:]):
                continue
            o = np.load(f)
            rows = [json.loads(x) for x in (BIG / 'hard' / 'rows' / f"{f.stem[7:]}.jsonl").read_text().splitlines()]
            pos = np.array([np.asarray(r['T']).reshape(4, 4)[:2, 3] for r in rows if r['h'] is not None])
            n += len(pos)
            for e, lv in LEV.items():
                acc = np.isfinite(o['b']) & (np.minimum(o['SA'], o['GA']) >= lv - 1e-12)
                acc_all[e] += places(pos[acc])
        for e in LEV:
            sz = acc_all[e]
            de, ci = cluster_ci(sz, n)
            c = cp(int(np.sum(sz)), n)
            print(f'{nm} eps {e:g}: {int(np.sum(sz))} in {len(sz)} places; exact [{1e3 * c[0]:.2f}, {1e3 * c[1]:.2f}] by places [{1e3 * ci[0]:.2f}, {1e3 * ci[1]:.2f}] deff {de:.1f}')


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    for w in (('shape', 'insample', 'lines', 'hard', 'simes', 'deff', 'fviews') if what == 'all' else (what,)):
        print(f'\n######## {w}')
        globals()[f'cmd_{w}']()
