"""Map null of the count rule (docs/map_null.md; development sets of docs/unified_method.md only).

The wrong-place counts of a map come from the map-only step of place_bg.py (every view of the map as a virtual query
against the same map, hypotheses within 30 m of the view dropped; outputs place_bg/bg/<data>/<map>.npz). This
script reads these files, models the null of the test2 count per map and judges the stored development scores of U
with one rule for all data sets. The map-only part reads no query; the ground truth is read only by the evaluation.

  map_null.py frames      cache the development rows with the map of every query (evaluation input)
  map_null.py diag        task 1: why the place-background rules failed
  map_null.py report      task 2-3: the null rules, both forms, common pair, leave-one-data-set-out
  map_null.py levels      the thresholds that each map gives (eps = 1e-3), bytes and fit time
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'spires'))
import data as Dm  # noqa: E402

BG = Dm.OUT / 'place_bg' / 'bg'
OUT = Dm.OUT / 'map_null'
DROP = 30.0          # map-only step: hypotheses within this of the view are the same place
TOP = 5              # the rule's candidates
NAMES = {'kitti': 'KITTI', 'mulran': 'MulRan', 'nclt': 'NCLT', 'spires': 'Spires'}
OWN = {'kitti': (41.75, 25.0), 'mulran': (43.375, 1.0), 'nclt': (27.75, 2.0), 'spires': (18.8, 5.0)}
SPIRES_KEYS = {s: f'{s}-objects+topview@r03-v5sub' for s in ('christ-church', 'keble-college', 'observatory-quarter')}


# ---- maps (keys of the place_bg files) -----------------------------------------------------------------------------
def lc_keys(D, seq):
    """[(block, key or None)] of a loop-closure run: the reuse rule of lc.block_map, with the place_bg file in place
    of the built map (the block maps themselves are no longer on disk)."""
    import lc as L
    P = D.poses(seq)
    out, prev = [], None
    for b in range((D.n(seq) + L.BLOCK - 1) // L.BLOCK):
        lim = L.block_limit(D, seq, b)
        if lim <= 0:
            out.append((b, None))
            continue
        nk = len(Dm.keyframes(P, np.arange(lim)))
        if prev is not None and prev[1] == nk:
            out.append((b, prev[0]))
            continue
        k = f'ours_u_{seq}_b{b:03d}'
        k = k if (BG / D.name / f'{k}.npz').exists() else None
        prev = (k, nk)
        out.append((b, k))
    return out


def last_key(D, seq):
    import lc as L
    return f'ours_u_{seq}_b{(D.n(seq) + L.BLOCK - 1) // L.BLOCK - 1:03d}'


def groups(data):
    """Nested map groups (lists of keys; a block map holds the views of the earlier block maps of its group)."""
    if data in ('kitti', 'mulran'):
        import lc_eval as LE
        D = Dm.dataset(data)
        gs = []
        for s in LE.dev_seqs(D):
            gs.append([k for _, k in lc_keys(D, s) if k is not None])
            if data == 'kitti':
                gs.append([last_key(D, D.CONTROL[s])])
        if data == 'mulran':
            gs += [['ours_u_Riverside01'], ['ours_u_DCC01']]
        out, seen = [], set()
        for g in sorted(gs, key=len, reverse=True):
            g = list(dict.fromkeys(g))
            if not set(g) <= seen:
                seen.update(g)
                out.append(g)
        return out
    if data == 'nclt':
        return [['lm_test2'], ['control_kitti00_lm_test2']]
    return [[k] for k in SPIRES_KEYS.values()]


_BG = {}


def file_rule(z, drop=DROP, top=TOP):
    """The rule on every view of one place_bg file, as on a query outside the map: the first `top` hypotheses farther
    than `drop` from the view. Returns best count, lead over the best other place (> 5 m from the pick), distance of
    the pick from the view, and the count of the best hypothesis within 2 m of the view (the view's own place)."""
    best, lead, dpick, selfc = [], [], [], []
    for sc, t, p in zip(z['score'], z['t'], z['pos']):
        d = np.hypot(*(t[:, :2] - p[:2]).T)
        fin = np.isfinite(sc)
        own = fin & (d <= 2.0)
        selfc.append(sc[own].max() if own.any() else np.nan)
        ok = fin & (d > drop)
        s, tt, dd = sc[ok][:top], t[ok][:top], d[ok][:top]
        if not len(s):
            best.append(np.nan), lead.append(np.nan), dpick.append(np.nan)
            continue
        i = int(np.argmax(s))
        o = np.hypot(*(tt[:, :2] - tt[i, :2]).T) > 5.0
        o[i] = False
        best.append(s[i]), lead.append(s[i] - (s[o].max() if o.any() else 0.0)), dpick.append(dd[i])
    return dict(best=np.array(best), lead=np.array(lead), dpick=np.array(dpick), self=np.array(selfc))


def bg(data, key, drop=DROP, top=TOP):
    """Map-only background of map `key`: the rule simulated on the views of the map and of the earlier maps of its
    group (each view ran once, on the first map of the group that holds it). Arrays per view: best, lead, n, dpick,
    self (count at the view's own place), K (keyframes of the map the view ran on), last (view of this map)."""
    ck = (data, key, drop, top)
    if ck in _BG:
        return _BG[ck]
    cache = OUT / 'bg' / data / f'{key}_d{int(drop)}_t{top}.npz'
    g = next(g for g in groups(data) if key in g)
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        parts = []
        for j, k in enumerate(g[:g.index(key) + 1]):
            z = np.load(BG / data / f'{k}.npz')
            r = file_rule(z, drop, top)
            r.update(n=z['n'].astype(float), K=np.full(len(z['n']), len(z['kf'])), last=np.full(len(z['n']), k == key))
            parts.append(r)
        out = {c: np.concatenate([p[c] for p in parts]) for c in parts[0]}
        np.savez(cache, **out)
    z = np.load(cache)
    out = {c: z[c] for c in z.files}
    ok = np.isfinite(out['best'])
    out = {c: v[ok] for c, v in out.items()}
    _BG[ck] = out
    return out


# ---- the null model (map only) -------------------------------------------------------------------------------------
Q_TAIL = 0.9         # tail model above this quantile of the map's wrong-place values
SIG_MIN = 0.25       # floor of the tail scale (counts)
MIN_VIEWS = 20       # a map with fewer views gives no answer (frozen rule)


def tail_model(smp, q=Q_TAIL):
    """Tail of one map statistic from the map's views: threshold u (quantile q), mean excess sigma, number of
    exceedances m, sorted samples. 12 bytes per statistic are enough on the robot: u, sigma, m (float32)."""
    smp = np.sort(smp[np.isfinite(smp)])
    u = float(np.quantile(smp, q))
    ex = smp[smp > u] - u
    return dict(u=u, sigma=max(float(ex.mean()) if len(ex) else 1.0, SIG_MIN), m=max(len(ex), 1), q=q, smp=smp)


def tail_p(x, t, kind='lomax'):
    """Probability that a wrong place of the map reaches x. Below u: the empirical share of views ((r + 1) / (V + 1)).
    Above u: (1 - q) times the exponential tail ('exp', plug-in scale) or its predictive form for a scale estimated from
    m exceedances ('lomax': (1 + (x - u) / (m sigma))^-m, heavier when the map has few views). Above u only u, sigma
    and m are used (the stored map values)."""
    smp, q, u, sg, m = t['smp'], t['q'], t['u'], t['sigma'], t['m']
    x = np.asarray(x, float)
    V = len(smp)
    emp = (V - np.searchsorted(smp, x, 'left') + 1) / (V + 1)
    with np.errstate(all='ignore'):
        tail = (1 - q) * (np.exp(-(x - u) / sg) if kind == 'exp' else (1 + (x - u) / (m * sg)) ** (-m))
    p = np.where(x > u, tail, emp)
    return np.where(np.isfinite(x), p, 1.0)


def null_scores(data, f, q=Q_TAIL, kind='lomax', drop=DROP):
    """S = -log10 P0(best >= s), G = -log10 P0(lead >= g) of every query against the background of its map."""
    S, G = np.zeros(len(f)), np.zeros(len(f))
    for key, idx in f.groupby('mkey').groups.items():
        b = bg(data, key, drop)
        ii = f.index.get_indexer(idx)
        if len(b['best']) < MIN_VIEWS:
            continue
        S[ii] = -np.log10(tail_p(f.loc[idx, 's'].to_numpy(float), tail_model(b['best'], q), kind))
        G[ii] = -np.log10(tail_p(f.loc[idx, 'g'].to_numpy(float), tail_model(b['lead'], q), kind))
    return S, G


# ---- development rows (evaluation input; reads the ground truth) ---------------------------------------------------
def frames():
    import lc_eval as LE
    import u_eval as U
    import xs as X
    import xs_eval as XE
    import lc as L
    out = {}
    for name in ('kitti', 'mulran'):
        D = Dm.dataset(name)
        root = L.out_root(name)
        parts = []
        for s in LE.dev_seqs(D):
            bk = dict(lc_keys(D, s))
            d = LE.score_rows(D, LE.load(root, 'ours_u', s, 'lc', 'main'))
            f = U._frame_rows(d, LE.classes(d), 'lc', float(d['R'].iloc[0]))
            f['mkey'] = [bk.get(int(b)) for b in d['block']]
            f['est'], f['seq'], f['frame'] = list(d['est']), s, list(d['frame'])
            parts.append(f)
            c = LE.score_rows(D, LE.control_run(D, root, 'ours_u', s), 'main')
            f = U._frame_rows(c, LE.classes(c), 'control')
            f['mkey'] = [last_key(D, mq) for mq in c['map']] if name == 'kitti' else 'ours_u_DCC01'
            f['est'], f['seq'], f['frame'] = list(c['est']), s, list(c['frame'])
            parts.append(f)
        if name == 'mulran':
            d = XE.score_rows(D, XE.load(X.out_root('mulran'), 'ours_u', 'Riverside03', 'own'))
            f = U._frame_rows(d, XE.classes(d, None), 'xs')
            f['mkey'], f['est'], f['seq'], f['frame'] = 'ours_u_Riverside01', list(d['est']), 'Riverside03', list(d['frame'])
            parts.append(f)
        out[name] = pd.concat(parts, ignore_index=True)
    import nclt_lmeval as NE
    f = U.nclt_data()
    raw = [dict(json.loads(x), kind=k) for k in ('own', 'control')
           for x in open(NE.ROOT / 'lm_test2' / f'2012-05-26_2012-08-20_{k}.jsonl')]
    f['mkey'] = ['lm_test2' if q['kind'] == 'own' else 'control_kitti00_lm_test2' for q in raw]
    f['est'], f['seq'], f['frame'] = [q['est'] for q in raw], [q['seq'] for q in raw], [q['frame'] for q in raw]
    f['part'] = ['nclt' if q['kind'] == 'own' else 'control' for q in raw]
    out['nclt'] = f
    import tls_lmrules as T
    Ls = T.lists('C')
    S = pd.read_pickle(T.D.DENSE / 'r10_C.pkl')
    s, g, lab, pick = T.candidates_t2(Ls, S, ('excess', '03'), 'b')
    f = U.spires_data()
    f['mkey'] = [SPIRES_KEYS[ms] for ms in Ls['map_site']]
    f['est'] = [None if p < 0 else np.asarray(q['t'])[p] for q, p in zip(Ls.to_dict('records'), pick)]
    f['seq'] = list(Ls['sequence']) if 'sequence' in Ls else None
    f['part'] = np.where(f['own'], 'spires', 'control')
    out['spires'] = f
    for f in out.values():
        f['n'] = f['n'].astype(float)
        f['mkey'] = [None if (k is None or isinstance(k, float)) else str(k) for k in f['mkey']]
    return out


def load_frames():
    p = OUT / 'frames.pkl'
    if not p.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        pickle.dump(frames(), open(p, 'wb'))
    return pickle.load(open(p, 'rb'))


def dev(fr, k):
    """The development set of the unified method: MulRan = loop closure Riverside03 and its control."""
    f = fr[k]
    return f[f['part'] != 'xs'].reset_index(drop=True) if k == 'mulran' else f


# ---- evaluation ----------------------------------------------------------------------------------------------------
GRID_RAW = (0, 1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 40, 50, 60, 80)     # the frozen policy (u_freeze.py)
GRID_LOG = (0, 0.5, 1, 1.5, 2, 2.5, 3)
MARGIN_LOG = 0.3     # factor 2 in the allowed rate
EPS = 1e-3           # one allowed false-answer rate for all data sets (a = b = 3)


def evaluate(f, a, b, sc='s', gc='g'):
    import u_eval as U
    d = f.copy()
    d['s'], d['g'] = f[sc], f[gc]
    return U.evaluate(d, a, b)


def r100(f, score):
    """Recall at 100% precision with the score swept (u_test_eval.r100): (a) over the positives, right within R,
    false beyond R; (b) over the own queries, right = 2 m and 5 deg, false = beyond 15 m or a control answer."""
    import u_test_eval as UT
    own, pos = f['own'].to_numpy(bool), f['pos'].to_numpy(bool) & f['own'].to_numpy(bool)
    te, R, lab = f['te'].to_numpy(float), f['R'].to_numpy(float), f['lab'].to_numpy(object)
    sc = np.where(np.isfinite(score), score, -np.inf)
    known = np.isfinite(te[pos]).any()
    ra = UT.r100((te <= R)[pos] if known else (lab == 'true')[pos], (te > R)[pos] if known else (lab == 'wrong')[pos],
                 sc[pos], int(pos.sum()))
    rb = UT.r100(own & (lab == 'true'), (own & (lab == 'wrong')) | (~own & (lab == 'control')), sc, int(own.sum()))
    return ra, rb


def cal_raw(f):
    import tls_lmrules as T
    th, de, _, _ = T.calibrate(f['s'].to_numpy(float), f['g'].to_numpy(float), f['lab'].to_numpy(object), GRID_RAW,
                               T.MARGIN_COUNT, np.ones(len(f), bool))
    return float(th), float(de)


def cal_log(f, grid=GRID_LOG, margin=MARGIN_LOG):
    import tls_lmrules as T
    a, b, _, _ = T.calibrate(f['S'].to_numpy(float), f['G'].to_numpy(float), f['lab'].to_numpy(object), grid, margin,
                             np.ones(len(f), bool))
    return float(a), float(b)


def cal_one(f, margin=MARGIN_LOG):
    """One value a = b: the largest min(S, G) of the negatives plus the margin."""
    neg = f['lab'].isin(['wrong', 'control']).to_numpy()
    return float(np.minimum(f['S'], f['G']).to_numpy()[neg].max() + margin)


def short(o):
    p = o['p']
    return (f"{p['tp_place'] if p['tp_place'] is not None else '-'} / {p['tp_pose']} ({p['wrong']}); "
            f"{o['true']} / {o['near']} / {o['wrong']}, c {o['control']}")


def null_rows(fr, q=Q_TAIL, kind='lomax', drop=DROP):
    out = {}
    for k in NAMES:
        f = dev(fr, k).copy()
        f['S'], f['G'] = null_scores(k, f, q, kind, drop)
        f['W'] = np.minimum(f['S'], f['G'])
        out[k] = f
    return out


def lodo(rows, calib, sc, gc):
    res = {}
    for k, f in rows.items():
        rest = pd.concat([x for kk, x in rows.items() if kk != k], ignore_index=True)
        a, b = calib(rest)
        o = evaluate(f, a, b, sc, gc)
        res[NAMES[k]] = dict(a=a, b=b, result=short(o), wrong=o['wrong'], control=o['control'], true=o['true'],
                             passed=o['wrong'] == 0 and o['control'] == 0)
    return res


def cmd_eval(a):
    fr = load_frames()
    res = dict(reference={}, common={}, raw_lodo={}, null={})
    raw = {k: dev(fr, k) for k in NAMES}
    th_c, de_c = max(v[0] for v in OWN.values()), max(v[1] for v in OWN.values())
    for k, f in raw.items():
        o = evaluate(f, *OWN[k])
        res['reference'][NAMES[k]] = dict(pair=OWN[k], result=short(o), r100=r100(f, np.where(f['g'] >= OWN[k][1], f['s'], -np.inf)))
        res['common'][NAMES[k]] = dict(pair=(th_c, de_c), result=short(evaluate(f, th_c, de_c)))
    p = cal_raw(raw['mulran'])
    res['reference']['MulRan own pair with control'] = dict(pair=p, result=short(evaluate(raw['mulran'], *p)))
    res['raw_lodo'] = lodo(raw, cal_raw, 's', 'g')
    for kind in ('lomax', 'exp'):
        for q in (0.5, 0.8, 0.9, 0.95):
            rows = null_rows(fr, q, kind)
            r = dict(max_neg={NAMES[k]: round(float(f['W'][f['lab'].isin(['wrong', 'control'])].max()), 3)
                              for k, f in rows.items()},
                     eps={NAMES[k]: short(evaluate(f, 3.0, 3.0, 'S', 'G')) for k, f in rows.items()},
                     r100={NAMES[k]: r100(f, f['W'].to_numpy()) for k, f in rows.items()},
                     lodo_one=lodo(rows, lambda d: (cal_one(d),) * 2, 'S', 'G'),
                     lodo_one_m0=lodo(rows, lambda d: (cal_one(d, 1e-9),) * 2, 'S', 'G'),
                     lodo_two=lodo(rows, cal_log, 'S', 'G'))
            allr = pd.concat(rows.values(), ignore_index=True)
            a1 = cal_one(allr)
            r['pooled_one'] = dict(a=a1, per={NAMES[k]: short(evaluate(f, a1, a1, 'S', 'G')) for k, f in rows.items()})
            a2 = cal_log(allr)
            r['pooled_two'] = dict(ab=a2, per={NAMES[k]: short(evaluate(f, *a2, 'S', 'G')) for k, f in rows.items()})
            res['null'][f'{kind}_q{q}'] = r
            print(kind, q, json.dumps(r['max_neg']), flush=True)
    # the chosen form (lomax, q 0.9, 30 m): calibration of the null on the negatives, one statistic alone
    rows = null_rows(fr)
    cal = {}
    for k, f in rows.items():
        neg = f[f['lab'].isin(['wrong', 'control'])]
        cal[NAMES[k]] = dict(negatives=len(neg), **{f'share_S_ge_{x}': round(float((neg['S'] >= x).mean()), 5)
                                                     for x in (1, 2, 2.5)},
                             **{f'share_G_ge_{x}': round(float((neg['G'] >= x).mean()), 5) for x in (1, 2, 2.5)},
                             max_S=round(float(neg['S'].max()), 2), max_G=round(float(neg['G'].max()), 2),
                             score_only_eps=short(evaluate(f, 3.0, -1e9, 'S', 'G')),
                             lead_only_eps=short(evaluate(f, -1e9, 3.0, 'S', 'G')))
    res['calibration'] = cal
    # leave-one-data-set-out over every free value: exclusion radius, tail form, tail quantile and the level a
    conf = {(d, kd, q): null_rows(fr, q, kd, d) for d in (15.0, 30.0, 50.0) for kd in ('lomax', 'exp')
            for q in (0.5, 0.8, 0.9, 0.95)}
    res['lodo_all'] = {}
    for fold in NAMES:
        best = None
        for c, rws in conf.items():
            rest = pd.concat([x for kk, x in rws.items() if kk != fold], ignore_index=True)
            a1 = cal_one(rest)
            t = evaluate(rest, a1, a1, 'S', 'G')['true']
            if best is None or t > best[2]:
                best = (c, a1, t)
        c, a1, _ = best
        o = evaluate(conf[c][fold], a1, a1, 'S', 'G')
        res['lodo_all'][NAMES[fold]] = dict(drop=c[0], kind=c[1], q=c[2], a=a1, result=short(o),
                                            passed=o['wrong'] == 0 and o['control'] == 0)
    (OUT / 'eval.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res['calibration'], indent=1), json.dumps(res['lodo_all'], indent=1, default=float))


def map_table(data, keys, drop=DROP):
    rec = []
    for key in keys:
        b = bg(data, key, drop)
        t, tl = tail_model(b['best']), tail_model(b['lead'])
        rec.append(dict(mkey=key, V=len(b['best']), K=int(b['K'].max()), B=float(b['best'].max()),
                        L=float(b['lead'].max()), q50=float(np.median(b['best'])),
                        q90=t['u'], q99=float(np.quantile(b['best'], .99)), sigma=t['sigma'], m=t['m'],
                        lu=tl['u'], lsigma=tl['sigma'], nview=float(np.median(b['n']))))
    return pd.DataFrame(rec).set_index('mkey')


def cmd_diag(a):
    """Task 1: what the map's own views did not show (numbers per data set; reads the ground truth)."""
    from scipy.stats import spearmanr
    fr = load_frames()
    res, frs = {}, {}
    qs = lambda x: [round(float(v), 1) for v in np.quantile(x, [.5, .9, .99, 1])]
    for k in NAMES:
        f = dev(fr, k)
        T = map_table(k, f['mkey'].dropna().unique())
        f = f.join(T, on='mkey')
        neg = f[f['lab'].isin(['wrong', 'control']) & np.isfinite(f['s'])]
        tru = f[(f['lab'] == 'true') & np.isfinite(f['s'])]
        allv = pd.concat([pd.DataFrame({c: bg(k, g[-1])[c] for c in ('best', 'lead', 'n', 'K', 'self', 'dpick')})
                          for g in groups(k)], ignore_index=True)
        r = dict(maps=len(T), views=len(allv), n_view=float(allv['n'].median()), n_query=float(f['n'].median()),
                 spearman_best_n_views=round(float(spearmanr(allv['n'], allv['best'])[0]), 2),
                 spearman_s_n_negatives=round(float(spearmanr(neg['n'], neg['s'])[0]), 2),
                 neg=len(neg), neg_s_q50_q90_q99_max=qs(neg['s']), neg_g_q50_q90_q99_max=qs(neg['g']),
                 map_q50_q90_q99_B_median_over_negatives=[round(float(neg[c].median()), 1) for c in ('q50', 'q90', 'q99', 'B')],
                 map_L_median_over_negatives=round(float(neg['L'].median()), 1),
                 neg_above_B=int((neg['s'] > neg['B']).sum()), neg_above_B_and_L=int(((neg['s'] > neg['B']) & (neg['g'] > neg['L'])).sum()),
                 expected_above_B=round(float((1 / (neg['V'] + 1)).sum()), 1),
                 neg_15_30m=int(((neg['te'] > 15) & (neg['te'] <= 30)).sum()),
                 neg_15_30m_s_max=round(float(neg.loc[(neg['te'] > 15) & (neg['te'] <= 30), 's'].max()), 1)
                 if ((neg['te'] > 15) & (neg['te'] <= 30)).any() else None,
                 true_above_B=round(float((tru['s'] > tru['B']).mean()), 3),
                 self_over_n_views=round(float(np.nanmedian(allv['self'] / allv['n'])), 3),
                 true_s_over_n=round(float(np.median(tru['s'] / tru['n'])), 3),
                 pick_30_60m=round(float(((allv['dpick'] > 30) & (allv['dpick'] <= 60)).mean()), 3))
        by = []
        for lo, hi in ((0, 100), (100, 300), (300, 1000), (1000, 10 ** 6)):
            s = neg[(neg['V'] >= lo) & (neg['V'] < hi)]
            if len(s):
                by.append(dict(views=f'{lo}-{hi}', negatives=len(s), above_B=int((s['s'] > s['B']).sum()),
                               expected=round(float((1 / (s['V'] + 1)).sum()), 1)))
        r['above_B_by_map_views'] = by
        if allv['K'].nunique() > 3:
            bins = pd.qcut(np.log(allv['K']), 6, duplicates='drop')
            qq = allv.groupby(bins, observed=True).agg(lK=('K', lambda x: np.log(x).mean()),
                                                       q90=('best', lambda x: x.quantile(.9)))
            r['slope_q90_per_lnK'] = round(float(np.polyfit(qq['lK'], qq['q90'], 1)[0]), 2)
        # the first attempt, variant M add (c - B, g - L), on these development rows, leave-one-data-set-out
        f['Ma_s'], f['Ma_g'] = f['s'] - f['B'], f['g'] - f['L']
        res[k] = r
        frs[k] = f
    import tls_lmrules as T
    for k in NAMES:
        rest = pd.concat([frs[x] for x in NAMES if x != k], ignore_index=True)
        th, de, _, _ = T.calibrate(rest['Ma_s'].to_numpy(float), rest['Ma_g'].to_numpy(float),
                                   rest['lab'].to_numpy(object), (-40, -30, -20, -10, -5, 0, 5), 2.0,
                                   np.ones(len(rest), bool))
        f = frs[k]
        acc = (f['Ma_s'] >= th) & (f['Ma_g'] >= de)
        bad = f[acc & f['lab'].isin(['wrong', 'control'])]
        res[k]['M_add_lodo'] = dict(theta=float(th), delta=float(de), result=short(evaluate(f, th, de, 'Ma_s', 'Ma_g')),
                                    failures=[dict(part=r['part'], seq=str(r['seq']), te=round(float(r['te']), 1),
                                                   s=float(r['s']), g=float(r['g']), n=float(r['n']), B=r['B'],
                                                   L=r['L'], V=int(r['V']), K=int(r['K']), q99=round(r['q99'], 1))
                                              for _, r in bad.iterrows()])
    (OUT / 'diag.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


def level(t, eps=EPS, kind='lomax'):
    """The count at which tail_p reaches eps (the threshold that the map gives)."""
    r = eps / (1 - t['q'])
    return t['u'] + (t['m'] * t['sigma'] * (r ** (-1 / t['m']) - 1) if kind == 'lomax' else -t['sigma'] * np.log(r))


def cmd_levels(a):
    """The thresholds read from each map (eps = 1e-3) against the per-data-set pairs; map bytes; fit time."""
    import time
    fr = load_frames()
    res = {}
    for k in NAMES:
        f = dev(fr, k)
        own = f[f['own'] & f['mkey'].notna()]
        rec, t0 = [], time.perf_counter()
        for key in f['mkey'].dropna().unique():
            b = bg(k, key)
            tb, tl = tail_model(b['best']), tail_model(b['lead'])
            rec.append(dict(mkey=key, theta=level(tb), delta=level(tl), V=len(b['best']), u=tb['u'], sigma=tb['sigma'],
                            lu=tl['u'], lsigma=tl['sigma']))
        dt = (time.perf_counter() - t0) / max(len(rec), 1)
        T = pd.DataFrame(rec).set_index('mkey')
        w = own.join(T, on='mkey')                      # weighted by the own queries of each map
        res[NAMES[k]] = dict(own_pair=OWN[k], maps=len(T),
                             theta_median=round(float(w['theta'].median()), 1),
                             theta_range=[round(float(T.loc[T.index.isin(own['mkey']), 'theta'].min()), 1),
                                          round(float(T.loc[T.index.isin(own['mkey']), 'theta'].max()), 1)],
                             delta_median=round(float(w['delta'].median()), 1),
                             delta_range=[round(float(T.loc[T.index.isin(own['mkey']), 'delta'].min()), 1),
                                          round(float(T.loc[T.index.isin(own['mkey']), 'delta'].max()), 1)],
                             u_sigma_median=[round(float(w['u'].median()), 1), round(float(w['sigma'].median()), 2)],
                             lead_u_sigma_median=[round(float(w['lu'].median()), 1), round(float(w['lsigma'].median()), 2)],
                             views_median=float(w['V'].median()), fit_ms_per_map=round(1e3 * dt, 2),
                             map_bytes=24)
    (OUT / 'levels.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def cmd_frames(a):
    fr = load_frames()
    for k, f in fr.items():
        print(k, len(f), f['lab'].value_counts().to_dict(), 'no map:', int(f['mkey'].isna().sum()),
              'no map with score:', int((f['mkey'].isna() & np.isfinite(f['s'])).sum()))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('frames')
    sp.add_parser('report')
    sp.add_parser('diag')
    sp.add_parser('levels')
    a = ap.parse_args()
    {'frames': cmd_frames, 'report': cmd_eval, 'diag': cmd_diag, 'levels': cmd_levels}[a.cmd](a)


if __name__ == '__main__':
    main()
