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


# ---- maps (keys of the map-only files) -----------------------------------------------------------------------------
SRC = OUT / 'src'    # map-only files of maps rebuilt here (test block maps, joint maps); same format as place_bg
SRC_ACC = OUT / 'src_acc'   # map-only files with accumulated views (section 11)


MODE = {'acc': False, 'name': ''}   # map-only files and caches: '' (U), 'acc' (section 11), 'final', 'final_acc'


WINDOW_MODES = {'accw': 'acc', 'accuw': 'accu', 'final_accw': 'final_acc', 'accrw': 'accr', 'final_accrw': 'final_accr'}   # same files, window exclusion


def srcdir(name=None):
    """Folder of the map-only files of a mode (other than U: one folder each)."""
    name = MODE['name'] if name is None else name
    return OUT / f'src_{WINDOW_MODES.get(name, name)}'


def set_mode(name):
    MODE['name'], MODE['acc'] = name, name in ('acc', 'final_acc', 'accu', 'accr', 'final_accr')
    groups.cache_clear()
    _LCK.clear()


def src(data, key):
    """The map-only file of a map: place_bg (development maps) or map_null/src (maps of the test and size runs);
    accumulated views: map_null/src_acc only."""
    for r in ((srcdir(),) if MODE['name'] else (BG, SRC)):
        if (r / data / f'{key}.npz').exists():
            return r / data / f'{key}.npz'
    return None


_LCK = {}


def lc_keys(D, seq, check=True):
    if (D.name, seq, check) not in _LCK:
        _LCK[(D.name, seq, check)] = _lc_keys(D, seq, check)
    return _LCK[(D.name, seq, check)]


def _lc_keys(D, seq, check=True):
    """[(block, key or None)] of a loop-closure run: the reuse rule of lc.block_map, with the map-only file in place
    of the built map (the block maps themselves are caches, not kept)."""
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
        k = k if (not check or src(D.name, k) is not None) else None
        prev = (k, nk)
        out.append((b, k))
    return out


def last_key(D, seq):
    return lc_keys(D, seq, check=False)[-1][1]


@__import__("functools").lru_cache(maxsize=None)
def groups(data):
    """Nested map groups (lists of keys; a block map holds the views of the earlier block maps of its group)."""
    if data in ('kitti', 'mulran'):
        import lc_eval as LE
        D = Dm.dataset(data)
        gs = []
        for s in tuple(LE.dev_seqs(D)) + tuple(LE.test_seqs(D)):
            gs.append([k for _, k in lc_keys(D, s) if k is not None])
            if data == 'kitti':
                gs.append([last_key(D, D.CONTROL[s])])
        if data == 'mulran':
            gs += [['ours_u_Riverside01'], ['ours_u_DCC01'], ['ours_u_Sejong01']]
        if data == 'kitti':                              # global localisation maps (kitti_baselines, own map per seq)
            gs += [[f'kgl_u_{s}'] for s in KGL_SEQS if src('kitti', f'kgl_u_{s}') is not None]
        out, seen = [], set()
        for g in sorted(gs, key=len, reverse=True):
            g = list(dict.fromkeys(g))
            if g and not set(g) <= seen:
                seen.update(g)
                out.append(g)
        return out
    if data == 'nclt':
        return [['lm_test2'], ['control_kitti00_lm_test2']]
    if data == 'mapsize':
        return [[p.stem] for p in sorted((SRC / 'mapsize').glob('*.npz'))]
    return [[k] for k in SPIRES_KEYS.values()]


_BG = {}


def set_acc(on=True):
    set_mode('acc' if on else '')


def file_rule(z, drop=DROP, top=TOP, window=False):
    """The rule on every view of one place_bg file, as on a query outside the map: the first `top` hypotheses farther
    than `drop` from the view. Returns best count, lead over the best other place (> 5 m from the pick), distance of
    the pick from the view, and the count of the best hypothesis within 2 m of the view (the view's own place).
    window: accumulated views; the place of a view is its whole window (the keyframe and its earlier views at 10-60 m
    of path), so the hypotheses within `drop` of any keyframe of the window are dropped."""
    best, lead, dpick, selfc = [], [], [], []
    kfp = z['kf'] if window else None
    for j, sc, t, p in zip(z['view'], z['score'], z['t'], z['pos']):
        d = np.hypot(*(t[:, :2] - p[:2]).T)
        if window:
            w = kfp[[int(j)] + acc_views(kfp, int(j))][:, :2]
            dw = np.min(np.hypot(t[:, None, 0] - w[None, :, 0], t[:, None, 1] - w[None, :, 1]), axis=1)
        else:
            dw = d
        fin = np.isfinite(sc)
        own = fin & (d <= 2.0)
        selfc.append(sc[own].max() if own.any() else np.nan)
        ok = fin & (dw > drop)
        s, tt, dd = sc[ok][:top], t[ok][:top], d[ok][:top]
        if not len(s):
            best.append(np.nan), lead.append(np.nan), dpick.append(np.nan)
            continue
        i = int(np.argmax(s))
        o = np.hypot(*(tt[:, :2] - tt[i, :2]).T) > 5.0
        o[i] = False
        best.append(s[i]), lead.append(s[i] - (s[o].max() if o.any() else 0.0)), dpick.append(dd[i])
    return dict(best=np.array(best), lead=np.array(lead), dpick=np.array(dpick), self=np.array(selfc))


def file_rule_cached(data, k, drop=DROP, top=TOP):
    """file_rule of one map-only file, cached (block maps share the files of the earlier blocks)."""
    c = OUT / (f"rule_{MODE['name']}" if MODE['name'] else 'rule') / data / f'{k}_d{int(drop)}_t{top}.npz'
    if not c.exists():
        z = np.load(src(data, k))
        r = file_rule(z, drop, top, window=MODE['name'] in WINDOW_MODES)
        r.update(n=z['n'].astype(float), K=np.full(len(z['n']), len(z['kf'])))
        c.parent.mkdir(parents=True, exist_ok=True)
        np.savez(c, **r)
    z = np.load(c)
    return {x: z[x] for x in z.files}


def bg(data, key, drop=DROP, top=TOP):
    """Map-only background of map `key`: the rule simulated on the views of the map and of the earlier maps of its
    group (each view ran once, on the first map of the group that holds it). Arrays per view: best, lead, n, dpick,
    self (count at the view's own place), K (keyframes of the map the view ran on), last (view of this map)."""
    ck = (data, key, drop, top, MODE['name'])
    if ck in _BG:
        return _BG[ck]
    cache = OUT / (f"bg_{MODE['name']}" if MODE['name'] else 'bg') / data / f'{key}_d{int(drop)}_t{top}.npz'
    g = next(g for g in groups(data) if key in g)
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        parts = []
        for j, k in enumerate(g[:g.index(key) + 1]):
            r = dict(file_rule_cached(data, k, drop, top))
            r['last'] = np.full(len(r['n']), k == key)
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


OWN_ACC = {'kitti': (2.0, 40.0), 'mulran_lc': (56.125, 25.0), 'mulran_xs': (118.25, 60.0), 'nclt': (31.25, 20.0)}


def frames_acc(method='ours_ua'):
    """Development rows of a method run by lc.py / xs.py (accumulation row ours_ua by default; also ours_uf, ours_ufa)
    with the map key of every query (reads the ground truth)."""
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
            bk = dict(lc_keys(D, s, check=False))
            d = LE.score_rows(D, LE.load(root, method, s, 'lc', 'main'))
            f = U._frame_rows(d, LE.classes(d), 'lc', float(d['R'].iloc[0]))
            f['mkey'] = [bk.get(int(b)) for b in d['block']]
            f['seq'], f['frame'] = s, list(d['frame'])
            parts.append(f)
            c = LE.score_rows(D, LE.control_run(D, root, method, s), 'main')
            f = U._frame_rows(c, LE.classes(c), 'control')
            f['mkey'] = [last_key(D, mq) for mq in c['map']] if name == 'kitti' else [f'ours_u_{mq}' for mq in c['map']]
            f['seq'], f['frame'] = s, list(c['frame'])
            parts.append(f)
        if name == 'mulran':
            d = XE.score_rows(D, XE.load(X.out_root('mulran'), method, 'Riverside03', 'own'))
            f = U._frame_rows(d, XE.classes(d, None), 'xs')
            f['mkey'], f['seq'], f['frame'] = 'ours_u_Riverside01', 'Riverside03', list(d['frame'])
            parts.append(f)
        out[name] = pd.concat(parts, ignore_index=True)
    D = Dm.dataset('nclt')
    parts = []
    for s in D.DEV:
        for kind in ('own', 'control'):
            d = XE.score_rows(D, XE.load(X.out_root('nclt'), method, s, kind))
            f = U._frame_rows(d, XE.classes(d, None), 'xs' if kind == 'own' else 'control')
            f['mkey'] = 'lm_test2' if kind == 'own' else 'control_kitti00_lm_test2'
            f['seq'], f['frame'] = s, list(d['frame'])
            parts.append(f)
    out['nclt'] = pd.concat(parts, ignore_index=True)
    for f in out.values():
        f['mkey'] = [None if (k is None or isinstance(k, float)) else str(k) for k in f['mkey']]
    return out


def acc_sets(fr):
    """Development sets of the accumulation row: KITTI, MulRan loop closure (with control), MulRan across sessions
    (with control), NCLT."""
    m = fr['mulran']
    return {'kitti': fr['kitti'], 'mulran_lc': m[m['part'] != 'xs'].reset_index(drop=True),
            'mulran_xs': m[m['part'] != 'lc'].reset_index(drop=True), 'nclt': fr['nclt']}


def cmd_accdev(a):
    set_acc(True)
    p = OUT / 'frames_acc.pkl'
    if not p.exists():
        pickle.dump(frames_acc(), open(p, 'wb'))
    fr = pickle.load(open(p, 'rb'))
    sets = acc_sets(fr)
    res = dict(sets={}, lodo={})
    data_of = {'kitti': 'kitti', 'mulran_lc': 'mulran', 'mulran_xs': 'mulran', 'nclt': 'nclt'}
    for k, f in sets.items():
        missing = sorted(set(f['mkey'].dropna()) - {x for g in groups(data_of[k]) for x in g})
        res.setdefault('maps_without_file', {})[k] = missing          # block maps without tuples (.empty): no answer
        f.loc[f['mkey'].isin(missing), 'mkey'] = None
        f['S'], f['G'] = null_scores(data_of[k], f)
        f['W'] = np.minimum(f['S'], f['G'])
        neg = f['lab'].isin(['wrong', 'control'])
        o = evaluate(f, 3.0, 3.0, 'S', 'G')
        bad = f[neg & (f['S'] >= 3) & (f['G'] >= 3)]
        res['sets'][k] = dict(map_rule=short(o), own_pair=OWN_ACC[k], own=short(evaluate(f, *OWN_ACC[k])),
                              max_neg=round(float(f.loc[neg, 'W'].max()), 3),
                              r100_map=r100(f, f['W'].to_numpy()),
                              r100_own=r100(f, np.where(f['g'] >= OWN_ACC[k][1], f['s'], -np.inf)),
                              failures=[dict(seq=str(r['seq']), part=r['part'], lab=r['lab'], te=float(r['te']),
                                             s=float(r['s']), g=float(r['g']), S=float(r['S']), G=float(r['G']),
                                             mkey=r['mkey']) for _, r in bad.iterrows()])
        print(k, json.dumps(res['sets'][k], default=float), flush=True)
    xs = sets['mulran_xs']
    folds = {'KITTI': sets['kitti'], 'MulRan': pd.concat([sets['mulran_lc'], xs[xs['part'] == 'xs']], ignore_index=True),
             'NCLT': sets['nclt']}
    for k, f in folds.items():
        rest = pd.concat([x for kk, x in folds.items() if kk != k], ignore_index=True)
        a1 = cal_one(rest)
        o = evaluate(f, a1, a1, 'S', 'G')
        a0 = cal_one(rest, 1e-9)
        o0 = evaluate(f, a0, a0, 'S', 'G')
        res['lodo'][k] = dict(a=a1, result=short(o), passed=o['wrong'] == 0 and o['control'] == 0,
                              a_nomargin=a0, result_nomargin=short(o0))
        print('lodo', k, json.dumps(res['lodo'][k], default=float), flush=True)
    (OUT / 'accdev.json').write_text(json.dumps(res, indent=1, default=float))


ACC_FORM = dict(mode='final_accrw', min_views=100)   # accumulation row (section 15): raw views, window, 100 views


def scored(data, f, mode, min_views):
    """S, G of rows f (column mkey) against the statistics of `mode`; maps with fewer than min_views: no answer."""
    set_mode(mode)
    keys = {x for g in groups(data) for x in g}
    g = f.copy()
    miss = sorted(set(g['mkey'].dropna()) - keys)
    g.loc[~g['mkey'].isin(keys), 'mkey'] = None
    S, G, V = np.zeros(len(g)), np.zeros(len(g)), np.zeros(len(g))
    for key, idx in g[g['mkey'].notna()].groupby('mkey').groups.items():
        b = bg(data, key)
        ii = g.index.get_indexer(idx)
        V[ii] = len(b['best'])
        if len(b['best']) < min_views:
            continue
        S[ii] = -np.log10(tail_p(g.loc[idx, 's'].to_numpy(float), tail_model(b['best'])))
        G[ii] = -np.log10(tail_p(g.loc[idx, 'g'].to_numpy(float), tail_model(b['lead'])))
    return S, G, V, miss


def cmd_accdev2(a):
    """Section 15: development check of the accumulation row with the final-design engine (queries ours_ufa and
    statistics of the raw accumulated views with window exclusion, at least 100 views), beside the single-scan final
    design (ours_uf, its own statistics); both count forms; leave-one-data-set-out of the level."""
    data_of = {'kitti': 'kitti', 'mulran_lc': 'mulran', 'mulran_xs': 'mulran', 'nclt': 'nclt'}
    res = {}
    rows = {}
    for meth, mode, mv in (('ours_ufa', ACC_FORM['mode'], ACC_FORM['min_views']), ('ours_uf', 'final', MIN_VIEWS)):
        fr = frames_acc(meth)
        sets = acc_sets(fr)
        for k, f in sets.items():
            f = f.reset_index(drop=True)
            f['S'], f['G'], f['V'], miss = scored(data_of[k], f, mode, mv)
            f['W'] = np.minimum(f['S'], f['G'])
            o = evaluate(f, 3.0, 3.0, 'S', 'G')
            neg = f['lab'].isin(['wrong', 'control'])
            bad = f[neg & (f['S'] >= 3) & (f['G'] >= 3)]
            res[f'{meth}/{k}'] = dict(result=short(o), true=o['true'], wrong=o['wrong'], control=o['control'],
                                      max_neg=float(f.loc[neg, 'W'].max()), r100=r100(f, f['W'].to_numpy()),
                                      maps_without_file=miss[:20],
                                      failures=[dict(seq=str(r['seq']), lab=r['lab'], te=float(r['te']), s=float(r['s']),
                                                     g=float(r['g']), S=float(r['S']), G=float(r['G']), V=float(r['V']),
                                                     mkey=r['mkey']) for _, r in bad.iterrows()])
            rows[(meth, k)] = f
            print(meth, k, json.dumps(res[f'{meth}/{k}'], default=float), flush=True)
    folds = {'KITTI': ['kitti'], 'MulRan': ['mulran_lc', 'mulran_xs'], 'NCLT': ['nclt']}
    for fk, ks in folds.items():
        lvl = max(res[f'ours_ufa/{k}']['max_neg'] for k in data_of if k not in ks) + MARGIN_LOG
        out = {}
        for k in ks:
            o = evaluate(rows[('ours_ufa', k)], lvl, lvl, 'S', 'G')
            out[k] = short(o)
            out[k + '_pass'] = o['wrong'] == 0 and o['control'] == 0
        res[f'lodo/{fk}'] = dict(level=lvl, **out)
        print('lodo', fk, json.dumps(res[f'lodo/{fk}'], default=float), flush=True)
    res['sum_true'] = {m: sum(res[f'{m}/{k}']['true'] for k in data_of) for m in ('ours_ufa', 'ours_uf')}
    print('sum of found', res['sum_true'])
    (OUT / 'accdev2.json').write_text(json.dumps(res, indent=1, default=float))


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


ACC_STEP, ACC_LMAX, ACC_CAP, ACC_MAXQ = 10.0, 60.0, 64, 2000     # lc.Accum (docs/unified_method.md section B)


def acc_views(kf_pos, j):
    """Map keyframes at 10, 20, ..., 60 m of path before keyframe j (lc.Accum.views on the map keyframes)."""
    path = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(kf_pos, axis=0), axis=1))]
    out, mark = [], ACC_STEP
    for k in range(j - 1, -1, -1):
        d = path[j] - path[k]
        if d > ACC_LMAX + 1e-9:
            break
        if d >= mark:
            out.append(k)
            mark += ACC_STEP
    return out


def raw_query(raw, T, j, kposes, kfp):
    """Accumulated view built like a real query (task 2): the landmarks the extractor gave for map keyframe j (all) and
    for its earlier keyframes at 10-60 m of path (objects and the 64 strongest corners each, at most 2,000), each
    keyframe's detections kept apart, moved into the frame of j with the map poses. Returns xyz, saliency, size, tag,
    the view ranges."""
    parts = [raw(j)]
    Ti = np.linalg.inv(T)
    for k in acc_views(kfp, j):
        lk = raw(k)
        kk = np.arange(len(lk.xyz))
        if lk.tag is not None:
            c = kk[np.asarray(lk.tag) == 1]
            c = c[np.argsort(-np.asarray(lk.saliency)[c], kind='stable')[:ACC_CAP]]
            kk = np.sort(np.r_[kk[np.asarray(lk.tag) != 1], c])
        if sum(len(q.xyz) for q in parts) + len(kk) > ACC_MAXQ:
            break
        if not len(kk):
            continue
        R = Ti @ kposes[k]
        parts.append(lk.take(kk))
        parts[-1].xyz = (np.asarray(parts[-1].xyz, np.float64) @ R[:3, :3].T + R[:3, 3]).astype(np.float32)
    parts = [q for q in parts if len(q.xyz)]
    xyz = np.concatenate([np.asarray(q.xyz, np.float64) for q in parts])
    sal = np.concatenate([np.asarray(q.saliency, np.float32) for q in parts])
    size = np.concatenate([np.asarray(q.size, np.float32) for q in parts])
    tag = None if parts[0].tag is None else np.concatenate([np.asarray(q.tag, np.int8) for q in parts])
    ends = np.cumsum([len(q.xyz) for q in parts])
    return xyz, sal, size, tag, [(int(e - len(q.xyz)), int(e)) for q, e in zip(parts, ends)]


def run_views(m, wd, out, start=0, sel=None, tag='', accum=False, raw=None):
    """The map-only step on the map in `wd` (loaded in m): views `start`.. (or the indices `sel`) as queries; writes
    `out` in the place_bg format. Returns (views run, seconds). accum: True (map landmarks of the window), 'dedup'
    (every map landmark once), 'raw' (the extractor's landmarks of every keyframe, `raw(j)` -> Landmarks)."""
    import time
    import place_bg as PB
    from ellipse_recog.landmarks.base import Landmarks
    z, V = PB.views(wd)
    kind = 'objects_topview'
    rows = []
    t1 = time.perf_counter()
    kfp = z['keyframes'][:, :3, 3]
    for j in (range(start, len(V)) if sel is None else sel):
        idx, T = V[j]
        if len(idx) < 10:
            continue
        if accum == 'raw':
            x, sal, size, tg, views = raw_query(raw, T, j, z['keyframes'], kfp)
            lm = Landmarks(x.astype(np.float32), sal, size, {}, kind, 0.0, tg)
            m._frame_uid = f'mn_{tag}_{wd.parent.name}_{j}'
            m.query_views = views if len(views) > 1 else None
            try:
                d = m._localize_vote(x, lm, {}).debug
            finally:
                m.query_views = None
            if 'lm_score' in d:
                sc, t = np.asarray(d['lm_score'], float), np.asarray(d['lm_t'], float).reshape(-1, 3)
                rows.append(dict(view=j, n=len(x), pos=T[:3, 3].copy(), score=sc, t=t))
            continue
        parts = [idx]
        if accum:                     # earlier views: objects and the 64 strongest corners; at most 2,000 landmarks
            for k in acc_views(kfp, j):
                ik = V[k][0]
                if 'tag' in z.files:
                    tk = z['tag'][ik]
                    c = ik[tk == 1]
                    c = c[np.argsort(-z['saliency'][c], kind='stable')[:ACC_CAP]]
                    ik = np.sort(np.r_[ik[tk != 1], c])
                if accum == 'dedup':      # every map landmark once per accumulated view (task 2 of 2026-12-08)
                    ik = np.setdiff1d(ik, np.concatenate(parts))
                if sum(len(q) for q in parts) + len(ik) > ACC_MAXQ:
                    break
                if len(ik):
                    parts.append(ik)
        allidx = np.concatenate(parts)
        x = (z['xyz'][allidx].astype(np.float64) - T[:3, 3]) @ T[:3, :3]
        tg = z['tag'][allidx].astype(np.int8) if 'tag' in z.files else None
        lm = Landmarks(x.astype(np.float32), z['saliency'][allidx].astype(np.float32),
                       z['size'][allidx].astype(np.float32), {}, kind, 0.0, tg)
        m._frame_uid = f'mn_{tag}_{wd.parent.name}_{j}'
        ends = np.cumsum([len(q) for q in parts])
        m.query_views = [(int(e - len(q)), int(e)) for q, e in zip(parts, ends)] if len(parts) > 1 else None
        try:
            d = m._localize_vote(x, lm, {}).debug
        finally:
            m.query_views = None
        if 'lm_score' not in d:
            continue
        sc, t = np.asarray(d['lm_score'], float), np.asarray(d['lm_t'], float).reshape(-1, 3)
        rows.append(dict(view=j, n=len(allidx), pos=T[:3, 3].copy(), score=sc, t=t))
    dt = time.perf_counter() - t1
    k = 50
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, n_views=len(V), view=np.array([r['view'] for r in rows], int),
             n=np.array([r['n'] for r in rows], int), pos=np.array([r['pos'] for r in rows]).reshape(-1, 3),
             score=np.array([np.pad(r['score'], (0, k - len(r['score'])), constant_values=np.nan)
                             for r in rows]).reshape(-1, k),
             t=np.array([np.pad(r['t'], ((0, k - len(r['t'])), (0, 0)), constant_values=np.nan)
                         for r in rows]).reshape(-1, k, 3),
             kf=z['keyframes'][:, :3, 3])
    return len(rows), dt


def cmd_kglstep(a):
    """Map-only step on a KITTI global-localisation map (all views)."""
    import time
    import lc as L
    wd = KGL_MAPS / f'u_{a.seq}' / 'map'
    lcm = L.unified('ours_u', 'kitti')
    lcm.m.lmrule['top'] = 50
    out = SRC / 'kitti' / f'kgl_u_{a.seq}.npz'
    if out.exists():
        return
    t0 = time.perf_counter()
    lcm.load(wd)
    nrun, dt = run_views(lcm.m, wd, out, tag='kgl')
    print(f'kgl {a.seq}: {nrun} views in {dt:.1f} s (load {time.perf_counter() - t0 - dt:.1f} s)', flush=True)


SL = Dm.OUT.parent / 'scale_lookup'                      # size bench of branch scale-lookup (development query sets)
SL_OWN = {'k13': ('kitti', SL / 'parts' / 'ours_u_kitti' / 'ours_u_kitti_own_k13' / 'map'),
          'n0526': ('nclt', Dm.OUT.parent / 'mapsize' / 'parts' / 'ours_u_nclt' / 'ours_u_nclt_own_nclt0204' / 'map')}
SL_VAR = {'U': {}, 'ccap4096': dict(cell_cap=4096)}


def cmd_slstep(a):
    """Map-only step (frozen: all views, 30 m) on the own map of a size-bench query set, with U as it was
    (member_cap 65536) or the bounded lookup (cell_cap 4096). Joint maps: `--step 100 --seed s --chunk c`
    (own-part views against the joint map)."""
    import time
    import lc as L
    from ellipse_recog.methods.ours_engine import engine_cache_path
    data, own = SL_OWN[a.qset]
    wd = own
    if a.step != 'own':
        wd = (MS / 'maps' / 'ours_u' / f'ours_u_nclt0204_all_{a.step}' / 'map' if a.qset == 'n0526' else
              SL / 'maps' / 'ours_u' / f'ours_u_{a.qset}_all_{a.step}' / 'map')
    lcm = L.unified('ours_u', data)
    lcm.m.lmrule['top'] = 50
    if not engine_cache_path(wd, lcm.m.ecfg, lcm.m._map_select()).exists():
        raise SystemExit(f'no engine cache for {wd}: not built here')
    out = SRC / 'scale' / (f'{a.qset}_{a.variant}.npz' if a.step == 'own' else
                           f'{a.qset}_{a.variant}_{a.step}_s{a.seed}_c{a.chunk}.npz')
    if out.exists():
        return
    sel = None
    if a.step != 'own':
        K = len(np.load(own / 'landmarks.npz')['keyframes'])
        assert np.allclose(np.load(wd / 'landmarks.npz')['keyframes'][:K], np.load(own / 'landmarks.npz')['keyframes'])
        s1 = np.random.default_rng(1).choice(K, min(MS_SAMPLE, K), replace=False)
        sel = np.sort(s1) if a.seed == 1 else np.sort(np.random.default_rng(2).choice(
            np.setdiff1d(np.arange(K), s1), min(MS_SAMPLE, K - len(s1)), replace=False))
        sel = sel[a.chunk * MS_CHUNK:(a.chunk + 1) * MS_CHUNK].tolist()
    t0 = time.perf_counter()
    lcm.load(wd)
    be = lcm.m.backend
    be.member_cap = 65536
    be.opt.update(SL_VAR[a.variant])
    nrun, dt = run_views(lcm.m, wd, out, sel=sel, tag=f'sl{a.variant}')
    print(f'{a.qset} {a.variant} {a.step}: {nrun} views in {dt:.1f} s (load {time.perf_counter() - t0 - dt:.1f} s)',
          flush=True)


def sl_stats(qset, variant, step='own'):
    """(best, lead) samples of a size-bench map: own map (all views) or a joint map (pooled own-part samples)."""
    if step == 'own':
        if qset == 'n0526' and variant == 'U':
            b = bg('nclt', 'lm_test2')
            return b['best'], b['lead']
        fs = [SRC / 'scale' / f'{qset}_{variant}.npz']
    else:
        fs = sorted((SRC / 'scale').glob(f'{qset}_{variant}_{step}_s*_c*.npz'))
        if not fs and qset == 'n0526' and variant == 'U':          # the study's map and own part (section 8 files)
            fs = sorted((SRC / 'mapsize_parts').glob(f'nclt0204_{step}_s*_c*.npz'))
    if not fs or not all(f.exists() for f in fs):
        return None
    r = [file_rule(np.load(f)) for f in fs]
    best, lead = np.concatenate([x['best'] for x in r]), np.concatenate([x['lead'] for x in r])
    ok = np.isfinite(best)
    return best[ok], lead[ok]


def sl_level(st):
    tb, tl = tail_model(st[0]), tail_model(st[1])
    return tb, tl


def classify_rows(rows, acc, z, frames, out_map):
    """found / near / wrong / distractor (answer outside the own-map box + 500 m), as bench.classify."""
    T_true = {int(i): (z['T'][k], z['dist'][k]) for k, i in enumerate(frames)}
    lo, hi = z['box'][0] - 500, z['box'][1] + 500
    c = dict(found=0, near=0, wrong=0, distractor=0, answers=int(acc.sum()))
    if out_map:
        return c
    for r, ok in zip(rows, acc):
        if not ok:
            continue
        T = np.asarray(r['est']).reshape(4, 4)
        Tg, _ = T_true[r['frame']]
        if not ((T[:2, 3] >= lo).all() and (T[:2, 3] <= hi).all()):
            c['distractor'] += 1
            continue
        te = np.linalg.norm(T[:3, 3] - Tg[:3, 3])
        re = np.degrees(np.arccos(np.clip((np.trace(T[:3, :3].T @ Tg[:3, :3]) - 1) / 2, -1, 1)))
        c['found' if te <= 2 and re <= 5 else 'wrong' if te > 15 else 'near'] += 1
    return c


def sg(rows):
    s = np.array([(-np.inf if not isinstance(q.get('lm_score'), list) or q.get('lm_pick') is None
                   else float(q['lm_score'][int(q['lm_pick'])])) for q in rows])
    g = np.array([(-np.inf if q.get('lm_margin') is None else float(q['lm_margin'])) for q in rows])
    has = np.array([q['est'] is not None for q in rows])
    return s, g, has


def cmd_slrule(a):
    """Rule A (own-map statistics, not updated) and rule B (larger of own-map and 100 km joint-map level) on the
    size bench of branch scale-lookup (development query sets k13, n0526); frozen pair of U beside them."""
    frozen = json.loads((Dm.OUT / 'unified_frozen.json').read_text())
    pairs = {'k13': frozen['ours_u/kitti'], 'n0526': frozen['ours_u/nclt']}
    res = {}
    for qset in ('k13', 'n0526'):
        z = np.load(SL / 'queries' / f'{qset}_eval.npz')
        frames = np.load(SL / 'queries' / f'{qset}_frames.npy')
        for var, svar in (('member=65536', 'U'), ('member=65536+ccap=4096', 'ccap4096'), ('member=65536+r=0.5', 'U')):
            own = sl_stats(qset, svar)
            if own is None:
                continue
            tb, tl = sl_level(own)
            j100 = sl_stats(qset, svar, '100')
            jb, jl = sl_level(j100) if j100 is not None else (None, None)
            for step in ('own', '10', '30', '100', 'm300', 'x100'):
                p = SL / 'runs' / qset / step / f'{var}.jsonl'
                if not p.exists():
                    continue
                rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
                s, g, has = sg(rows)
                with np.errstate(all='ignore'):
                    S, G = -np.log10(tail_p(s, tb)), -np.log10(tail_p(g, tl))
                accA = has & (S >= 3) & (G >= 3)
                pr = pairs[qset]
                accP = has & (s >= pr['theta']) & (g >= pr['delta'])
                out = step.startswith('x')
                r = dict(levels=dict(theta=level(tb), delta=level(tl), views=len(own[0])),
                         A=classify_rows(rows, accA, z, frames, out), pair=classify_rows(rows, accP, z, frames, out))
                if jb is not None and step in ('100', 'x100'):
                    thB, deB = max(level(tb), level(jb)), max(level(tl), level(jl))
                    accB = has & (s >= thB) & (g >= deB)
                    r['B'] = classify_rows(rows, accB, z, frames, out)
                    r['levels'].update(theta_joint100=level(jb), delta_joint100=level(jl), views_joint=len(j100[0]))
                if out:
                    r['A_passes'] = [dict(s=float(s[i]), g=float(g[i]), S=float(S[i]), G=float(G[i]))
                                     for i in np.flatnonzero(accA)]
                    r['pair_passes'] = [dict(s=float(s[i]), g=float(g[i])) for i in np.flatnonzero(accP)]
                res[f'{qset}/{step}/{var}'] = r
                print(qset, step, var, json.dumps(r, default=float), flush=True)
    (OUT / 'slrule.json').write_text(json.dumps(res, indent=1, default=float))


def cmd_sizeA(a):
    """Rule A on the test size-study runs of section 8 (labelled: chosen after the look at that table)."""
    sys.path.insert(0, str(Dm.REPO / 'scripts' / 'mapsize'))
    import mapsize as MZ
    frozen = json.loads((Dm.OUT / 'unified_frozen.json').read_text())
    res = {}
    for qset in MS_DATA:
        data, qseq, _ = MZ.QSETS[qset]
        Pq = MZ.Pa.source(data).poses(qseq)
        pr = frozen[MZ.U_PAIR[qset]]
        b = ms_rule(qset, 'own', (1,))
        tb, tl = tail_model(b['best']), tail_model(b['lead'])
        for run in ('own', '10', '30', '100', 'x10', 'x30', 'x100'):
            p = MS / 'runs' / f'{qset}_all' / run / 'ours_u.jsonl'
            if not p.exists():
                continue
            rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
            s, g, has = sg(rows)
            with np.errstate(all='ignore'):
                S, G = -np.log10(tail_p(s, tb)), -np.log10(tail_p(g, tl))
            r = {}
            for name, acc in (('A', has & (S >= 3) & (G >= 3)), ('pair', has & (s >= pr['theta']) & (g >= pr['delta']))):
                c = dict(found=0, near=0, wrong=0, distractor=0, answers=int(acc.sum()))
                for q, ok in zip(rows, acc):
                    if not ok or run.startswith('x'):
                        continue
                    T = np.asarray(q['est']).reshape(4, 4)
                    Tg = Pq[q['frame']]
                    te = float(np.linalg.norm(T[:3, 3] - Tg[:3, 3]))
                    re = float(np.degrees(np.arccos(np.clip((np.trace(Tg[:3, :3].T @ T[:3, :3]) - 1) / 2, -1, 1))))
                    c['distractor' if te > 1000 else 'found' if te <= 2 and re <= 5 else 'wrong' if te > 15
                      else 'near'] += 1
                r[name] = c
            res[f'{qset}/{run}'] = r
            print(qset, run, json.dumps(r), flush=True)
    (OUT / 'sizeA.json').write_text(json.dumps(res, indent=1))


FIXED_MAPS = {
    ('nclt', 'lm_test2'): Dm.OUT / 'nclt_diag' / 'lm_test2' / 'map',
    ('nclt', 'control_kitti00_lm_test2'): Dm.OUT / 'nclt_diag' / 'lm_test2' / 'control_kitti00_lm_test2' / 'map',
    ('mulran', 'ours_u_Riverside01'): Dm.OUT / 'mulran_xs' / 'maps' / 'ours_u' / 'ours_u_Riverside01' / 'map',
    ('mulran', 'ours_u_DCC01'): Dm.OUT / 'mulran_xs' / 'maps' / 'ours_u' / 'ours_u_DCC01' / 'map',
    ('mulran', 'ours_u_Sejong01'): Dm.OUT / 'mulran_xs' / 'maps' / 'ours_u' / 'ours_u_Sejong01' / 'map',
    **{('kitti', f'kgl_u_{q}'): Dm.OUT.parent / 'kitti_baselines' / 'sem' / 'maps' / 'ours_u' / f'u_{q}' / 'map'
       for q in ('00', '02', '05', '06', '08')}}



MODE_METHOD = {'': ('ours_u', False), 'acc': ('ours_u', True), 'final': ('ours_uf', False), 'final_acc': ('ours_uf', True),
               'accu': ('ours_u', 'dedup'), 'accr': ('ours_u', 'raw'), 'final_accr': ('ours_uf', 'raw')}

FIXED_SRC = {('nclt', 'lm_test2'): ('nclt', '2012-01-15'), ('nclt', 'control_kitti00_lm_test2'): ('kitti', '00'),
             ('mulran', 'ours_u_Riverside01'): ('mulran', 'Riverside01'), ('mulran', 'ours_u_DCC01'): ('mulran', 'DCC01'),
             ('mulran', 'ours_u_Sejong01'): ('mulran', 'Sejong01')}


def raw_fn(lcm, D, seq, kf_idx, wd):
    """raw(j): the extractor's landmarks of map keyframe j (its cache), after a check of the keyframe poses."""
    from ellipse_recog.landmarks.base import Landmarks
    K = np.load(wd / 'landmarks.npz')['keyframes']
    if len(K) != len(kf_idx) or not np.allclose(D.poses(seq)[kf_idx], K, atol=1e-6):
        raise ValueError(f'keyframes of {wd} are not the 2 m keyframes of {seq}')
    ex = lcm.m.extract

    def raw(j):
        uid = D.uid(seq, int(kf_idx[j]))
        if ex.path(uid).exists():
            return Landmarks.load(ex.path(uid))
        import lc as L                       # not in the cache: the extractor on the scan (written to the cache)
        return ex(L._frame(uid, D.scan(seq, int(kf_idx[j]))))
    return raw

def cmd_accstep(a):
    """Map-only step on a map that exists (all views), in a mode: accumulated views (section 11; default), final
    design (section 13: 'final', 'final_acc')."""
    import time
    import lc as L
    meth, accum = MODE_METHOD[a.mode]
    wd = FIXED_MAPS[(a.data, a.key)]
    out = srcdir(a.mode) / a.data / f'{a.key}.npz'
    if out.exists():
        return
    lcm = L.unified(meth, a.data)
    lcm.m.lmrule['top'] = 50
    t0 = time.perf_counter()
    lcm.load(wd)
    raw = None
    if accum == 'raw' and a.key.startswith('kgl_u_'):          # KITTI global localisation maps (kitti_baselines)
        sys.path.insert(0, str(HERE.parent / 'kitti_baselines'))
        import kitti as K
        q = a.key[len('kgl_u_'):]
        D = Dm.dataset('kitti')
        raw = raw_fn(lcm, D, q, K.map_frames(q)[K.keyframes_2m(q)], wd)
    elif accum == 'raw':
        dn, seq = FIXED_SRC[(a.data, a.key)]
        D = Dm.dataset(dn)
        raw = raw_fn(lcm, D, seq, Dm.keyframes(D.poses(seq), np.arange(D.n(seq)), 2.0), wd)
    nrun, dt = run_views(lcm.m, wd, out, tag=a.mode, accum=accum, raw=raw)
    print(f'{a.mode} {a.data} {a.key}: {nrun} views in {dt:.1f} s (load {time.perf_counter() - t0 - dt:.1f} s)', flush=True)


def cmd_mapstep(a):
    """Loop closure: build (or reuse, --lcroot) each block map of a drive, run the map-only step on its new views in one
    or more modes (comma list), delete the block map and its engine cache again (the statistics files stay)."""
    import shutil
    import time
    import lc as L
    D = Dm.dataset(a.data)
    modes = (a.mode or ('acc' if a.acc else '')).split(',')
    root = L.out_root(a.data) if a.lcroot else OUT / 'lc_rebuild' / a.data      # lcroot: the maps of the query run
    meths = {}
    for mo in modes:
        meth = MODE_METHOD[mo][0]
        if meth not in meths:
            meths[meth] = L.unified(meth, a.data)
            meths[meth].m.lmrule['top'] = 50
    builder = next(iter(meths.values()))
    log, prev, done = [], None, 0
    for b in range((D.n(a.seq) + L.BLOCK - 1) // L.BLOCK):
        key = f'ours_u_{a.seq}_b{b:03d}'
        cost = []
        wd, nkf = r = L.block_map(D, root, a.seq, b, builder, cost, prev, 'ours_u')
        if wd is None or (prev is not None and r == prev):
            prev = r
            continue
        prev = r
        for meth, lcm in meths.items():
            todo = [mo for mo in modes if MODE_METHOD[mo][0] == meth
                    and not ((srcdir(mo) if mo else SRC) / a.data / f'{key}.npz').exists()]
            if not todo:
                continue
            t0 = time.perf_counter()
            lcm.load(wd)
            t_load = time.perf_counter() - t0
            for mo in todo:
                f = (srcdir(mo) if mo else SRC) / a.data / f'{key}.npz'
                raw = None
                if MODE_METHOD[mo][1] == 'raw':
                    raw = raw_fn(lcm, D, a.seq, Dm.keyframes(D.poses(a.seq), np.arange(L.block_limit(D, a.seq, b))), wd)
                nrun, dt = run_views(lcm.m, wd, f, done, tag=a.data, accum=MODE_METHOD[mo][1], raw=raw)
                log.append(dict(map=key, mode=mo, keyframes=nkf, run=nrun,
                                build_s=cost[0]['build_s'] if cost else None, load_s=t_load, query_s=dt))
                print(f'{key} {mo}: {nkf} keyframes, {nrun} views in {dt:.1f} s', flush=True)
        done = nkf
        for c in (root / 'maps' / 'demos' / 'boreas' / 'engine').glob(f'{wd.parent.name}-*'):
            c.unlink()
        shutil.rmtree(wd.parent)
    p = OUT / f'mapstep_cost_{a.data}_{"+".join(m or "u" for m in modes)}.json'
    old = json.loads(p.read_text()) if p.exists() else []
    p.write_text(json.dumps(old + log, indent=1))


# ---- map-size study (docs/lidar_benchmarks.md part D) --------------------------------------------------------------
MS = Dm.OUT.parent / 'mapsize'
MS_DATA = {'kitti00': 'kitti', 'dcc02': 'mulran', 'nclt0204': 'nclt'}
MS_SAMPLE, MS_CHUNK = 500, 250


def ms_maps(qset, step):
    own = MS / 'parts' / f'ours_u_{MS_DATA[qset]}' / f'ours_u_{MS_DATA[qset]}_own_{qset}' / 'map'
    return own, (own if step == 'own' else MS / 'maps' / 'ours_u' / f'ours_u_{qset}_all_{step}' / 'map')


def ms_sample(qset, seed):
    """Views of the own part: sample 1 (seed 1) and sample 2 (seed 2, from the rest), 500 each (frozen rule)."""
    own, _ = ms_maps(qset, 'own')
    K = len(np.load(own / 'landmarks.npz')['keyframes'])
    s1 = np.random.default_rng(1).choice(K, min(MS_SAMPLE, K), replace=False)
    if seed == 1:
        return np.sort(s1)
    rest = np.setdiff1d(np.arange(K), s1)
    return np.sort(np.random.default_rng(2).choice(rest, min(MS_SAMPLE, len(rest)), replace=False))


def cmd_sizestep(a):
    """Map-only step of a joint map of the size study: a chunk of one view sample of the own part. Step 'own':
    all views of the own map (chunk of 250 views)."""
    import lc as L
    from ellipse_recog.methods.ours_engine import engine_cache_path
    data = MS_DATA[a.qset]
    own, wd = ms_maps(a.qset, a.step)
    lcm = L.unified('ours_u', data)
    lcm.m.lmrule['top'] = 50
    if a.step != 'own' and not engine_cache_path(wd, lcm.m.ecfg, lcm.m._map_select()).exists():
        raise SystemExit(f'no engine cache for {wd}: not built here')
    K = len(np.load(own / 'landmarks.npz')['keyframes'])
    jk = np.load(wd / 'landmarks.npz')['keyframes']
    ok = np.load(own / 'landmarks.npz')['keyframes']
    assert np.allclose(jk[:K], ok), 'the own part is not the first block of the joint map'
    sel = np.arange(K) if a.step == 'own' else ms_sample(a.qset, a.seed)
    sel = sel[a.chunk * MS_CHUNK:(a.chunk + 1) * MS_CHUNK]
    out = SRC / 'mapsize_parts' / f'{a.qset}_{a.step}_s{a.seed}_c{a.chunk}.npz'
    if out.exists() or not len(sel):
        return
    t0 = __import__('time').perf_counter()
    lcm.load(wd)
    t_load = __import__('time').perf_counter() - t0
    nrun, dt = run_views(lcm.m, wd, out, sel=sel.tolist(), tag='ms')
    print(f'{a.qset} {a.step} seed {a.seed} chunk {a.chunk}: {nrun} views in {dt:.1f} s (load {t_load:.1f} s)', flush=True)
    p = OUT / 'sizestep_cost.json'
    old = json.loads(p.read_text()) if p.exists() else []
    p.write_text(json.dumps(old + [dict(qset=a.qset, step=a.step, seed=a.seed, chunk=a.chunk, views=nrun, query_s=dt,
                                        load_s=t_load)], indent=1))


MS_OWN = {'dcc02': ('mulran', 'ours_u_DCC01'), 'nclt0204': ('nclt', 'lm_test2')}   # same landmark maps (md5)


def ms_rule(qset, step, seeds=(1, 2)):
    """Simulated rule on the views of a joint map (pooled samples), from the chunk files. Own maps of DCC02 and
    NCLT: the development map-only files (the same landmark maps)."""
    if step == 'own' and qset in MS_OWN:
        return bg(*MS_OWN[qset])
    parts = []
    for s in seeds:
        for f in sorted((SRC / 'mapsize_parts').glob(f'{qset}_{step}_s{s}_c*.npz')):
            parts.append(file_rule(np.load(f)))
    out = {c: np.concatenate([p[c] for p in parts]) for c in parts[0]}
    ok = np.isfinite(out['best'])
    return {c: v[ok] for c, v in out.items()}


def cmd_size(a):
    """Map-null rule on the size study: found / near / wrong, answers in a distractor part, out-of-map answers."""
    sys.path.insert(0, str(Dm.REPO / 'scripts' / 'mapsize'))
    import mapsize as MZ
    res = {}
    for qset in MS_DATA:
        data, qseq, mseq = MZ.QSETS[qset]
        Dq = MZ.Pa.source(data)
        Pq = Dq.poses(qseq)
        plan = json.loads((MS / 'plan.json').read_text())[f'{qset}/all']
        for step in ('own', '10', '30', '100'):
            if not (step == 'own' and qset in MS_OWN) and \
                    not list((SRC / 'mapsize_parts').glob(f'{qset}_{step}_s1_c*.npz')):
                continue
            seeds = (1,) if step == 'own' else (1, 2)
            b = ms_rule(qset, step, seeds)
            tb, tl = tail_model(b['best']), tail_model(b['lead'])
            fit = dict(views=len(b['best']), u=tb['u'], sigma=tb['sigma'], m=tb['m'], theta=level(tb),
                       lu=tl['u'], lsigma=tl['sigma'], delta=level(tl))
            if step != 'own':
                for s in (1, 2):
                    bs = ms_rule(qset, step, (s,))
                    t1, t2 = tail_model(bs['best']), tail_model(bs['lead'])
                    fit[f'seed{s}'] = dict(views=len(bs['best']), u=t1['u'], sigma=t1['sigma'], theta=level(t1),
                                           lu=t2['u'], lsigma=t2['sigma'], delta=level(t2))
            r = dict(fit=fit)
            for run in (step, f'x{step}') if step != 'own' else ('own',):
                p = MS / 'runs' / f'{qset}_all' / run / 'ours_u.jsonl'
                if not p.exists():
                    continue
                rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
                s = np.array([(-np.inf if not isinstance(q.get('lm_score'), list) or q.get('lm_pick') is None
                               else float(q['lm_score'][int(q['lm_pick'])])) for q in rows])
                g = np.array([(-np.inf if q.get('lm_margin') is None else float(q['lm_margin'])) for q in rows])
                est = [q['est'] for q in rows]
                with np.errstate(all='ignore'):
                    S = -np.log10(tail_p(s, tb))
                    G = -np.log10(tail_p(g, tl))
                acc = np.array([e is not None for e in est]) & (S >= 3) & (G >= 3)
                # place of each answer: own map (distance to the truth) or a distractor part (beyond the own box)
                found = near = wrong = dist = 0
                for q, e, ac in zip(rows, est, acc):
                    if not ac:
                        continue
                    T = np.asarray(e).reshape(4, 4)
                    if run.startswith('x'):
                        dist += 1
                        continue
                    te = float(np.linalg.norm(T[:3, 3] - Pq[q['frame']][:3, 3]))
                    Tg = Pq[q['frame']]
                    re = float(np.degrees(np.arccos(np.clip((np.trace(Tg[:3, :3].T @ T[:3, :3]) - 1) / 2, -1, 1))))
                    in_part = te > 1000.0                   # parts are placed 5 km from the own map
                    if in_part:
                        dist += 1
                    elif te <= 2.0 and re <= 5.0:
                        found += 1
                    elif te > 15.0:
                        wrong += 1
                    else:
                        near += 1
                key = 'out_of_map' if run.startswith('x') else 'in_map'
                r[key] = dict(queries=len(rows), found=found, near=near, wrong_own=wrong, in_distractor=dist,
                              answers=int(acc.sum()))
            res[f'{qset}/{step}'] = r
            print(qset, step, json.dumps(r, default=float), flush=True)
    (OUT / 'size.json').write_text(json.dumps(res, indent=1, default=float))


# ---- test sets (frozen map-null rule; offline on the stored test runs of U) ----------------------------------------
KGL_SEQS = ('00', '02', '05', '06', '08')
KGL_MAPS = Dm.OUT.parent / 'kitti_baselines' / 'sem' / 'maps' / 'ours_u'   # SemanticKITTI poses (2026-12-06 runs)
TEST_DATA = {'kgl': 'kitti', 'klc': 'kitti', 'mlc': 'mulran', 'mxs': 'mulran', 'nclt': 'nclt'}


def test_key(bench, kind, r):
    """The map of one stored test query (key of its map-only file)."""
    D = Dm.dataset(TEST_DATA[bench])
    if bench == 'nclt':
        return 'lm_test2' if kind == 'own' else 'control_kitti00_lm_test2'
    if bench == 'kgl':
        import kitti as K
        return f"kgl_u_{r['seq'] if kind == 'own' else K.CONTROL[r['seq']]}"
    if bench == 'mxs' or (bench == 'mlc' and kind == 'control'):
        return f"ours_u_{r['map']}"
    if bench in ('klc', 'mlc') and kind == 'own':
        return dict(lc_keys(D, r['seq'])).get(int(r['block']))
    if bench == 'klc':
        return last_key(D, str(r['map']))
    raise ValueError(bench)


def test_table(d, acc, sc):
    import u_test_eval as UT
    own, pos = d['own'].to_numpy(bool), d['pos'].to_numpy(bool) & d['own'].to_numpy(bool)
    te, re, R = d['te'].to_numpy(float), d['re'].to_numpy(float), d['R'].to_numpy(float)
    pose = (te <= 2.0) & (re <= 5.0)
    a = dict(positives=int(pos.sum()), place=int((acc & pos & (te <= R)).sum()), pose=int((acc & pos & pose).sum()),
             answers=int((acc & pos).sum()), wrong=int((acc & pos & (te > R)).sum()))
    b = dict(queries=int(own.sum()), found=int((acc & own & pose).sum()), wrong=int((acc & own & (te > 15.0)).sum()),
             control=int((acc & ~own).sum()))
    b['near'] = int((acc & own).sum()) - b['found'] - b['wrong']
    ra = UT.r100((te <= R)[pos], (te > R)[pos], sc[pos], int(pos.sum()))
    rb = UT.r100(own & pose, (own & (te > 15.0)) | ~own, sc, int(own.sum()))
    return dict(a=a, b=b, r100_a=ra, r100_b=rb)


def cmd_test(a):
    import u_test_eval as UT
    res = json.loads((OUT / 'test.json').read_text()) if (OUT / 'test.json').exists() else {}
    for bench in a.bench.split(','):
        data = TEST_DATA[bench]
        fs = UT.frames(bench, 'ours_u')
        d = pd.concat(fs, ignore_index=True)
        d['s'] = [(-np.inf if not isinstance(sc, list) or p is None or (isinstance(p, float) and np.isnan(p))
                   else float(sc[int(p)])) for sc, p in zip(d['lm_score'], d['lm_pick'])]
        d['g'] = pd.to_numeric(d['lm_margin'], errors='coerce').fillna(-np.inf).to_numpy()
        d['mkey'] = [test_key(bench, 'own' if o else 'control', r) for o, r in zip(d['own'], d.to_dict('records'))]
        miss = int(pd.isna(d['mkey']).sum())
        d.loc[pd.isna(d['mkey']), 'mkey'] = None
        d = d.reset_index(drop=True)
        S, G = np.zeros(len(d)), np.zeros(len(d))
        for key, idx in d[d['mkey'].notna()].groupby('mkey').groups.items():
            if src(data, key) is None:
                raise FileNotFoundError(f'no map-only file for {data} {key}')
            b = bg(data, key)
            if len(b['best']) < MIN_VIEWS:
                continue
            ii = d.index.get_indexer(idx)
            S[ii] = -np.log10(tail_p(d.loc[idx, 's'].to_numpy(float), tail_model(b['best'])))
            G[ii] = -np.log10(tail_p(d.loc[idx, 'g'].to_numpy(float), tail_model(b['lead'])))
        acc = d['est'].notna().to_numpy() & (S >= 3) & (G >= 3)
        r = test_table(d, acc, np.where(d['est'].notna().to_numpy(), np.minimum(S, G), -np.inf))
        r['maps'] = int(d['mkey'].nunique())
        r['queries_without_map'] = miss
        res[f'{bench}/map_null'] = r
        UT.COMMON = False
        res[f'{bench}/ours_u'] = {k: v for k, v in UT.table(bench, 'ours_u').items() if k != 'time'}
        UT.COMMON = True
        res[f'{bench}/ours_u_common'] = {k: v for k, v in UT.table(bench, 'ours_u').items() if k != 'time'}
        UT.COMMON = False
        try:
            res[f'{bench}/bevplace'] = {k: v for k, v in UT.table(bench, 'bevplace').items() if k != 'time'}
        except Exception as e:                       # noqa: BLE001
            res[f'{bench}/bevplace'] = dict(error=str(e)[:200])
        for k in ('map_null', 'ours_u', 'ours_u_common', 'bevplace'):
            print(bench, k, json.dumps(res[f'{bench}/{k}']), flush=True)
    (OUT / 'test.json').write_text(json.dumps(res, indent=1))


def rule_frame(bench, method, mode, min_views=None):
    """The stored test rows of a method with the map-null decision (statistics of `mode`): DataFrame with acc and the
    score min(S, G); reads the ground truth (evaluation)."""
    import u_test_eval as UT
    set_mode(mode)
    data = TEST_DATA[bench]
    d = pd.concat(UT.frames(bench, method), ignore_index=True)
    d['s'] = [(-np.inf if not isinstance(sc, list) or p is None or (isinstance(p, float) and np.isnan(p))
               else float(sc[int(p)])) for sc, p in zip(d['lm_score'], d['lm_pick'])]
    d['g'] = pd.to_numeric(d['lm_margin'], errors='coerce').fillna(-np.inf).to_numpy()
    d['mkey'] = [test_key(bench, 'own' if o else 'control', r) for o, r in zip(d['own'], d.to_dict('records'))]
    d.loc[pd.isna(d['mkey']), 'mkey'] = None
    S, G = np.zeros(len(d)), np.zeros(len(d))
    for key, idx in d[d['mkey'].notna()].groupby('mkey').groups.items():
        if src(data, key) is None:
            raise FileNotFoundError(f'no map-only file for {data} {key} (mode {mode!r})')
        b = bg(data, key)
        if len(b['best']) < (min_views or MIN_VIEWS):
            continue
        ii = d.index.get_indexer(idx)
        S[ii] = -np.log10(tail_p(d.loc[idx, 's'].to_numpy(float), tail_model(b['best'])))
        G[ii] = -np.log10(tail_p(d.loc[idx, 'g'].to_numpy(float), tail_model(b['lead'])))
    d['S'], d['G'] = S, G
    d['acc'] = d['est'].notna().to_numpy() & (S >= 3) & (G >= 3)
    d['sc'] = np.where(d['est'].notna().to_numpy(), np.minimum(S, G), -np.inf)
    return d


def cmd_final(a):
    """Task 1 tables (section 13): the final design with thresholds from the map against U with the map rule (section
    7), the baselines (stored rows) and found lost / gained per query."""
    import u_test_eval as UT
    res = json.loads((OUT / 'final.json').read_text()) if (OUT / 'final.json').exists() else {}
    for bench in a.bench.split(','):
        f = rule_frame(bench, a.method, a.mode, a.min_views)
        r = test_table(f, f['acc'].to_numpy(), f['sc'].to_numpy())
        for k in ('wall_s', 't_desc', 't_pose'):
            if k in f:
                v = pd.to_numeric(f.loc[f['own'], k], errors='coerce')
                r[f'{k}_median_ms'] = round(1e3 * float(v.median()), 1) if v.notna().any() else None
        res[f'{bench}/{a.method}'] = r
        cm, cmode = a.compare.split(':')
        u = rule_frame(bench, cm, cmode)
        key = lambda x: list(zip(x['own'], x.get('seq', pd.Series([''] * len(x))).astype(str), x['frame']))   # noqa
        pose = lambda x: x['acc'] & x['own'] & (x['te'] <= 2.0) & (x['re'] <= 5.0)                             # noqa
        A = dict(zip(key(f), pose(f)))
        B = dict(zip(key(u), pose(u)))
        common = set(A) & set(B)
        res[f'{bench}/{a.method}_vs_{cm}'] = dict(common=len(common), gained=int(sum(A[k] and not B[k] for k in common)),
                                             lost=int(sum(B[k] and not A[k] for k in common)),
                                             U_found=int(sum(B[k] for k in common)), final_found=int(sum(A[k] for k in common)))
        set_mode('')
        for m in ('bevplace', 'egonn', 'sc', 'std', 'btc', 'imlpr', 'ours_u', 'unilgl', 'unilgl_j10', 'segmap_j10', 'segmap'):
            try:
                res[f'{bench}/{m}'] = UT.table(bench, m)
            except Exception as e:                       # noqa: BLE001
                res[f'{bench}/{m}'] = dict(error=f'{type(e).__name__}: {e}'[:200])
        for k in [x for x in res if x.startswith(bench + '/')]:
            print(k, json.dumps(res[k], default=float), flush=True)
    (OUT / 'final.json').write_text(json.dumps(res, indent=1, default=float))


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
    b = sp.add_parser('mapstep')
    b.add_argument('--data', required=True, choices=('kitti', 'mulran'))
    b.add_argument('--seq', required=True)
    b.add_argument('--acc', action='store_true')
    b.add_argument('--mode', default='')
    b.add_argument('--lcroot', action='store_true', help='the block maps of the query runs (built there), deleted after')
    sp.add_parser('accdev')
    sp.add_parser('accdev2')
    b = sp.add_parser('accstep')
    b.add_argument('--data', required=True)
    b.add_argument('--key', required=True)
    b.add_argument('--mode', default='acc')
    b = sp.add_parser('sizestep')
    b.add_argument('--qset', required=True, choices=tuple(MS_DATA))
    b.add_argument('--step', required=True, choices=('own', '10', '30', '100'))
    b.add_argument('--seed', type=int, default=1)
    b.add_argument('--chunk', type=int, default=0)
    sp.add_parser('size')
    b = sp.add_parser('slstep')
    b.add_argument('--qset', required=True, choices=('k13', 'n0526'))
    b.add_argument('--variant', default='U', choices=('U', 'ccap4096'))
    b.add_argument('--step', default='own')
    b.add_argument('--seed', type=int, default=1)
    b.add_argument('--chunk', type=int, default=0)
    sp.add_parser('slrule')
    sp.add_parser('sizeA')
    b = sp.add_parser('kglstep')
    b.add_argument('--seq', required=True)
    b = sp.add_parser('final')
    b.add_argument('--bench', required=True)
    b.add_argument('--method', default='ours_uf')
    b.add_argument('--mode', default='final')
    b.add_argument('--min-views', type=int, default=0)
    b.add_argument('--compare', default='ours_u:', help='method:mode of the per-query comparison')
    b = sp.add_parser('test')
    b.add_argument('--bench', required=True, help='kgl, klc, mlc, mxs, nclt (comma list)')
    a = ap.parse_args()
    {'frames': cmd_frames, 'report': cmd_eval, 'diag': cmd_diag, 'levels': cmd_levels, 'mapstep': cmd_mapstep, 'test': cmd_test, 'sizestep': cmd_sizestep, 'size': cmd_size, 'kglstep': cmd_kglstep, 'slstep': cmd_slstep, 'final': cmd_final, 'slrule': cmd_slrule, 'sizeA': cmd_sizeA, 'accstep': cmd_accstep, 'accdev': cmd_accdev, 'accdev2': cmd_accdev2}[a.cmd](a)


if __name__ == '__main__':
    main()
