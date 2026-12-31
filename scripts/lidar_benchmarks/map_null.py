"""Decision from the map ("map null", docs/map_null.md): map statistics of the final design and its evaluation.

The rule itself (statistics per view, tail model, levels) is ``ellipse_recog.core.map_statistics``. This script runs
the map-only step (every view of a map as a query against the same map; ``run_views``) and judges stored runs. The
map-only part reads no query; the ground truth is read only by the evaluation.

  map_null.py accstep --data D --key K --mode final|final_accr     map-only step on a map on disk
  map_null.py mapstep --data D --seq S --mode final[,final_accr] --lcroot   the same on the block maps of a run
  map_null.py final --bench B [--method ours_ufa --mode final_accrw --min-views 100]   test tables (section 13, 15)
  map_null.py test --bench B     test tables of U with the map rule (section 7)
  map_null.py accdev2            development check of the accumulation row (section 15)
  map_null.py frames | diag | report | levels     development rows of U; the rule's diagnosis, LODO, levels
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
# the decision from the map (map statistics, tail model, levels) lives in src: ellipse_recog.core.map_statistics; the
# names below are those of this script before 2026-12-23
from ellipse_recog.core.map_statistics import (CANDIDATES as TOP, EPS, EXCLUSION_RADIUS as DROP, MIN_VIEWS,  # noqa: E402
                                               MIN_VIEWS_ACC,
                                               TAIL_QUANTILE as Q_TAIL, WINDOW_CORNERS as ACC_CAP,
                                               WINDOW_LENGTH as ACC_LMAX, WINDOW_MAX as ACC_MAXQ,
                                               WINDOW_STEP as ACC_STEP, level, tail_model, tail_p)
from ellipse_recog.core.map_statistics import view_statistics as file_rule  # noqa: E402
from ellipse_recog.core.map_statistics import window_keyframes as acc_views  # noqa: E402
NAMES = {'kitti': 'KITTI', 'mulran': 'MulRan', 'nclt': 'NCLT', 'spires': 'Spires'}
OWN = {'kitti': (41.75, 25.0), 'mulran': (43.375, 1.0), 'nclt': (27.75, 2.0), 'spires': (18.8, 5.0)}
SPIRES_KEYS = {s: f'{s}-objects+topview@r03-v5sub' for s in ('christ-church', 'keble-college', 'observatory-quarter')}


# ---- maps (keys of the map-only files) -----------------------------------------------------------------------------
SRC = OUT / 'src'    # map-only files of maps rebuilt here (test block maps, joint maps); same format as place_bg


MODE = {'acc': False, 'name': ''}   # map-only files and caches: '' (U), 'acc' (section 11), 'final', 'final_acc'


WINDOW_MODES = {'accw': 'acc', 'accuw': 'accu', 'final_accw': 'final_acc', 'accrw': 'accr', 'final_accrw': 'final_accr',
                'f3_accrw': 'f3_accr'}   # same files, window exclusion


def srcdir(name=None):
    """Folder of the map-only files of a mode (other than U: one folder each)."""
    name = MODE['name'] if name is None else name
    return OUT / f'src_{WINDOW_MODES.get(name, name)}'


def set_mode(name):
    MODE['name'], MODE['acc'] = name, name in ('acc', 'final_acc', 'accu', 'accr', 'final_accr', 'f3_accr')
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
    if data == 'helipr':                                 # held-out test (docs/proof/heldout_protocol.md): one map
        return [['ours_u_Town01']]
    return [[k] for k in SPIRES_KEYS.values()]


_BG = {}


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


ACC_FORM = dict(mode='final_accrw', min_views=MIN_VIEWS_ACC)   # accumulation row (section 15): raw views, window, 100 views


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
        idx, T = V[j]       # every view (the rule "at least 10 landmarks" was removed on 2026-12-31: never active)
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
                rows.append(dict(view=j, n=len(x), pos=T[:3, 3].copy(), score=sc, t=t,
                                 obj=np.asarray(d.get('lm_obj', np.full(len(sc), np.nan)), float)))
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
        rows.append(dict(view=j, n=len(allidx), pos=T[:3, 3].copy(), score=sc, t=t,
                         obj=np.asarray(d.get('lm_obj', np.full(len(sc), np.nan)), float)))
    dt = time.perf_counter() - t1
    k = 50
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, n_views=len(V), view=np.array([r['view'] for r in rows], int),
             n=np.array([r['n'] for r in rows], int), pos=np.array([r['pos'] for r in rows]).reshape(-1, 3),
             score=np.array([np.pad(r['score'], (0, k - len(r['score'])), constant_values=np.nan)
                             for r in rows]).reshape(-1, k),
             # object-only count per hypothesis (third test F, docs/map_null.md section 17)
             obj=np.array([np.pad(r['obj'], (0, k - len(r['obj'])), constant_values=np.nan)
                           for r in rows]).reshape(-1, k),
             t=np.array([np.pad(r['t'], ((0, k - len(r['t'])), (0, 0)), constant_values=np.nan)
                         for r in rows]).reshape(-1, k, 3),
             kf=z['keyframes'][:, :3, 3])
    return len(rows), dt


def sg(rows):
    s = np.array([(-np.inf if not isinstance(q.get('lm_score'), list) or q.get('lm_pick') is None
                   else float(q['lm_score'][int(q['lm_pick'])])) for q in rows])
    g = np.array([(-np.inf if q.get('lm_margin') is None else float(q['lm_margin'])) for q in rows])
    has = np.array([q['est'] is not None for q in rows])
    return s, g, has


FIXED_MAPS = {
    ('nclt', 'lm_test2'): Dm.OUT / 'nclt_diag' / 'lm_test2' / 'map',
    ('nclt', 'control_kitti00_lm_test2'): Dm.OUT / 'nclt_diag' / 'lm_test2' / 'control_kitti00_lm_test2' / 'map',
    ('mulran', 'ours_u_Riverside01'): Dm.OUT / 'mulran_xs' / 'maps' / 'ours_u' / 'ours_u_Riverside01' / 'map',
    ('mulran', 'ours_u_DCC01'): Dm.OUT / 'mulran_xs' / 'maps' / 'ours_u' / 'ours_u_DCC01' / 'map',
    ('mulran', 'ours_u_Sejong01'): Dm.OUT / 'mulran_xs' / 'maps' / 'ours_u' / 'ours_u_Sejong01' / 'map',
    ('helipr', 'ours_u_Town01'): Dm.OUT / 'helipr_xs' / 'maps' / 'ours_u' / 'ours_u_Town01' / 'map',   # held-out test
    **{('kitti', f'kgl_u_{q}'): Dm.OUT.parent / 'kitti_baselines' / 'sem' / 'maps' / 'ours_u' / f'u_{q}' / 'map'
       for q in ('00', '02', '05', '06', '08')}}


MODE_METHOD = {'': ('ours_u', False), 'acc': ('ours_u', True), 'final': ('ours_uf', False), 'final_acc': ('ours_uf', True),
               'accu': ('ours_u', 'dedup'), 'accr': ('ours_u', 'raw'), 'final_accr': ('ours_uf', 'raw'),
               # third test F (docs/map_null.md section 17): the same steps, map files with the object count (obj)
               'f3': ('ours_uf', False), 'f3_accr': ('ours_uf', 'raw')}

FIXED_SRC = {('nclt', 'lm_test2'): ('nclt', '2012-01-15'), ('nclt', 'control_kitti00_lm_test2'): ('kitti', '00'),
             ('mulran', 'ours_u_Riverside01'): ('mulran', 'Riverside01'), ('mulran', 'ours_u_DCC01'): ('mulran', 'DCC01'),
             ('mulran', 'ours_u_Sejong01'): ('mulran', 'Sejong01'), ('helipr', 'ours_u_Town01'): ('helipr', 'Town01')}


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


# ---- test sets (frozen map-null rule; offline on the stored test runs of U) ----------------------------------------
KGL_SEQS = ('00', '02', '05', '06', '08')
TEST_DATA = {'kgl': 'kitti', 'klc': 'kitti', 'mlc': 'mulran', 'mxs': 'mulran', 'nclt': 'nclt', 'helipr': 'helipr'}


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


THIRD_MODES = ('f3', 'f3_accr', 'f3_accrw')     # map files with the object count: the final design answers with F


def decide_rows(d, data, min_views, third):
    """The decision of the final-design methods on rows with s, g, est, mkey (and lm_obj, lm_pick when third): per map
    key the map statistics of the current mode; two tests (S, G >= 3), and with ``third`` the third test F
    (map_statistics.decide_f: calibrated third test Fc >= 3 from 2026-12-29). Adds S, G, O, F, Fc, acc and the score sc
    (min(S, G, Fc) with the third test, min(S, G) without). A map key without a map-only file
    raises."""
    import ellipse_recog.core.map_statistics as MS
    est = d['est'].notna().to_numpy()
    if third:
        o = np.array([MS.pick_value(v, p) for v, p in zip(d['lm_obj'], d['lm_pick'])]) if 'lm_obj' in d \
            else np.full(len(d), np.nan)
        o = np.where(est, o, 0.0)              # no estimate: refused anyway; the object count is not needed
    S, G, O, F, Fc = (np.zeros(len(d)) for _ in range(5))
    ok = np.zeros(len(d), bool)
    for key, idx in d[d['mkey'].notna()].groupby('mkey').groups.items():
        if src(data, key) is None:
            raise FileNotFoundError(f'no map-only file for {data} {key} (mode {MODE["name"]!r})')
        b = bg(data, key)
        if len(b['best']) < min_views:
            continue
        ii = d.index.get_indexer(idx)
        s_, g_ = d.loc[idx, 's'].to_numpy(float), d.loc[idx, 'g'].to_numpy(float)
        if third:
            S[ii], G[ii], O[ii], F[ii], Fc[ii], ok[ii] = MS.decide_f(s_, g_, o[ii], tail_model(b['best']),
                                                                     tail_model(b['lead']), MS.object_tail(b))
        else:
            S[ii] = -np.log10(tail_p(s_, tail_model(b['best'])))
            G[ii] = -np.log10(tail_p(g_, tail_model(b['lead'])))
            ok[ii] = (S[ii] >= 3) & (G[ii] >= 3)
    d['S'], d['G'] = S, G
    if third:
        d['O'], d['F'], d['Fc'] = O, F, Fc
    d['acc'] = est & ok
    d['sc'] = np.where(est, MS.row_score(S, G, Fc) if third else np.minimum(S, G), -np.inf)
    return d


def rule_frame(bench, method, mode, min_views=None, frames=None):
    """The test rows of a method with the map-null decision (statistics of `mode`): DataFrame with acc and the score
    min(S, G); reads the ground truth (evaluation). Modes of THIRD_MODES (map files with the object count): the
    decision of the final design with the third test F (needs lm_obj in the rows). frames: the rows (default: the
    stored rows of the method, UT.frames)."""
    import u_test_eval as UT
    set_mode(mode)
    data = TEST_DATA[bench]
    d = (frames.reset_index(drop=True).copy() if frames is not None
         else pd.concat(UT.frames(bench, method), ignore_index=True))
    d['s'] = [(-np.inf if not isinstance(sc, list) or p is None or (isinstance(p, float) and np.isnan(p))
               else float(sc[int(p)])) for sc, p in zip(d['lm_score'], d['lm_pick'])]
    d['g'] = pd.to_numeric(d['lm_margin'], errors='coerce').fillna(-np.inf).to_numpy()
    d['mkey'] = [test_key(bench, 'own' if o else 'control', r) for o, r in zip(d['own'], d.to_dict('records'))]
    d.loc[pd.isna(d['mkey']), 'mkey'] = None
    return decide_rows(d, data, min_views or MIN_VIEWS, mode in THIRD_MODES)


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
    sp.add_parser('accdev2')
    b = sp.add_parser('accstep')
    b.add_argument('--data', required=True)
    b.add_argument('--key', required=True)
    b.add_argument('--mode', default='acc')
    b = sp.add_parser('final')
    b.add_argument('--bench', required=True)
    b.add_argument('--method', default='ours_uf')
    b.add_argument('--mode', default='final')
    b.add_argument('--min-views', type=int, default=0)
    b.add_argument('--compare', default='ours_u:', help='method:mode of the per-query comparison')
    b = sp.add_parser('test')
    b.add_argument('--bench', required=True, help='kgl, klc, mlc, mxs, nclt (comma list)')
    a = ap.parse_args()
    {'frames': cmd_frames, 'report': cmd_eval, 'diag': cmd_diag, 'levels': cmd_levels, 'mapstep': cmd_mapstep,
     'test': cmd_test, 'final': cmd_final, 'accstep': cmd_accstep, 'accdev2': cmd_accdev2}[a.cmd](a)


if __name__ == '__main__':
    main()
