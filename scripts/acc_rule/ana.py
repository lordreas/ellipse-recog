"""Why the map rule of the accumulated query finds fewer answers than one fixed lead threshold (docs/proof/acc_rule.md).

Offline, stored rows and stored map-only files only; development data only:
  car  : fp_audit/dev.pkl (KITTI development drives with negatives and controls, MulRan Riverside03 loop closure and
         Riverside01 -> 03 with controls, NCLT 2012-05-26 / 08-20 with controls); single scan and accumulated query
         (stored odometry); views of the map-only files of modes final / final_accrw (as rule_gain_final.py)
  rt   : Road Trip city route and short road; single scan and accumulated query with the stored odometry
         (fp_audit/frames.pkl) and with repair A (final_f/rt_acc); views fp_audit/obj and final_f/rt_stats

  ana.py mech        mechanism tables -> OUT/mech.json
  ana.py cand        candidate rules  -> OUT/cand.json

The ground truth enters only through the stored labels and errors (evaluation).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'proof'))
import rule_gain_final as RG  # noqa: E402
from ellipse_recog.core import map_statistics as MS  # noqa: E402

MN = RG.MN
RG.W = W = Path('/home/leonard/git/ellipse-recog/data/work/demos')      # data of the main checkout
RG.FF, RG.AUD, RG.FOREST = W / 'final_f', W / 'fp_audit', W / 'f_forests_scale' / 'forest'
OUT = Path('/media/leonard/T9/ellipse-recog/acc_rule')
LEV = 3.0
PAIR_ACC = 45.375          # common fixed pair of the accumulated query (rule_gain_final.md section 4): g > 45.375
PAIR_SINGLE = (49.0, 42.0)
SETNAME = {'dev_kitti': 'KITTI', 'dev_mulran_lc': 'MulRan lc', 'dev_mulran_xs': 'MulRan xs', 'dev_nclt': 'NCLT',
           'rt_glen': 'city route', 'rt_short': 'short road'}


def lab_of(te, re_):
    return RG.labels(te, re_)


def load():
    """All development rows; columns fam, set, row (single / acc / accA), qkey, own, s, g, lab, d_map, mid."""
    out = []
    d = RG.car_dev_rows()
    d['row'] = d['row'].astype(str)
    d['lab'] = np.where(d['own'], d['lab_dev'].astype(str), 'control')
    dd = pd.read_pickle(W / 'fp_audit' / 'dev.pkl')
    q = []
    for meth in ('ours_uf', 'ours_ufa'):
        x = dd[dd['row'] == meth].reset_index(drop=True)
        q.append(x['set'] + '/' + x['seq'].astype(str) + '/' + x['frame'].astype(str) + '/' + x['own'].astype(str))
    d['qkey'] = pd.concat(q, ignore_index=True).to_numpy()
    d['d_map'] = np.nan
    out.append(d[['fam', 'set', 'row', 'qkey', 'own', 's', 'g', 'lab', 'd_map', 'mid', 'te']])
    # Road Trip, stored odometry (and single scan)
    r = RG.rt_rows()
    r = r[r['set'].isin(RG.RT_DEV)].copy()
    r['lab'] = lab_of(r['te'], r['re'])
    fr = pd.read_pickle(W / 'fp_audit' / 'frames.pkl')
    fr = fr[fr['set'].isin(RG.RT_DEV)]
    keys = []
    for meth in ('ours_uf', 'ours_ufa'):
        x = fr[(fr['row'] == meth)].reset_index(drop=True)
        keys.append(x['set'] + '/' + x['seq'].astype(str) + '/' + x['stamp'].astype('int64').astype(str))
    r['qkey'] = pd.concat(keys, ignore_index=True).to_numpy()
    out.append(r[['fam', 'set', 'row', 'qkey', 'own', 's', 'g', 'lab', 'd_map', 'mid', 'te']])
    # Road Trip, repair A (accumulated)
    rows = []
    for f in sorted((W / 'final_f' / 'rt_acc').glob('rt_*_map__*.jsonl')):
        mk = f.name.split('__')[0]
        st = {'rt_glen_map': 'rt_glen', 'rt_short_map': 'rt_short'}.get(mk)
        if st is None:
            continue
        for line in f.read_text().splitlines():
            z = json.loads(line)
            rows.append(dict(set=st, seq=z['seq'], stamp=int(z['stamp']), s=z.get('s', -np.inf), g=z.get('g', -np.inf),
                             te=z.get('te', np.inf), re=z.get('re', np.inf), d_map=z['d_map'],
                             direction=z['direction'], mk=mk))
    a = pd.DataFrame(rows)
    a['s'] = a['s'].astype(float).fillna(-np.inf)
    a['g'] = a['g'].astype(float).fillna(-np.inf)
    a['te'] = a['te'].astype(float).fillna(np.inf)
    a['re'] = a['re'].astype(float).fillna(np.inf)
    mids = [RG.file_views(f'acc:boreas:{k}', W / 'final_f' / 'rt_stats' / f'{k}_f3_accrw.npz', True, MS.MIN_VIEWS_ACC,
                          'boreas', 'rt') for k in a['mk']]
    out.append(pd.DataFrame(dict(fam='rt', set=a['set'], row='accA', qkey=a['set'] + '/' + a['seq'] + '/' +
                                 a['stamp'].astype(str), own=True, s=a['s'], g=a['g'], lab=lab_of(a['te'], a['re']),
                                 d_map=a['d_map'], mid=mids, te=a['te'])))
    MN.set_mode('')
    d = pd.concat(out, ignore_index=True)
    d['s'] = d['s'].astype(float)
    d['g'] = d['g'].astype(float)
    # out-of-map line of the city route (more than 200 m from the map drive): every answer is false
    d['oom'] = (d['fam'] == 'rt') & (d['d_map'] > 200)
    d['false'] = (~d['own']) | (d['lab'] == 'wrong')
    d['found'] = d['own'] & (d['lab'].isin(['found', 'true']))
    d['near'] = d['own'] & (d['lab'] == 'near')
    return d


def info():
    return RG.map_info()


def SG(d, inf, tq=None, kind='lomax'):
    """S, G of every row with the tail model of its map (tq: other tail start); 0 for maps that may not answer."""
    n = len(d)
    S, G, ok = np.zeros(n), np.zeros(n), np.zeros(n, bool)
    for mid, idx in d.groupby('mid').groups.items():
        if not mid:
            continue
        m = inf[mid]
        ii = d.index.get_indexer(idx)
        if not m['ok']:
            continue
        v = RG.VIEWS[mid]
        tb = m['tb'] if tq is None else MS.tail_model(v['best'], tq)
        tl = m['tl'] if tq is None else MS.tail_model(v['lead'], tq)
        S[ii] = -np.log10(MS.tail_p(d['s'].to_numpy(float)[ii], tb, kind))
        G[ii] = -np.log10(MS.tail_p(d['g'].to_numpy(float)[ii], tl, kind))
        ok[ii] = True
    return S, G, ok


def counts(d, acc):
    acc = np.asarray(acc, bool) & np.isfinite(d['s'].to_numpy(float))
    own = d['own'].to_numpy(bool)
    oom = d['oom'].to_numpy(bool)
    return dict(found=int((acc & d['found'] & ~oom).sum()), near=int((acc & d['near'] & ~oom).sum()),
                wrong=int((acc & own & (d['lab'] == 'wrong') & ~oom).sum()),
                refused=int((~acc & own & ~oom).sum()), control=int((acc & ~own).sum()),
                oom=int((acc & oom).sum()), n_oom=int(oom.sum()), n_ctl=int((~own).sum()))


def f5(c):
    return f"{c['found']} / {c['near']} / {c['wrong']} / {c['refused']} / {c['control'] + c['oom']}"


# ---- mechanism -------------------------------------------------------------------------------------------------------
def cmd_mech(a):
    d = load()
    inf = info()
    S, G, ok = SG(d, inf)
    d['S'], d['G'], d['ok'] = S, G, ok
    res = {}
    # 1. views per map, landmarks per view against queries: from the map-only files (n) where present
    # 2. calibration of the tails on real negatives: share of negatives with S >= 1, 2 and G >= 1, 2 (nominal 0.1, 0.01)
    cal = {}
    for (row, st), x in d[d['ok'] & np.isfinite(d['s'])].groupby(['row', 'set']):
        neg = x[x['false'] | x['oom']]
        fo = x[x['found']]
        e = dict(neg=len(neg), found=len(fo))
        for k in (1, 2, 2.5):
            e[f'neg_S{k}'] = float((neg['S'] >= k).mean()) if len(neg) else None
            e[f'neg_G{k}'] = float((neg['G'] >= k).mean()) if len(neg) else None
        e['neg_maxmin'] = float(np.minimum(neg['S'], neg['G']).max()) if len(neg) else None
        e['neg_maxS'] = float(neg['S'].max()) if len(neg) else None
        e['neg_maxG'] = float(neg['G'].max()) if len(neg) else None
        for nm, y in (('found', fo), ('neg', neg)):
            for c in ('S', 'G', 's', 'g'):
                e[f'{nm}_{c}_q'] = [float(v) for v in np.quantile(y[c], [0.1, 0.5, 0.9])] if len(y) else None
        cal[f'{row}/{st}'] = e
    res['calibration'] = cal
    # 3. where the map rule refuses what the fixed pair accepts (found answers): by S, by G or by both
    ref = {}
    for (row, st), x in d[d['row'].isin(['acc', 'accA']) & d['found']].groupby(['row', 'set']):
        pa = x['g'] > PAIR_ACC
        mr = x['ok'] & (x['S'] >= LEV) & (x['G'] >= LEV)
        lost = x[pa & ~mr]
        gain = x[~pa & mr]
        e = dict(found_pair=int(pa.sum()), found_map=int(mr.sum()), pair_not_map=len(lost), map_not_pair=len(gain),
                 by_S_only=int(((lost['S'] < LEV) & (lost['G'] >= LEV) & lost['ok']).sum()),
                 by_G_only=int(((lost['S'] >= LEV) & (lost['G'] < LEV) & lost['ok']).sum()),
                 by_both=int(((lost['S'] < LEV) & (lost['G'] < LEV) & lost['ok']).sum()),
                 by_few_views=int((~lost['ok']).sum()))
        # per map: the maps that hold most of the loss
        pm = lost.groupby('mid').size().sort_values(ascending=False)
        e['top_maps'] = {k: int(v) for k, v in pm.head(6).items()}
        if x['d_map'].notna().any():
            bands = [0, 5, 15, 30, 60, 200, np.inf]
            e['lost_by_dmap'] = {f'{lo}-{hi}': int(((lost['d_map'] >= lo) & (lost['d_map'] < hi)).sum())
                                 for lo, hi in zip(bands[:-1], bands[1:])}
        ref[f'{row}/{st}'] = e
    res['refusals'] = ref
    # 4. per map: tail of the views against the real negatives and the found answers of that map
    maps = {}
    for mid, x in d[d['row'].isin(['acc', 'accA', 'single']) & d['ok']].groupby('mid'):
        m = inf[mid]
        v = RG.VIEWS[mid]
        neg = x[(x['false'] | x['oom']) & np.isfinite(x['s'])]
        fo = x[x['found']]
        lb_exp = float(MS.level(m['tb'], kind='exp'))
        ll_exp = float(MS.level(m['tl'], kind='exp'))
        e = dict(V=m['V'], u_b=m['tb']['u'], sig_b=m['tb']['sigma'], m_b=m['tb']['m'], lev_b=m['lb'], lev_b_exp=lb_exp,
                 u_l=m['tl']['u'], sig_l=m['tl']['sigma'], m_l=m['tl']['m'], lev_l=m['ll'], lev_l_exp=ll_exp,
                 b_q999=float(np.quantile(v['best'], 0.999)), l_q999=float(np.quantile(v['lead'], 0.999)),
                 b_max=float(v['best'].max()), l_max=float(v['lead'].max()),
                 neg=len(neg), neg_s_q99=float(np.quantile(neg['s'], 0.99)) if len(neg) else None,
                 neg_g_q99=float(np.quantile(neg['g'], 0.99)) if len(neg) else None,
                 neg_s_max=float(neg['s'].max()) if len(neg) else None,
                 neg_g_max=float(neg['g'].max()) if len(neg) else None,
                 found=len(fo), found_s_med=float(fo['s'].median()) if len(fo) else None,
                 found_g_med=float(fo['g'].median()) if len(fo) else None,
                 rows=sorted(set(x['row'])), sets=sorted(set(x['set'])))
        maps[mid] = e
    res['maps'] = maps
    # 5. correlation of b and l in the views (joint distribution) per row type
    cor = {}
    for mid, v in RG.VIEWS.items():
        if len(v['best']) < 100:
            continue
        from scipy.stats import spearmanr
        r = spearmanr(v['best'], v['lead']).correlation
        top = v['best'] >= np.quantile(v['best'], 0.9)
        cor[mid] = dict(V=len(v['best']), spearman=float(r),
                        lead_share_top=float(np.mean(v['lead'][top] >= np.quantile(v['lead'], 0.9))))
    res['view_corr'] = cor
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'mech.json').write_text(json.dumps(res, indent=1, default=float))
    d.to_pickle(OUT / 'rows.pkl')
    print(json.dumps(res['calibration'], indent=1, default=float))
    print(json.dumps(res['refusals'], indent=1, default=float))


# ---- candidates ------------------------------------------------------------------------------------------------------
def view_SG(mid, inf):
    """S and G of every view of a map under the map's own tails (in-sample), for the joint statistic."""
    m, v = inf[mid], RG.VIEWS[mid]
    return -np.log10(MS.tail_p(v['best'], m['tb'])), -np.log10(MS.tail_p(v['lead'], m['tl']))


def joint_level(mid, inf, eps=1e-3, cache={}):
    """Joint form: T = min(S, G); the tail model of T over the map's views (same model: 90 % value, Lomax); the level
    of T at eps. The rule S >= 3 and G >= 3 bounds the joint rate by 1e-3 from above; this form sets the joint rate."""
    if mid not in cache:
        Sv, Gv = view_SG(mid, inf)
        t = MS.tail_model(np.minimum(Sv, Gv))
        cache[mid] = (float(MS.level(t, eps)), t)
    return cache[mid]


def rules(d, inf):
    """Answers of every candidate (boolean columns)."""
    est = np.isfinite(d['s'].to_numpy(float))
    S, G, ok = d['S'].to_numpy(), d['G'].to_numpy(), d['ok'].to_numpy(bool)
    out = {}
    out['a map rule'] = est & ok & (S >= LEV) & (G >= LEV)
    out['b fixed lead pair'] = est & (d['g'].to_numpy(float) > PAIR_ACC)
    out['G lead test only'] = est & ok & (G >= LEV)
    # joint statistic min(S, G) with its own tail over the views
    T = np.minimum(S, G)
    jl = np.array([joint_level(m, inf)[0] if (m and inf[m]['ok']) else np.inf for m in d['mid']])
    out['J joint min(S,G) tail'] = est & ok & (T >= jl)
    d['jl'] = jl
    # tail form variants (conservativeness of the fit)
    for tq in (0.8, 0.95):
        S2, G2, ok2 = SG(d, inf, tq=tq)
        out[f'T tail start {tq}'] = est & ok2 & (S2 >= LEV) & (G2 >= LEV)
    S3, G3, ok3 = SG(d, inf, kind='exp')
    out['E plug-in exponential tail'] = est & ok3 & (S3 >= LEV) & (G3 >= LEV)
    # minimum of views: 20 instead of 100 for the accumulated statistics
    return out


def cmd_cand(a):
    d = pd.read_pickle(OUT / 'rows.pkl')
    MN.set_mode('')
    # views again (rows.pkl holds the map ids only)
    load_views_only(d)
    inf = info()
    res = {}
    for row in ('single', 'acc', 'accA'):
        x = d[d['row'] == row].copy()
        rr = rules(x, inf)
        for nm, acc in rr.items():
            for st, idx in x.groupby('set').groups.items():
                ii = x.index.get_indexer(idx)
                res.setdefault(f'{row}/{nm}', {})[st] = counts(x.iloc[ii], acc[ii])
        x['acc_a'] = rr['a map rule']
        if row == 'single':
            single = x.set_index('qkey')['acc_a']
    # union: single scan first (map rule), the accumulated query only where the single scan refuses
    for row in ('acc', 'accA'):
        x = d[d['row'] == row].copy()
        sg = x['qkey'].map(single)
        if sg.isna().any():
            print(row, 'queries without a single-scan row', int(sg.isna().sum()), flush=True)
        y = d[d['row'] == 'single'].set_index('qkey').reindex(x['qkey'])
        rr = rules(x, inf)
        acc_s = sg.fillna(False).to_numpy(bool)
        for nm in ('a map rule', 'J joint min(S,G) tail'):
            for st, idx in x.groupby('set').groups.items():
                ii = x.index.get_indexer(idx)
                # union: answer of the single scan where it answers (its own label), else that of the accumulated row
                lab_s = y['lab'].to_numpy()[ii]
                xs = x.iloc[ii].copy()
                use_s = acc_s[ii]
                xs['lab'] = np.where(use_s, lab_s, xs['lab'])
                xs['found'] = xs['own'] & xs['lab'].isin(['found', 'true'])
                xs['near'] = xs['own'] & (xs['lab'] == 'near')
                xs['s'] = np.where(use_s, 1.0, xs['s'])
                res.setdefault(f'{row}/U union single then {nm}', {})[st] = counts(xs, use_s | rr[nm][ii])
    (OUT / 'cand.json').write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(f'{k:55s}', ' | '.join(f'{SETNAME[s]}: {f5(c)}' for s, c in v.items()))


def load_views_only(d):
    """Fill RG.VIEWS for the map ids of the rows (as load does)."""
    for mid in d['mid'].unique():
        if not mid or mid in RG.VIEWS:
            continue
        row, data, key = mid.split(':', 2)
        if data == 'boreas':
            if row == 'single':
                RG.file_views(mid, W / 'fp_audit' / 'obj' / f'{key}_views.npz', False, MS.MIN_VIEWS, 'boreas', 'rt',
                              obj_split=True)
            else:
                RG.file_views(mid, W / 'final_f' / 'rt_stats' / f'{key}_f3_accrw.npz', True, MS.MIN_VIEWS_ACC,
                              'boreas', 'rt')
        else:
            RG.car_views(data, row, key)
    MN.set_mode('')


# ---- candidate X: the own place of an accumulated view extends ahead along the map path --------------------------
def window_both(ahead):
    """map_statistics.window_keyframes plus the map keyframes at 10, 20, ... m of path *after* keyframe j up to
    `ahead` m (the window mirrored ahead). Used only by view_statistics(window=True) here (offline)."""
    base = MS.window_keyframes

    def f(kf_pos, j):
        out = base(kf_pos, j)
        if ahead <= 0:
            return out
        path = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(kf_pos, axis=0), axis=1))]
        mark = MS.WINDOW_STEP
        for k in range(j + 1, len(kf_pos)):
            dd = path[k] - path[j]
            if dd > ahead + 1e-9:
                break
            if dd >= mark:
                out.append(k)
                mark += MS.WINDOW_STEP
        return out
    return f


def file_ahead(f, ahead, cache={}):
    if (f, ahead) not in cache:
        base = MS.window_keyframes
        MS.window_keyframes = window_both(ahead)
        try:
            cache[(f, ahead)] = MS.view_statistics(np.load(f), window=True)
        finally:
            MS.window_keyframes = base
    return cache[(f, ahead)]


def views_ahead(mid, ahead, cache={}):
    """best / lead of the views of one accumulated map with the exclusion extended `ahead` m along the map path.
    Read from the map-only files directly (no rule cache is read or written)."""
    ck = (mid, ahead)
    if ck in cache:
        return cache[ck]
    row, data, key = mid.split(':', 2)
    if data == 'boreas':
        files = [W / 'final_f' / 'rt_stats' / f'{key}_f3_accrw.npz']
    else:
        MN.set_mode('final_accrw')
        g = next(g for g in MN.groups(data) if key in g)
        files = [MN.src(data, k) for k in g[:g.index(key) + 1]]
        MN.set_mode('')
    vs = [file_ahead(str(f), ahead) for f in files]
    best = np.concatenate([v['best'] for v in vs])
    lead = np.concatenate([v['lead'] for v in vs])
    ok = np.isfinite(best)
    cache[ck] = (best[ok], lead[ok])
    return cache[ck]


def cmd_ahead(a):
    d = pd.read_pickle(OUT / 'rows.pkl')
    load_views_only(d)
    inf = info()
    res = {}
    for ahead in [float(x) for x in a.ahead.split(',')]:
        for row in ('acc', 'accA'):
            x = d[d['row'] == row].copy()
            S, G = np.zeros(len(x)), np.zeros(len(x))
            ok = np.zeros(len(x), bool)
            lev = {}
            for mid, idx in x.groupby('mid').groups.items():
                if not mid or not inf[mid]['ok']:
                    continue
                b, l = views_ahead(mid, ahead) if ahead > 0 else (RG.VIEWS[mid]['best'], RG.VIEWS[mid]['lead'])
                if len(b) < MS.MIN_VIEWS_ACC:
                    continue
                tb, tl = MS.tail_model(b), MS.tail_model(l)
                lev[mid] = (float(MS.level(tb)), float(MS.level(tl)), len(b))
                ii = x.index.get_indexer(idx)
                S[ii] = -np.log10(MS.tail_p(x['s'].to_numpy(float)[ii], tb))
                G[ii] = -np.log10(MS.tail_p(x['g'].to_numpy(float)[ii], tl))
                ok[ii] = True
            acc = np.isfinite(x['s'].to_numpy(float)) & ok & (S >= LEV) & (G >= LEV)
            neg = (x['false'] | x['oom']).to_numpy() & np.isfinite(x['s'].to_numpy(float)) & ok
            for st, idx in x.groupby('set').groups.items():
                ii = x.index.get_indexer(idx)
                c = counts(x.iloc[ii], acc[ii])
                nn = neg[ii]
                c['neg_max_minSG'] = float(np.minimum(S[ii], G[ii])[nn].max()) if nn.any() else None
                res.setdefault(f'{row}/X ahead {ahead:g}', {})[st] = c
            res.setdefault('levels', {})[f'{row}/{ahead:g}'] = {k: v for k, v in lev.items()
                                                                 if 'b0' not in k or k.endswith(('b015', 'b097'))}
    old = json.loads((OUT / 'ahead.json').read_text()) if (OUT / 'ahead.json').exists() else {}
    old.update(res)
    (OUT / 'ahead.json').write_text(json.dumps(old, indent=1))
    for k, v in res.items():
        if k == 'levels':
            continue
        print(f'{k:28s}', ' | '.join(f"{SETNAME[s]}: {f5(c)} (max {c['neg_max_minSG'] or 0:.2f})" for s, c in v.items()),
              flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['mech', 'cand', 'ahead'])
    ap.add_argument('--ahead', default='0,30,60,100')
    a = ap.parse_args()
    {'mech': cmd_mech, 'cand': cmd_cand, 'ahead': cmd_ahead}[a.cmd](a)
