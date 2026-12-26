"""What the map rule buys over one fixed pair of thresholds, on the final design (docs/proof/rule_gain_final.md;
analysis A1 of the simulated review, findings F11 and F2). Offline, on stored rows only: no method run, no GPU.

Rules, all on the stored count s and lead g of every query (two-test design, stored odometry):
  (a) map     the map rule as stored: S = -log10 P_b(s), G = -log10 P_l(g) from the tail model of the map's own views;
              answer if S >= 3 and G >= 3 and the map has at least 20 (single) / 100 (accumulated) views
  (b) pair    one fixed pair for all maps: answer if s > a and g > b; (a, b) = the pair with the most found answers at
              0 false answers on the development data (one pair for the single scan, one for the accumulated query)
  (b')        the same, one pair per family (car / Road Trip / forest), each chosen on the development data of the
              family
  (c) rank    rank form: p = (1 + views at or above x) / (V + 1) for s and g, answer if both <= 1e-3; a map with fewer
              than 999 views cannot answer
  (d) thin    the tail model of (a) fitted on one view per 30 m of route (views in map order, a view is kept when the
              path from the last kept view is at least 30 m); same eligibility as (a)

  rule_gain_final.py run      tables and per-map thresholds; OUT/result.json, OUT/tables.md (small files)

Inputs (read only): data/work/demos/final_f/rows (car rows, stored decision), data/work/demos/fp_audit/frames.pkl
(map keys, Road Trip rows), fp_audit/dev.pkl (car development rows), fp_audit/obj (Road Trip single-scan views),
final_f/rt_stats (Road Trip accumulated views), map_null map-only files (car views), f_forests_scale/forest (forest
rows and views), the calibration rows on the T9 disk (distance to the map, joint-map rows) and scale_lookup/null
(joint-map views). The ground truth enters only through the stored labels and errors (evaluation).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
os.environ.setdefault('KITTI_POSES', 'semantic')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
for p in ('lidar_benchmarks', 'baseline_scale', 'spires', 'final_f'):
    sys.path.insert(0, str(ROOT / 'scripts' / p))
import map_null as MN  # noqa: E402
from ellipse_recog.core import map_statistics as MS  # noqa: E402

W = ROOT / 'data' / 'work' / 'demos'
FF = W / 'final_f'
AUD = W / 'fp_audit'
FOREST = W / 'f_forests_scale' / 'forest'
CAL = Path('/media/leonard/T9/ellipse-recog/calibration')
OUT = W / 'rule_gain_final'
EPS = 1e-3
LEV = -np.log10(EPS)
THIN = 30.0
CAR = ('kgl', 'klc', 'mlc', 'mxs', 'nclt', 'sejong')
CAR_DATA = {'kgl': 'kitti', 'klc': 'kitti', 'mlc': 'mulran', 'mxs': 'mulran', 'nclt': 'nclt', 'sejong': 'mulran'}
DEV_DATA = {'dev_kitti': 'kitti', 'dev_mulran_lc': 'mulran', 'dev_mulran_xs': 'mulran', 'dev_nclt': 'nclt'}
MODE = {'single': ('final', MS.MIN_VIEWS), 'acc': ('final_accrw', MS.MIN_VIEWS_ACC)}
METH = {'single': 'ours_uf', 'acc': 'ours_ufa'}
RT_DEV = ('rt_short', 'rt_glen')
RULES = ('a', 'b', 'b2', 'c', 'd')

MISSING = set()     # map keys without map-only file (no answer under rules a, c, d)
VIEWS = {}          # map id -> dict(best, lead, pos, minv, data, fam)


# ---- labels ---------------------------------------------------------------------------------------------------------
def labels(te, re_):
    te, re_ = np.asarray(te, float), np.asarray(re_, float)
    with np.errstate(invalid='ignore'):
        return np.where((te <= 2) & (re_ <= 5), 'found', np.where(te <= 15, 'near', 'wrong'))


# ---- views ----------------------------------------------------------------------------------------------------------
def thin_mask(pos, step=THIN):
    """One view per `step` m of route: views in map order, kept when the path since the last kept view >= step."""
    if not len(pos):
        return np.zeros(0, bool)
    d = np.r_[0.0, np.hypot(*np.diff(pos[:, :2], axis=0).T)]
    keep = np.zeros(len(pos), bool)
    keep[0], acc = True, 0.0
    for i in range(1, len(pos)):
        acc += d[i]
        if acc >= step:
            keep[i], acc = True, 0.0
    return keep


def add_views(mid, best, lead, pos, minv, data, fam):
    ok = np.isfinite(best)
    VIEWS[mid] = dict(best=np.asarray(best, float)[ok], lead=np.asarray(lead, float)[ok],
                      pos=np.asarray(pos, float)[ok], minv=minv, data=data, fam=fam)


def car_views(data, row, key):
    """The views of a car map as map_null.bg builds them (the map and the earlier maps of its group), with the view
    positions from the map-only files (for the thinning). Checked against bg."""
    mid = f'{row}:{data}:{key}'
    if mid in VIEWS:
        return mid
    if mid in MISSING:
        return ''
    mode, minv = MODE[row]
    if MN.MODE['name'] != mode:
        MN.set_mode(mode)
    g = next((g for g in MN.groups(data) if key in g), None)
    if g is None:                     # no map-only file of this mode (map_null.scored: no answer)
        MISSING.add(mid)
        return ''
    best, lead, pos = [], [], []
    for k in g[:g.index(key) + 1]:
        r = MN.file_rule_cached(data, k)
        z = np.load(MN.src(data, k))
        if len(z['pos']) != len(r['best']):
            raise ValueError(f'{mid}: {k} views {len(z["pos"])} against rule {len(r["best"])}')
        best.append(r['best']), lead.append(r['lead']), pos.append(z['pos'])
    best, lead, pos = np.concatenate(best), np.concatenate(lead), np.concatenate(pos)
    b = MN.bg(data, key)
    ok = np.isfinite(best)
    if not (np.array_equal(best[ok], b['best']) and np.array_equal(lead[ok], b['lead'])):
        raise ValueError(f'{mid}: views differ from map_null.bg')
    add_views(mid, best, lead, pos, minv, data, 'car')
    return mid


def file_views(mid, path, window, minv, data, fam, obj_split=False):
    if mid in VIEWS:
        return mid
    z = dict(np.load(path))
    if obj_split:
        z['obj'] = z['split'][..., 1]
    v = MS.view_statistics(z, window=window)
    add_views(mid, v['best'], v['lead'], z['pos'], minv, data, fam)
    return mid


# ---- rows -----------------------------------------------------------------------------------------------------------
def frame(**cols):
    d = pd.DataFrame(cols)
    for c, v in (('direction', ''), ('line', ''), ('dev', False), ('sub', '')):
        if c not in d:
            d[c] = v
    return d


def car_rows():
    """Car test rows (final_f rows: stored decision acc, label lab2, stored S, G) with the map keys of fp_audit
    frames (final_f rows of Sejong carry the key 'other' for both control maps) and the distance to the map of the
    calibration rows (car outside the map)."""
    with open(AUD / 'frames.pkl', 'rb') as fh:
        fr = pickle.load(fh)
    out = []
    for row, meth in METH.items():
        for st in CAR:
            d = pd.read_parquet(FF / 'rows' / f'{st}_{meth}3.parquet')
            f = fr[(fr['set'] == st) & (fr['row'] == meth)][['seq', 'frame', 'own', 'mkey', 's', 'g']].copy()
            f['seq'] = f['seq'].str.split('_').str[0]       # Sejong: part names of rows.ours_sejong
            d = d.merge(f.rename(columns={'mkey': 'mk', 's': 's_f', 'g': 'g_f'}), on=['seq', 'frame', 'own'],
                        how='left', validate='one_to_one')
            nok = d['mk'].isna()
            if (nok & np.isfinite(d['s'])).any() or (nok & d['acc']).any() or not np.array_equal(
                    np.nan_to_num(d['s'], neginf=-1), np.nan_to_num(d['s_f'], neginf=-1)):
                raise ValueError(f'{st}/{meth}: rows and frames differ')
            c = pd.read_parquet(CAL / 'rows' / f'car_{st}_{meth}.parquet')[['seq', 'frame', 'kind', 'dmin']]
            c['own'] = c['kind'] == 'own'
            c['seq'] = c['seq'].astype(str).str.split('_').str[0]
            d = d.merge(c[['seq', 'frame', 'own', 'dmin']], on=['seq', 'frame', 'own'], how='left',
                        validate='one_to_one')
            print(st, meth, 'own rows without distance to the map', int((d['own'] & d['dmin'].isna()).sum()), flush=True)
            mids = [car_views(CAR_DATA[st], row, k) if isinstance(k, str) else '' for k in d['mk']]
            lim = 50.0 if row == 'single' else 120.0
            line = np.where(~d['own'], 'car control', np.where(d['dmin'] > lim, 'car outside the map', ''))
            out.append(frame(fam='car', row=row, set=st, own=d['own'].to_numpy(bool), s=d['s'].to_numpy(float),
                             g=d['g'].to_numpy(float), te=d['te'].to_numpy(float), re=d['re'].to_numpy(float),
                             mid=mids, acc_st=d['acc'].to_numpy(bool), lab_st=d['lab2'].to_numpy(),
                             S_st=d['S'].to_numpy(float), G_st=d['G'].to_numpy(float), line=line,
                             dmin=d['dmin'].to_numpy(float)))
    return pd.concat(out, ignore_index=True)


def car_dev_rows():
    d = pd.read_pickle(AUD / 'dev.pkl')
    out = []
    for row, meth in METH.items():
        x = d[d['row'] == meth].reset_index(drop=True)
        mids = [car_views(DEV_DATA[s], row, k) if isinstance(k, str) and k != 'nan' else '' for s, k in
                zip(x['set'], x['mkey'])]
        lab = np.where(x['lab_dev'] == 'true', 'found', x['lab_dev'])
        out.append(frame(fam='car', row=row, set=x['set'].to_numpy(), own=x['own'].to_numpy(bool),
                         s=x['s'].to_numpy(float), g=x['g'].to_numpy(float), te=x['te'].to_numpy(float),
                         re=np.nan, mid=mids, acc_st=x['acc'].to_numpy(bool),
                         lab_st=np.where(x['acc'], np.where(x['own'], lab, 'control'), 'none'),
                         S_st=x['S'].to_numpy(float), G_st=x['G'].to_numpy(float), dev=True, lab_dev=lab))
    return pd.concat(out, ignore_index=True)


def rt_rows():
    with open(AUD / 'frames.pkl', 'rb') as fh:
        fr = pickle.load(fh)
    out = []
    for row, meth in METH.items():
        x = fr[fr['set'].str.startswith('rt_') & (fr['row'] == meth) & (fr['set'] != 'rt_farm_control_full')]
        x = x.reset_index(drop=True)
        mids = []
        for k in x['mkey']:
            if row == 'single':
                key = 'rt_freeway_map' if k == 'rt_farm_control' else k     # farm drives on the freeway map
                mids.append(file_views(f'single:boreas:{key}', AUD / 'obj' / f'{key}_views.npz', False, MS.MIN_VIEWS,
                                       'boreas', 'rt', obj_split=True))
            else:
                mids.append(file_views(f'acc:boreas:{k}', FF / 'rt_stats' / f'{k}_f3_accrw.npz', True,
                                       MS.MIN_VIEWS_ACC, 'boreas', 'rt'))
        line = np.where(x['set'] == 'rt_farm_control', np.where(x['d_map'] > 200, 'rt farm on freeway map', ''),
                        np.where((x['set'] == 'rt_glen') & (x['d_map'] > 200), 'rt city route > 200 m', ''))
        out.append(frame(fam='rt', row=row, set=x['set'].to_numpy(), own=x['own'].to_numpy(bool),
                         s=x['s'].to_numpy(float), g=x['g'].to_numpy(float), te=x['te'].to_numpy(float),
                         re=x['re'].to_numpy(float), mid=mids, acc_st=x['acc'].to_numpy(bool),
                         lab_st=np.where(x['acc'] & ~x['own'], 'control', x['lab']), S_st=x['S'].to_numpy(float),
                         G_st=x['G'].to_numpy(float), direction=x['direction'].to_numpy(), line=line,
                         dev=x['set'].isin(RT_DEV).to_numpy(), d_map=x['d_map'].to_numpy(float)))
    return pd.concat(out, ignore_index=True)


def forest_rows():
    import forest_mapnull as F
    import forest_mapnull_table as T
    stored = F.OUT.parent / 'forest_final'
    out = []
    groups = [('forest Venman test', T.WP_TEST, False), ('forest DigiForests test', T.DF_TEST, False),
              ('forest Venman dev', ['wp:q04_m03'], True), ('forest DigiForests dev', ['df:c1_2023-10'], True)]
    for name, pairs, dev in groups:
        for p in pairs:
            fn = p.replace(':', '_')
            rows = [json.loads(x) for x in (FOREST / f'{fn}.jsonl').read_text().splitlines()]
            old = [json.loads(x) for x in (stored / f'{fn}.jsonl').read_text().splitlines()]
            meta = json.loads((stored / f'{fn}.meta.json').read_text())
            mid = file_views(f'single:forest:{meta["map"]}', FOREST / 'mapstep' / f'{meta["map"]}.npz', False,
                             MS.MIN_VIEWS, 'forest', 'forest')
            out.append(frame(fam='forest', row='single', set=name, sub=p, own=True,
                             s=[r.get('s', -np.inf) for r in rows], g=[r.get('g', -np.inf) for r in rows],
                             te=[r.get('te', np.nan) for r in rows], re=[r.get('re', np.nan) for r in rows],
                             mid=mid, acc_st=[bool(r.get('answer', False)) for r in old], lab_st='',
                             S_st=np.nan, G_st=np.nan, dev=dev))
    return pd.concat(out, ignore_index=True)


def joint_rows():
    d = pd.read_parquet(CAL / 'rows' / 'joint.parquet')
    mids = [file_views(f'single:{dt}:joint_{q}', W / 'scale_lookup' / 'null' / f'{q}_q256.npz', False, MS.MIN_VIEWS,
                       dt, 'joint') for q, dt in zip(d['qset'], d['data'])]
    s = np.where(d['has'], d['s'], -np.inf)
    return frame(fam='joint', row='single', set=np.where(d['dev'], 'joint maps dev', 'joint maps test'), own=False,
                 s=s, g=np.where(d['has'], d['g'], -np.inf), te=np.nan, re=np.nan, mid=mids,
                 acc_st=(d['has'] & (d['S'] >= LEV) & (d['G'] >= LEV)).to_numpy(bool), lab_st='',
                 S_st=d['S'].to_numpy(float), G_st=d['G'].to_numpy(float),
                 line=np.where(d['dev'], 'joint maps dev', 'joint maps test'), dev=d['dev'].to_numpy(bool))


# ---- rules ----------------------------------------------------------------------------------------------------------
def rank_p(x, smp):
    smp = np.sort(smp)
    V = len(smp)
    return (V - np.searchsorted(smp, x, 'left') + 1) / (V + 1)


def rank_threshold(smp):
    """Values above this pass the rank test at EPS (None: the map cannot pass)."""
    V = len(smp)
    k = int(np.floor(EPS * (V + 1) + 1e-9)) - 1          # views allowed at or above x
    if k < 0:
        return None
    return float(np.sort(smp)[::-1][k]) if k < V else -np.inf


def map_info():
    info = {}
    for mid, v in VIEWS.items():
        V = len(v['best'])
        r = dict(V=V, ok=V >= v['minv'], data=v['data'], fam=v['fam'])
        if V:
            tb, tl = MS.tail_model(v['best']), MS.tail_model(v['lead'])
            r.update(tb=tb, tl=tl, lb=float(MS.level(tb)), ll=float(MS.level(tl)))
            k = thin_mask(v['pos'])
            r['Vt'] = int(k.sum())
            tbt, tlt = MS.tail_model(v['best'][k]), MS.tail_model(v['lead'][k])
            r.update(tbt=tbt, tlt=tlt, lbt=float(MS.level(tbt)), llt=float(MS.level(tlt)))
            r['rank_ok'] = V + 1 >= 1 / EPS
            r['rb'], r['rl'] = rank_threshold(v['best']), rank_threshold(v['lead'])
        info[mid] = r
    return info


def decide(d, info):
    """S, G and the answer of rules a, c, d per row; columns acc_a, acc_c, acc_d, S, G."""
    n = len(d)
    S, G = np.zeros(n), np.zeros(n)
    acc = {r: np.zeros(n, bool) for r in ('a', 'c', 'd')}
    est = np.isfinite(d['s'].to_numpy(float))
    for mid, idx in d.groupby('mid').groups.items():
        if not mid:
            continue
        m = info[mid]
        ii = d.index.get_indexer(idx)
        if not m['ok']:
            continue
        s, g = d['s'].to_numpy(float)[ii], d['g'].to_numpy(float)[ii]
        S[ii] = -np.log10(MS.tail_p(s, m['tb']))
        G[ii] = -np.log10(MS.tail_p(g, m['tl']))
        acc['a'][ii] = (S[ii] >= LEV) & (G[ii] >= LEV)
        St = -np.log10(MS.tail_p(s, m['tbt']))
        Gt = -np.log10(MS.tail_p(g, m['tlt']))
        acc['d'][ii] = (St >= LEV) & (Gt >= LEV)
        if m['rank_ok']:
            v = VIEWS[mid]
            acc['c'][ii] = (rank_p(s, v['best']) <= EPS) & (rank_p(g, v['lead']) <= EPS)
    d = d.copy()
    d['S'], d['G'] = S, G
    for r in acc:
        d[f'acc_{r}'] = acc[r] & est
    return d


def best_pair(s, g, found, false):
    """The pair (a, b) with the most found answers at 0 false answers: answer if s > a and g > b. Exact over the
    frontier: for each b in {-inf} and the leads of the false rows, a = largest count of a false row with g > b."""
    fs, fg = s[false], g[false]
    cands = np.r_[-np.inf, np.unique(fg)]
    best = None
    for b in cands:
        m = fg > b
        a = fs[m].max() if m.any() else -np.inf
        nf = int((found & (s > a) & (g > b)).sum())
        if best is None or nf > best[0] or (nf == best[0] and b > best[2]):
            best = (nf, float(a), float(b))
    return dict(found=best[0], a=best[1], b=best[2])


def dev_outcome(d):
    """found / false of the development rows (any rule): found and false labels at the pick, for every answered
    row."""
    lab = np.where(d['dev_lab'].astype(str) != '', d['dev_lab'], labels(d['te'], d['re']))
    own = d['own'].to_numpy(bool)
    found = own & (lab == 'found')
    false = (~own) | (lab == 'wrong')
    return found, false


# ---- tables ---------------------------------------------------------------------------------------------------------
def counts(d, acc):
    own = d['own'].to_numpy(bool)
    lab = labels(d['te'], d['re'])
    if 'dev_lab' in d:
        lab = np.where(d['dev_lab'].astype(str) != '', d['dev_lab'], lab)
    return dict(n=int(own.sum()), found=int((acc & own & (lab == 'found')).sum()),
                near=int((acc & own & (lab == 'near')).sum()), wrong=int((acc & own & (lab == 'wrong')).sum()),
                control=int((acc & ~own).sum()), nctl=int((~own).sum()), answers=int(acc.sum()))


def check_a(d):
    """Rule (a) against the stored decision: answers equal on every row; S and G equal on every row the map rule
    scores (maps with enough views)."""
    res = {}
    for key, g in d.groupby(['fam', 'row', 'set']):
        k = '/'.join(key)
        eq = int((g['acc_a'] == g['acc_st']).sum())
        sc = g['S_st'].notna() & np.isfinite(g['s'])
        dS = float(np.max(np.abs(g.loc[sc, 'S'] - g.loc[sc, 'S_st']))) if sc.any() else None
        dG = float(np.max(np.abs(g.loc[sc, 'G'] - g.loc[sc, 'G_st']))) if sc.any() else None
        res[k] = dict(rows=len(g), equal=eq, answers_stored=int(g['acc_st'].sum()), answers_a=int(g['acc_a'].sum()),
                      max_dS=dS, max_dG=dG)
    return res


def cmd_run(a):
    OUT.mkdir(parents=True, exist_ok=True)
    parts = [car_rows(), car_dev_rows(), rt_rows(), forest_rows(), joint_rows()]
    MN.set_mode('')
    d = pd.concat(parts, ignore_index=True)
    if 'lab_dev' in d:
        d['dev_lab'] = d['lab_dev'].fillna('')
    else:
        d['dev_lab'] = ''
    print('rows', len(d), 'maps', len(VIEWS), flush=True)
    info = map_info()
    d = decide(d, info)
    chk = check_a(d)
    # (b) one pair for each row type on all development data; (b') one per family
    est = np.isfinite(d['s'].to_numpy(float))
    pairs = {}
    for row in ('single', 'acc'):
        dv = d[d['dev'] & (d['row'] == row) & est & (d['fam'] != 'joint')]
        fo, fa = dev_outcome(dv)
        pairs[row] = dict(best_pair(dv['s'].to_numpy(float), dv['g'].to_numpy(float), fo, fa),
                          dev_rows=len(dv), dev_false=int(fa.sum()), dev_found=int(fo.sum()))
        for fam in ('car', 'rt', 'forest'):
            x = dv[dv['fam'] == fam]
            if not len(x):
                continue
            fo, fa = dev_outcome(x)
            pairs[f'{row}/{fam}'] = dict(best_pair(x['s'].to_numpy(float), x['g'].to_numpy(float), fo, fa),
                                         dev_rows=len(x), dev_false=int(fa.sum()), dev_found=int(fo.sum()))
    s, g = d['s'].to_numpy(float), d['g'].to_numpy(float)
    pa = np.array([pairs[r]['a'] for r in d['row']])
    pb = np.array([pairs[r]['b'] for r in d['row']])
    d['acc_b'] = est & (s > pa) & (g > pb)
    fam2 = np.where(d['fam'] == 'joint', 'car', d['fam'])         # joint maps: car scans
    pa2 = np.array([pairs[f'{r}/{f}']['a'] for r, f in zip(d['row'], fam2)])
    pb2 = np.array([pairs[f'{r}/{f}']['b'] for r, f in zip(d['row'], fam2)])
    d['acc_b2'] = est & (s > pa2) & (g > pb2)
    # outcome tables
    tab = {}

    def put(key, x):
        tab[key] = {r: counts(x, x[f'acc_{r}'].to_numpy(bool)) for r in RULES}
        tab[key]['stored'] = counts(x, x['acc_st'].to_numpy(bool))
        tab[key]['maps'] = int(x['mid'].nunique())
        tab[key]['rows'] = len(x)
        mm = [info[m] for m in x['mid'].unique() if m]
        tab[key]['maps_no_rank'] = int(sum(1 for m in mm if m['ok'] and not m['rank_ok']))
        tab[key]['maps_few_views'] = int(sum(1 for m in mm if not m['ok']))
        tab[key]['rows_no_rank'] = int(x['mid'].map(lambda m: bool(m) and info[m]['ok'] and not info[m]['rank_ok']).sum())
    for (fam, row, st), x in d.groupby(['fam', 'row', 'set']):
        if st == 'rt_farm_control':            # farm drives on the freeway map: only the line > 200 m below
            continue
        if fam == 'rt':
            for dr in ('same', 'opposite'):
                h = x[x['direction'] == dr]
                if len(h):
                    put(f'{fam}/{row}/{st}/{dr}', h)
        elif fam != 'joint':
            put(f'{fam}/{row}/{st}', x)
    for (row, line), x in d[d['line'] != ''].groupby(['row', 'line']):
        x = x.copy()
        if line in ('car outside the map',):
            x['own'] = False                     # every answer more than 15 m from the truth is false
            x = x.assign(acc_st=x['acc_st'] & (x['te'] > 15))
            for r in RULES:
                x[f'acc_{r}'] = x[f'acc_{r}'] & (x['te'] > 15)
        put(f'line/{row}/{line}', x)
    # per-map thresholds (raw units) per data set
    spread = {}
    for (fam, row, st), x in d.groupby(['fam', 'row', 'set']):
        mids = [m for m in x['mid'].unique() if m and info[m]['ok']]
        if not mids:
            continue
        name = st if fam != 'rt' else 'rt (all routes)'
        k = f'{fam}/{row}/{name}'
        e = spread.setdefault(k, dict(lb=[], ll=[], lbt=[], llt=[], V=[], Vt=[], rb=[], rl=[], seen=set()))
        for mid in mids:
            if mid in e['seen']:
                continue
            e['seen'].add(mid)
            m = info[mid]
            for c in ('lb', 'll', 'lbt', 'llt', 'V', 'Vt'):
                e[c].append(m[c])
            if m['rank_ok']:
                e['rb'].append(m['rb']), e['rl'].append(m['rl'])
    sp = {}
    for k, e in spread.items():
        sp[k] = dict(maps=len(e['V']), maps_thin_below_min=None)
        for c in ('lb', 'll', 'lbt', 'llt', 'V', 'Vt', 'rb', 'rl'):
            v = np.asarray(e[c], float)
            sp[k][c] = [float(v.min()), float(np.median(v)), float(v.max())] if len(v) else None
    res = dict(pairs=pairs, check_a=chk, table=tab, spread=sp)
    (OUT / 'result.json').write_text(json.dumps(res, indent=1, default=float))
    write_md(res)


def f4(c, ctl=True):
    s = f"{c['found']} / {c['near']} / {c['wrong']}"
    return s + (f" / {c['control']}" if ctl and c['nctl'] else '')


def write_md(res):
    L = ['pairs: ' + json.dumps(res['pairs'], default=float), '', 'check (a):']
    for k, v in res['check_a'].items():
        L.append(f'  {k}: {json.dumps(v)}')
    L += ['', '| key | queries | stored | (a) map | (b) pair | (b\') family pair | (c) rank | (d) thin 30 m | maps | no rank |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for k, t in res['table'].items():
        if k.startswith('line/'):
            row = f"| {k} | {t['rows']} | " + ' | '.join(str(t[r]['answers']) for r in ('stored',) + RULES)
        else:
            row = f"| {k} | {t['a']['n']} | " + ' | '.join(f4(t[r]) for r in ('stored',) + RULES)
        L.append(row + f" | {t['maps']} | {t['maps_no_rank']} ({t['rows_no_rank']} rows) |")
    L += ['', '| data set | maps | V | V thinned | count level (a) | lead level (a) | count level (d) | lead level (d) | rank count | rank lead |',
          '|---|---|---|---|---|---|---|---|---|---|']

    def m3(v, f='.1f'):
        return '-' if v is None else ' / '.join(format(x, f) for x in v)
    for k, e in res['spread'].items():
        L.append(f"| {k} | {e['maps']} | {m3(e['V'], '.0f')} | {m3(e['Vt'], '.0f')} | {m3(e['lb'])} | {m3(e['ll'])} | "
                 f"{m3(e['lbt'])} | {m3(e['llt'])} | {m3(e['rb'])} | {m3(e['rl'])} |")
    (OUT / 'tables.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run'])
    a = ap.parse_args()
    {'run': cmd_run}[a.cmd](a)


if __name__ == '__main__':
    main()
