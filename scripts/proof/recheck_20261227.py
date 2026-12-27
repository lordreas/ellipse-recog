"""Independent recheck of the headline numbers of five evaluation documents of 2026-12-26 (docs/proof/recheck_20261227.md).

Own scoring code: reads the stored row files and truth files, applies the stated rules and counts. It imports no
scoring function of the scripts that wrote the documents; it uses the data loaders (truth poses) and, for STD on
Sejong only, the stored row reader (cached once in OUT/sejong_std_rows.parquet). Nothing is run, chosen or tuned.

  recheck_20261227.py doc1    classes_and_scoring.md: classes, bands, planar, near as false, corrected truth
  recheck_20261227.py doc2    intervals_and_negatives.md: distinct scans, hardness, paired differences + bootstrap
  recheck_20261227.py doc3    rule_gain_final.md: map rule, common pair, car pair (car sets, Road Trip)
  recheck_20261227.py doc4    scale_statistics.md: rows at 1,000 km, rule 3 and rule 2, the false answer
  recheck_20261227.py doc5    cut_map.md: classes of the cut queries, out-of-map counts, bands, hardness

Outputs: /media/leonard/T9/ellipse-recog/recheck_20261227/<doc>.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
os.environ.setdefault('KITTI_POSES', 'semantic')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts' / 'paper_tables'), str(ROOT / 'scripts' / 'lidar_benchmarks'),
                str(ROOT / 'scripts' / 'kitti_baselines'), str(ROOT / 'src')]
OUT = Path('/media/leonard/T9/ellipse-recog/recheck_20261227')
W = ROOT / 'data' / 'work' / 'demos'
ROWS = W / 'paper_tables' / 'rows'
FROWS = W / 'final_f' / 'rows'
CAL = Path('/media/leonard/T9/ellipse-recog/calibration')
SETS = ('kgl', 'klc', 'mlc', 'mxs', 'nclt', 'sejong')
DATA = {'kgl': 'kitti', 'klc': 'kitti', 'mlc': 'mulran', 'mxs': 'mulran', 'nclt': 'nclt', 'sejong': 'mulran'}
BASES = ('bevplace', 'egonn', 'imlpr', 'unilgl', 'unilgl_j10', 'sc', 'std', 'btc', 'segmap_native', 'segmap_same',
         'segmap_j10', 'mapclosures_native', 'mapclosures_same')
OURS = ('ours_uf', 'ours_uf3', 'ours_ufa', 'ours_ufa3')
MC_B = {'mapclosures_native': json.loads((ROOT / 'configs/lidar_benchmarks/mapclosures_native_frozen.json').read_text())['thresholds_B'],
        'mapclosures_same': json.loads((ROOT / 'configs/lidar_benchmarks/mapclosures_same_frozen.json').read_text())['thresholds_B']}
CORR = Path('/media/leonard/T9/ellipse-recog/truth_fix/truth')


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{name}.json').write_text(json.dumps(obj, indent=1, default=float))


# ---- truth ----------------------------------------------------------------------------------------------------------
_P = {}


def poses(ds, seq):
    if (ds, seq) not in _P:
        import data as Dm
        _P[(ds, seq)] = Dm.dataset(ds).poses(seq)
    return _P[(ds, seq)]


def corrected():
    T = {}
    for q in ('DCC02', 'Riverside02', 'Sejong02'):
        t = pd.read_parquet(CORR / f'{q}.parquet')
        t = t[t['status'] == 'ok']
        T[q] = {int(f): np.asarray(w, float).reshape(4, 4) for f, w in zip(t['frame'], t['W'])}
    return T


def angle(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


def err(G, E):
    """te (3-D distance), re (full rotation angle), horizontal error and yaw error of E in the frame of G."""
    d = np.linalg.solve(G, E)
    return (float(np.linalg.norm(E[:3, 3] - G[:3, 3])), angle(G[:3, :3].T @ E[:3, :3]),
            float(np.hypot(d[0, 3], d[1, 3])), float(abs(np.degrees(np.arctan2(d[1, 0], d[0, 0])))))


def est16(e):
    if e is None or (isinstance(e, float) and np.isnan(e)):
        return None
    e = json.loads(e) if isinstance(e, str) else e
    return np.asarray(e, float).reshape(4, 4)


# ---- rows -----------------------------------------------------------------------------------------------------------
def rows(s, m):
    """All rows of set s, method m: own, seq, frame, acc, est (4x4 or None), te_st, re_st (stored)."""
    if m in ('ours_uf3', 'ours_ufa3'):
        b = rows(s, m[:-1]).drop(columns=['acc'])
        x = pd.read_parquet(FROWS / f'{s}_{m}.parquet')[['own', 'seq', 'frame', 'acc3', 'te']]
        x['seq'] = x['seq'].astype(str)
        d = b.merge(x.rename(columns={'acc3': 'acc', 'te': 'te_f'}), on=['own', 'seq', 'frame'], how='inner',
                    validate='1:1')
        assert len(d) == len(b)
        assert np.allclose(d['te_st'], d['te_f'], equal_nan=True, atol=1e-6)
        return d.drop(columns=['te_f'])
    if m.startswith('mapclosures'):
        d = pd.read_parquet(W / 'proof' / f'car_{s}_{m}.parquet')
        thr = MC_B[m].get(s, MC_B[m]['mxs'])
        d['acc'] = d['acc'].to_numpy(bool) & (d['sc'].to_numpy(float) > thr)
    elif s == 'sejong' and m == 'std':
        d = pd.read_parquet(OUT / 'sejong_std_rows.parquet')
        d['acc'] = d['acc'].to_numpy(bool) & (d['sc'].to_numpy(float) > 0.8289)
    else:
        f = ROWS / f'{s}_{m}.parquet'
        if not f.exists():
            return None
        d = pd.read_parquet(f)
    d = d[['own', 'seq', 'frame', 'acc', 'te', 're', 'est']].rename(columns={'te': 'te_st', 're': 're_st'}).copy()
    d['seq'] = d['seq'].astype(str)
    d['frame'] = d['frame'].astype(int)
    d['own'] = d['own'].astype(bool)
    d['acc'] = d['acc'].astype(bool)
    d['est'] = [est16(e) for e in d['est']]
    return d.reset_index(drop=True)


def scored(s, m, T=None, every=False):
    """Rows with own errors from est and truth: te, re, txy, yaw (stored truth), te_c, re_c, txy_c, yaw_c (corrected
    truth where it exists, else stored)."""
    d = rows(s, m)
    if d is None:
        return None
    n = len(d)
    C = {k: np.full(n, np.nan) for k in ('te', 're', 'txy', 'yaw', 'te_c', 're_c', 'txy_c', 'yaw_c')}
    hasc = np.zeros(n, bool)
    for k, r in enumerate(d.itertuples()):
        if not ((r.acc or every) and r.own) or r.est is None:
            continue
        G = poses(DATA[s], r.seq)[r.frame]
        v = err(G, r.est)
        C['te'][k], C['re'][k], C['txy'][k], C['yaw'][k] = v
        t = None if T is None else T.get(r.seq, {}).get(r.frame)
        if t is not None:
            hasc[k] = True
            v = err(t, r.est)
        C['te_c'][k], C['re_c'][k], C['txy_c'][k], C['yaw_c'][k] = v
    for k, v in C.items():
        d[k] = v
    d['has_c'] = hasc
    return d


def cls(te, re, line=15.0):
    te, re = np.asarray(te, float), np.asarray(re, float)
    f = (te <= 2.0) & (re <= 5.0)
    w = te > line
    return dict(found=int(f.sum()), near=int((~f & ~w).sum()), wrong=int(w.sum()))


def bands(te, re):
    te, re = np.asarray(te, float), np.asarray(re, float)
    return {'0-2': int((te <= 2).sum()), '2-5': int(((te > 2) & (te <= 5)).sum()),
            '5-15': int(((te > 5) & (te <= 15)).sum()), '15-30': int(((te > 15) & (te <= 30)).sum()),
            '>30': int((te > 30).sum()), '0-2 over 5 deg': int(((te <= 2) & (re > 5)).sum())}


# ---- document 1 -----------------------------------------------------------------------------------------------------
def doc1():
    T = corrected()
    res, chk, far = {}, {}, []
    for s in SETS:
        for m in OURS + BASES:
            d = scored(s, m, T)
            if d is None:
                continue
            a = d[d['acc']]
            o = a[a['own']]
            ctl = int((~a['own']).sum())
            noest = int(sum(e is None for e in o['est']))
            chk[f'{s}/{m}'] = dict(answers=len(o), no_est=noest,
                                   max_dte=float(np.nanmax(np.abs(o['te'] - o['te_st']))) if len(o) else 0.0,
                                   max_dre=float(np.nanmax(np.abs(o['re'] - o['re_st']))) if len(o) else 0.0)
            r = dict(control=ctl, queries=int(d['own'].sum()))
            for tag, sfx in (('st', ''), ('co', '_c')):
                if tag == 'co' and s not in ('mxs', 'sejong'):
                    continue
                te, re = o['te' + sfx], o['re' + sfx]
                r[tag] = dict(c15=cls(te, re), c10=cls(te, re, 10.0), c30=cls(te, re, 30.0),
                              planar=cls(o['txy' + sfx], o['yaw' + sfx]), bands=bands(te, re))
            if s in ('mxs', 'sejong'):
                r['with_corrected'] = int(o['has_c'].sum())
                oc = o[o['has_c']]
                r['near_c_5_15_with_corr'] = int(((oc['te_c'] > 5) & (oc['te_c'] <= 15)).sum())
            res[f'{s}/{m}'] = r
            if m in OURS:
                for x in o[o['te'] > 15].itertuples():
                    far.append(dict(set=s, m=m, seq=x.seq, frame=x.frame, te=x.te))
            print(s, m, r['st']['c15'], ctl, chk[f'{s}/{m}'], flush=True)
    tot = {}
    for m in OURS + BASES:
        for tag in ('st', 'co'):
            z = dict(found=0, near=0, wrong=0, control=0, w10=0, w30=0, pf=0, pn=0, pw=0)
            for s in SETS:
                r = res.get(f'{s}/{m}')
                if r is None:
                    continue
                c = r[tag] if tag in r else r['st']
                z['found'] += c['c15']['found']
                z['near'] += c['c15']['near']
                z['wrong'] += c['c15']['wrong']
                z['control'] += r['control']
                z['w10'] += c['c10']['wrong']
                z['w30'] += c['c30']['wrong']
                z['pf'] += c['planar']['found']
                z['pn'] += c['planar']['near']
                z['pw'] += c['planar']['wrong']
            z['false_i'] = z['wrong'] + z['control']
            z['false_ii'] = z['near'] + z['wrong'] + z['control']
            tot[f'{m}/{tag}'] = z
    save('doc1', dict(res=res, check=chk, far=far, totals=tot))
    for k in ('ours_uf/st', 'ours_uf/co', 'bevplace/st', 'bevplace/co', 'ours_ufa3/st'):
        print(k, tot[k])


NAME = {'Ours, single scan, two tests': 'ours_uf', 'Ours, single scan, with F': 'ours_uf3',
        'Ours, accumulation, two tests': 'ours_ufa', 'Ours, accumulation, with F': 'ours_ufa3', 'BEVPlace++': 'bevplace',
        'EgoNN': 'egonn', 'ImLPR': 'imlpr', 'UniLGL': 'unilgl', 'UniLGL, 10 scans': 'unilgl_j10', 'Scan Context': 'sc',
        'STD': 'std', 'BTC': 'btc', 'SegMap native': 'segmap_native', 'SegMap, same data': 'segmap_same',
        'SegMap, 10 scans': 'segmap_j10', 'MapClosures native': 'mapclosures_native',
        'MapClosures, same data': 'mapclosures_same'}
SNAME1 = {'KITTI global localisation': 'kgl', 'KITTI loop closure': 'klc', 'MulRan loop closure': 'mlc',
          'MulRan across sessions': 'mxs', 'NCLT': 'nclt', 'MulRan Sejong': 'sejong'}


def nums(cell):
    import re
    return [int(x.replace(',', '')) for x in re.findall(r'-?\d[\d,]*', cell)]


def cmp1():
    """Every number of the tables of classes_and_scoring.md section 5 against doc1.json."""
    J = json.loads((OUT / 'doc1.json').read_text())
    res, tot = J['res'], J['totals']
    lines = (ROOT / 'docs' / 'proof' / 'classes_and_scoring.md').read_text().splitlines()
    n_eq, diffs, sec, kind = 0, [], None, None

    def chk(ln, what, doc, mine):
        nonlocal n_eq
        if doc == mine:
            n_eq += 1
        else:
            diffs.append(dict(line=ln, what=what, doc=doc, mine=mine))
    for i, L in enumerate(lines, 1):
        if L.startswith('#### '):
            nm, tr = L[5:].rsplit(', ', 1)
            sec = (SNAME1[nm], 'st' if tr.startswith('stored') else 'co')
            kind = None
            continue
        if L.startswith('### '):
            sec = 'keyrows' if 'Key rows' in L else ('sums' if 'Sums' in L else None)
            continue
        if not L.startswith('| ') or L.startswith('|---') or L.startswith('| Method') or L.startswith('| Set'):
            if L.startswith('| Method | Answers'):
                kind = 'bands'
            elif L.startswith('| Method | Found'):
                kind = 'classes'
            continue
        c = [x.strip() for x in L.strip('|').split('|')]
        if isinstance(sec, tuple) and c[0] in NAME:
            r = res.get(f'{sec[0]}/{NAME[c[0]]}')
            if r is None:
                diffs.append(dict(line=i, what='row missing', doc=c[0], mine=None))
                continue
            z = r[sec[1]]
            if kind == 'bands':
                b = z['bands']
                mine = [sum(b[k] for k in ('0-2', '2-5', '5-15', '15-30', '>30')), b['0-2'], b['2-5'], b['5-15'],
                        b['15-30'], b['>30'], b['0-2 over 5 deg'], r['control'], r['queries'] if False else None]
                doc = [nums(x)[0] for x in c[1:8]] + [nums(c[8])[0]]
                for k, (dv, mv) in enumerate(zip(doc, mine[:8])):
                    chk(i, f'{sec} {c[0]} bands col {k}', dv, mv)
            elif kind == 'classes':
                a, ctl = z['c15'], r['control']
                mine = [a['found'], a['near'], a['wrong'], a['wrong'] + ctl, a['near'] + a['wrong'] + ctl,
                        z['c10']['near'], z['c10']['wrong'], z['c10']['wrong'] + ctl,
                        z['c30']['near'], z['c30']['wrong'], z['c30']['wrong'] + ctl,
                        z['planar']['found'], z['planar']['near'], z['planar']['wrong'], z['planar']['wrong'] + ctl,
                        z['planar']['near'] + z['planar']['wrong'] + ctl]
                doc = sum((nums(x) for x in c[1:]), [])
                for k, (dv, mv) in enumerate(zip(doc, mine)):
                    chk(i, f'{sec} {c[0]} classes col {k}', dv, mv)
        elif sec == 'keyrows' and len(c) == 9 and c[0] in SNAME1:
            s, tg = SNAME1[c[0]], ('st' if c[1] == 'stored' else 'co')
            r = res[f'{s}/{NAME[c[2]]}']
            z, ctl = r[tg], r['control']
            mine = [z['c15']['found'], z['c15']['wrong'] + ctl, z['c15']['near'] + z['c15']['wrong'] + ctl,
                    z['planar']['found'], z['planar']['wrong'] + ctl, z['planar']['near'] + z['planar']['wrong'] + ctl]
            for k, (dv, mv) in enumerate(zip([nums(x)[0] for x in c[3:]], mine)):
                chk(i, f'keyrow {c[0]} {c[1]} {c[2]} col {k}', dv, mv)
        elif sec == 'sums' and c[0] in NAME:
            z = tot[f'{NAME[c[0]]}/{"st" if c[1] == "stored" else "co"}']
            mine = [z['found'], z['near'], z['wrong'], z['control'], z['false_i'], z['false_ii'],
                    z['w10'] + z['control'], z['w30'] + z['control'], z['pf'], z['pn'], z['pw'],
                    z['pn'] + z['pw'] + z['control']]
            doc = sum((nums(x) for x in c[2:]), [])
            for k, (dv, mv) in enumerate(zip(doc, mine)):
                chk(i, f'sum {c[0]} {c[1]} col {k}', dv, mv)
    out = dict(equal=n_eq, differ=len(diffs), diffs=diffs)
    save('cmp1', out)
    print(n_eq, len(diffs))
    for d in diffs[:60]:
        print(d)


# ---- document 2 -----------------------------------------------------------------------------------------------------
_V = {}


def view_best(stat, data, mkey):
    k = (stat, data, mkey)
    if k not in _V:
        v = np.load(CAL / 'views' / stat / data / f'{mkey}.npz')['best'].astype(float)
        _V[k] = v[np.isfinite(v)]
    return _V[k]


def above99(d, col='s'):
    """Rows whose raw value lies strictly above the 99 % value of the views of the row's map (no value: not above)."""
    out = np.zeros(len(d), bool)
    x = np.nan_to_num(pd.to_numeric(d[col], errors='coerce').to_numpy(float), nan=-np.inf)
    for (stat, data, mkey), ii in d.groupby(['stat', 'data', 'mkey']).indices.items():
        out[ii] = x[ii] > np.quantile(view_best(stat, data, mkey), 0.99)
    return out


def false_two(d):
    """Answers (two tests, stored S and G) that are false: any answer to a control / distractor / out-of-map row;
    own rows: an answer more than 15 m from the truth."""
    te = pd.to_numeric(d['te'], errors='coerce').to_numpy(float)
    ans = d['has'].to_numpy(bool) & (np.minimum(d['S'], d['G']).to_numpy(float) >= 3 - 1e-12)
    return ans & ~((d['kind'] != 'control').to_numpy() & (te <= 15.0))


def doc2():
    out = dict(lines={}, pool={}, paired={}, blocks={})
    car = {s: pd.read_parquet(CAL / 'rows' / f'car_{s}_ours_uf.parquet') for s in SETS}
    cara = {s: pd.read_parquet(CAL / 'rows' / f'car_{s}_ours_ufa.parquet') for s in SETS}
    rt = pd.read_parquet(CAL / 'rows' / 'rt.parquet')
    jt = pd.read_parquet(CAL / 'rows' / 'joint.parquet')
    L = {}
    L['car control'] = pd.concat([car[s][car[s].kind == 'control'] for s in SETS], ignore_index=True)
    L['car outside > 50 m'] = pd.concat([car[s][(car[s].kind == 'own') & (car[s].dmin > 50)] for s in SETS],
                                        ignore_index=True)
    for s in SETS:
        L[f'car control {s}'] = car[s][car[s].kind == 'control'].reset_index(drop=True)
    L['rt city > 200 m'] = rt[(rt.mkey == 'rt_glen_map') & (rt.dmin > 200)].reset_index(drop=True)
    L['rt farm on freeway > 200 m'] = rt[(rt.kind == 'control') & (rt.dmin > 200)].reset_index(drop=True)
    L['joint dev'] = jt[jt.dev].reset_index(drop=True)
    L['joint test'] = jt[~jt.dev].reset_index(drop=True)
    L['car control acc'] = pd.concat([cara[s][cara[s].kind == 'control'] for s in SETS], ignore_index=True)
    L['car outside > 120 m acc'] = pd.concat([cara[s][(cara[s].kind == 'own') & (cara[s].dmin > 120)] for s in SETS],
                                             ignore_index=True)
    uid = {k: set(zip(v['data'], v['seq'].astype(str), v['frame'].astype(int))) for k, v in L.items()}
    for k, v in L.items():
        ab = above99(v)
        out['lines'][k] = dict(rows=len(v), scans=len(uid[k]), hard_k=int(ab.sum()), hard_share=float(ab.mean()),
                               false_two=int(false_two(v).sum()))
        print(k, out['lines'][k], flush=True)
    pool = ['car control', 'car outside > 50 m', 'rt farm on freeway > 200 m', 'joint dev', 'joint test']
    U = set().union(*[uid[k] for k in pool])
    out['pool'] = dict(rows=sum(len(L[k]) for k in pool), distinct=len(U),
                       distinct_with_city=len(U | uid['rt city > 200 m']),
                       rows_with_city=sum(len(L[k]) for k in pool) + len(L['rt city > 200 m']),
                       false_two=sum(int(false_two(L[k]).sum()) for k in pool),
                       control_and_outside=len(uid['car control'] & uid['car outside > 50 m']))
    # are the control scans own-query scans of a car set (same drive and frame, same true position)?
    own = pd.concat([car[s][car[s].kind == 'own'][['data', 'seq', 'frame', 'x', 'y']] for s in SETS]).drop_duplicates(
        ['data', 'seq', 'frame'])
    c = L['car control'][['data', 'seq', 'frame', 'x', 'y']].merge(own, on=['data', 'seq', 'frame'], how='left',
                                                                     suffixes=('', '_o'))
    out['pool']['control_in_own'] = int(c['x_o'].notna().sum())
    out['pool']['control_pos_maxdiff'] = float(np.nanmax(np.hypot(c['x'] - c['x_o'], c['y'] - c['y_o'])))
    # do repeated uids carry the same true position (joint and car lines)?
    allr = pd.concat([L[k][['data', 'seq', 'frame', 'x', 'y']] for k in pool])
    g = allr.groupby(['data', 'seq', 'frame'])
    out['pool']['pos_spread_max'] = float(np.hypot(g['x'].max() - g['x'].min(), g['y'].max() - g['y'].min()).max())
    print('pool', out['pool'], flush=True)
    # hard lines (own place taken out): b = best count beyond 30 m among the first 5 such hypotheses
    for f in sorted((CAL / 'hard' / 'rows').glob('*.jsonl')):
        R = [json.loads(x) for x in f.read_text().splitlines()]
        R = [r for r in R if r['h'] is not None]
        b = []
        for r in R:
            p = np.asarray(r['T']).reshape(4, 4)[:3, 3]
            sc, tt = np.asarray(r['h']['score'], float), np.asarray(r['h']['t'], float).reshape(-1, 3)
            ok = np.isfinite(sc) & (np.hypot(tt[:, 0] - p[0], tt[:, 1] - p[1]) > 30.0)
            b.append(sc[ok][:5].max() if ok.any() else np.nan)
        d = pd.DataFrame(dict(stat=[r.get('stat', R[0]['stat']) for r in R],
                              data=[r.get('data', R[0]['data']) for r in R], mkey=[r['mkey'] for r in R], b=b))
        ab = above99(d, 'b')
        out['lines'][f'hard {f.stem}'] = dict(rows=len(d), hard_k=int(ab.sum()))
    # paired differences ours minus BEVPlace++ and found intervals by places (own seed)
    rng_seed, B = 20261227, 4000
    for s in SETS:
        bev = scored(s, 'bevplace')
        bev = bev[bev['own']].reset_index(drop=True)
        key = bev[['seq', 'frame']]
        xy = np.array([poses(DATA[s], q)[f][:2, 3] for q, f in zip(key['seq'], key['frame'])])
        area = key['seq'] if s in ('kgl', 'klc') else (pd.Series('nclt', index=key.index) if s == 'nclt'
                                                       else key['seq'].str.rstrip('0123456789'))
        cell = area + '_' + np.floor(xy[:, 0] / 50).astype(int).astype(str) + '_' + np.floor(xy[:, 1] / 50).astype(int).astype(str)
        blk = pd.factorize(cell)[0]
        nb = blk.max() + 1
        # compare positions with the calibration rows
        c = car[s][car[s].kind == 'own'][['seq', 'frame', 'x', 'y']].copy()
        c['seq'] = c['seq'].astype(str)
        mm = key.merge(c, on=['seq', 'frame'], how='left')
        out['blocks'][s] = dict(places=int(nb), drives=int(key['seq'].nunique()),
                                pos_vs_cal=float(np.nanmax(np.hypot(mm['x'] - xy[:, 0], mm['y'] - xy[:, 1]))))
        rng = np.random.default_rng([rng_seed, SETS.index(s)])
        idx = rng.integers(0, nb, (B, nb))
        Wt = np.zeros((B, nb))
        np.add.at(Wt, (np.repeat(np.arange(B), nb), idx.ravel()), 1.0)

        def found(d):
            return (d['acc'] & d['own'] & (d['te'] <= 2) & (d['re'] <= 5)).to_numpy(bool)
        fb = found(bev).astype(float)
        res = dict(n=len(bev), bev=int(fb.sum()))
        for m in ('ours_uf', 'ours_uf3', 'ours_ufa', 'ours_ufa3A'):
            if m == 'ours_ufa3A':          # repair A + F: no estimate stored; stored te / re; not run = refused
                x = pd.read_parquet(FROWS / f'{s}_ours_ufa3_odoA.parquet')
                x = x[x['own']].copy()
                x['seq'] = x['seq'].astype(str)
                x['f'] = x['acc'].astype(bool) & (x['te'] <= 2) & (x['re'] <= 5)
                fo = key.merge(x[['seq', 'frame', 'f']], on=['seq', 'frame'], how='left')['f'].fillna(False).to_numpy(float)
            else:
                d = scored(s, m)
                d = d[d['own']].reset_index(drop=True)
                assert (d['seq'].to_numpy() == key['seq'].to_numpy()).all() and (d['frame'].to_numpy() == key['frame'].to_numpy()).all()
                fo = found(d).astype(float)
            diff = fo - fb
            sb = np.bincount(blk, weights=diff, minlength=nb)
            t = Wt @ sb
            so = np.bincount(blk, weights=fo, minlength=nb)
            to = Wt @ so
            res[m] = dict(found=int(fo.sum()), diff=int(diff.sum()), lo=float(np.quantile(t, 0.025)),
                          hi=float(np.quantile(t, 0.975)), found_lo=float(np.quantile(to, 0.025)),
                          found_hi=float(np.quantile(to, 0.975)))
        tb = Wt @ np.bincount(blk, weights=fb, minlength=nb)
        res['bev_lo'], res['bev_hi'] = float(np.quantile(tb, 0.025)), float(np.quantile(tb, 0.975))
        out['paired'][s] = res
        print(s, out['blocks'][s], res, flush=True)
    save('doc2', out)


def doc2b():
    """The repeats named in intervals_and_negatives.md 2 (KITTI lines, joint test scans in the car lines)."""
    car = {s: pd.read_parquet(CAL / 'rows' / f'car_{s}_ours_uf.parquet') for s in SETS}
    jt = pd.read_parquet(CAL / 'rows' / 'joint.parquet')

    def u(d):
        return set(zip(d['data'], d['seq'].astype(str), d['frame'].astype(int)))
    o = {s: u(car[s][(car[s].kind == 'own') & (car[s].dmin > 50)]) for s in SETS}
    c = {s: u(car[s][car[s].kind == 'control']) for s in SETS}
    carall = set().union(*o.values(), *c.values())
    jtest = u(jt[~jt.dev])
    r = dict(kitti_outside_both=len(o['kgl'] & o['klc']), kitti_control_both=len(c['kgl'] & c['klc']),
             joint_test_scans=len(jtest), joint_test_in_car=len(jtest & carall))
    print(r)
    save('doc2b', r)


# ---- document 3 -----------------------------------------------------------------------------------------------------
PAIRS = {'single': {'common': (49.0, 42.0), 'car': (41.75, 28.5)},
         'acc': {'common': (-np.inf, 45.375), 'car': (-np.inf, 44.25)}}


def lab_counts(own, ans, te, re):
    own, ans = np.asarray(own, bool), np.asarray(ans, bool)
    te, re = np.asarray(te, float), np.asarray(re, float)
    f = ans & own & (te <= 2) & (re <= 5)
    w = ans & own & (te > 15)
    return dict(found=int(f.sum()), near=int((ans & own).sum() - f.sum() - w.sum()), wrong=int(w.sum()),
                control=int((ans & ~own).sum()))


def doc3():
    out = dict(car={}, rt={}, lines={})
    for q, base, fr in (('single', 'ours_uf', 'ours_uf3'), ('acc', 'ours_ufa', 'ours_ufa3')):
        for s in SETS:
            d = scored(s, base, every=True)
            x = pd.read_parquet(FROWS / f'{s}_{fr}.parquet')[['own', 'seq', 'frame', 's', 'g', 'S', 'G', 'acc']]
            x['seq'] = x['seq'].astype(str)
            d = d.drop(columns=['acc']).merge(x, on=['own', 'seq', 'frame'], how='inner', validate='1:1')
            has = np.array([e is not None for e in d['est']])
            rule_a = (d['S'] >= 3 - 1e-12) & (d['G'] >= 3 - 1e-12)
            r = dict(a_equals_stored=bool((rule_a == d['acc']).all()),
                     a=lab_counts(d['own'], d['acc'], d['te'], d['re']))
            for nm, (a_, b_) in PAIRS[q].items():
                ans = has & (d['s'].to_numpy(float) > a_) & (d['g'].to_numpy(float) > b_)
                r[nm] = lab_counts(d['own'], ans, d['te'], d['re'])
            # car outside the map (> 50 m single, > 120 m accumulated): dmin of the calibration rows
            c = pd.read_parquet(CAL / 'rows' / f'car_{s}_{base}.parquet')
            c = c[c.kind == 'own'][['seq', 'frame', 'dmin']]
            c['seq'] = c['seq'].astype(str)
            dd = d.merge(c, on=['seq', 'frame'], how='left')
            far = dd['own'].to_numpy(bool) & (dd['dmin'].to_numpy(float) > (50.0 if q == 'single' else 120.0))
            r['outside_n'] = int(far.sum())
            for nm in ('a',) + tuple(PAIRS[q]):
                if nm == 'a':
                    ans = dd['acc'].to_numpy(bool)
                else:
                    a_, b_ = PAIRS[q][nm]
                    ans = np.array([e is not None for e in dd['est']]) & (dd['s'].to_numpy(float) > a_) & (dd['g'].to_numpy(float) > b_)
                r[f'outside_false_{nm}'] = int((far & ans & (dd['te'].to_numpy(float) > 15)).sum())
            out['car'][f'{q}/{s}'] = r
            print(q, s, r, flush=True)
    # Road Trip (fp_audit/frames.pkl): own errors from est and the stored truth of the frame file
    F = pd.read_pickle(W / 'fp_audit' / 'frames.pkl')
    F = F[F['set'].str.startswith('rt_')]
    for (st, row), g in F.groupby(['set', 'row']):
        q = 'single' if row == 'ours_uf' else 'acc'
        te = np.full(len(g), np.nan)
        re = np.full(len(g), np.nan)
        for k, (e, t) in enumerate(zip(g['est'], g['truth'])):
            if e is None or t is None or (isinstance(e, float)) or (isinstance(t, float)):
                continue
            te[k], re[k] = err(np.asarray(t, float).reshape(4, 4), np.asarray(e, float).reshape(4, 4))[:2]
        has = np.isfinite(te) | (~g['own'].to_numpy(bool) & np.array([not isinstance(e, float) and e is not None for e in g['est']]))
        dte = np.nanmax(np.abs(te - g['te'].to_numpy(float))) if np.isfinite(te).any() else 0.0
        for dr, h in g.groupby('direction'):
            ii = g.index.get_indexer(h.index)
            r = dict(queries=len(h), max_dte=float(dte), a=lab_counts(h['own'], h['acc'], te[ii], re[ii]))
            for nm, (a_, b_) in PAIRS[q].items():
                ans = has[ii] & (h['s'].to_numpy(float) > a_) & (h['g'].to_numpy(float) > b_)
                r[nm] = lab_counts(h['own'], ans, te[ii], re[ii])
            out['rt'][f'{q}/{st}/{dr}'] = r
            print(q, st, dr, r, flush=True)
    # joint maps without the own map (single scan): every answer is false
    j = pd.read_parquet(CAL / 'rows' / 'joint.parquet')
    for dev, h in j.groupby('dev'):
        r = dict(n=len(h), a=int((h['has'] & (np.minimum(h['S'], h['G']) >= 3 - 1e-12)).sum()))
        for nm, (a_, b_) in PAIRS['single'].items():
            r[nm] = int((h['has'] & (h['s'] > a_) & (h['g'] > b_)).sum())
        out['lines'][f'joint dev={dev}'] = r
    save('doc3', out)


# ---- tail model and decision, written from the definitions (map_null.md 13, 17; scale_statistics.md 1) --------------
def view_stats(z, window=False):
    """Per view: best count of the first 5 hypotheses farther than 30 m from the view (from every keyframe of its
    window for accumulated views), its lead over the best of them more than 5 m from the pick, its object count."""
    best, lead, obj = [], [], []
    kf = z['kf'] if window else None
    if window:
        path = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(kf, axis=0), axis=1))]
    ob = z['obj'] if 'obj' in z else np.full(np.shape(z['score']), np.nan)
    for j, sc, t, p, oc in zip(z['view'], z['score'], z['t'], z['pos'], ob):
        if window:
            j = int(j)
            ks = [j]
            mark = 10.0
            for k in range(j - 1, -1, -1):
                dd = path[j] - path[k]
                if dd > 60.0 + 1e-9:
                    break
                if dd >= mark:
                    ks.append(k)
                    mark += 10.0
            w = kf[ks][:, :2]
            dw = np.min(np.hypot(t[:, None, 0] - w[None, :, 0], t[:, None, 1] - w[None, :, 1]), axis=1)
        else:
            dw = np.hypot(t[:, 0] - p[0], t[:, 1] - p[1])
        ok = np.isfinite(sc) & (dw > 30.0)
        s, tt, oo = sc[ok][:5], t[ok][:5], oc[ok][:5]
        if not len(s):
            best.append(np.nan), lead.append(np.nan), obj.append(np.nan)
            continue
        i = int(np.argmax(s))
        oth = np.hypot(tt[:, 0] - tt[i, 0], tt[:, 1] - tt[i, 1]) > 5.0
        oth[i] = False
        best.append(s[i]), lead.append(s[i] - (s[oth].max() if oth.any() else 0.0)), obj.append(oo[i])
    return np.array(best), np.array(lead), np.array(obj)


def tail(v):
    v = np.sort(v[np.isfinite(v)])
    u = float(np.quantile(v, 0.9))
    ex = v[v > u] - u
    return dict(u=u, sig=max(float(ex.mean()) if len(ex) else 1.0, 0.25), m=max(len(ex), 1), v=v)


def p_of(x, t):
    x = np.asarray(x, float)
    V = len(t['v'])
    emp = (V - np.searchsorted(t['v'], x, 'left') + 1) / (V + 1)
    with np.errstate(all='ignore'):
        tl = 0.1 * (1 + (x - t['u']) / (t['m'] * t['sig'])) ** (-t['m'])
    return np.where(np.isfinite(x), np.where(x > t['u'], tl, emp), 1.0)


def lvl(t, eps=1e-3):
    return t['u'] + t['m'] * t['sig'] * ((eps / 0.1) ** (-1 / t['m']) - 1)


def tails_of(z, minv=20, window=False):
    b, l, o = view_stats(z, window)
    if int(np.isfinite(b).sum()) < minv:
        return None
    return dict(b=tail(b), l=tail(l), o=tail(o) if np.isfinite(o).any() else None, views=int(np.isfinite(b).sum()))


def decide(s, g, o, t):
    """S, G, O, F and the answers with two and with three tests (F >= 3.7, Fisher combination of S and O)."""
    n = len(s)
    if t is None:
        z = np.zeros(n, bool)
        return dict(S=np.zeros(n), G=np.zeros(n), O=np.zeros(n), F=np.zeros(n), two=z, three=z)
    with np.errstate(all='ignore'):
        S = -np.log10(p_of(s, t['b']))
        G = -np.log10(p_of(g, t['l']))
        O = -np.log10(p_of(np.where(np.isfinite(o), o, -np.inf), t['o'])) if t['o'] is not None else np.zeros(n)
    x = (S + O) * np.log(10)
    F = -np.log10(np.exp(-x) * (1 + x))
    two = (S >= 3 - 1e-12) & (G >= 3 - 1e-12)
    return dict(S=S, G=G, O=O, F=F, two=two, three=two & (F >= 3.7 - 1e-12))


# ---- document 4 -----------------------------------------------------------------------------------------------------
def doc4():
    FSO = W / 'f_forests_scale' / 'scale'
    T9S = Path('/media/leonard/T9/ellipse-recog/scale_stats')
    V = 'member=65536+ccap=256'
    out = {}
    for qs in ('t_kitti00', 't_dcc02', 't_nclt0204'):
        zh = dict(np.load(FSO / 'null' / f'{qs}_q256.npz'))
        th = tails_of(zh)
        ev = np.load(W / 'scale_lookup' / 'queries' / f'{qs}_eval.npz')
        fr = np.load(W / 'scale_lookup' / 'queries' / f'{qs}_frames.npy')
        idx = {int(i): k for k, i in enumerate(fr)}
        lo, hi = ev['box'][0] - 500, ev['box'][1] + 500
        out[f'{qs}/home'] = dict(theta=lvl(th['b']), delta=lvl(th['l']), views=th['views'])
        for st in ('j10', 'j30', 'j100', 'j316', 'j1000'):
            f = FSO / 'runs' / qs / st / f'{V}_f3.jsonl'
            R = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            obj = json.loads((f.parent / 'obj_f3.json').read_text())
            has = np.array([r['est'] is not None for r in R])
            s = np.array([float(r['lm_score'][int(r['lm_pick'])]) if isinstance(r.get('lm_score'), list) and r.get('lm_pick') is not None else -np.inf for r in R])
            g = np.array([float(r['lm_margin']) if r.get('lm_margin') is not None else -np.inf for r in R])
            o = np.array([float(obj[str(r['frame'])][int(r['lm_pick'])]) if (str(r['frame']) in obj and r.get('lm_pick') is not None and obj[str(r['frame'])] is not None) else np.nan for r in R])
            # labels
            lab = []
            est = []
            for r in R:
                if r['est'] is None:
                    lab.append('none'), est.append([np.nan, np.nan])
                    continue
                E = np.asarray(r['est'], float).reshape(4, 4)
                est.append(E[:2, 3])
                if not ((E[:2, 3] >= lo).all() and (E[:2, 3] <= hi).all()):
                    lab.append('distractor')
                    continue
                Gt = ev['T'][idx[int(r['frame'])]]
                te, re = err(Gt, E)[:2]
                lab.append('found' if te <= 2 and re <= 5 else 'wrong' if te > 15 else 'near')
            lab = np.array(lab)
            est = np.array(est, float)

            def count(ok):
                return [int((ok & (lab == k)).sum()) for k in ('found', 'near', 'wrong', 'distractor')]
            rec = {}
            d3 = decide(s, g, o, th)
            rec['r3_two'], rec['r3_three'] = count(has & d3['two']), count(has & d3['three'])
            key = f'ours_u_{qs}_{st}'
            fs = sorted((T9S / 'null').glob(f'{key}_c*.npz'))
            zs = [dict(np.load(x)) for x in fs]
            kf = zs[0]['kf'][:, :2]
            z = {k: np.concatenate([q[k] for q in zs]) for k in ('view', 'pos', 'score', 'obj', 't')}
            smp = np.load(T9S / 'samples' / f'{key}.npz')
            start = smp['start']
            from scipy.spatial import cKDTree
            ok_e = np.isfinite(est).all(1)
            part = np.full(len(R), -1)
            part[ok_e] = np.searchsorted(start, cKDTree(kf).query(est[ok_e])[1], 'right') - 1
            two, three = np.zeros(len(R), bool), np.zeros(len(R), bool)
            S2, G2, F2 = np.full(len(R), np.nan), np.full(len(R), np.nan), np.full(len(R), np.nan)
            thp = {}
            for b in range(len(start) - 1):
                mb = part == b
                if not mb.any() and b != 0:
                    continue
                vb = smp['s2'][(smp['s2'] >= start[b]) & (smp['s2'] < start[b + 1])]
                sel = np.isin(z['view'], vb)
                t = tails_of({k: v[sel] for k, v in z.items()}) if len(vb) else None
                if b == 0 and t is not None:
                    thp['home'] = dict(theta=lvl(t['b']), delta=lvl(t['l']))
                if mb.any():
                    dd = decide(s[mb], g[mb], o[mb], t)
                    two[mb], three[mb] = dd['two'], dd['three']
                    S2[mb], G2[mb], F2[mb] = dd['S'], dd['G'], dd['F']
            rec['r2_two'], rec['r2_three'] = count(has & two), count(has & three)
            rec['r2_home_part_answers'] = int((has & two & (part == 0)).sum())
            rec['r2_answers'] = int((has & two).sum())
            rec['home_part'] = thp.get('home')
            bad = np.flatnonzero(has & two & (lab == 'wrong'))
            rec['r2_wrong'] = []
            for i in bad:
                E = np.asarray(R[i]['est'], float).reshape(4, 4)
                te = err(ev['T'][idx[int(R[i]['frame'])]], E)[0]
                rec['r2_wrong'].append(dict(frame=int(R[i]['frame']), te=te, s=s[i], g=g[i], o=o[i], S=S2[i], G=G2[i],
                                            F=F2[i], part=int(part[i]), r3_two=bool(d3['two'][i]),
                                            dist_map=float(ev['dist'][idx[int(R[i]['frame'])]])))
            out[f'{qs}/{st}'] = rec
            print(qs, st, rec, flush=True)
    save('doc4', out)


# ---- document 5 -----------------------------------------------------------------------------------------------------
def doc5():
    from scipy.spatial import cKDTree
    CM = Path('/media/leonard/T9/ellipse-recog/cut_map')
    plan = json.loads((W / 'proof' / 'cut_map' / 'plan.json').read_text())
    out = dict(cls={}, false=[], kept={})
    for ds in ('nclt', 'glen'):
        Q = pd.read_pickle(W / 'proof' / 'cut_map' / f'queries_{ds}.pkl')
        Tq = np.stack([np.asarray(t, float).reshape(4, 4) for t in Q['truth']])
        xy = Tq[:, :2, 3]
        kf_full = np.load(CM / 'geom' / f'{ds}_full_kept_kf.npy')[:, :2]
        for cfg in ('c200', 'c500', 'full'):
            keep = np.asarray(plan[f'{ds}_{cfg}']['keep'], bool)
            kk = np.load(CM / 'geom' / f'{ds}_{cfg}_kept_kf.npy')[:, :2]
            lm = np.load(CM / 'geom' / f'{ds}_{cfg}_kept_lm.npy')[:, :2]
            assert len(kk) == keep.sum() and np.allclose(kk, kf_full[keep])
            dfull, jf = cKDTree(kf_full).query(xy)
            cut = (~keep[jf]) & (dfull <= 10.0)
            d_lm = cKDTree(lm).query(xy)[0]
            d_kf = cKDTree(kk).query(xy)[0]
            c = np.where(d_lm > 50, 'out', np.where(d_kf >= 50, 'lm<50', np.where(d_kf >= 30, '30-50',
                         np.where(d_kf >= 15, '15-30', '<15'))))
            for mode in ('single', 'acc'):
                R = []
                for f in sorted((CM / 'rows').glob(f'{ds}_{cfg}_{mode}_p*of4.jsonl')):
                    R += [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
                Rd = pd.DataFrame(R)
                Rd['frame'] = Rd['frame'].astype(int)
                d = Q[['seq', 'frame', 'uid', 'direction']].reset_index().merge(
                    Rd[['uid', 's', 'g', 'o', 'est']], on='uid', how='left', validate='1:1')
                assert d['s'].notna().sum() + d['s'].isna().sum() == len(Q)
                z = dict(np.load(CM / 'stats' / f'{ds}_{cfg}_{mode}.npz'))
                t = tails_of(z, 20 if mode == 'single' else 100, window=(mode == 'acc'))
                s_ = np.nan_to_num(d['s'].to_numpy(float), nan=-np.inf)
                g_ = np.nan_to_num(d['g'].to_numpy(float), nan=-np.inf)
                o_ = d['o'].to_numpy(float)
                has = np.array([isinstance(e, list) for e in d['est']])
                dd = decide(s_, g_, o_, t)
                hard = s_ > np.quantile(t['b']['v'], 0.99)
                te, re = np.full(len(d), np.nan), np.full(len(d), np.nan)
                for k in np.flatnonzero(has & dd['two']):
                    te[k], re[k] = err(Tq[k], np.asarray(d['est'][k], float).reshape(4, 4))[:2]
                lab2 = np.where(~(has & dd['two']), 'r', np.where((te <= 2) & (re <= 5), 'f', np.where(te > 15, 'w', 'n')))
                lab3 = np.where(dd['three'], lab2, 'r')
                dirs = ('all',) if ds == 'nclt' else ('same', 'opposite')
                for dr in dirs:
                    sel = np.ones(len(d), bool) if dr == 'all' else (d['direction'].to_numpy() == dr)
                    if cfg != 'full':
                        for cl in ('out', 'out>110', 'lm<50', '30-50', '15-30', '<15'):
                            m = sel & cut & ((c == 'out') & (d_lm > 110) if cl == 'out>110' else (c == cl))
                            if not m.any():
                                continue
                            rec = dict(rows=int(m.sum()), hard=float(hard[m].mean()), hard_k=int(hard[m].sum()),
                                       two=[int((lab2[m] == k).sum()) for k in 'fnwr'],
                                       three=[int((lab3[m] == k).sum()) for k in 'fnwr'])
                            if cl == 'out>110' and mode == 'single':
                                continue
                            out['cls'][f'{ds}/{cfg}/{mode}/{dr}/{cl}'] = rec
                        # kept part: labels with F on this map (full-map labels come from cfg 'full')
                    km = sel & ~cut
                    out['kept'][f'{ds}/{cfg}/{mode}/{dr}'] = dict(n=int(km.sum()), three=[int((lab3[km] == k).sum()) for k in 'fnwr'],
                                                                 wrong_two=int((lab2[km] == 'w').sum()))
                    for k in np.flatnonzero(sel & cut & (lab2 == 'w')):
                        out['false'].append(dict(ds=ds, cfg=cfg, mode=mode, cls=str(c[k]), uid=d['uid'][k], te=te[k],
                                                 d_lm=float(d_lm[k]), d_kf=float(d_kf[k]), S=float(dd['S'][k]),
                                                 G=float(dd['G'][k]), F=float(dd['F'][k]), kept=bool(dd['three'][k])))
                print(ds, cfg, mode, 'views', t['views'], 'levels', round(lvl(t['b']), 1), round(lvl(t['l']), 1), flush=True)
                out[f'level/{ds}/{cfg}/{mode}'] = [lvl(t['b']), lvl(t['l'])]
    save('doc5', out)
    for k, v in out['cls'].items():
        print(k, v)
    for v in out['false']:
        print(v)


if __name__ == '__main__':
    globals()[sys.argv[1]]()
