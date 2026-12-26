"""Error bands, other class definitions and planar scoring of every stored answer of every method on the six car test
sets (docs/proof/classes_and_scoring.md; review analyses A2 and A4). Evaluation only: the answers and decisions are the
stored ones; the truth is read here.

  classes_and_scoring.py          tables in data/work/demos/proof/classes_scoring.{json,md}

Rows: the readers of truth_score.py (paper_tables rows; F rows of final_f with the estimate of the two-test row; STD on
Sejong with the 5-shard threshold) plus MapClosures (native and same data, rule B) by the reader of eval_mc.py. Control
rows are kept: every answer to a control query is false under every definition.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
os.environ.setdefault('KITTI_POSES', 'semantic')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts' / 'proof'), str(ROOT / 'scripts' / 'paper_tables'),
                str(ROOT / 'scripts' / 'lidar_benchmarks'), str(ROOT / 'scripts' / 'kitti_baselines'),
                str(ROOT / 'scripts' / 'baseline_scale'), str(ROOT / 'src')]
import data as Dm  # noqa: E402
import truth_score as TS  # noqa: E402

OUT = ROOT / 'data' / 'work' / 'demos' / 'proof'
CACHE = OUT / 'classes_rows'
SETS = [('kgl', 'KITTI global localisation'), ('klc', 'KITTI loop closure'), ('mlc', 'MulRan loop closure'),
        ('mxs', 'MulRan across sessions'), ('nclt', 'NCLT'), ('sejong', 'MulRan Sejong')]
DATA = {'kgl': 'kitti', 'klc': 'kitti', 'mlc': 'mulran', 'mxs': 'mulran', 'nclt': 'nclt', 'sejong': 'mulran'}
METHODS = TS.METHODS + [('mapclosures_native', 'MapClosures native'), ('mapclosures_same', 'MapClosures, same data')]
OURS = ('ours_uf', 'ours_uf3', 'ours_ufa', 'ours_ufa3')
BANDS = [(0, 2), (2, 5), (5, 15), (15, 30), (30, np.inf)]
BAND_NAMES = ['0-2', '2-5', '5-15', '15-30', '>30']


def _est16(e):
    if e is None or (isinstance(e, float) and np.isnan(e)):
        return None
    e = json.loads(e) if isinstance(e, str) else e
    return np.asarray(e, float).reshape(16)


def load_all(s, m):
    """Every row of set s (own queries and control queries): own, seq, frame, acc, te, re, est (16 floats or None)."""
    f = CACHE / f'{s}_{m}.pkl'
    if f.exists():
        return pd.read_pickle(f)
    if m.startswith('mapclosures'):
        sys.path.insert(0, str(ROOT / 'scripts' / 'mapclosures'))
        import eval_mc as MC
        d = MC.frame_at(s, m, 'B')
        if d is None:
            raise FileNotFoundError(m)
        if 'est' not in d:
            src = Dm.OUT / 'mulran_xs' / 'runs' / m / 'Sejong02_own.jsonl'
            est = {int(x['frame']): x['est'] for x in map(json.loads, src.read_text().splitlines())}
            d = d.copy()
            d['est'] = [est.get(int(fr)) if (o and q == 'Sejong02') else None
                        for fr, o, q in zip(d['frame'], d['own'], d['seq'])]
    elif m in ('ours_uf3', 'ours_ufa3'):
        b = load_all(s, m[:-1])
        x = pd.read_parquet(TS.FROWS / f'{s}_{m}.parquet')[['own', 'seq', 'frame', 'te', 'acc3']]
        d = b.drop(columns=['acc']).merge(x.rename(columns={'te': 'te3'}), on=['own', 'seq', 'frame'], how='inner',
                                          validate='1:1')
        assert len(d) == len(b), (s, m)
        assert np.allclose(d['te'], d['te3'], equal_nan=True, atol=1e-6), (s, m)
        d = d.rename(columns={'acc3': 'acc'}).drop(columns=['te3'])
    elif s == 'sejong' and m == 'std':
        import rows as R
        d = R.load('sejong', 'std').copy()
        d['acc'] = d['acc'].to_numpy(bool) & (d['sc'].to_numpy(float) > TS.STD_SEJONG_THR)
    else:
        d = pd.read_parquet(TS.ROWS / f'{s}_{m}.parquet')
    d = d[['own', 'seq', 'frame', 'acc', 'te', 're', 'est']].copy()
    d['seq'] = d['seq'].astype(str)
    d['frame'] = d['frame'].astype(int)
    d['own'] = d['own'].astype(bool)
    d['acc'] = d['acc'].astype(bool)
    d['est'] = [_est16(e) for e in d['est']]
    d = d.reset_index(drop=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    d.to_pickle(f)
    return d


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def errors(G, E):
    """3-D error (te, re as stored: position distance, full rotation angle) and planar error (as eval_mc.planar:
    E in the truth frame of the query, dl = G^-1 E; txy = |dl_x, dl_y|, yaw = |atan2(dl_10, dl_00)|)."""
    dl = np.linalg.inv(G) @ E
    return (float(np.linalg.norm(E[:3, 3] - G[:3, 3])), rot_deg(G[:3, :3].T @ E[:3, :3]),
            float(np.hypot(dl[0, 3], dl[1, 3])), float(abs(np.degrees(np.arctan2(dl[1, 0], dl[0, 0])))))


def answers(s, m, T):
    """Answered rows of set s with the errors under the stored truth (te, re stored; te_r, re_r recomputed from est;
    txy, yaw planar) and, on DCC02 / Riverside02 / Sejong02, under the corrected truth (suffix _c; stored truth where
    a query has no corrected truth)."""
    d = load_all(s, m)
    a = d[d['acc']].copy().reset_index(drop=True)
    D = Dm.dataset(DATA[s])
    n = len(a)
    cols = {k: np.full(n, np.nan) for k in ('te_r', 're_r', 'txy', 'yaw', 'te_c', 're_c', 'txy_c', 'yaw_c')}
    hasc = np.zeros(n, bool)
    P = {}
    for k, r in enumerate(a.itertuples()):
        if not r.own or r.est is None:
            continue
        if r.seq not in P:
            P[r.seq] = D.poses(r.seq)
        E = r.est.reshape(4, 4)
        cols['te_r'][k], cols['re_r'][k], cols['txy'][k], cols['yaw'][k] = errors(P[r.seq][r.frame], E)
        t = T.get(r.seq)
        if t is not None and r.frame in t:
            hasc[k] = True
            cols['te_c'][k], cols['re_c'][k], cols['txy_c'][k], cols['yaw_c'][k] = errors(t[r.frame], E)
        else:
            cols['te_c'][k], cols['re_c'][k] = r.te, r.re
            cols['txy_c'][k], cols['yaw_c'][k] = cols['txy'][k], cols['yaw'][k]
    for k, v in cols.items():
        a[k] = v
    a['has_c'] = hasc
    return a, d


def corrected():
    T = {}
    for q, t in TS.truths().items():
        t = t[t['status'] == 'ok']
        T[q] = {int(f): np.asarray(W, float).reshape(4, 4) for f, W in zip(t['frame'], t['W'])}
    return T


def counts(te, re, own, line=15.0):
    """found / near / wrong of the own answers (te, re of answered own rows) with the wrong line at `line` m."""
    te, re = np.asarray(te, float), np.asarray(re, float)
    f = (te <= 2) & (re <= 5)
    w = te > line
    return dict(found=int(f.sum()), near=int((~f & ~w).sum()), wrong=int(w.sum()))


def bands(te, re):
    te, re = np.asarray(te, float), np.asarray(re, float)
    b = {nm: int(((te > lo) & (te <= hi)).sum()) if lo > 0 else int((te <= hi).sum())
         for (lo, hi), nm in zip(BANDS, BAND_NAMES)}
    b['0-2 over 5 deg'] = int(((te <= 2) & (re > 5)).sum())
    return b


def evaluate():
    T = corrected()
    res = {}
    check = {}
    for s, _ in SETS:
        for m, _ in METHODS:
            try:
                a, d = answers(s, m, T)
            except FileNotFoundError:
                continue
            own = a['own'].to_numpy(bool)
            ctl = int((~own).sum())
            o = a[own]
            noest = int(sum(e is None for e in o['est']))
            dte = np.nanmax(np.abs(o['te_r'] - o['te'])) if len(o) and o['te_r'].notna().any() else np.nan
            dre = np.nanmax(np.abs(o['re_r'] - o['re'])) if len(o) and o['re_r'].notna().any() else np.nan
            check[f'{s}/{m}'] = dict(answers=int(len(o)), no_estimate=noest, max_dte=float(dte), max_dre=float(dre))
            r = dict(queries=int(d['own'].sum()), control_queries=int((~d['own']).sum()), control=ctl)
            for tag, te, re, tx, yw in (('st', o['te'], o['re'], o['txy'], o['yaw']),
                                        ('co', o['te_c'], o['re_c'], o['txy_c'], o['yaw_c'])):
                if tag == 'co' and s not in ('mxs', 'sejong'):
                    continue
                r[tag] = dict(bands=bands(te, re), c15=counts(te, re, own), c10=counts(te, re, own, 10.0),
                              c30=counts(te, re, own, 30.0), planar=counts(tx, yw, own),
                              planar_bands=bands(tx, yw), planar_missing=int(np.isnan(np.asarray(tx, float)).sum()))
            if s in ('mxs', 'sejong'):
                r['with_corrected'] = int(o['has_c'].sum())
            res[f'{s}/{m}'] = r
            print(s, m, json.dumps(r['st']['c15']), r['control'], flush=True)
    return res, check


def reference():
    """Stored counts: paper_tables tables.json (two-test rows, baselines), final_f car.json (F rows), STD on Sejong as
    in paper_tables.md, MapClosures rule B as in baseline_mapclosures.md section 4."""
    ref = {}
    t = json.loads((ROOT / 'data/work/demos/paper_tables/tables.json').read_text())['counts']
    for k, v in t.items():
        ref[k] = (v['all']['found'], v['all']['near'], v['all']['wrong'], v['control'])
    c = json.loads((ROOT / 'data/work/demos/final_f/tables/car.json').read_text())
    for k, v in c.items():
        if '/' in k:
            x = v['three']
            ref[k + '3'] = (x['found'], x['near'], x['wrong'], x['control'])
    ref['sejong/std'] = (967, 468, 292, 0)
    mc = {'mapclosures_native': [(1769, 4, 2, 1), (2439, 11, 1, 0), (9171, 385, 0, 0), (2747, 3653, 0, 0),
                                 (6588, 5904, 15, 0), (3438, 976, 0, 0)],
          'mapclosures_same': [(1785, 5, 0, 0), (1725, 2, 0, 0), (7654, 385, 2, 0), (2559, 2613, 1, 0),
                               (3763, 2614, 1, 0), (986, 265, 0, 0)]}
    mcp = {'mapclosures_native': [(1771, 2, 2), (2442, 8, 1), (9177, 379, 0), (2761, 3639, 0), (11377, 1125, 5),
                                  (3445, 969, 0)],
           'mapclosures_same': [(1785, 5, 0), (1725, 2, 0), (7872, 167, 2), (2587, 2585, 1), (6098, 279, 1),
                                (1025, 226, 0)]}
    refp = {}
    for m in mc:
        for (s, _), v, p in zip(SETS, mc[m], mcp[m]):
            ref[f'{s}/{m}'] = v
            refp[f'{s}/{m}'] = p
    return ref, refp


def rank_flips(vals_a, vals_b, names, higher_better):
    """Pairs (i, j) strictly ordered one way under a and strictly the other way under b."""
    out = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            da = vals_a[i] - vals_a[j]
            db = vals_b[i] - vals_b[j]
            if da * db < 0:
                out.append((names[i], names[j]))
    return out


def fmt3(c):
    return f"{c['found']:,} / {c['near']:,} / {c['wrong']:,}"


def tables(res, check, ref, refp):
    name = dict(METHODS)
    L = []
    # check
    L.append('## Check\n')
    L.append('| Set | Method | Stored (found / near / wrong, control) | Here | Equal | Answers without estimate | Largest |te recomputed - te stored| (m) / |re| (deg) |')
    L.append('|---|---|---|---|---|---|---|')
    for k, r in res.items():
        s, m = k.split('/')
        c = r['st']['c15']
        here = (c['found'], c['near'], c['wrong'], r['control'])
        st = ref.get(k)
        eq = 'yes' if st == here else ('no reference' if st is None else 'NO')
        ch = check[k]
        L.append(f"| {s} | {name[m]} | {'' if st is None else f'{st[0]:,} / {st[1]:,} / {st[2]:,}, c {st[3]}'} | "
                 f"{here[0]:,} / {here[1]:,} / {here[2]:,}, c {here[3]} | {eq} | {ch['no_estimate']} | "
                 f"{ch['max_dte']:.2g} / {ch['max_dre']:.2g} |")
    L.append('\nPlanar reading of MapClosures (eval_mc.planar, baseline_mapclosures.md section 4) against here:\n')
    L.append('| Set | Method | Stored planar | Here | Equal |')
    L.append('|---|---|---|---|---|')
    for k, p in refp.items():
        if k in res:
            c = res[k]['st']['planar']
            here = (c['found'], c['near'], c['wrong'])
            L.append(f"| {k.split('/')[0]} | {name[k.split('/')[1]]} | {p[0]:,} / {p[1]:,} / {p[2]:,} | "
                     f"{here[0]:,} / {here[1]:,} / {here[2]:,} | {'yes' if p == here else 'NO'} |")
    for sname, tag, title in [(s, 'st', 'stored truth') for s, _ in SETS] + [('mxs', 'co', 'corrected truth'),
                                                                               ('sejong', 'co', 'corrected truth')]:
        sl = dict(SETS)[sname]
        L.append(f'\n## {sl}, {title}\n')
        rows = [(m, res[f'{sname}/{m}']) for m, _ in METHODS if f'{sname}/{m}' in res and tag in res[f'{sname}/{m}']]
        L.append('Translation error bands of the answers (m; own queries); "0-2 over 5 deg" = in 0-2 m with the angle '
                 'above 5 deg (near under the paper\'s classes).\n')
        L.append('| Method | Answers | ' + ' | '.join(BAND_NAMES) + ' | 0-2 over 5 deg | Control answers |')
        L.append('|---|---|' + '---|' * (len(BAND_NAMES) + 2))
        for m, r in rows:
            b = r[tag]['bands']
            L.append(f"| {name[m]} | {sum(b[x] for x in BAND_NAMES):,} | " + ' | '.join(f'{b[x]:,}' for x in BAND_NAMES)
                     + f" | {b['0-2 over 5 deg']:,} | {r['control']} of {r['control_queries']:,} |")
        L.append('\nClasses. (i) paper: found / near / wrong, False = wrong + control answers. (ii) near counted as '
                 'false: False = near + wrong + control answers. (iii) wrong line at 10 m and at 30 m. Planar: x, y, '
                 'yaw (2 m, 5 deg of yaw, wrong beyond 15 m horizontal).\n')
        L.append('| Method | Found | (i) near / wrong | (i) False | (ii) False | (iii) 10 m: near / wrong, False | (iii) 30 m: near / wrong, False | Planar found / near / wrong | Planar False | Planar, near false |')
        L.append('|---|---|---|---|---|---|---|---|---|---|')
        for m, r in rows:
            x = r[tag]
            c, c10, c30, p = x['c15'], x['c10'], x['c30'], x['planar']
            k = r['control']
            L.append(f"| {name[m]} | {c['found']:,} | {c['near']:,} / {c['wrong']:,} | {c['wrong'] + k:,} | "
                     f"{c['near'] + c['wrong'] + k:,} | {c10['near']:,} / {c10['wrong']:,}, {c10['wrong'] + k:,} | "
                     f"{c30['near']:,} / {c30['wrong']:,}, {c30['wrong'] + k:,} | {fmt3(p)} | {p['wrong'] + k:,} | "
                     f"{p['near'] + p['wrong'] + k:,} |")
    return '\n'.join(L)


def rankings(res):
    """Order changes between the definitions, per set and truth; found (higher first) and False (lower first). Full
    pair lists go to the json; the table lists the changed pairs among the key rows (ours single scan and
    accumulation, two tests, and the three baselines with the most found answers on the set under the stored truth)."""
    name = dict(METHODS)
    out = {}
    L = ['\n## Order changes between the definitions\n',
         'A pair counts when the two rows are strictly ordered one way under the paper\'s classes (i) and strictly the '
         'other way under the other definition (ties do not count). Columns 5-6 count the changed pairs over all rows '
         '(ours against ours not counted). Column 7 names the changed pairs among the key rows (value under (i) -> '
         'value under the definition).\n',
         '| Set | Truth | Measure | Definition | Changed pairs, ours against a baseline: ours now behind / now ahead | Changed pairs among baselines | Changed pairs among the key rows |',
         '|---|---|---|---|---|---|---|']
    for s, sl in SETS:
        base_ms = [m for m, _ in METHODS if f'{s}/{m}' in res and m not in OURS]
        top = sorted(base_ms, key=lambda m: -res[f'{s}/{m}']['st']['c15']['found'])[:3]
        key = ['ours_uf', 'ours_ufa'] + top
        for tag in ('st', 'co'):
            ms = [m for m, _ in METHODS if f'{s}/{m}' in res and tag in res[f'{s}/{m}']]
            if not ms:
                continue
            R = [res[f'{s}/{m}'] for m in ms]
            found = [r[tag]['c15']['found'] for r in R]
            false_i = [r[tag]['c15']['wrong'] + r['control'] for r in R]
            defs = {
                'found': {'planar': [r[tag]['planar']['found'] for r in R]},
                'False': {'(ii) near false': [r[tag]['c15']['near'] + r[tag]['c15']['wrong'] + r['control'] for r in R],
                          '(iii) 10 m': [r[tag]['c10']['wrong'] + r['control'] for r in R],
                          '(iii) 30 m': [r[tag]['c30']['wrong'] + r['control'] for r in R],
                          'planar': [r[tag]['planar']['wrong'] + r['control'] for r in R],
                          'planar, near false': [r[tag]['planar']['near'] + r[tag]['planar']['wrong'] + r['control']
                                                 for r in R]}}
            for meas, base in (('found', found), ('False', false_i)):
                for dn, v in defs[meas].items():
                    sign = 1 if meas == 'found' else -1
                    fl = rank_flips([sign * x for x in base], [sign * x for x in v], ms, True)
                    ours = [(a, b) for a, b in fl if (a in OURS) != (b in OURS)]
                    vb = dict(zip(ms, [sign * x for x in v]))
                    behind = [(a, b) if a in OURS else (b, a) for a, b in ours]
                    behind_l = [(o, b) for o, b in behind if vb[o] < vb[b]]       # ours worse under the definition
                    ahead_l = [(o, b) for o, b in behind if vb[o] > vb[b]]
                    base_only = [(a, b) for a, b in fl if a not in OURS and b not in OURS]
                    keyp = [(a, b) for a, b in fl if a in key and b in key and not (a in OURS and b in OURS)]
                    out[f'{s}/{tag}/{meas}/{dn}'] = dict(ours=ours, ours_behind=behind_l, ours_ahead=ahead_l, baselines=base_only,
                                                          key=keyp, key_rows=key)

                    def lab(p):
                        a, b = p
                        i, j = ms.index(a), ms.index(b)
                        return f'{name[a]} {base[i]:,} -> {v[i]:,} against {name[b]} {base[j]:,} -> {v[j]:,}'
                    L.append(f"| {sl} | {'stored' if tag == 'st' else 'corrected'} | {meas} | {dn} | {len(behind_l)} / {len(ahead_l)} | "
                             f"{len(base_only)} | {'; '.join(lab(p) for p in keyp) or 'none'} |")
    return '\n'.join(L), out


def keyrows(res):
    """Per set: ours single scan and accumulation (two tests and with F) and the three baselines with the most found
    answers (stored truth); found, False (i), False (ii), planar found, planar False (ii)."""
    name = dict(METHODS)
    L = ['\n## Key rows per set: near counted as false and planar scoring\n',
         'False (i) = wrong + control answers; False (ii) = near + wrong + control answers. Planar: x, y, yaw.\n',
         '| Set | Truth | Row | Found | False (i) | False (ii) | Planar found | Planar False (i) | Planar False (ii) |',
         '|---|---|---|---|---|---|---|---|---|']
    for s, sl in SETS:
        base_ms = [m for m, _ in METHODS if f'{s}/{m}' in res and m not in OURS]
        top = sorted(base_ms, key=lambda m: -res[f'{s}/{m}']['st']['c15']['found'])[:3]
        for tag in ('st', 'co'):
            for m in list(OURS) + top:
                r = res.get(f'{s}/{m}')
                if r is None or tag not in r:
                    continue
                c, p, k = r[tag]['c15'], r[tag]['planar'], r['control']
                L.append(f"| {sl} | {'stored' if tag == 'st' else 'corrected'} | {name[m]} | {c['found']:,} | "
                         f"{c['wrong'] + k:,} | {c['near'] + c['wrong'] + k:,} | {p['found']:,} | {p['wrong'] + k:,} | "
                         f"{p['near'] + p['wrong'] + k:,} |")
    return '\n'.join(L)


def totals(res):
    """Sums over the six car sets per method: stored truth, and corrected truth on DCC02 / Riverside02 / Sejong02
    with the stored truth elsewhere."""
    name = dict(METHODS)
    out = {}
    L = ['\n## Sums over the six car sets\n',
         'Stored = stored truth on every set; corrected = corrected truth on MulRan across sessions and Sejong (queries '
         'with a corrected truth), stored truth elsewhere. False (ii) = near + wrong + control answers. STD and BTC: '
         'KITTI loop closure on 1,713 key-frame queries.\n',
         '| Method | Truth | Found | Near | Wrong | Control | False (i) | False (ii) | Wrong at 10 m (+ control) | Wrong at 30 m (+ control) | Planar found / near / wrong | Planar False (ii) |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for m, nm in METHODS:
        for tag in ('st', 'co'):
            rs = [(s, res.get(f'{s}/{m}')) for s, _ in SETS]
            if any(r is None for _, r in rs):
                continue
            z = dict(found=0, near=0, wrong=0, control=0, w10=0, w30=0, pf=0, pn=0, pw=0)
            for s, r in rs:
                t = tag if tag in r else 'st'
                c = r[t]['c15']
                z['found'] += c['found']
                z['near'] += c['near']
                z['wrong'] += c['wrong']
                z['control'] += r['control']
                z['w10'] += r[t]['c10']['wrong']
                z['w30'] += r[t]['c30']['wrong']
                z['pf'] += r[t]['planar']['found']
                z['pn'] += r[t]['planar']['near']
                z['pw'] += r[t]['planar']['wrong']
            out[f'{m}/{tag}'] = z
            k = z['control']
            L.append(f"| {nm} | {'stored' if tag == 'st' else 'corrected'} | {z['found']:,} | {z['near']:,} | "
                     f"{z['wrong']:,} | {k:,} | {z['wrong'] + k:,} | {z['near'] + z['wrong'] + k:,} | {z['w10'] + k:,} | "
                     f"{z['w30'] + k:,} | {z['pf']:,} / {z['pn']:,} / {z['pw']:,} | {z['pn'] + z['pw'] + k:,} |")
    return '\n'.join(L), out


def forests():
    """Forest rows (paper_tables.md 8) scored in 3-D and on x, y and yaw with the same answers (threshold of the 3-D
    row). Baselines: the stored per-query files (txy, yaw stored). Ours (forest_final): txy stored, yaw not stored;
    since |yaw| <= full rotation angle, every answer within 2 m horizontal and 5 deg in 3-D is planar found (lower
    bound); answers within 2 m horizontal with more than 5 deg in 3-D are open (upper bound adds them)."""
    sys.path.insert(0, str(ROOT / 'scripts' / 'baseline_scale'))
    import forest as FB
    import forest_mapnull_table as FT
    pairs = {'wp': FT.WP_TEST, 'df': FT.DF_TEST}
    out = {}

    def forms3(d, planar):
        d = d.copy()
        if planar:
            d['te'], d['re'] = d['txy'], d['yaw']
        return FT.forms(d[['in_map', 'answered', 'te', 'txy', 're', 'score']])

    for kind in ('wp', 'df'):
        # ours, final design
        fin = ROOT / 'data/work/demos/baseline_scale/forest_final'
        R = []
        for pr in pairs[kind]:
            k, q = pr.split(':')
            f = fin / (f'wp_{q}.jsonl' if k == 'wp' else f'df_{q}.jsonl')
            if not f.exists():
                g = sorted(fin.glob(f'df_{q}*.jsonl'))
                f = g[0]
            R += [json.loads(x) for x in f.read_text().splitlines()]
        d = pd.DataFrame(dict(in_map=[r['in_map'] for r in R], answered=[bool(r.get('answer')) for r in R],
                              te=[r.get('te', np.nan) for r in R], txy=[r.get('txy', np.nan) for r in R],
                              re=[r.get('re', np.nan) for r in R],
                              score=[min(r['S'], r['G']) if 'S' in r else np.nan for r in R]))
        c3 = FT.forms(d)
        a = d['answered'].to_numpy(bool)
        te, txy, re = (d[c].to_numpy(float) for c in ('te', 'txy', 're'))
        lo = int((a & (txy <= 2) & (re <= 5)).sum())
        op = int((a & (txy <= 2) & (re > 5)).sum())
        out[f'{kind}/ours'] = dict(n=c3['n'], d3=[c3['found'], c3['near'], c3['wrong']], rb3=c3['rb'],
                                   planar_found_low=lo, planar_found_high=lo + op,
                                   planar_wrong=int((a & (txy > 15)).sum()), answers=int(a.sum()))
        rows = [('bevplace_rt', 'BEVPlace++, retrained on other forest places'),
                ('bevplace_map', 'BEVPlace++, trained on the map session'),
                ('bevplace', 'BEVPlace++, public KITTI weights'), ('sc', 'Scan Context')]
        for m, nm in rows:
            parts = []
            for pr in pairs[kind]:
                try:
                    x = FT.baseline(pr, m)
                except (FileNotFoundError, StopIteration):
                    x = None
                if x is None:
                    continue
                k, q = pr.split(':')
                raw = FB.load(FT.FB.OUT / (f'wp_{q}_{m}.jsonl' if k == 'wp' else
                                           next(FB.OUT.glob(f'df_{q}*_{m}.jsonl')).name))
                x['yaw'] = [abs(r['yaw']) if 'yaw' in r else np.nan for r in raw]
                parts.append(x)
            if not parts:
                continue
            d = pd.concat(parts, ignore_index=True)
            c3, cp = forms3(d, False), forms3(d, True)
            out[f'{kind}/{m}'] = dict(name=nm, n=c3['n'], d3=[c3['found'], c3['near'], c3['wrong']], rb3=c3['rb'],
                                      planar=[cp['found'], cp['near'], cp['wrong']], rbp=cp['rb'])
        if kind == 'wp':
            d = pd.concat([FT.treeloc(pr) for pr in pairs['wp']], ignore_index=True)
            yaw = pd.concat([pd.read_csv(FT.F.FOREST / 'runs' / 'venman' / f"tlpp_{pr.split(':')[1]}.csv")['yaw_deg']
                             for pr in pairs['wp']], ignore_index=True).abs().to_numpy()
            d['yaw'] = yaw
            c3, cp = forms3(d, False), forms3(d, True)
            out['wp/treeloc'] = dict(name='TreeLoc++ first answer', n=c3['n'], d3=[c3['found'], c3['near'], c3['wrong']],
                                     rb3=c3['rb'], planar=[cp['found'], cp['near'], cp['wrong']], rbp=cp['rb'])
    L = ['\n## Forests: 3-D against x, y, yaw with the same answers\n',
         'Found / near / wrong over all queries; R100 = recall at 100% precision by a full sweep of the score (right = '
         'found, false = wrong). The answers are those of the 3-D row (same threshold).\n',
         '| Set | Row | Queries | 3-D | R100 3-D % | x, y, yaw | R100 x, y, yaw % |', '|---|---|---|---|---|---|---|']
    for k, r in out.items():
        kind = 'Wild-Places Venman' if k.startswith('wp') else 'DigiForests'
        if k.endswith('/ours'):
            lo, hi = r['planar_found_low'], r['planar_found_high']
            pf = f'{lo:,}' if lo == hi else f'{lo:,} to {hi:,}'
            L.append(f"| {kind} | Ours, final design | {r['n']:,} | {r['d3'][0]:,} / {r['d3'][1]:,} / {r['d3'][2]:,} | "
                     f"{r['rb3']:.1f} | found {pf} of {r['answers']:,} answers, wrong {r['planar_wrong']} | at least "
                     f"{r['rb3']:.1f} (yaw not stored) |")
        else:
            L.append(f"| {kind} | {r['name']} | {r['n']:,} | {r['d3'][0]:,} / {r['d3'][1]:,} / {r['d3'][2]:,} | "
                     f"{r['rb3']:.1f} | {r['planar'][0]:,} / {r['planar'][1]:,} / {r['planar'][2]:,} | {r['rbp']:.1f} |")
    return '\n'.join(L), out


def main():
    res, check = evaluate()
    ref, refp = reference()
    md = tables(res, check, ref, refp)
    rk, rko = rankings(res)
    fo, foo = forests()
    to, too = totals(res)
    md += '\n' + keyrows(res) + '\n' + to + '\n' + rk + '\n' + fo
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'classes_scoring.json').write_text(json.dumps(dict(results=res, check=check, flips=rko, forests=foo, totals=too), indent=1,
                                                         default=str))
    (OUT / 'classes_scoring.md').write_text(md)
    print(md)


if __name__ == '__main__':
    main()
