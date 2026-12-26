"""Uncertainty of the found counts (analysis A3) and the table of negatives (analysis A5) of the simulated review
(docs/proof/intervals_and_negatives.md). Stored rows only; no method is run. Evaluation side: reads the truth.

  intervals_and_negatives.py a3car     six car sets: block bootstrap of found counts and paired differences, 2 % rule
  intervals_and_negatives.py a3rt      Road Trip per route and direction: same, against the four single-scan baselines
  intervals_and_negatives.py a5        table of negatives (out-of-map, control, joint-map and hard lines)
  intervals_and_negatives.py tables    markdown tables of the document from the JSON outputs
  intervals_and_negatives.py all

Blocks of the bootstrap: (i) drives (query sequences), (ii) places = cells of 50 m x 50 m of the true position, in the
frame shared by all drives of one area (KITTI: one area per sequence; NCLT: one; MulRan: one per place; Boreas: one).
Percentile interval, SEED and B below. Outputs: data/work/demos/proof/intervals_neg/*.json (not in git).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / 'scripts' / 'boreas' / 'rt_baselines'), str(ROOT / 'src')]

SEED = 20261226
B = 4000
CELL = 50.0
ROWS = ROOT / 'data' / 'work' / 'demos' / 'paper_tables' / 'rows'
FROWS = ROOT / 'data' / 'work' / 'demos' / 'final_f' / 'rows'
CAL = Path('/media/leonard/T9/ellipse-recog/calibration')
OUT = ROOT / 'data' / 'work' / 'demos' / 'proof' / 'intervals_neg'
SETS = ('kgl', 'klc', 'mlc', 'mxs', 'nclt', 'sejong')
SNAME = {'kgl': 'KITTI global loc.', 'klc': 'KITTI loop closure', 'mlc': 'MulRan loop closure',
         'mxs': 'MulRan across sessions', 'nclt': 'NCLT', 'sejong': 'MulRan Sejong'}
OURS = ('ours_uf', 'ours_uf3', 'ours_ufa', 'ours_ufa3', 'ours_ufa3A')
ONAME = {'ours_uf': 'ours single, two tests', 'ours_uf3': 'ours single, with F', 'ours_ufa': 'ours accumulated, two tests',
         'ours_ufa3': 'ours accumulated, with F', 'ours_ufa3A': 'ours accumulated, repair A + F'}
BASES = ('bevplace', 'egonn', 'imlpr', 'unilgl', 'unilgl_j10', 'sc', 'std', 'btc', 'segmap_native', 'segmap_same',
         'segmap_j10')
BNAME = {'bevplace': 'BEVPlace++', 'egonn': 'EgoNN', 'imlpr': 'ImLPR', 'unilgl': 'UniLGL',
         'unilgl_j10': 'UniLGL, 10 scans', 'sc': 'Scan Context', 'std': 'STD', 'btc': 'BTC',
         'segmap_native': 'SegMap native', 'segmap_same': 'SegMap, same data', 'segmap_j10': 'SegMap, 10 scans'}
COUNTS = ('all', 'ov', 'rev')


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{name}.json').write_text(json.dumps(obj, indent=1, default=float))


# ---- bootstrap ------------------------------------------------------------------------------------------------------
def weights(nb, key):
    """B x nb matrix of block multiplicities (blocks drawn with replacement), one generator per key."""
    rng = np.random.default_rng([SEED] + list(key))
    idx = rng.integers(0, nb, (B, nb))
    W = np.zeros((B, nb), np.float32)
    np.add.at(W, (np.repeat(np.arange(B), nb), idx.ravel()), 1.0)
    return W


def interval(W, blk, v):
    """95 % percentile interval of sum(v) under the block bootstrap (blk: block index per element)."""
    s = np.bincount(blk, weights=np.asarray(v, float), minlength=W.shape[1])
    t = W @ s.astype(np.float32)
    return float(np.quantile(t, 0.025)), float(np.quantile(t, 0.975))


def verdict_2pct(diff, n):
    return 'par' if abs(diff) <= 0.02 * n else ('ahead' if diff > 0 else 'behind')


def verdict_ci(lo, hi):
    return 'ahead' if lo > 0 else ('behind' if hi < 0 else 'par')


# ---- A3, car sets ---------------------------------------------------------------------------------------------------
def found_of(d):
    return d['acc'].to_numpy(bool) & (d['te'].to_numpy(float) <= 2.0) & (d['re'].to_numpy(float) <= 5.0)


def car_rows(s):
    """{method: own rows (seq, frame, found, ov, dmin)}; ours with F and repair A + F on the same queries."""
    base = pd.read_parquet(ROWS / f'{s}_ours_uf.parquet')
    keys = base[base['own']][['seq', 'frame', 'ov', 'dmin']].reset_index(drop=True)
    keys['seq'] = keys['seq'].astype(str)
    out = {}
    for m in ('ours_uf', 'ours_ufa') + BASES:
        f = ROWS / f'{s}_{m}.parquet'
        if not f.exists():
            continue
        d = pd.read_parquet(f)
        d = d[d['own']].copy()
        d['seq'] = d['seq'].astype(str)
        d['found'] = found_of(d)
        out[m] = d[['seq', 'frame', 'found', 'ov', 'dmin']].reset_index(drop=True)
    for m, src, col in (('ours_uf3', 'ours_uf3', 'acc3'), ('ours_ufa3', 'ours_ufa3', 'acc3'),
                        ('ours_ufa3A', 'ours_ufa3_odoA', 'acc')):
        d = pd.read_parquet(FROWS / f'{s}_{src}.parquet')
        d = d[d['own']].copy()
        d['seq'] = d['seq'].astype(str)
        d['acc'] = d[col]
        d['found'] = found_of(d)
        d = keys.merge(d[['seq', 'frame', 'found']], on=['seq', 'frame'], how='left', validate='1:1')
        d['found'] = d['found'].fillna(False).astype(bool)        # queries not run with repair A: refused (as the doc)
        out[m] = d
    return out


def car_blocks(s, keys):
    """Drive and place index per own query (keys: seq, frame), true positions of the calibration rows."""
    c = pd.read_parquet(CAL / 'rows' / f'car_{s}_ours_uf.parquet')
    c = c[c['kind'] == 'own'][['seq', 'frame', 'x', 'y']].copy()
    c['seq'] = c['seq'].astype(str)
    k = keys[['seq', 'frame']].merge(c, on=['seq', 'frame'], how='left', validate='1:1')
    if k['x'].isna().any():
        raise ValueError(f'{s}: {int(k["x"].isna().sum())} queries without a true position')
    if s in ('kgl', 'klc'):
        area = k['seq']
    elif s == 'nclt':
        area = pd.Series('nclt', index=k.index)
    else:
        area = k['seq'].str.rstrip('0123456789')
    cell = area + '_' + np.floor(k['x'] / CELL).astype(int).astype(str) + '_' + np.floor(k['y'] / CELL).astype(int).astype(str)
    drv = pd.factorize(k['seq'])[0]
    plc = pd.factorize(cell)[0]
    return k.assign(drive=drv, place=plc)


def mask(d, c):
    if c == 'all':
        return np.ones(len(d), bool)
    if c == 'ov':
        return d['ov'].fillna(0).to_numpy() >= 0.2
    return d['dmin'].fillna(np.inf).to_numpy() <= 5.0


def cmd_a3car(a):
    ref = json.loads((ROOT / 'data' / 'work' / 'demos' / 'paper_tables' / 'tables.json').read_text())['counts']
    res = dict(seed=SEED, B=B, cell=CELL, sets={}, checks=[])
    for si, s in enumerate(SETS):
        R = car_rows(s)
        keys = R['ours_uf'][['seq', 'frame']]
        K = car_blocks(s, keys)
        idx = {(q, f): i for i, (q, f) in enumerate(zip(K['seq'], K['frame']))}
        nb = dict(drive=int(K['drive'].max()) + 1, place=int(K['place'].max()) + 1)
        W = {b: weights(nb[b], (si, j)) for j, b in enumerate(('drive', 'place'))}
        S = dict(n=len(K), blocks=nb, rows={}, pairs=[])
        for m, d in R.items():
            ii = np.array([idx[(q, f)] for q, f in zip(d['seq'], d['frame'])])
            rec = {}
            for c in COUNTS:
                k = mask(d, c)
                v = d['found'].to_numpy(bool) & k
                rec[c] = dict(n=int(k.sum()), found=int(v.sum()),
                              drive=interval(W['drive'], K['drive'].to_numpy()[ii], v),
                              place=interval(W['place'], K['place'].to_numpy()[ii], v))
            S['rows'][m] = rec
            r = ref.get(f'{s}/{m}')
            if r is not None:
                res['checks'].append(dict(set=s, method=m, **{c: [rec[c]['found'], r[c]['found'], rec[c]['n'], r[c]['n']]
                                                              for c in COUNTS}))
        for b in BASES:
            if b not in R or (s == 'sejong' and b == 'std'):
                continue
            db = R[b]
            ii = np.array([idx[(q, f)] for q, f in zip(db['seq'], db['frame'])])
            for m in OURS:
                do = db[['seq', 'frame']].merge(R[m][['seq', 'frame', 'found']], on=['seq', 'frame'], how='left',
                                                validate='1:1')
                fo = do['found'].fillna(False).to_numpy(bool)
                fb = db['found'].to_numpy(bool)
                for c in COUNTS:
                    k = mask(db, c)
                    dv = (fo & k).astype(float) - (fb & k).astype(float)
                    n = int(k.sum())
                    lo_d, hi_d = interval(W['drive'], K['drive'].to_numpy()[ii], dv)
                    lo_p, hi_p = interval(W['place'], K['place'].to_numpy()[ii], dv)
                    diff = int(dv.sum())
                    S['pairs'].append(dict(base=b, ours=m, count=c, n=n, ours_found=int((fo & k).sum()),
                                           base_found=int((fb & k).sum()), diff=diff, drive=[lo_d, hi_d],
                                           place=[lo_p, hi_p], v2=verdict_2pct(diff, n),
                                           v_drive=verdict_ci(lo_d, hi_d), v_place=verdict_ci(lo_p, hi_p)))
        res['sets'][s] = S
        print(s, 'queries', len(K), 'blocks', nb, flush=True)
    bad = [c for c in res['checks'] if any(c[x][0] != c[x][1] or c[x][2] != c[x][3] for x in COUNTS)]
    res['checks_failed'] = bad
    print('check against paper_tables/tables.json:', len(res['checks']), 'rows,', len(bad), 'differ')
    save('a3car', res)
    report_a3car(res)


def report_a3car(res):
    for s, S in res['sets'].items():
        print(f"\n#### {SNAME[s]} ({S['n']:,} queries; {S['blocks']['drive']} drives, {S['blocks']['place']} places)\n")
        print('| Row | found (all) | 95 % by drives | 95 % by places |')
        print('|---|---|---|---|')
        for m, r in S['rows'].items():
            x = r['all']
            nm = ONAME.get(m, BNAME.get(m, m))
            print(f"| {nm} | {x['found']:,} | {x['drive'][0]:,.0f}-{x['drive'][1]:,.0f} | {x['place'][0]:,.0f}-{x['place'][1]:,.0f} |")
    print('\nChanged cells (two-test rows of ours, the verdict grids 7a1 / 7a2):')
    for s, S in res['sets'].items():
        for p in S['pairs']:
            if p['ours'] in ('ours_uf', 'ours_ufa') and p['v2'] != p['v_place']:
                print(s, p['ours'], p['base'], p['count'], p['diff'], p['n'], p['place'], p['v2'], '->', p['v_place'],
                      '| drive', p['v_drive'])


# ---- A3, Road Trip --------------------------------------------------------------------------------------------------
def rt_frame():
    """Ours single scan (frozen), the four baselines and the truth position per query: the reader of rtb_eval.load
    with the true position and the frame index kept."""
    import rtb
    import rtb_eval as E
    out = []
    for key, folder in rtb.OURS_FILES.items():
        r = E.key_route(key)
        for f in sorted(folder.glob(f'{key}__*.jsonl')):
            seq = f.stem.split('__')[1]
            Bm = {}
            for ms in (rtb.PAIR, ('egonn',), ('btc',)):
                bf = rtb.run_file(key, seq, ms)
                if bf.exists():
                    for x in map(json.loads, bf.read_text().splitlines()):
                        Bm.setdefault(x['stamp'], {}).update({m: x[m] for m in ms})
            for x in map(json.loads, f.read_text().splitlines()):
                Tg = np.asarray(x['truth']).reshape(4, 4)
                row = dict(key=key, route=r, group=E.group(key, seq), seq=seq, i=int(x['i']), stamp=x['stamp'],
                           d_map=x['d_map'], direction=x['direction'], ours_label=x['label'], x=Tg[0, 3], y=Tg[1, 3],
                           has_base=x['stamp'] in Bm and all(m in Bm[x['stamp']] for m in rtb.PAIR),
                           **{f'{m}_have': x['stamp'] in Bm and m in Bm[x['stamp']] for m in E.EVAL})
                b = Bm.get(x['stamp'])
                for m in E.EVAL:
                    e = None if b is None else b.get(m)
                    if e is None or e['est'] is None or e['score'] is None:
                        row.update({f'{m}_score': np.nan, f'{m}_raw': 'none'})
                        continue
                    T = np.asarray(e['est']).reshape(4, 4)
                    te = float(np.linalg.norm(T[:3, 3] - Tg[:3, 3]))
                    re = E.rot_err(Tg, T)
                    row.update({f'{m}_score': e['score'],
                                f'{m}_raw': 'found' if te <= 2 and re <= 5 else ('near' if te <= 15 else 'wrong')})
                out.append(row)
    return pd.DataFrame(out)


def cmd_a3rt(a):
    import rtb_eval as E
    cache = OUT / 'rt_frame.parquet'
    if cache.exists():
        f = pd.read_parquet(cache)
    else:
        f = rt_frame()
        OUT.mkdir(parents=True, exist_ok=True)
        f.to_parquet(cache)
    f = f[f['has_base']].reset_index(drop=True)
    for m in E.EVAL:
        f[f'{m}_place'] = False                                     # place recall is not used here
    t = E.thresholds(f)
    L = {('ours', '-'): f['ours_label']}
    for m in E.EVAL:
        for row in 'ABC':
            L[(m, row)] = E.labels(f, m, row, t)[0]
    # ours with F (single scan) and ours accumulated, repair A + F (final_f rows), joined on drive and frame / stamp
    u3 = pd.read_parquet(FROWS / 'rt_ours_uf3.parquet')[['set', 'seq', 'frame', 'lab', 'lab3']]
    f['set'] = f['key'].str.replace('_map', '', regex=False)
    m3 = f[['set', 'seq', 'i']].merge(u3.rename(columns={'frame': 'i'}), on=['set', 'seq', 'i'], how='left', validate='1:1')
    a3 = pd.read_parquet(FROWS / 'rt_ours_ufa3.parquet')[['set', 'seq', 'stamp', 'label3']]
    ma = f[['set', 'seq', 'stamp']].merge(a3, on=['set', 'seq', 'stamp'], how='left', validate='1:1')
    has3 = m3['lab3'].notna().to_numpy()
    chk_lab = int((m3.loc[has3, 'lab'].to_numpy() != f.loc[has3, 'ours_label'].to_numpy()).sum())
    L[('ours3', '-')] = m3['lab3'].fillna('n/a')
    L[('oursA3', '-')] = ma['label3'].fillna('n/a')
    # check against eval.json (recall, wrong per group and direction)
    ev = json.loads((E.rtb.OUT / 'eval.json').read_text())['result']
    diffs = 0
    for r in ev:
        g = f[(f['group'] == r['group']) & (f['direction'] == r['direction'])]
        lab = L[(r['method'], r['row'])][g.index]
        pos = g['d_map'] <= 5
        rec = float(((lab == 'found') & pos).sum() / max(pos.sum(), 1))
        if abs(rec - r['recall']) > 1e-9 or int((lab == 'wrong').sum()) != r['wrong'] or len(g) != r['queries']:
            diffs += 1
    print('check against eval.json:', len(ev), 'cells,', diffs, 'differ; frozen label vs rt_ours_uf3 lab:', chk_lab,
          'differ of', int(has3.sum()))
    f['cell'] = np.floor(f['x'] / CELL).astype(int).astype(str) + '_' + np.floor(f['y'] / CELL).astype(int).astype(str)
    res = dict(seed=SEED, B=B, cell=CELL, check=dict(cells=len(ev), differ=diffs, label_differ=chk_lab,
                                                     with_F_rows=int(has3.sum()), rows=len(f)), cells=[])
    oursrows = [('ours', '-'), ('ours3', '-'), ('oursA3', '-')]
    for gi, ((gname, dr), g) in enumerate(f.groupby(['group', 'direction'], sort=False)):
        g = g[g['d_map'] <= 5.0]                                    # positives: recall of the verdict cells
        if not len(g):
            continue
        drv = pd.factorize(g['seq'])[0]
        plc = pd.factorize(g['cell'])[0]
        W = dict(drive=weights(drv.max() + 1, (100 + gi, 0)), place=weights(plc.max() + 1, (100 + gi, 1)))
        C = dict(group=gname, direction=dr, positives=len(g), drives=int(drv.max() + 1), places=int(plc.max() + 1),
                 rows={}, pairs=[])
        for key_ in oursrows + [(m, r) for m in E.EVAL for r in 'ABC']:
            lab = L[key_][g.index]
            if key_[0] in E.EVAL and not g[f'{key_[0]}_have'].all():
                continue
            if (lab == 'n/a').any():
                continue
            v = (lab == 'found').to_numpy()
            C['rows']['|'.join(key_)] = dict(found=int(v.sum()), drive=interval(W['drive'], drv, v),
                                             place=interval(W['place'], plc, v))
        for o in oursrows:
            ko = '|'.join(o)
            if ko not in C['rows']:
                continue
            fo = (L[o][g.index] == 'found').to_numpy()
            for m in E.EVAL:
                for r in 'ABC':
                    kb = f'{m}|{r}'
                    if kb not in C['rows']:
                        continue
                    fb = (L[(m, r)][g.index] == 'found').to_numpy()
                    dv = fo.astype(float) - fb.astype(float)
                    d_ = int(dv.sum())
                    lo_d, hi_d = interval(W['drive'], drv, dv)
                    lo_p, hi_p = interval(W['place'], plc, dv)
                    C['pairs'].append(dict(ours=ko, base=kb, diff=d_, drive=[lo_d, hi_d], place=[lo_p, hi_p],
                                           v_strict='par' if d_ == 0 else ('ahead' if d_ > 0 else 'behind'),
                                           v2=verdict_2pct(d_, len(g)), v_drive=verdict_ci(lo_d, hi_d),
                                           v_place=verdict_ci(lo_p, hi_p)))
        res['cells'].append(C)
    save('a3rt', res)
    for C in res['cells']:
        print(f"\n{C['group']} / {C['direction']}: {C['positives']} positives, {C['drives']} drives, {C['places']} places")
        for k, r in C['rows'].items():
            print(f"  {k:12s} {r['found']:6d}  drives {r['drive'][0]:.0f}-{r['drive'][1]:.0f}  places {r['place'][0]:.0f}-{r['place'][1]:.0f}")
        for p in C['pairs']:
            if p['ours'] in ('ours|-', 'ours3|-') and p['v_strict'] != p['v_place']:
                print('   change', p['ours'], p['base'], p['diff'], p['place'], p['v_strict'], '->', p['v_place'])


# ---- A5, table of negatives -----------------------------------------------------------------------------------------
def q99_above(d, col, views_fn):
    """Share of rows whose raw value col lies above the 99 % value of the views of the row's map (no value: not above)."""
    above = np.zeros(len(d), bool)
    le001 = np.zeros(len(d), bool)
    for (stat, data, mkey), ii in d.groupby(['stat', 'data', 'mkey']).indices.items():
        v = views_fn(stat, data, mkey)
        v = v[np.isfinite(v)]
        x = np.nan_to_num(d[col].to_numpy(float)[ii], nan=-np.inf)
        above[ii] = x > np.quantile(v, 0.99)
        vs = np.sort(v)
        p = (len(vs) - np.searchsorted(vs, x, 'left') + 1) / (len(vs) + 1)
        le001[ii] = np.isfinite(x) & (p <= 0.01)
    return above, le001


def link_groups(xy, r=50.0):
    """Number of single-linkage groups (links shorter than r) of the points."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    xy = np.asarray(xy, float).reshape(-1, 2)
    if not len(xy):
        return 0
    p = cKDTree(xy).query_pairs(r, output_type='ndarray')
    A = coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), shape=(len(xy), len(xy)))
    return int(connected_components(A, directed=False)[0])


def line_rec(name, d, fm, mn, F3, uid, dev, views_fn=None, col='s', hard_b=None, n_scan_ci=False):
    """d: rows with x, y, grp; fm: rows that can be a false answer; mn: min(S, G); F3: F (NaN where none)."""
    import tail_proof as TP
    n = len(d)
    u = list(uid)
    nsc = len(set(u))
    xy = d[['x', 'y']].to_numpy(float)
    grp = d['grp'].astype(str).to_numpy()
    ul = pd.DataFrame(dict(g=grp, x=xy[:, 0], y=xy[:, 1], u=[str(x) for x in u])).drop_duplicates('u')
    lg = sum(link_groups(h[['x', 'y']].to_numpy()) for _, h in ul.groupby('g'))
    cells = len(set(zip(ul['g'], np.floor(ul['x'] / CELL).astype(int), np.floor(ul['y'] / CELL).astype(int))))
    rec = dict(line=name, dev=dev, rows=n, scans=nsc, sites_linked=lg, sites_cells=cells)
    if views_fn is not None:
        ab, le = q99_above(d, col, views_fn)
        rec.update(hard_share=float(ab.mean()), hard_k=int(ab.sum()), rank_le001=int(le.sum()),
                   rank_le001_share_of_answered=float(le.sum() / max(int(np.isfinite(d[col].to_numpy(float)).sum()), 1)))
    acc2 = fm & (mn >= 3 - 1e-12)
    for tag, acc in (('two', acc2), ('F', None if F3 is None else acc2 & (np.nan_to_num(F3, nan=-1) >= 3.7 - 1e-12))):
        if acc is None:
            rec[tag] = None
            continue
        if F3 is not None and tag == 'F' and np.isnan(F3[acc2]).any():
            raise ValueError(f'{name}: answered row without F')
        sz = TP.place_sizes(d, acc)
        de, ci = TP.cluster_ci(sz, n)
        de_s, ci_s = TP.cluster_ci(sz, nsc)
        rec[tag] = dict(k=int(acc.sum()), places=len(sz), rate=float(acc.sum() / n), lo=ci[0], hi=ci[1], deff=de,
                        rate_scans=float(acc.sum() / nsc), lo_scans=ci_s[0], hi_scans=ci_s[1])
    return rec


def hard_frames():
    """Hard queries of calibration.md 2 (own place taken out): best count b and lead l beyond 30 m from the 50 stored
    hypotheses, S and G with the full-map statistics (as crit_rate.hard_lines), F of final_f/tables/hard.json."""
    import tail_proof as TP
    hf = pd.DataFrame(json.loads((ROOT / 'data' / 'work' / 'demos' / 'final_f' / 'tables' / 'hard.json').read_text()))
    parts = []
    for f in sorted((CAL / 'hard').glob('scores_*.npz')):
        name = f.stem[len('scores_'):]
        rows = [json.loads(x) for x in (CAL / 'hard' / 'rows' / f'{name}.jsonl').read_text().splitlines()]
        rows = [r for r in rows if r['h'] is not None]
        n = len(rows)
        pos = np.array([np.asarray(r['T']).reshape(4, 4)[:3, 3] for r in rows])
        mkey = np.array([r['mkey'] for r in rows])
        b, l = np.full(n, np.nan), np.full(n, np.nan)
        for i, r in enumerate(rows):
            sc, tt = np.asarray(r['h']['score'], float), np.asarray(r['h']['t'], float).reshape(-1, 3)
            ok = np.isfinite(sc) & (np.hypot(tt[:, 0] - pos[i, 0], tt[:, 1] - pos[i, 1]) > 30.0)
            s_, t_ = sc[ok][:5], tt[ok][:5]
            if len(s_):
                j = int(np.argmax(s_))
                oth = np.hypot(t_[:, 0] - t_[j, 0], t_[:, 1] - t_[j, 1]) > 5.0
                b[i], l[i] = s_[j], s_[j] - (s_[oth].max() if oth.any() else 0.0)
        S, G = np.zeros(n), np.zeros(n)
        stat, data = rows[0]['stat'], rows[0]['data']
        for mk in np.unique(mkey):
            ii = np.flatnonzero(mkey == mk)
            vb, vl = TP.views(stat, data, mk)
            with np.errstate(all='ignore'):
                S[ii] = -np.log10(TP.tp(np.nan_to_num(b[ii], nan=-np.inf), TP.tail(vb)))
                G[ii] = -np.log10(TP.tp(np.nan_to_num(l[ii], nan=-np.inf), TP.tail(vl)))
        F = np.full(n, np.nan)
        for r in hf[hf['set'] == name].itertuples():
            ii = [i for i, x in enumerate(rows) if str(x['seq']) == str(r.seq) and x.get('frame') == r.frame and x['mkey'] == r.mkey]
            F[ii] = r.F
        parts.append(pd.DataFrame(dict(set=name, x=pos[:, 0], y=pos[:, 1], grp=name, mkey=mkey, stat=stat, data=data,
                                       b=b, S=S, G=G, F=F, has=np.isfinite(b),
                                       uid=[str(r.get('uid', (r['seq'], r['frame']))) for r in rows])))
    return pd.concat(parts, ignore_index=True)


def cmd_a5(a):
    import crit_rate as CR
    import tail_proof as TP

    def vb(stat, data, mkey):
        return TP.views(stat, data, mkey)[0]

    res = dict(lines=[], checks={})
    L = TP.lines('ours_uf')
    Fc = CR.car_F('ours_uf')
    car = {}
    for nm, pre in (('Car control (six sets)', 'control'), ('Car outside the map (six sets), > 50 m', 'outside')):
        d = CR.lab_frame(pd.concat([L[k] for k in L if k.startswith(pre)], ignore_index=True))
        d['own'] = d['kind'] != 'control'
        m = d.merge(Fc, on=['set', 'seq', 'frame', 'own'], how='left')
        assert len(m) == len(d)
        uid = list(zip(d['data'], d['seq'], d['frame']))
        car[pre] = (d, uid)
        res['lines'].append(line_rec(nm, d, TP.false_mask(d), np.minimum(d['S'], d['G']).to_numpy(float),
                                     m['F'].to_numpy(float), uid, 'test', vb))
        if pre == 'control':                                     # per set (the easy line is not one line)
            for s in SETS:
                g = d[d['set'] == s].reset_index(drop=True)
                mg = m[m['set'] == s].reset_index(drop=True)
                res['lines'].append(line_rec(f'  control, {SNAME[s]}', g, TP.false_mask(g),
                                             np.minimum(g['S'], g['G']).to_numpy(float), mg['F'].to_numpy(float),
                                             zip(g['data'], g['seq'], g['frame']), 'test', vb))
    d = CR.lab_frame(L['rt city'])
    x = CR.lab_frame(pd.read_parquet(FROWS / 'rt_ours_uf3.parquet'))
    x = x[x['set'] == 'rt_glen'][['seq', 'frame', 'F']]
    m = d.merge(x, on=['seq', 'frame'], how='left')
    res['lines'].append(line_rec('Road Trip city route, > 200 m', d, TP.false_mask(d), np.minimum(d['S'], d['G']).to_numpy(float),
                                 m['F'].to_numpy(float), zip(d['seq'], d['frame']), 'development area', vb))
    rt_city = (d, list(zip(d['data'], d['seq'], d['frame'])))
    pool = [car['control'], car['outside']]
    for nm, k, dev in (('Road Trip farm on the freeway map, > 200 m', 'rt farm on freeway', 'test'),
                       ('Joint maps without the own map, development', 'joint dev', 'development'),
                       ('Joint maps without the own map, test', 'joint test', 'test')):
        d = L[k]
        uid = list(zip(d['data'], d['seq'], d['frame']))
        F3 = None
        if k == 'rt farm on freeway':
            F3 = np.full(len(d), np.nan)                             # no answer on this line: F not needed
        res['lines'].append(line_rec(nm, d, TP.false_mask(d), np.minimum(d['S'], d['G']).to_numpy(float),
                                     F3 if F3 is not None else np.full(len(d), np.nan), uid, dev, vb))
        pool.append((d, uid))
    # the pool of 70,122 rows (all single-scan out-of-map lines but the city route)
    rows_p = sum(len(p[0]) for p in pool)
    u_line = sum(len(set(p[1])) for p in pool)                     # distinct scans per line, summed
    u_all = len(set().union(*[set(p[1]) for p in pool]))           # distinct scans over the pool (a scan in two lines once)
    k2 = sum(int((TP.false_mask(p[0]) & (np.minimum(p[0]['S'], p[0]['G']).to_numpy(float) >= 3 - 1e-12)).sum()) for p in pool)
    res['checks']['pool'] = dict(rows=rows_p, distinct_per_line_summed=u_line, distinct_over_pool=u_all, false_two=k2,
                                 with_city=rows_p + len(rt_city[0]),
                                 distinct_with_city=len(set().union(*[set(p[1]) for p in pool + [rt_city]])))
    print('pool:', res['checks']['pool'])
    # hard lines
    H = hard_frames()
    for nm, sel, dev in (('Hard queries, six car sets (place taken out)', ~H['set'].str.startswith('rt_'), 'test'),
                         ('Hard queries, Road Trip five routes (place taken out)', H['set'].str.startswith('rt_'),
                          'short road: development route; four locked routes')):
        g = H[sel].reset_index(drop=True)
        res['lines'].append(line_rec(nm, g, g['has'].to_numpy(bool), np.minimum(g['S'], g['G']).to_numpy(float),
                                     g['F'].to_numpy(float), g['uid'], dev, vb, col='b'))
    import hard_city as HC
    hc = pd.DataFrame(HC.evaluate('single', True))
    hc['grp'], hc['stat'], hc['data'], hc['mkey'] = 'rt_glen', 'rt_final_20', 'boreas', 'rt_glen_map'
    if 'b' not in hc:
        hc['b'] = np.nan
    F3 = np.where(hc['has'].to_numpy(bool), hc['F'].to_numpy(float), np.nan)
    rec = line_rec('Hard queries, Road Trip city route, all (place taken out)', hc, hc['has'].to_numpy(bool),
                   np.minimum(hc['S'], hc['G']).to_numpy(float), F3, hc['uid'], 'development area', vb, col='b')
    res['lines'].append(rec)
    # accumulated lines (stored odometry for the car lines; repair A for the city route)
    La = TP.lines('ours_ufa')
    Fa = CR.car_F('ours_ufa')
    for nm, pre in (('Car control (six sets), accumulated', 'control'), ('Car outside the map (six sets), > 120 m, accumulated', 'outside')):
        d = CR.lab_frame(pd.concat([La[k] for k in La if k.startswith(pre)], ignore_index=True))
        d['own'] = d['kind'] != 'control'
        m = d.merge(Fa, on=['set', 'seq', 'frame', 'own'], how='left')
        res['lines'].append(line_rec(nm, d, TP.false_mask(d), np.minimum(d['S'], d['G']).to_numpy(float),
                                     m['F'].to_numpy(float), zip(d['data'], d['seq'], d['frame']), 'test', vb))
    acc = [r for r in CR.acc_lines() if 'A odometry' in r['group']]
    for r in acc:
        res['lines'].append(dict(line='Road Trip city route, > 200 m, accumulated, repair A', dev='development area',
                                 rows=r['n'], scans=r['scans'], sites_linked=None, sites_cells=None,
                                 two=dict(k=r['0.001']['k'], places=r['0.001']['places'], rate=r['0.001']['rate'],
                                          lo=r['0.001']['lo'], hi=r['0.001']['hi']),
                                 F=dict(k=r['F3']['k'], places=r['F3']['places'], rate=r['F3']['rate'], lo=r['F3']['lo'],
                                        hi=r['F3']['hi'])))
    save('a5', res)
    print('| Line | data | rows | distinct scans | sites (linked / cells) | count above 99 % view value | false, two tests '
          '(places) | rate, interval by places (per 1,000) | false with F | rate with F |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for r in res['lines']:
        hs = f"{100 * r['hard_share']:.2f} % ({r['hard_k']:,})" if 'hard_share' in r else 'not computed'
        t, f3 = r['two'], r['F']

        def rt(c):
            return '-' if c is None else f"{1e3 * c['rate']:.3g} [{1e3 * c['lo']:.3g}, {1e3 * c['hi']:.3g}]"
        st = '-' if r['sites_linked'] is None else f"{r['sites_linked']:,} / {r['sites_cells']:,}"
        print(f"| {r['line']} | {r['dev']} | {r['rows']:,} | {r['scans']:,} | {st} | {hs} | {t['k']} ({t['places']}) | "
              f"{rt(t)} | {'-' if f3 is None else f3['k']} | {rt(f3)} |")


def cmd_tables(a):
    """Markdown tables of the document from the JSON outputs."""
    def iv(x):
        return f'{x[0]:,.0f} to {x[1]:,.0f}'

    def sg(v):
        return f'{v:+,d}'
    d = json.loads((OUT / 'a3car.json').read_text())
    print('\n### Car sets: found answers (all queries), 95 % interval\n')
    print('| Set | drives / places | Row | found | by drives | by places |')
    print('|---|---|---|---|---|---|')
    for s, S in d['sets'].items():
        nd = S['blocks']['drive']
        for m in OURS + BASES:
            if m not in S['rows']:
                continue
            x = S['rows'][m]['all']
            print(f"| {SNAME[s]} | {nd} / {S['blocks']['place']} | {ONAME.get(m, BNAME.get(m))} | {x['found']:,} | "
                  f"{iv(x['drive']) if nd >= 5 else '-'} | {iv(x['place'])} |")
    print('\n### Car sets: paired difference ours minus baseline, found answers on all queries of the baseline, '
          'interval by places (by drives in brackets where a set has 5 or more drives)\n')
    print('| Set | Baseline | n | single, two tests | single, with F | accumulated, two tests | accumulated, repair A + F |')
    print('|---|---|---|---|---|---|---|')
    for s, S in d['sets'].items():
        nd = S['blocks']['drive']
        P = {(p['base'], p['ours'], p['count']): p for p in S['pairs']}
        for b in BASES:
            if (b, 'ours_uf', 'all') not in P:
                continue
            cells = []
            for m in ('ours_uf', 'ours_uf3', 'ours_ufa', 'ours_ufa3A'):
                p = P[(b, m, 'all')]
                c = f"{sg(p['diff'])} [{iv(p['place'])}]"
                if nd >= 5:
                    c += f" ({iv(p['drive'])})"
                cells.append(c)
            print(f"| {SNAME[s]} | {BNAME[b]} | {P[(b, 'ours_uf', 'all')]['n']:,} | " + ' | '.join(cells) + ' |')
    print('\n### Car sets: every cell where the two rules differ (all ours rows; counts all / overlap / revisit)\n')
    print('| Set | Ours | Baseline | count | ours / baseline of n | difference [by places] | 2 % rule | interval rule (places) | by drives |')
    print('|---|---|---|---|---|---|---|---|---|')
    for s, S in d['sets'].items():
        nd = S['blocks']['drive']
        for p in S['pairs']:
            vd = p['v_drive'] if nd >= 5 else '-'
            if p['v2'] != p['v_place'] or (nd >= 5 and p['v2'] != vd):
                print(f"| {SNAME[s]} | {ONAME[p['ours']]} | {BNAME[p['base']]} | {p['count']} | {p['ours_found']:,} / "
                      f"{p['base_found']:,} of {p['n']:,} | {sg(p['diff'])} [{iv(p['place'])}] | {p['v2']} | {p['v_place']} | {vd} |")
    r = json.loads((OUT / 'a3rt.json').read_text())
    bases = [f'{m}|{x}' for m in ('bevplace', 'egonn', 'sc', 'btc') for x in 'ABC']
    bn = {'bevplace': 'BEVPlace++', 'egonn': 'EgoNN', 'sc': 'Scan Context', 'btc': 'BTC'}
    print('\n### Road Trip: found among the positives (true position within 5 m of the map drive), interval by places\n')
    print('| Route | Direction | positives | drives / places | ours single, two tests | ours single, with F | '
          'ours accumulated, repair A + F |')
    print('|---|---|---|---|---|---|---|')
    for C in r['cells']:
        cells = []
        for k in ('ours|-', 'ours3|-', 'oursA3|-'):
            x = C['rows'].get(k)
            cells.append('-' if x is None else f"{x['found']:,} [{iv(x['place'])}]")
        print(f"| {C['group']} | {C['direction']} | {C['positives']:,} | {C['drives']} / {C['places']} | " + ' | '.join(cells) + ' |')
    print('\n### Road Trip: paired difference ours single with F minus each baseline row, found among the positives, '
          'interval by places; mark: + / = / - by the interval (n/a: fewer than 5 places); * the strict verdict differs\n')
    print('| Route | Direction | ' + ' | '.join(f"{bn[b.split('|')[0]]} {b.split('|')[1]}" for b in bases) + ' |')
    print('|---|---|' + '---|' * len(bases))
    for C in r['cells']:
        P = {p['base']: p for p in C['pairs'] if p['ours'] == ('ours3|-' if 'ours3|-' in C['rows'] else 'ours|-')}
        cells = []
        for b in bases:
            p = P.get(b)
            if p is None:
                cells.append('not run')
                continue
            mk = 'n/a' if C['places'] < 5 else {'ahead': '+', 'par': '=', 'behind': '-'}[p['v_place']]
            star = '*' if C['places'] >= 5 and p['v_place'] != p['v_strict'] else ''
            cells.append(f"{sg(p['diff'])} [{p['place'][0]:,.0f}, {p['place'][1]:,.0f}] {mk}{star}")
        tag = '' if 'ours3|-' in C['rows'] else ' (frozen row; no F row)'
        print(f"| {C['group']}{tag} | {C['direction']} | " + ' | '.join(cells) + ' |')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['a3car', 'a3rt', 'a5', 'tables', 'all'])
    a = ap.parse_args()
    for c in (['a3car', 'a3rt', 'a5'] if a.cmd == 'all' else [a.cmd]):
        globals()[f'cmd_{c}'](a)


if __name__ == '__main__':
    main()
