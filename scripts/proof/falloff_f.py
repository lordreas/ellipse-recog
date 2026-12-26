"""Fall-off of recall with the distance to the map drive and recall form (a) for the final design with the third test
F and for the accumulated query with repair A (docs/proof/falloff_f.md). Stored rows only; no method is run.

Rows (six kinds):
  single, two tests         Road Trip: rt_ours_uf3.parquet (lab); car: paper_tables/rows/<set>_ours_uf.parquet
  single, + F               rt_ours_uf3.parquet (lab3); car: final_f/rows/<set>_ours_uf3.parquet (lab3)
  acc. stored odo, two      Road Trip: proof/rt_rows.parquet (row accumulation); car: paper_tables/rows/<set>_ours_ufa
  acc. stored odo, + F      car only: final_f/rows/<set>_ours_ufa3.parquet (lab3)
  acc. repair A, two        Road Trip: final_f/rt_acc/*.jsonl (label2); car: final_f/rows/<set>_ours_ufa3_odoA.parquet
                            (S >= 3 and G >= 3: the two tests on the stored S and G of the A run)
  acc. repair A, + F        Road Trip: rt_acc (label3); car: <set>_ours_ufa3_odoA.parquet (acc)
Distance to the map drive: Road Trip d_map of the rows (query truth to the nearest map keyframe); car sets dmin of the
paper_tables rows (true distance to the nearest map entry; loop closure: the map at query time, inf before the first
block map). Evaluation only (the rows carry pose errors computed from the truth).

  falloff_f.py            writes data/work/demos/proof/falloff_f.json and falloff_f_tables.md
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEM = ROOT / 'data' / 'work' / 'demos'
FF = DEM / 'final_f'
PT = DEM / 'paper_tables' / 'rows'
PROOF = DEM / 'proof'
RT_SUMMARY = Path('/media/leonard/T9/ellipse-recog/work/boreas_rt_full/summary.md')
BANDS = [(0, 5, '0-5'), (5, 15, '5-15'), (15, 30, '15-30'), (30, 50, '30-50'), (50, 200, '50-200'),
         (200, np.inf, '>200')]
SETS = ('kgl', 'klc', 'mlc', 'mxs', 'nclt', 'sejong')
SETNAME = {'kgl': 'KITTI global localisation', 'klc': 'KITTI loop closure', 'mlc': 'MulRan loop closure',
           'mxs': 'MulRan across sessions', 'nclt': 'NCLT', 'sejong': 'MulRan Sejong'}
ROUTES = ('farm', 'short', 'glen', 'l0806', 'l1204', 'l0718', 'freeway')
RTNAME = {'farm': 'Farm loop', 'short': 'Short road', 'glen': 'Glen Shields', 'l0806': 'Loop of 2025-08-06',
          'l1204': 'Loop of 2024-12-04', 'l0718': 'Loop of 2025-07-18', 'freeway': 'Freeway',
          'farm_control_full': 'Farm loop, control (full freeway map)',
          'farm_control_old': 'Farm loop, control (freeway map, scans on disk then)'}
KINDS = ('single2', 'single3', 'acc2', 'acc3', 'accA2', 'accA3')
KNAME = {'single2': 'single, two tests', 'single3': 'single, + F', 'acc2': 'accumulated, stored odometry, two tests',
         'acc3': 'accumulated, stored odometry, + F', 'accA2': 'accumulated, repair A, two tests',
         'accA3': 'accumulated, repair A, + F'}
CLASSES = ('found', 'near', 'wrong', 'refused')


def labels(te, re_, acc):
    lab = np.where((te <= 2) & (re_ <= 5), 'found', np.where(te <= 15, 'near', 'wrong'))
    return np.where(acc, lab, 'refused')


def norm(lab):
    return pd.Series(lab).astype(str).replace({'none': 'refused'}).to_numpy()


def band(d):
    d = np.asarray(d, float)
    out = np.full(len(d), 'no map', dtype=object)          # loop closure before the first block map (inf)
    for lo, hi, b in BANDS:
        out[(d >= lo) & (d < hi) & np.isfinite(d)] = b
    return out


def cnt(lab):
    lab = np.asarray(lab)
    return {k: int((lab == k).sum()) for k in CLASSES} | {'queries': int(len(lab))}


# ---- Road Trip ---------------------------------------------------------------------------------------------------
def rt_frame():
    """One row per Road Trip query (route, drive, stamp) with d_map, direction and the label of every row kind."""
    s = pd.read_parquet(FF / 'rows' / 'rt_ours_uf3.parquet')
    s['route'] = s['set'].str.replace('^rt_', '', regex=True)
    s['single2'], s['single3'] = norm(s['lab']), norm(s['lab3'])
    rr = pd.read_parquet(PROOF / 'rt_rows.parquet')
    rs = rr[rr['row'] == 'single'].rename(columns={'i': 'frame'})
    chk = {}
    m = s.merge(rs[['route', 'seq', 'frame', 'stamp', 'd_map', 'direction', 'lab']], on=['route', 'seq', 'frame'],
                how='left', suffixes=('', '_rr'))
    chk['single_rows_without_recount_row'] = int(m['stamp'].isna().sum())
    chk['single_d_map_differs'] = int((~np.isclose(m['d_map'], m['d_map_rr'])).sum())
    chk['single_direction_differs'] = int((m['direction'] != m['direction_rr']).sum())
    chk['single_label_differs_from_recount'] = int((m['single2'] != m['lab_rr']).sum())
    d = m[['route', 'seq', 'frame', 'stamp', 'd_map', 'direction', 'single2', 'single3']].copy()
    d['stamp'] = d['stamp'].astype(np.int64)
    ra = rr[rr['row'] == 'accumulation'][['route', 'seq', 'stamp', 'd_map', 'direction', 'lab']]
    d = d.merge(ra.rename(columns={'lab': 'acc2', 'd_map': 'd_map_acc', 'direction': 'dir_acc'}),
                on=['route', 'seq', 'stamp'], how='left')
    chk['acc_rows_missing'] = int(d['acc2'].isna().sum())
    chk['acc_d_map_differs'] = int((~np.isclose(d['d_map'], d['d_map_acc'])).sum())
    chk['acc_direction_differs'] = int((d['direction'] != d['dir_acc']).sum())
    a = pd.DataFrame([json.loads(x) for f in sorted((FF / 'rt_acc').glob('*.jsonl'))
                      for x in f.read_text().splitlines() if x.strip()])
    a['route'] = a['map'].str.replace('^rt_', '', regex=True).str.replace('_map$', '', regex=True)
    a['accA2'], a['accA3'] = norm(a['label2']), norm(a['label3'])
    chk['A_rows'] = int(len(a))
    chk['A_drives'] = int(a['seq'].nunique())
    chk['A_duplicates'] = int(a.duplicated(['route', 'seq', 'stamp']).sum())
    d = d.merge(a[['route', 'seq', 'stamp', 'd_map', 'direction', 'accA2', 'accA3']].rename(
        columns={'d_map': 'd_map_A', 'direction': 'dir_A'}), on=['route', 'seq', 'stamp'], how='left')
    chk['A_rows_missing'] = int(d['accA2'].isna().sum())
    chk['A_d_map_differs'] = int((~np.isclose(d['d_map'], d['d_map_A'])).sum())
    chk['A_direction_differs'] = int((d['direction'] != d['dir_A']).sum())
    d['acc3'] = None                                           # not available on the Road Trip (no object counts)
    d['band'] = band(d['d_map'])
    ctl = rr[(rr['row'] == 'single') & rr['route'].str.startswith('farm_control')].copy()
    ctl['single2'] = ctl['lab']
    ctl['band'] = band(ctl['d_map'])
    return d, ctl, chk


def rt_tables(d, ctl):
    out = {}
    for (route, dr, b), g in d.groupby(['route', 'direction', 'band']):
        out[f'{route}|{dr}|{b}'] = {k: (cnt(g[k]) if g[k].notna().all() else None) for k in KINDS}
    for (route, dr, b), g in ctl.groupby(['route', 'direction', 'band']):
        out[f'{route}|{dr}|{b}'] = {'single2': cnt(g['single2'])}
    return out


def num(x):
    return int(str(x).replace(',', ''))


def rt_check(tab):
    """Stored fall-off tables (boreas_rt.md: single scan, non-freeway; summary.md: single and accumulation, every
    route and the farm control) against the two-test rows here: queries, found, wrong per cell."""
    names = {v: k for k, v in RTNAME.items()} | {'Glen Shields, 2020 map': 'glen'}
    res, n = [], 0
    for path, has_row in ((ROOT / 'docs' / 'boreas_rt.md', False), (RT_SUMMARY, True)):
        txt = path.read_text().split('## Fall-off')[1].split('\n## ')[0]
        for ln in txt.splitlines():
            c = [x.strip() for x in ln.strip().strip('|').split('|')]
            if len(c) < 7 or c[0] not in names:
                continue
            if has_row:
                route, row, dr, b, q, f, w = names[c[0]], c[1], c[2], c[3], num(c[4]), num(c[5]), num(c[7])
            else:
                route, row, dr, b, q, f, w = names[c[0]], 'single', c[1], c[2], num(c[3]), num(c[4]), num(c[6])
            k = 'single2' if row == 'single' else 'acc2'
            v = tab.get(f'{route}|{dr}|{b}', {}).get(k)
            n += 1
            mine = None if v is None else [v['queries'], v['found'], v['wrong']]
            if mine != [q, f, w]:
                res.append(dict(doc=path.name, route=route, row=row, direction=dr, band=b, stored=[q, f, w], here=mine))
    return dict(cells_compared=n, differences=res)


# ---- car sets ----------------------------------------------------------------------------------------------------
def car_frame(s):
    """Own queries of a car set with dmin, pos (papers' positive) and the label of every row kind."""
    chk = {}
    p1 = pd.read_parquet(PT / f'{s}_ours_uf.parquet')
    pa = pd.read_parquet(PT / f'{s}_ours_ufa.parquet')
    d = p1[p1['own']][['seq', 'frame', 'dmin', 'pos', 'te', 're', 'acc']].copy()
    d['seq'] = d['seq'].astype(str)
    d['single2'] = labels(d['te'].to_numpy(float), d['re'].to_numpy(float), d['acc'].to_numpy(bool))
    a = pa[pa['own']][['seq', 'frame', 'dmin', 'te', 're', 'acc']].copy()
    a['seq'] = a['seq'].astype(str)
    a['acc2'] = labels(a['te'].to_numpy(float), a['re'].to_numpy(float), a['acc'].to_numpy(bool))
    d = d.merge(a[['seq', 'frame', 'dmin', 'acc2']].rename(columns={'dmin': 'dmin_a'}), on=['seq', 'frame'], how='left')
    chk['acc_rows_missing'] = int(d['acc2'].isna().sum())
    chk['dmin_single_vs_acc_differs'] = int((~np.isclose(d['dmin'], d['dmin_a'], equal_nan=True)).sum())
    for meth, k2, k3 in (('ours_uf3', 'single2', 'single3'), ('ours_ufa3', 'acc2', 'acc3')):
        f = pd.read_parquet(FF / 'rows' / f'{s}_{meth}.parquet')
        f = f[f['own']].copy()
        f['seq'] = f['seq'].astype(str)
        f[k3] = norm(f['lab3'])
        f['_l2'] = norm(f['lab2'])
        d = d.merge(f[['seq', 'frame', k3, '_l2']], on=['seq', 'frame'], how='left')
        chk[f'{meth}_rows_missing'] = int(d[k3].isna().sum())
        chk[f'{meth}_lab2_differs_from_paper_rows'] = int((d['_l2'] != d[k2]).sum())
        chk[f'{meth}_no_statistic'] = int((d[k3] == 'no_statistic').sum())
        d = d.drop(columns='_l2')
    o = pd.read_parquet(FF / 'rows' / f'{s}_ours_ufa3_odoA.parquet')
    o = o[o['own']].copy()
    o['seq'] = o['seq'].astype(str)
    te, re_ = o['te'].to_numpy(float), o['re'].to_numpy(float)
    acc2 = (o['S'].to_numpy(float) >= 3) & (o['G'].to_numpy(float) >= 3)
    chk['A_three_not_within_two'] = int((o['acc'].to_numpy(bool) & ~acc2).sum())
    o['accA2'], o['accA3'] = labels(te, re_, acc2), labels(te, re_, o['acc'].to_numpy(bool))
    d = d.merge(o[['seq', 'frame', 'accA2', 'accA3']], on=['seq', 'frame'], how='left')
    nr = d['accA2'].isna()
    chk['A_not_run_own'] = int(nr.sum())
    chk['A_not_run_own_answered_in_stored_row'] = int((nr & (d['acc2'] != 'refused')).sum())
    chk['A_not_run_own_within_5m'] = int((nr & (d['dmin'] <= 5)).sum())
    chk['A_not_run_own_dmin_min'] = float(d.loc[nr, 'dmin'].min()) if nr.any() else None
    d.loc[nr, ['accA2', 'accA3']] = 'refused'                  # no map and no answer in the stored row (section 8)
    d['band'] = band(d['dmin'])
    return d, chk


PTNAME = {'KITTI global loc.': 'kgl', 'KITTI loop closure': 'klc', 'MulRan loop closure': 'mlc',
          'MulRan across sessions': 'mxs', 'NCLT': 'nclt', 'MulRan Sejong': 'sejong'}


def stored_form_a():
    """Column "Recall revisit" of docs/paper_tables.md tables 1-2 (ours): {(set, kind): (found, positives)}."""
    txt = (ROOT / 'docs' / 'paper_tables.md').read_text().split('### 1-2.')[1].split('\n### ')[0]
    out, cur = {}, None
    for ln in txt.splitlines():
        if ln.startswith('**') and ln.strip('* ') in PTNAME:
            cur = PTNAME[ln.strip('* ')]
        c = [x.strip() for x in ln.strip().strip('|').split('|')]
        if cur and c and c[0] in ('Ours, single scan', 'Ours, accumulation'):
            f, p = c[-1].split('(')[1].rstrip(')').split('/')
            out[(cur, 'single2' if 'single' in c[0] else 'acc2')] = (num(f), num(p))
    return out


def form_a(d, mask):
    out = {}
    for k in KINDS:
        f = int(((d[k] == 'found') & mask).sum())
        out[k] = dict(found=f, positives=int(mask.sum()), pct=round(100.0 * f / max(int(mask.sum()), 1), 1))
    return out


# ---- markdown ----------------------------------------------------------------------------------------------------
def fmt(v):
    return '-' if v is None else f"{v['found']:,} / {v['near']:,} / {v['wrong']:,} / {v['refused']:,}"


def pct(v):
    return '-' if v is None or not v['queries'] else f"{100.0 * v['found'] / v['queries']:.1f}"


BORDER = ['0-5', '5-15', '15-30', '30-50', '50-200', '>200', 'no map']


def md_bands(tab, keys, title, label):
    L = [f'**{title}**', '', f'| {label} | Direction | Distance (m) | Queries | ' +
         ' | '.join(KNAME[k] for k in KINDS) + ' |', '|---|---|---|---|' + '---|' * len(KINDS)]
    for name, key, dr in keys:
        for b in BORDER:
            v = tab.get(f'{key}|{dr}|{b}')
            if v is None:
                continue
            q = next(x['queries'] for x in v.values() if x is not None)
            L.append(f'| {name} | {dr} | {b} | {q:,} | ' +
                     ' | '.join(f'{fmt(v.get(k))} ({pct(v.get(k))} %)' if v.get(k) else '-' for k in KINDS) + ' |')
    return L


def main():
    res = dict(rt={}, car={}, checks={})
    d, ctl, chk = rt_frame()
    res['checks']['rt'] = chk
    tab = rt_tables(d, ctl)
    res['rt'] = tab
    res['checks']['rt_stored_falloff'] = rt_check(tab)
    # Road Trip totals per route and direction (check against final_design_f.md section 5)
    res['rt_totals'] = {f'{r}|{dr}': {k: (cnt(g[k]) if g[k].notna().all() else None) for k in KINDS}
                        for (r, dr), g in d.groupby(['route', 'direction'])}
    L = []
    keys = [(RTNAME[r], r, dr) for r in ROUTES for dr in ('same', 'opposite')]
    L += md_bands(tab, keys, 'Road Trip', 'Route') + ['']
    keys = [(RTNAME[r], r, dr) for r in ('farm_control_full', 'farm_control_old') for dr in ('same', 'opposite')]
    L += md_bands(tab, keys, 'Road Trip, farm control on the freeway map (single scan, two tests only)', 'Route') + ['']
    fa = ['| Set | Positives | ' + ' | '.join(KNAME[k] for k in KINDS) + ' |', '|---|---|' + '---|' * len(KINDS)]
    carL = []
    for s in SETS:
        cd, cchk = car_frame(s)
        res['checks'][s] = cchk
        t = {}
        for b, g in cd.groupby('band'):
            t[f'{s}|all|{b}'] = {k: cnt(g[k]) for k in KINDS}
        res['car'][s] = dict(bands=t, totals={k: cnt(cd[k]) for k in KINDS},
                             form_a_5m=form_a(cd, (cd['dmin'] <= 5).to_numpy()))
        rows = [('5 m', res['car'][s]['form_a_5m'])]
        if s == 'mlc':
            res['car'][s]['form_a_3m_papers'] = form_a(cd, cd['pos'].to_numpy(bool))
            rows.append(('3 m (papers)', res['car'][s]['form_a_3m_papers']))
        for nm, v in rows:
            fa.append(f"| {SETNAME[s]} ({nm}) | {v['single2']['positives']:,} | " +
                      ' | '.join(f"{v[k]['pct']} ({v[k]['found']:,})" for k in KINDS) + ' |')
        carL += md_bands(t, [(SETNAME[s], s, 'all')], SETNAME[s], 'Set') + ['']
    st = stored_form_a()
    diff = [dict(set=s, kind=k, stored=v, here=(res['car'][s]['form_a_5m'][k]['found'],
                                                res['car'][s]['form_a_5m'][k]['positives']))
            for (s, k), v in st.items()
            if v != (res['car'][s]['form_a_5m'][k]['found'], res['car'][s]['form_a_5m'][k]['positives'])]
    res['checks']['stored_form_a'] = dict(cells_compared=len(st), differences=diff)
    L += ['**Form (a), car sets: found among the positives (map entry within the radius), % (numerator)**', ''] + fa
    tl = ['| Set | ' + ' | '.join(KNAME[k] for k in KINDS) + ' |', '|---|' + '---|' * len(KINDS)]
    for s in SETS:
        tl.append(f'| {SETNAME[s]} | ' + ' | '.join(fmt(res['car'][s]['totals'][k]) for k in KINDS) + ' |')
    L += ['', '**Car sets, all own queries: found / near / wrong / refused**', ''] + tl
    tl = ['| Route | Direction | Queries | ' + ' | '.join(KNAME[k] for k in KINDS) + ' |',
          '|---|---|---|' + '---|' * len(KINDS)]
    for r in ROUTES:
        for dr in ('same', 'opposite'):
            v = res['rt_totals'].get(f'{r}|{dr}')
            if v:
                tl.append(f"| {RTNAME[r]} | {dr} | {v['single2']['queries']:,} | " +
                          ' | '.join(fmt(v[k]) for k in KINDS) + ' |')
    L += ['', '**Road Trip, all queries of a route and direction: found / near / wrong / refused**', ''] + tl
    L += [''] + carL
    PROOF.mkdir(parents=True, exist_ok=True)
    (PROOF / 'falloff_f.json').write_text(json.dumps(res, indent=1, default=float))
    (PROOF / 'falloff_f_tables.md').write_text('\n'.join(L) + '\n')
    print(json.dumps(res['checks'], indent=1, default=float))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
