"""Critique check 1 (docs/proof/critique_checks.md): sensitivity of the third test F. Stored rows only; no engine run.

  crit_f.py sweep     found / near / wrong / refused per set and F level (3.0-4.5, step 0.1, and no F), S and G at 3
  crit_f.py margin    every stored false answer of the two-test design: its F and the level that removes it; cost
                      of each level in found answers on the locked data

Inputs: data/work/demos/final_f/rows/*_ours_uf3 / ufa3 (locked car sets; Road Trip single scan and accumulated with
the A odometry), data/work/demos/final_f/tables/hard.json (hard queries), the audit's development rows
(scripts/fp_audit/fp_table.sets(): KITTI, MulRan, NCLT development drives, city route and short road samples),
/media/leonard/T9/ellipse-recog/calibration/rows (distance to the map of the car queries).
Output: data/work/demos/proof/critique/sweep.json, margin.json and printed markdown tables. Evaluation side only.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FF = ROOT / 'data' / 'work' / 'demos' / 'final_f'
CAL = Path('/media/leonard/T9/ellipse-recog/calibration/rows')
OUT = ROOT / 'data' / 'work' / 'demos' / 'proof' / 'critique'
LEVELS = [None] + [round(3.0 + 0.1 * i, 1) for i in range(16)]
CAR = ('kgl', 'klc', 'mlc', 'mxs', 'nclt', 'sejong')
NAMES = {'kgl': 'KITTI global localisation', 'klc': 'KITTI loop closure', 'mlc': 'MulRan loop closure',
         'mxs': 'MulRan across sessions', 'nclt': 'NCLT', 'sejong': 'MulRan Sejong'}
RT_NAME = {'rt_short': 'short road (dev)', 'rt_glen': 'city route (dev)', 'rt_l1204': 'loop 2024-12-04',
           'rt_farm': 'farm', 'rt_freeway': 'freeway', 'rt_l0718': 'loop 2025-07-18', 'rt_l0806': 'loop 2025-08-06'}
DEV_RT = ('rt_short', 'rt_glen')


def fisher(S, O):
    """F = -log10[q (1 - ln q)], q = 10^-S 10^-O (docs/map_null.md section 17), written again."""
    lnq = -(np.asarray(S, float) + np.asarray(O, float)) * np.log(10)
    return -(lnq + np.log1p(-lnq)) / np.log(10)


def lv(x):
    return 'no F' if x is None else f'{x:.1f}'


def keep(acc, F, level):
    return acc if level is None else acc & (F >= level - 1e-12)


def tally(lab2, own, acc, F, level):
    """lab2: label of the answer of the two-test rule ('found', 'near', 'wrong', 'none'); own: own query (else
    control). Returns found / near / wrong / refused of the own queries and the control answers."""
    a = keep(acc, F, level)
    own = np.asarray(own, bool)
    lab = np.where(a, lab2, 'none')
    return dict(found=int(((lab == 'found') & own).sum()), near=int(((lab == 'near') & own).sum()),
                wrong=int(((lab == 'wrong') & own).sum()), refused=int((own & ~a).sum()),
                control=int((a & ~own).sum()))


# ---- the row groups -------------------------------------------------------------------------------------------------
def car_rows():
    out = {}
    for b in CAR:
        for meth, row in (('ours_uf3', 'single'), ('ours_ufa3', 'accumulated')):
            d = pd.read_parquet(FF / 'rows' / f'{b}_{meth}.parquet')
            out[(b, row)] = d
    return out


def groups():
    """(name, part, data) with part 'dev' or 'locked'; data dict(lab2, own, acc, F, ids)."""
    G = []
    for (b, row), d in car_rows().items():
        G.append((f'{NAMES[b]}, {row}', 'locked', 'car',
                  dict(lab2=d['lab2'].to_numpy(object), own=d['own'].to_numpy(bool), acc=d['acc'].to_numpy(bool),
                       F=d['F'].to_numpy(float), ids=(b + ' ' + row + ' ' + d['seq'].astype(str) + ' / ' + d['frame'].astype(str)).to_numpy())))
    x = pd.read_parquet(FF / 'rows' / 'rt_ours_uf3.parquet')
    for st in RT_NAME:
        for dr in ('same', 'opposite'):
            h = x[(x['set'] == st) & (x['direction'] == dr)]
            if len(h):
                G.append((f'RT {RT_NAME[st]}, {dr}, single', 'dev' if st in DEV_RT else 'locked', 'rt1',
                          dict(lab2=h['lab'].to_numpy(object), own=np.ones(len(h), bool), acc=h['acc'].to_numpy(bool),
                               F=h['F'].to_numpy(float), ids=('RT single ' + h['seq'] + ' / ' + h['frame'].astype(str)).to_numpy())))
    a = pd.read_parquet(FF / 'rows' / 'rt_ours_ufa3.parquet')
    for st in RT_NAME:
        for dr in ('same', 'opposite'):
            h = a[(a['set'] == st) & (a['direction'] == dr)]
            if len(h):
                G.append((f'RT {RT_NAME[st]}, {dr}, accumulated (A)', 'dev' if st in DEV_RT else 'locked', 'rtacc',
                          dict(lab2=h['label2'].to_numpy(object), own=np.ones(len(h), bool),
                               acc=h['accept2'].to_numpy(bool), F=h['F'].to_numpy(float),
                               ids=('RT acc A ' + h['seq'] + ' / ' + h['i'].astype(str)).to_numpy())))
    return G


def dev_car_groups():
    """Development car drives of the audit (single scan; KITTI, MulRan, NCLT development drives): S, G, O of the
    audit's offline re-decision; F written again here."""
    sys.path.insert(0, str(ROOT / 'scripts' / 'fp_audit'))
    import fp_table as T
    G = []
    for st, row, d in T.sets():
        if not st.startswith('dev_'):
            continue
        ok = np.isfinite(d['s'].to_numpy(float))
        S, Gs = d['S'].to_numpy(float), d['G'].to_numpy(float)
        acc = ok & (S >= 3) & (Gs >= 3)
        lab = d['lab'].to_numpy(object)
        own = lab != 'control'
        lab2 = np.where(own, lab, 'control')
        G.append((f'{st} ({row})', 'dev', 'cardev',
                  dict(lab2=lab2, own=own, acc=acc, F=fisher(S, d['O'].to_numpy(float)),
                       ids=(st + ' ' + d['seq'].astype(str) + ' / ' + d['frame'].astype(str)).to_numpy())))
    return G


def out_of_map_groups():
    """Out-of-map and control lines of final_design_f.md section 4 that have an object count."""
    L = []
    car = car_rows()
    for row, meth, dmin in (('single', 'ours_uf', 50.0), ('accumulated', 'ours_ufa', 120.0)):
        ctl = [car[(b, row)] for b in CAR]
        c = pd.concat([d[~d['own']] for d in ctl], ignore_index=True)
        L.append((f'Car control (six sets), {row}', 'locked',
                  dict(n=len(c), acc=c['acc'].to_numpy(bool), F=c['F'].to_numpy(float))))
        parts = []
        for b in CAR:
            cal = pd.read_parquet(CAL / f'car_{b}_{meth}.parquet')
            cal = cal[(cal['kind'] == 'own') & (cal['dmin'] > dmin)][['seq', 'frame']].astype({'seq': str, 'frame': int})
            d = car[(b, row)]
            d = d[d['own']].astype({'seq': str, 'frame': int})
            m = cal.merge(d, on=['seq', 'frame'], how='left')
            if m['acc'].isna().any():
                raise ValueError(f'{b} {row}: out-of-map rows without a row of final_f')
            parts.append(m)
        o = pd.concat(parts, ignore_index=True)
        fm = o['acc'].to_numpy(bool) & (o['te'].to_numpy(float) > 15.0)
        L.append((f'Car outside the map (six sets), {row}', 'locked', dict(n=len(o), acc=fm, F=o['F'].to_numpy(float))))
    x = pd.read_parquet(FF / 'rows' / 'rt_ours_uf3.parquet')
    g = x[(x['set'] == 'rt_glen') & (x['d_map'] > 200)]
    L.append(('RT city route > 200 m, single', 'dev', dict(n=len(g), acc=g['acc'].to_numpy(bool), F=g['F'].to_numpy(float))))
    a = pd.read_parquet(FF / 'rows' / 'rt_ours_ufa3.parquet')
    g = a[(a['set'] == 'rt_glen') & (a['d_map'] > 200)]
    L.append(('RT city route > 200 m, accumulated (A)', 'dev',
              dict(n=len(g), acc=g['accept2'].to_numpy(bool), F=g['F'].to_numpy(float))))
    h = pd.DataFrame(json.loads((FF / 'tables' / 'hard.json').read_text()))
    for nm, sel in (('Hard queries, six car sets (12,000)', ~h['set'].str.startswith('rt_')),
                    ('Hard queries, Road Trip (5,000)', h['set'].str.startswith('rt_'))):
        hh = h[sel]
        L.append((nm, 'locked', dict(n=None, acc=np.ones(len(hh), bool), F=hh['F'].to_numpy(float))))
    return L


# ---- commands -------------------------------------------------------------------------------------------------------
def cmd_sweep():
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(levels=[lv(x) for x in LEVELS], groups=[], lines=[], remaining=[])
    G = groups() + dev_car_groups()
    for part in ('dev', 'locked'):
        print(f'\n### {part}: found / near / wrong / refused (control answers)\n')
        print('| Set | ' + ' | '.join(lv(x) for x in LEVELS) + ' |')
        print('|---|' + '---|' * len(LEVELS))
        for name, p, kind, d in G:
            if p != part:
                continue
            t = [tally(d['lab2'], d['own'], d['acc'], d['F'], x) for x in LEVELS]
            res['groups'].append(dict(name=name, part=p, kind=kind, n_own=int(d['own'].sum()), n_control=int((~d['own']).sum()),
                                      **{lv(x): c for x, c in zip(LEVELS, t)}))
            cell = [f"{c['found']} / {c['near']} / {c['wrong']} / {c['refused']}" + (f" ({c['control']})" if (~d['own']).any() else '')
                    for c in t]
            print(f'| {name} | ' + ' | '.join(cell) + ' |')
            # false answers of the two-test rule: own answers beyond 15 m and control answers
            fm = d['acc'] & ((d['lab2'] == 'wrong') | ~d['own'])
            for i in np.flatnonzero(fm):
                res['remaining'].append(dict(group=name, part=p, id=str(d['ids'][i]), F=float(d['F'][i])))
    print('\n### out-of-map lines: false answers per level\n')
    print('| Line | part | n | ' + ' | '.join(lv(x) for x in LEVELS) + ' | F of the false answers |')
    print('|---|---|---|' + '---|' * len(LEVELS) + '---|')
    for name, p, d in out_of_map_groups():
        k = [int(keep(d['acc'], d['F'], x).sum()) for x in LEVELS]
        Fs = sorted(float(f) for f in d['F'][d['acc']])
        res['lines'].append(dict(name=name, part=p, n=d['n'], k=dict(zip([lv(x) for x in LEVELS], k)), F=Fs))
        print(f"| {name} | {p} | {d['n'] if d['n'] else '-'} | " + ' | '.join(map(str, k)) + ' | '
              + ', '.join(f'{f:.2f}' for f in Fs) + ' |')
    print('\n### false answers of the two-test rule in the rows above, with F\n')
    print('| Row group | part | query | F | removed at levels above |')
    print('|---|---|---|---|---|')
    for r in sorted(res['remaining'], key=lambda r: (r['part'], -r['F'])):
        print(f"| {r['group']} | {r['part']} | {r['id']} | {r['F']:.2f} | {r['F']:.2f} |")
    (OUT / 'sweep.json').write_text(json.dumps(res, indent=1))


STORED20 = [  # docs/fp_audit.md section 2: (row number, set key, row, seq, frame); identification only, F from rows
    (1, 'mlc', 'single', 'DCC03', 2795), (2, 'klc', 'accumulated', '08', 913),
    (3, 'rt_glen', 'single', '2024-12-03-13-13', 861), (4, 'rt_glen', 'single', '2024-12-03-13-13', 863),
    (5, 'rt_glen', 'single', '2024-12-10-12-07', 831), (6, 'rt_glen', 'single', '2024-12-10-12-07', 851),
    (7, 'rt_glen', 'single', '2024-12-10-12-07', 1113), (8, 'rt_glen', 'single', '2024-12-10-12-38', 814),
    (9, 'rt_glen', 'single', '2024-12-10-12-56', 1), (10, 'rt_glen', 'single', '2024-12-10-12-56', 704),
    (11, 'rt_glen', 'single', '2024-12-10-12-56', 897), (12, 'rt_short', 'single', '2024-12-04-15-10', 85),
    (13, 'rt_glen', 'acc', '2024-12-03-13-13', 6756), (14, 'rt_glen', 'acc', '2024-12-10-12-07', 6941),
    (15, 'rt_glen', 'acc', '2024-12-10-12-07', 7354), (16, 'rt_glen', 'acc', '2024-12-10-12-38', 3960),
    (17, 'rt_glen', 'acc', '2024-12-10-12-38', 5156), (18, 'rt_glen', 'acc', '2024-12-10-12-38', 5180),
    (19, 'rt_l1204', 'acc', '2024-12-04-11-56', 3752), (20, 'rt_l1204', 'acc', '2024-12-04-12-08', 3381)]


def cmd_margin():
    OUT.mkdir(parents=True, exist_ok=True)
    car = car_rows()
    x = pd.read_parquet(FF / 'rows' / 'rt_ours_uf3.parquet')
    a = pd.read_parquet(FF / 'rows' / 'rt_ours_ufa3.parquet')
    sys.path.insert(0, str(ROOT / 'scripts' / 'fp_audit'))
    import fp_table as T
    samp = {st: d for st, row, d in T.sets() if row.startswith('accumulated')}
    samp['rt_l1204_map'] = T.O.acc_rows('rt_l1204_map')[0]          # audit sample of loop 2024-12-04 (rows 19-20)
    rows = []
    for no, st, row, seq, fr in STORED20:
        rec = dict(no=no, set=st, row=row, seq=seq, frame=fr)
        if st in CAR:
            d = car[(st, row)]
            r = d[(d['seq'].astype(str) == seq) & (d['frame'] == fr) & d['own']].iloc[0]
            rec.update(te=float(r['te']), S=float(r['S3']), G=float(r['G3']), F=float(r['F']), src='final_f car row')
        elif row == 'single':
            r = x[(x['set'] == st) & (x['seq'] == seq) & (x['frame'] == fr)].iloc[0]
            rec.update(te=float(r['te']), S=float(r['S']), G=float(r['G']), F=float(r['F']), src='final_f rt single')
        else:
            # stored odometry: the audit's accumulated sample (city route; F written again from S and O). The loop
            # 2024-12-04 answers have no object count in a stored row (audit sample of loop 2024-12-04 not kept).
            key = st + '_map'
            if key in samp:
                s = samp[key]
                m = s[(s['seq'] == seq) & (s['frame'] == fr)]
                if len(m):
                    r = m.iloc[0]
                    rec.update(te=float(r['te']), S=float(r['S']), G=float(r['G']),
                               F=float(fisher(r['S'], r['O'])), src='audit accumulated sample (stored odometry)')
            # the same query with the A odometry (matched by drive and stamp through the audit frame of the stored row)
        rows.append(rec)
    # A odometry: every false answer of the two-test rule on the Road Trip accumulated rows
    w = a[a['accept2'] & (a['label2'] == 'wrong')]
    a_false = [dict(set=r.set, seq=r.seq, i=int(r.i), stamp=int(r.stamp), te=float(r.te), d_map=float(r.d_map),
                    S=float(r.S), G=float(r.G), F=float(r.F)) for r in w.itertuples()]
    # what each level costs in found answers on the locked data
    cost = []
    for L in LEVELS[1:]:
        c = dict(level=L)
        for (b, row), d in car.items():
            acc, F = d['acc'].to_numpy(bool), d['F'].to_numpy(float)
            f2 = int((acc & (d['lab2'] == 'found') & d['own']).sum())
            c[f'{b} {row}'] = f2 - int((keep(acc, F, L) & (d['lab2'] == 'found') & d['own']).sum())
            c[f'{b} {row} found2'] = f2
        for nm, h, labc, accc in (('RT single locked', x[~x['set'].isin(DEV_RT)], 'lab', 'acc'),
                                  ('RT acc A locked', a[~a['set'].isin(DEV_RT)], 'label2', 'accept2')):
            acc, F = h[accc].to_numpy(bool), h['F'].to_numpy(float)
            f2 = int((acc & (h[labc] == 'found')).sum())
            c[nm] = f2 - int((keep(acc, F, L) & (h[labc] == 'found')).sum())
            c[nm + ' found2'] = f2
        c['removed of 20'] = [r['no'] for r in rows if 'F' in r and r['F'] < L - 1e-12]
        c['removed A false'] = sum(1 for r in a_false if r['F'] < L - 1e-12)
        cost.append(c)
    (OUT / 'margin.json').write_text(json.dumps(dict(stored20=rows, a_false=a_false, cost=cost), indent=1))
    print('| # | set | row | query | answer to truth (m) | S | G | F | source |')
    print('|---|---|---|---|---|---|---|---|---|')
    for r in rows:
        if 'F' in r:
            print(f"| {r['no']} | {r['set']} | {r['row']} | {r['seq']} / {r['frame']} | {r['te']:.1f} | {r['S']:.2f} | {r['G']:.2f} | {r['F']:.2f} | {r['src']} |")
        else:
            print(f"| {r['no']} | {r['set']} | {r['row']} | {r['seq']} / {r['frame']} | - | - | - | no object count in a stored row | - |")
    print('\nA odometry, false answers of the two-test rule (Road Trip accumulated):')
    print('| query | answer to truth (m) | truth to map (m) | S | G | F |')
    print('|---|---|---|---|---|---|')
    for r in sorted(a_false, key=lambda r: -r['F']):
        print(f"| {r['seq']} / {r['i']} | {r['te']:.0f} | {r['d_map']:.0f} | {r['S']:.2f} | {r['G']:.2f} | {r['F']:.2f} |")
    keys = [f'{b} {row}' for b in CAR for row in ('single', 'accumulated')] + ['RT single locked', 'RT acc A locked']
    print('\nFound answers lost on the locked data against the two-test rule, per level (found of the two-test rule in the header):')
    print('| F level | stored false answers removed (# of fp_audit section 2) | A false answers removed (of %d) | ' % len(a_false)
          + ' | '.join(f"{k} ({cost[0][k + ' found2']})" for k in keys) + ' |')
    print('|---|---|---|' + '---|' * len(keys))
    for c in cost:
        print(f"| {c['level']:.1f} | {len(c['removed of 20'])}: {','.join(map(str, c['removed of 20']))} | {c['removed A false']} | "
              + ' | '.join(str(c[k]) for k in keys) + ' |')


if __name__ == '__main__':
    {'sweep': cmd_sweep, 'margin': cmd_margin}[sys.argv[1]]()
