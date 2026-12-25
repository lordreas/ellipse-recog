"""Recount of the headline numbers of the result documents from the stored per-query rows (proof, 2026-12-25).

Reads stored rows only; runs no method. Outcome definition (the evaluator's, u_test_eval.table / rtb_eval.load /
rt.py): an answer is a query with an estimate that the method accepts at its frozen setting.
  te = |t_est - t_truth| (3-D, m); re = arccos((trace(R_truth^T R_est) - 1) / 2) (full 3-D angle, deg).
  found = answer, te <= 2 and re <= 5;  wrong = answer, te > 15;  near = every other answer;  refused = no answer.
  recall (Road Trip) = found among the queries with a map keyframe within 5 m (d_map <= 5).
Here te and re are computed again from the stored estimate and truth wherever the row holds both (Road Trip rows of
ours and of the baselines; KITTI global localisation through the pose file), else the stored te / re are used.

  recount.py [part ...]      parts: rt rtb car kgl_truth cmp_paper cmp_kb10 cmp_rtb cmp_kb11 cmp_falloff mc_car mc_rt
                             same_car outram key calib disagree odo stamps (default all, in this order; rt first)
  writes data/work/demos/proof/<part>.json; docs/proof/numbers.md reads them
"""
from __future__ import annotations

import json
import re
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data' / 'work' / 'demos' / 'proof'
RT_OLD = ROOT / 'data' / 'work' / 'demos' / 'boreas_rt' / 'runs'
RT_FULL = Path('/media/leonard/T9/ellipse-recog/work/boreas_rt_full')
RTB = Path('/media/leonard/T9/ellipse-recog/rt_baselines')
GLEN_DEV = ['2024-12-03-10-24', '2025-02-15-16-58', '2025-09-22-13-16', '2024-12-10-12-07']
ROUTE = {'rt_farm_map': 'farm', 'rt_farm_control': 'farm_control_old', 'rt_farm_control_full': 'farm_control_full',
         'rt_short_map': 'short', 'rt_glen_map': 'glen', 'rt_l0806_map': 'l0806', 'rt_l1204_map': 'l1204',
         'rt_l0718_map': 'l0718', 'rt_freeway_map': 'freeway'}


def rot_deg(Rt, Re):
    return float(np.degrees(np.arccos(np.clip((np.trace(Rt.T @ Re) - 1) / 2, -1, 1))))


def label(acc, te, re):
    if not acc:
        return 'refused'
    if te <= 2.0 and re <= 5.0:
        return 'found'
    return 'wrong' if te > 15.0 else 'near'


def jl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def rt_rows(folder, key, row):
    out = []
    for f in sorted(Path(folder).glob(f'{key}__*.jsonl')):
        seq = f.stem.split('__')[1]
        for x in jl(f):
            Tg = np.asarray(x['truth'], float).reshape(4, 4)
            est = x.get('est')
            acc = bool(x.get('accept')) and est is not None
            if est is not None:
                T = np.asarray(est, float).reshape(4, 4)
                te, re = float(np.linalg.norm(T[:3, 3] - Tg[:3, 3])), rot_deg(Tg[:3, :3], T[:3, :3])
            else:
                te = re = np.inf
            S, G = x.get('S'), x.get('G')
            out.append(dict(row=row, key=key, route=ROUTE[key], seq=seq, i=x['i'], stamp=x['stamp'],
                            direction=x['direction'], kind=x.get('kind'), d_map=x['d_map'], te=te, re=re, acc=acc,
                            lab=label(acc, te, re), stored_lab=x.get('label'), stored_te=x.get('te'),
                            S=S, G=G, rule=(est is not None and S is not None and G is not None and S >= 3 and G >= 3),
                            tx=Tg[0, 3], ty=Tg[1, 3], wall_s=x.get('wall_s')))
    return out


def counts(g, lab='lab'):
    c = g[lab].value_counts()
    pos = g['d_map'] <= 5.0
    f = int(c.get('found', 0))
    return dict(drives=int(g['seq'].nunique()), queries=len(g), found=f, near=int(c.get('near', 0)),
                wrong=int(c.get('wrong', 0)), refused=int(c.get('refused', 0)), positives=int(pos.sum()),
                recall=round(100 * int(((g[lab] == 'found') & pos).sum()) / max(int(pos.sum()), 1), 1))


def part_rt():
    rows = []
    for key in ('rt_farm_map', 'rt_farm_control', 'rt_short_map', 'rt_glen_map', 'rt_l0806_map', 'rt_l1204_map',
                'rt_l0718_map'):
        rows += rt_rows(RT_OLD, key, 'single')
    for key in ('rt_freeway_map', 'rt_farm_control_full'):
        rows += rt_rows(RT_FULL / 'runs', key, 'single')
    for key in ('rt_farm_map', 'rt_short_map', 'rt_glen_map', 'rt_l0806_map', 'rt_l1204_map', 'rt_l0718_map',
                'rt_freeway_map'):
        rows += rt_rows(RT_FULL / 'runs_acc', key, 'accumulation')
    d = pd.DataFrame(rows)
    res = dict(per_route={}, checks={})
    for (row, route, dr), g in d.groupby(['row', 'route', 'direction']):
        res['per_route'][f'{row}|{route}|{dr}'] = counts(g)
    d['glen_part'] = np.where(d['seq'].isin(GLEN_DEV), 'dev', 'other')
    for (row, part, dr), g in d[d['route'] == 'glen'].groupby(['row', 'glen_part', 'direction']):
        res['per_route'][f'{row}|glen_{part}|{dr}'] = counts(g)
    main = d[~d['route'].str.startswith('farm_control')]
    for (row, dr), g in main.groupby(['row', 'direction']):
        res['per_route'][f'{row}|all_routes|{dr}'] = counts(g)
    nofw = main[main['route'] != 'freeway']
    for (row,), g in nofw.groupby(['row']):
        res['per_route'][f'{row}|all_but_freeway|both'] = counts(g)
    # out-of-map queries (more than 200 m from the map route), Glen Shields and all routes
    far = d[d['d_map'] > 200]
    for (row, route, dr), g in far.groupby(['row', 'route', 'direction']):
        res['per_route'][f'{row}|{route}_far200|{dr}'] = counts(g)
    # checks: stored label against the recomputed label; accept against the rule S >= 3, G >= 3
    res['checks']['label_mismatch'] = int((d['lab'].replace('refused', 'none') != d['stored_lab']).sum())
    res['checks']['label_mismatch_rows'] = d.loc[d['lab'].replace('refused', 'none') != d['stored_lab'],
                                                ['row', 'key', 'seq', 'i', 'lab', 'stored_lab', 'te', 're']].head(20).to_dict('records')
    res['checks']['accept_not_rule'] = int((d['acc'] != d['rule']).sum())
    res['checks']['sum_ok'] = bool(all(v['found'] + v['near'] + v['wrong'] + v['refused'] == v['queries']
                                       for v in res['per_route'].values()))
    res['checks']['duplicate_queries'] = int(d.duplicated(['row', 'key', 'seq', 'stamp']).sum())
    # map drive among the query drives?
    maps = {'rt_farm_map': '2025-08-13-10-12', 'rt_short_map': '2024-12-04-14-28', 'rt_glen_map': '2020-11-26-13-58',
            'rt_l0806_map': '2025-08-06-06-33', 'rt_l1204_map': '2024-12-04-11-45', 'rt_l0718_map': '2025-07-18-10-00',
            'rt_freeway_map': '2025-07-18-16-24', 'rt_farm_control': '2025-07-18-16-24',
            'rt_farm_control_full': '2025-07-18-16-24'}
    res['checks']['map_drive_in_queries'] = sorted({f'{k}:{s}' for k, s in zip(d['key'], d['seq']) if maps[k] == s})
    # false answers list (wrong) of ours
    w = d[d['lab'] == 'wrong'][['row', 'route', 'seq', 'i', 'direction', 'te', 're', 'd_map', 'S', 'G']]
    res['wrong'] = w.round(2).to_dict('records')
    # accumulated rows: same queries as the single rows?
    a = set(zip(d.loc[d['row'] == 'accumulation', 'key'], d.loc[d['row'] == 'accumulation', 'stamp']))
    s = set(zip(d.loc[(d['row'] == 'single') & ~d['key'].str.startswith('rt_farm_control'), 'key'],
                d.loc[(d['row'] == 'single') & ~d['key'].str.startswith('rt_farm_control'), 'stamp']))
    res['checks']['acc_queries_not_in_single'] = len(a - s)
    res['checks']['single_queries_not_in_acc'] = len(s - a)
    d.drop(columns=['stored_te']).to_parquet(OUT / 'rt_rows.parquet')
    return res


def part_rtb():
    d = pd.read_parquet(OUT / 'rt_rows.parquet')
    s = d[(d['row'] == 'single') & (d['key'] != 'rt_farm_control')].set_index(['key', 'stamp'])
    rows = []
    for folder, ms in ((RTB / 'runs', ('bevplace', 'sc')), (RTB / 'runs_egonn', ('egonn',)), (RTB / 'runs_btc', ('btc',))):
        for f in sorted(folder.glob('*.jsonl')):
            for x in jl(f):
                k = (x['key'], x['stamp'])
                if k not in s.index:
                    rows.append(dict(key=x['key'], stamp=x['stamp'], m='MISSING_TRUTH'))
                    continue
                q = s.loc[k]
                Tg = None
                for m in ms:
                    e = x.get(m)
                    if e is None:
                        continue
                    if e.get('est') is None or e.get('score') is None:
                        rows.append(dict(key=x['key'], seq=x['seq'], stamp=x['stamp'], m=m, score=np.nan, raw='none'))
                        continue
                    rows.append(dict(key=x['key'], seq=x['seq'], stamp=x['stamp'], m=m, score=float(e['score']),
                                     est=e['est']))
    b = pd.DataFrame(rows)
    res = dict(missing_truth=int((b['m'] == 'MISSING_TRUTH').sum()))
    b = b[b['m'] != 'MISSING_TRUTH'].drop_duplicates(['key', 'stamp', 'm'], keep='last')
    truth = {}
    for f in [*RT_OLD.glob('*.jsonl'), *(RT_FULL / 'runs').glob('*.jsonl')]:
        if f.name.startswith('rt_farm_control__'):
            continue
        for x in jl(f):
            truth[(x['map'] if 'map' in x else f.stem.split('__')[0], x['stamp'])] = np.asarray(x['truth'], float).reshape(4, 4)
    te, re = [], []
    for k, st, e in zip(b['key'], b['stamp'], b.get('est', [None] * len(b))):
        if e is None or (isinstance(e, float) and np.isnan(e)):
            te.append(np.inf)
            re.append(np.inf)
            continue
        Tg = truth[(k, st)]
        T = np.asarray(e, float).reshape(4, 4)
        te.append(float(np.linalg.norm(T[:3, 3] - Tg[:3, 3])))
        re.append(rot_deg(Tg[:3, :3], T[:3, :3]))
    b['te'], b['re'] = te, re
    b['raw'] = [('found' if t <= 2 and r <= 5 else ('wrong' if t > 15 else 'near')) if np.isfinite(t) else 'none'
                for t, r in zip(te, re)]
    q = s.reset_index()[['key', 'stamp', 'seq', 'route', 'direction', 'd_map']]
    b = b.drop(columns=['seq']).merge(q, on=['key', 'stamp'], how='left')
    # thresholds: A = highest score of a wrong answer on the 4 Glen development drives (recomputed); B per route; C
    thr = {}
    for m in ('bevplace', 'egonn', 'sc', 'btc'):
        g = b[(b['m'] == m)]
        dev = g[(g['key'] == 'rt_glen_map') & g['seq'].isin(GLEN_DEV)]
        thr[f'{m}|A'] = float(dev.loc[dev['raw'] == 'wrong', 'score'].max()) if (dev['raw'] == 'wrong').any() else np.nan
        for r in ('short', 'glen', 'l0806', 'l1204', 'farm', 'l0718', 'freeway'):
            gr = g[(g['route'] == r) & (g['key'] != 'rt_farm_control_full')]
            w = gr.loc[gr['raw'] == 'wrong', 'score']
            thr[f'{m}|B|{r}'] = float(w.max()) if len(w) else (float(gr['score'].min()) - 1e-9 if len(gr) else np.nan)
    thr.update({'bevplace|C': 58.0, 'sc|C': 0.8398, 'egonn|C': 99.0, 'btc|C': 0.7778})
    res['thresholds'] = thr
    b['group'] = np.where(b['key'] == 'rt_glen_map', np.where(b['seq'].isin(GLEN_DEV), 'glen_dev', 'glen_other'),
                          np.where(b['key'] == 'rt_farm_control_full', 'farm_control_full', b['route']))
    out = {}
    for m in ('bevplace', 'egonn', 'sc', 'btc'):
        g = b[b['m'] == m].copy()
        for row in ('A', 'B', 'C'):
            if row == 'B':
                t = g['route'].map(lambda r: thr[f'{m}|B|{"freeway" if r.startswith("farm_control") else r}'])
            else:
                t = thr[f'{m}|{row}']
            acc = g['score'] > t
            g['lab'] = np.where(acc & (g['raw'] != 'none'), g['raw'], 'refused')
            for (grp, dr), h in g.groupby(['group', 'direction']):
                out[f'{m}|{row}|{grp}|{dr}'] = counts(h)
            main = g[g['group'] != 'farm_control_full']
            for (dr,), h in main.groupby(['direction']):
                out[f'{m}|{row}|all_routes|{dr}'] = counts(h)
            far = g[(g['d_map'] > 200) & (g['route'] == 'glen')]
            for (dr,), h in far.groupby(['direction']):
                out[f'{m}|{row}|glen_far200|{dr}'] = counts(h)
    res['rows'] = out
    res['queries_per_method'] = b.groupby('m').size().to_dict()
    return res


CAR = ROOT / 'data' / 'work' / 'demos' / 'paper_tables' / 'rows'


def part_car():
    res = {}
    for f in sorted(CAR.glob('*.parquet')):
        name, m = f.stem.split('_', 1)
        d = pd.read_parquet(f)
        own = d['own'].to_numpy(bool)
        acc = d['acc'].to_numpy(bool)
        te = pd.to_numeric(d['te'], errors='coerce').to_numpy(float)
        re = pd.to_numeric(d['re'], errors='coerce').to_numpy(float)
        found = acc & own & (te <= 2) & (re <= 5)
        wrong = acc & own & (te > 15)
        near = acc & own & ~found & ~wrong
        r = dict(queries=int(own.sum()), control=int((~own).sum()), found=int(found.sum()), near=int(near.sum()),
                 wrong=int(wrong.sum()), refused=int((own & ~acc).sum()), control_answers=int((acc & ~own).sum()),
                 acc_nan_te=int((acc & np.isnan(te)).sum()))
        ov = pd.to_numeric(d['ov'], errors='coerce').to_numpy(float)
        dm = pd.to_numeric(d['dmin'], errors='coerce').to_numpy(float)
        r['overlap_n'] = int((own & (ov >= 0.2)).sum())
        r['overlap_found'] = int((found & (ov >= 0.2)).sum())
        r['revisit_n'] = int((own & (dm <= 5)).sum())
        r['revisit_found'] = int((found & (dm <= 5)).sum())
        if m.startswith('ours'):
            S, G = d['S'].to_numpy(float), d['G'].to_numpy(float)
            has = d['est'].notna().to_numpy()
            rule = has & (S >= 3) & (G >= 3)
            r['acc_not_rule'] = int((rule != acc).sum())
            for nm, a2 in (('count_alone', has & (S >= 3)), ('lead_alone', has & (G >= 3))):
                f2 = a2 & own & (te <= 2) & (re <= 5)
                w2 = a2 & own & (te > 15)
                r[nm] = [int(f2.sum()), int((a2 & own & ~f2 & ~w2).sum()), int(w2.sum()), int((a2 & ~own).sum())]
        # recall at 100 % precision, all queries: sweep the score, false = wrong or control answer
        sc = pd.to_numeric(d['sc'], errors='coerce').fillna(-np.inf).to_numpy(float)
        right = own & (te <= 2) & (re <= 5)
        false = (own & (te > 15)) | ~own
        o = np.argsort(-sc, kind='stable')
        s2, r2, f2 = sc[o], right[o], false[o]
        best, tp, i = 0, 0, 0
        while i < len(s2) and np.isfinite(s2[i]):
            j = i
            while j < len(s2) and s2[j] == s2[i]:
                j += 1
            if f2[i:j].any():
                break
            tp += int(r2[i:j].sum())
            best = tp
            i = j
        r['r100'] = round(100 * best / max(int(own.sum()), 1), 1)
        if found.any():
            r['te_med_p90'] = [round(float(np.median(te[found])), 2), round(float(np.percentile(te[found], 90)), 2)]
            r['re_med_p90'] = [round(float(np.median(re[found])), 2), round(float(np.percentile(re[found], 90)), 2)]
        res[f'{name}|{m}'] = r
    return res


def part_kgl_truth():
    """KITTI global localisation, ours: te / re again from the stored estimate and the SemanticKITTI pose file."""
    sys.path.insert(0, str(ROOT / 'scripts' / 'kitti_baselines'))
    os.environ.setdefault('KITTI_POSES', 'semantic')
    import kitti as K
    res = {}
    for m in ('ours_uf', 'ours_ufa'):
        d = pd.read_parquet(CAR / f'kgl_{m}.parquet')
        d = d[d['own'] & d['acc']]
        n = bad = 0
        lab = {'found': 0, 'near': 0, 'wrong': 0}
        for seq, g in d.groupby('seq'):
            P = K.poses(seq, 'semantic')
            for fr, e, te0 in zip(g['frame'], g['est'], g['te']):
                T = np.asarray(json.loads(e), float).reshape(4, 4)
                Tg = P[int(fr)]
                te = float(np.linalg.norm(T[:3, 3] - Tg[:3, 3]))
                re = rot_deg(Tg[:3, :3], T[:3, :3])
                lab[label(True, te, re)] += 1
                n += 1
                bad += abs(te - float(te0)) > 0.01
        res[m] = dict(answers=n, te_differs=bad, **lab)
    return res


NAMES = {'Ours, single scan': 'ours_uf', 'Ours, accumulation': 'ours_ufa', 'BEVPlace++': 'bevplace', 'EgoNN': 'egonn',
         'ImLPR': 'imlpr', 'UniLGL': 'unilgl', 'UniLGL, 10 scans': 'unilgl_j10', 'Scan Context': 'sc', 'STD': 'std',
         'BTC': 'btc', 'SegMap native': 'segmap_native', 'SegMap, same data': 'segmap_same', 'SegMap, 10 scans': 'segmap_j10'}
SETNAMES = {'KITTI global loc.': 'kgl', 'KITTI loop closure': 'klc', 'MulRan loop closure': 'mlc',
            'MulRan across sessions': 'mxs', 'NCLT': 'nclt', 'MulRan Sejong': 'sejong'}


KBSETS = {'KITTI global localisation': 'kgl', 'KITTI loop closure': 'klc', 'MulRan loop closure': 'mlc',
          'MulRan across sessions': 'mxs', 'NCLT': 'nclt', 'MulRan Sejong': 'sejong'}
KB = Path('/home/leonard/latex/hough_pr/kb/results')


def part_cmp_kb10():
    return part_cmp_paper(KB / '10_car_sets_vs_baselines.md')


def num(x):
    return int(x.replace(',', ''))


def part_cmp_paper(path=None):
    """docs/paper_tables.md sections 1-2, 4a (first value), 5 and 6 against car.json: one line per differing cell.
    The same parser reads kb/results/10_car_sets_vs_baselines.md (part cmp_kb10)."""
    car = json.loads((OUT / 'car.json').read_text())
    lines = Path(path or ROOT / 'docs' / 'paper_tables.md').read_text().splitlines()
    out, n, cur, sec = [], 0, None, None
    for ln in lines:
        if ln.startswith('### '):
            sec = ln[4:8]
            h = ln[4:].strip()
            if h in KBSETS:
                cur, sec = KBSETS[h], '1-2.'
        m = re.match(r'^\*\*(.+)\*\*$', ln.strip())
        if m and m.group(1) in SETNAMES:
            cur = SETNAMES[m.group(1)]
        if not ln.startswith('| ') or ln.startswith('| Method') or ln.startswith('|---') or ln.startswith('| Row'):
            continue
        c = [x.strip() for x in ln.strip('|').split('|')]
        meth = NAMES.get(c[0])
        if meth is None:
            continue
        if sec and sec.startswith('1-2') and cur and len(c) == 9 and c[1] != 'not run':
            r = car[f'{cur}|{meth}']
            fnw = [num(x) for x in c[2].split(' / ')]
            ca = num(c[3].split(' of ')[0])
            ov = re.findall(r'\(([\d,]+) / ([\d,]+)\)', ln)
            doc = dict(queries=num(c[1]), found=fnw[0], near=fnw[1], wrong=fnw[2], control_answers=ca,
                       control=num(c[3].split(' of ')[1]), false=num(c[4]), false_near=num(c[5]),
                       overlap_found=num(ov[1][0]), overlap_n=num(ov[1][1]), revisit_found=num(ov[2][0]),
                       revisit_n=num(ov[2][1]))
            new = dict(r, false=r['wrong'] + r['control_answers'], false_near=r['wrong'] + r['control_answers'] + r['near'])
            for k, v in doc.items():
                n += 1
                if new[k] != v:
                    out.append(dict(table='1-2', set=cur, method=meth, cell=k, doc=v, new=new[k]))
        elif sec and sec.startswith('4a.') and len(c) == 7:
            for sname, cell in zip(SETNAMES.values(), c[1:]):
                if cell == 'not run':
                    continue
                n += 1
                v = float(cell.split(' / ')[0])
                if abs(car[f'{sname}|{meth}']['r100'] - v) > 0.05:
                    out.append(dict(table='4a R100', set=sname, method=meth, doc=v, new=car[f'{sname}|{meth}']['r100']))
        elif sec and sec.startswith('5. ') and len(c) == 7:
            for sname, cell in zip(SETNAMES.values(), c[1:]):
                if cell in ('not run', 'no found answer'):
                    continue
                a, b = cell.split('; ')
                v = [float(x) for x in a.split(' / ')] + [float(x) for x in b.split(' / ')]
                r = car[f'{sname}|{meth}']
                w = r['te_med_p90'] + r['re_med_p90']
                n += 1
                if any(abs(x - y) > 0.005 for x, y in zip(v, w)):
                    out.append(dict(table='5 pose error', set=sname, method=meth, doc=v, new=w))
        elif sec and sec.startswith('6. ') and len(c) == 8:
            key = {'both': None, 'count alone': 'count_alone', 'lead alone': 'lead_alone'}[c[1]]
            for sname, cell in zip(SETNAMES.values(), c[2:]):
                a, b = cell.split(', c ')
                v = [num(x) for x in a.split(' / ')] + [num(b)]
                r = car[f'{sname}|{meth}']
                w = [r['found'], r['near'], r['wrong'], r['control_answers']] if key is None else r[key]
                n += 1
                if v != w:
                    out.append(dict(table='6', set=sname, method=meth, rule=c[1], doc=v, new=w))
    return dict(cells_compared=n, differences=out)


RTB_GROUPS = {'Short road': 'short', 'Glen Shields, dev (4 drives)': 'glen_dev', 'Glen Shields, other (29 drives)':
              'glen_other', 'Loop of 2025-08-06': 'l0806', 'Loop of 2024-12-04': 'l1204', 'Farm loop': 'farm',
              'Loop of 2025-07-18': 'l0718', 'Freeway': 'freeway', 'Farm control (freeway map)': 'farm_control_full'}


def part_cmp_kb11():
    return part_cmp_rtb(KB / '11_road_trip.md')


def part_cmp_rtb(path=None):
    """docs/boreas_rt_baselines.md section 3 (main table, recall / wrong) against rt.json and rtb.json; the same parser
    reads kb/results/11_road_trip.md 5.2 (part cmp_kb11)."""
    rt = json.loads((OUT / 'rt.json').read_text())['per_route']
    rb = json.loads((OUT / 'rtb.json').read_text())['rows']
    out, n = [], 0
    cols = ['ours'] + [f'{m}|{r}' for m in ('bevplace', 'egonn', 'sc', 'btc') for r in 'ABC']
    for ln in Path(path or ROOT / 'docs' / 'boreas_rt_baselines.md').read_text().splitlines():
        c = [x.strip() for x in ln.strip('|').split('|')]
        if len(c) != 16 or c[0] not in RTB_GROUPS:
            continue
        g, dr = RTB_GROUPS[c[0]], c[1]
        for col, cell in zip(cols, c[3:]):
            if cell == 'not run':
                continue
            rec, wr = cell.split(' / ')
            if col == 'ours':
                key = {'glen_dev': 'glen_dev', 'glen_other': 'glen_other'}.get(g, g)
                r = rt[f'single|{key}|{dr}']
            else:
                r = rb[f'{col}|{g}|{dr}']
            n += 1
            if abs(r['recall'] - float(rec)) > 0.05 or r['wrong'] != int(wr) or r['positives'] != num(c[2]):
                out.append(dict(group=g, direction=dr, column=col, doc=cell, new=f"{r['recall']} / {r['wrong']}",
                                positives_doc=c[2], positives_new=r['positives']))
    return dict(cells_compared=n, differences=out)


def car_counts(d, acc):
    own = d['own'].to_numpy(bool)
    te = pd.to_numeric(d['te'], errors='coerce').to_numpy(float)
    re = pd.to_numeric(d['re'], errors='coerce').to_numpy(float)
    found = acc & own & (te <= 2) & (re <= 5)
    wrong = acc & own & (te > 15)
    dm = pd.to_numeric(d['dmin'], errors='coerce').to_numpy(float)
    return dict(queries=int(own.sum()), found=int(found.sum()), near=int((acc & own & ~found & ~wrong).sum()),
                wrong=int(wrong.sum()), control_answers=int((acc & ~own).sum()), refused=int((own & ~acc).sum()),
                revisit_n=int((own & (dm <= 5)).sum()), revisit_found=int((found & (dm <= 5)).sum()))


def part_mc_car():
    """MapClosures on the six car sets: rows read with the reader of the paper tables (rows.load), thresholds of the
    frozen files applied here (rule B: inliers > value; Sejong the MulRan across-session value; rule A: > 5)."""
    sys.path.insert(0, str(ROOT / 'scripts' / 'paper_tables'))
    import rows as R
    res = {}
    for m in ('mapclosures_native', 'mapclosures_same'):
        fz = json.loads((ROOT / 'configs' / 'lidar_benchmarks' / f'{m}_frozen.json').read_text())
        for s in R.SETS:
            f = OUT / f'car_{s}_{m}.parquet'
            if not f.exists():
                d = R.load(s, m)
                d['est'] = d['est'].apply(lambda e: json.dumps(e) if e is not None else None)
                d.to_parquet(f)
            d = pd.read_parquet(f)
            raw = d['acc'].to_numpy(bool)
            sc = pd.to_numeric(d['sc'], errors='coerce').fillna(-np.inf).to_numpy(float)
            b = fz['thresholds_B']['mxs' if s == 'sejong' else s]
            res[f'{s}|{m}|B'] = car_counts(d, raw & (sc > b))
            res[f'{s}|{m}|A'] = car_counts(d, raw & (sc > fz['threshold_A']))
    return res


def part_same_car():
    """BEVPlace++, EgoNN, Scan Context with the same scans as ours_ufa (rows *_same, reader rows.load), thresholds of
    scripts/baselines_same/frozen.json applied here (score > threshold; Sejong the mxs value)."""
    sys.path.insert(0, str(ROOT / 'scripts' / 'paper_tables'))
    import rows as R
    fz = json.loads((ROOT / 'scripts' / 'baselines_same' / 'frozen.json').read_text())['thresholds']
    res = {}
    for m in ('bevplace_same', 'egonn_same', 'sc_same'):
        for s in R.SETS:
            f = OUT / f'car_{s}_{m}.parquet'
            if not f.exists():
                d = R.load(s, m)
                if d is None:
                    res[f'{s}|{m}'] = 'rows not found'
                    continue
                d['est'] = d['est'].apply(lambda e: json.dumps(e) if e is not None else None)
                d.to_parquet(f)
            d = pd.read_parquet(f)
            raw = d['acc'].to_numpy(bool)
            sc = pd.to_numeric(d['sc'], errors='coerce').fillna(-np.inf).to_numpy(float)
            t = fz[m]['mxs' if s == 'sejong' else s]['threshold']
            r = car_counts(d, raw & (sc > t))
            own = d['own'].to_numpy(bool)
            te = pd.to_numeric(d['te'], errors='coerce').to_numpy(float)
            re = pd.to_numeric(d['re'], errors='coerce').to_numpy(float)
            right, false = own & (te <= 2) & (re <= 5), (own & (te > 15)) | ~own
            sc2 = sc
            o = np.argsort(-sc2, kind='stable')
            s2, r2, f2 = sc2[o], right[o], false[o]
            best = tp = i = 0
            while i < len(s2) and np.isfinite(s2[i]):
                j = i
                while j < len(s2) and s2[j] == s2[i]:
                    j += 1
                if f2[i:j].any():
                    break
                tp += int(r2[i:j].sum())
                best = tp
                i = j
            r['r100'] = round(100 * best / max(int(own.sum()), 1), 1)
            r['threshold'] = t
            res[f'{s}|{m}'] = r
    return res


def part_outram():
    """Outram protocol (MulRan DCC01/02 -> DCC03, KAIST01/03 -> KAIST02): errors from the stored estimate and the
    MulRan truth reader; success = te < 5 and re < 10 (Outram); found / near / wrong as above; decision = the frozen
    map rule (map_null.file_rule, tail_model, tail_p on the stored map-only statistics), S >= 3 and G >= 3."""
    import importlib.util
    sp = importlib.util.spec_from_file_location('outram_run', ROOT / 'scripts' / 'outram_protocol' / 'run.py')
    RN = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(RN)
    sys.path.insert(0, str(ROOT / 'scripts' / 'lidar_benchmarks'))
    import map_null as MN
    OP = Path('/media/leonard/T9/ellipse-recog/outram_protocol')
    dec = {'ours_uf': ('final', 'final', False, 20), 'ours_ufa': ('final_accr', 'final_accrw', True, 100)}
    D = RN.Dm.dataset('mulran')
    res, pool = {}, {}
    for q, mseq in RN.PAIRS.items():
        P = D.poses(q)
        for m in ('ours_uf', 'ours_ufa'):
            rows = jl(OP / 'runs' / m / f'{q}_{mseq}.jsonl')
            te, re = [], []
            for x in rows:
                if x['est'] is None:
                    te.append(np.inf)
                    re.append(np.inf)
                    continue
                T, Tg = np.asarray(x['est'], float).reshape(4, 4), P[x['frame']]
                te.append(float(np.linalg.norm(T[:3, 3] - Tg[:3, 3])))
                re.append(rot_deg(Tg[:3, :3], T[:3, :3]))
            te, re = np.array(te), np.array(re)
            ok5, fd = (te < 5) & (re < 10), (te <= 2) & (re <= 5)
            smode, rmode, window, minv = dec[m]
            z = np.load(OP / 'map_null' / smode / f'ours_u_{mseq}.npz')
            MN.set_mode(rmode)
            r = MN.file_rule(z, window=window)
            ok = np.isfinite(r['best'])
            s = np.array([-np.inf if x.get('lm_pick') is None else float(x['lm_score'][int(x['lm_pick'])]) for x in rows])
            g = np.array([-np.inf if x.get('lm_margin') is None else float(x['lm_margin']) for x in rows])
            S = -np.log10(MN.tail_p(s, MN.tail_model(r['best'][ok])))
            G = -np.log10(MN.tail_p(g, MN.tail_model(r['lead'][ok])))
            acc = np.array([x['est'] is not None for x in rows]) & (S >= 3) & (G >= 3) & (int(ok.sum()) >= minv)
            n = len(rows)
            res[f'{q}|{m}'] = dict(queries=n, frames_unique=len({x['frame'] for x in rows}),
                                   forced_success_pct=round(100 * ok5.sum() / n, 2), ate=round(float(te[ok5].mean()), 2),
                                   are=round(float(re[ok5].mean()), 2), median_te=round(float(np.median(te)), 2),
                                   forced_found_pct=round(100 * fd.sum() / n, 1), forced_wrong=int((te > 15).sum()),
                                   answered_pct=round(100 * acc.sum() / n, 2),
                                   success_of_answers=round(100 * (acc & ok5).sum() / max(acc.sum(), 1), 2),
                                   success_of_queries=round(100 * (acc & ok5).sum() / n, 2),
                                   dec_found=int((acc & fd).sum()), dec_near=int((acc & ~fd & (te <= 15)).sum()),
                                   dec_wrong=int((acc & (te > 15)).sum()))
            pool.setdefault(m, []).append((te[ok5], re[ok5]))
    for m, v in pool.items():
        res[f'pooled|{m}'] = dict(ate=round(float(np.concatenate([a for a, _ in v]).mean()), 2),
                                  are=round(float(np.concatenate([b for _, b in v]).mean()), 2))
    return res


def part_key():
    """Key ablation (development sets k13, n0526, r03): truth matched by frame (not by row order); decision = frozen
    map rule with the map-only statistics of the variant's own map (rule A)."""
    sys.path.insert(0, str(ROOT / 'scripts' / 'key_ablation'))
    sys.path.insert(0, str(ROOT / 'scripts' / 'lidar_benchmarks'))
    import common as C
    import map_null as MN
    big = Path('/media/leonard/T9/ellipse-recog/key_ablation')
    sl = ROOT / 'data' / 'work' / 'demos' / 'scale_lookup' / 'queries'
    res = {}
    for qs in ('k13', 'n0526', 'r03'):
        if qs == 'r03':
            F = np.asarray(C.r03_frames())
            T, _ = C.truth(qs)
        else:
            F = np.load(sl / f'{qs}_frames.npy')
            T = np.load(sl / f'{qs}_eval.npz')['T']
        tmap = {int(f): T[k] for k, f in enumerate(F)}
        for f in sorted((big / 'runs' / qs).glob('*/*.jsonl')):
            step, var = f.parent.name, f.stem
            nf = big / 'null' / f'{qs}_{var}.npz'
            rows = jl(f)
            order_ok = [int(x['frame']) for x in rows] == [int(v) for v in F[:len(rows)]]
            if not nf.exists():
                res[f'{qs}|{var}|{step}'] = 'no map-only file'
                continue
            r = MN.file_rule(np.load(nf))
            ok = np.isfinite(r['best'])
            s, g, has = MN.sg(rows)
            with np.errstate(all='ignore'):
                acc = has & (-np.log10(MN.tail_p(s, MN.tail_model(r['best'][ok]))) >= 3) & \
                    (-np.log10(MN.tail_p(g, MN.tail_model(r['lead'][ok]))) >= 3) & (int(ok.sum()) >= MN.MIN_VIEWS)
            c = dict(found=0, near=0, wrong=0)
            if not step.startswith('x'):
                for x, a in zip(rows, acc):
                    if a:
                        Tg = tmap[int(x['frame'])]
                        E = np.asarray(x['est'], float).reshape(4, 4)
                        c[label(True, float(np.linalg.norm(E[:3, 3] - Tg[:3, 3])), rot_deg(Tg[:3, :3], E[:3, :3]))] += 1
            res[f'{qs}|{var}|{step}'] = dict(**c, answers=int(acc.sum()), queries=len(rows), order_ok=order_ok,
                                             frames_unique=len({x['frame'] for x in rows}))
    return res


EPS = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4)


def part_calib():
    """Set rate against measured rate (calibration.md 1): false answers at each eps from the stored S and G.
    Car control = every answer to a control query; car outside the map = own queries with dmin > 50 m (single) or
    > 120 m (accumulation), false = answer beyond 15 m; Road Trip city = Glen Shields queries more than 200 m from
    the map route; farm on the freeway map = old control rows (scans on disk then), more than 200 m."""
    res = {}
    for m, far in (('ours_uf', 50.0), ('ours_ufa', 120.0)):
        for s in ('kgl', 'klc', 'mlc', 'mxs', 'nclt', 'sejong'):
            d = pd.read_parquet(CAR / f'{s}_{m}.parquet')
            own = d['own'].to_numpy(bool)
            has = d['est'].notna().to_numpy()
            S, G = d['S'].to_numpy(float), d['G'].to_numpy(float)
            te = pd.to_numeric(d['te'], errors='coerce').to_numpy(float)
            dm = pd.to_numeric(d['dmin'], errors='coerce').to_numpy(float)
            out = own & (dm > far)
            res[f'{m}|control|{s}'] = dict(n=int((~own).sum()), k=[int((has & ~own & (S >= -np.log10(e)) & (G >= -np.log10(e))).sum()) for e in EPS])
            res[f'{m}|outside|{s}'] = dict(n=int(out.sum()), k=[int((has & out & (te > 15) & (S >= -np.log10(e)) & (G >= -np.log10(e))).sum()) for e in EPS])
    d = pd.read_parquet(OUT / 'rt_rows.parquet')
    for name, sel in (('rt_city', (d['row'] == 'single') & (d['route'] == 'glen') & (d['d_map'] > 200)),
                      ('rt_farm_freeway_old', (d['row'] == 'single') & (d['route'] == 'farm_control_old') & (d['d_map'] > 200)),
                      ('rt_farm_freeway_full', (d['row'] == 'single') & (d['route'] == 'farm_control_full') & (d['d_map'] > 200))):
        g = d[sel]
        S, G = g['S'].astype(float).to_numpy(), g['G'].astype(float).to_numpy()
        hasx = np.isfinite(g['te'].to_numpy(float))
        res[name] = dict(n=len(g), drives=int(g['seq'].nunique()),
                         k=[int((hasx & (g['te'].to_numpy(float) > 15) & (S >= -np.log10(e)) & (G >= -np.log10(e))).sum()) for e in EPS],
                         answers=[int((hasx & (S >= -np.log10(e)) & (G >= -np.log10(e))).sum()) for e in EPS])
    # joint maps without the own map (every answer false) and hard out-of-map queries (stored S, G of each query)
    cal = Path('/media/leonard/T9/ellipse-recog/calibration')
    j = pd.read_parquet(cal / 'rows' / 'joint.parquet')
    for dev, g in j.groupby('dev'):
        S, G, has = g['S'].to_numpy(float), g['G'].to_numpy(float), g['has'].to_numpy(bool)
        res[f'joint_{"dev" if dev else "test"}'] = dict(n=len(g), k=[int((has & (S >= -np.log10(e)) & (G >= -np.log10(e))).sum()) for e in EPS])
    for f in sorted((cal / 'hard').glob('scores_*.npz')):
        z = np.load(f)
        for v in ('A', 'B'):
            S, G = z[f'S{v}'], z[f'G{v}']
            res[f'hard_{f.stem[7:]}_{v}'] = dict(n=len(S), k=[int(((S >= -np.log10(e)) & (G >= -np.log10(e))).sum()) for e in EPS])
    return res


def part_disagree():
    """Disagreements of kb/results 21_open_items and the 'Disagreements' sections that stored rows can decide."""
    os.environ.setdefault('WORK_ROOT', str(ROOT / 'data' / 'work'))
    os.environ.setdefault('KITTI_POSES', 'semantic')
    sys.path.insert(0, str(ROOT / 'scripts' / 'lidar_benchmarks'))
    sys.path.insert(0, str(ROOT / 'scripts' / 'kitti_baselines'))
    res = {}
    # (a) SegMap native, KITTI global localisation, with and without the frozen stage-1 threshold
    import u_test_eval as UT
    import eval_kitti as EK
    d = pd.concat(UT.frames('kgl', 'segmap_native'), ignore_index=True)
    thr = json.loads(EK.THR.read_text()).get('segmap_native', {}).get('threshold')
    for name, acc in (('raw', d['acc'].to_numpy(bool)), ('frozen', d['acc'].to_numpy(bool) & (d['sc'].to_numpy(float) > (thr if thr is not None else -np.inf)))):
        own, te, re = d['own'].to_numpy(bool), d['te'].to_numpy(float), d['re'].to_numpy(float)
        f = acc & own & (te <= 2) & (re <= 5)
        w = acc & own & (te > 15)
        res[f'segmap_native_kgl_{name}'] = dict(threshold=thr, found=int(f.sum()), near=int((acc & own & ~f & ~w).sum()),
                                                wrong=int(w.sum()), control=int((acc & ~own).sum()))
    # (b) STD on Sejong (sharded map, baselines_extra.md 2), threshold 0.8289 of the document applied here
    sys.path.insert(0, str(ROOT / 'scripts' / 'paper_tables'))
    import rows as R
    try:
        d = R.load('sejong', 'std')
        if d is not None:
            for t in (None, 0.8289):
                acc = d['acc'].to_numpy(bool) if t is None else d['acc'].to_numpy(bool) & (d['sc'].to_numpy(float) > t)
                res[f'std_sejong_thr_{t}'] = car_counts(d, acc)
        else:
            res['std_sejong'] = 'rows not found'
    except Exception as e:  # noqa: BLE001
        res['std_sejong'] = f'{type(e).__name__}: {str(e)[:200]}'
    # (c) run time rows of ours, single scan (median ms of wall_s and of the front-end t_desc per set)
    lb = ROOT / 'data' / 'work' / 'demos' / 'lidar_benchmarks'
    for folder in ('nclt_xs', 'mulran_xs', 'kitti_lc', 'mulran_lc'):
        fs = sorted((lb / folder / 'runs' / 'ours_uf').glob('*time*.jsonl'))
        if not fs:
            continue
        rows = [x for f in fs for x in jl(f)]
        w = np.array([x['wall_s'] for x in rows]) * 1e3
        t = np.array([x.get('t_desc', np.nan) or np.nan for x in rows], float) * 1e3
        res[f'time_{folder}'] = dict(files=[f.name for f in fs], n=len(rows), median_ms=round(float(np.median(w)), 1),
                                     frontend_median_ms=round(float(np.nanmedian(t)), 1) if np.isfinite(t).any() else None)
    # (d) Road Trip: short road opposite at 5-15 m; single-scan time per route and direction
    d = pd.read_parquet(OUT / 'rt_rows.parquet')
    g = d[(d['row'] == 'single') & (d['route'] == 'short') & (d['direction'] == 'opposite') & (d['d_map'] >= 5) & (d['d_map'] < 15)]
    res['short_opposite_5_15'] = dict(queries=len(g), found=int((g['lab'] == 'found').sum()),
                                      pct=round(100 * float((g['lab'] == 'found').mean()), 1))
    w = d[d['row'] == 'single'].groupby(['route', 'direction'])['wall_s'].median() * 1e3
    res['rt_single_time_ms'] = {f'{a}|{b}': round(float(v), 1) for (a, b), v in w.items()}
    g = d[(d['row'] == 'single') & (d['lab'] == 'wrong') & (d['route'] == 'short')]
    res['short_false'] = g[['seq', 'i', 'te', 'd_map']].to_dict('records')
    # (e) places of the 9 city false answers (single linkage on the true positions, 50 m and 30 m)
    g = d[(d['row'] == 'single') & (d['lab'] == 'wrong') & (d['route'] == 'glen')]
    xy = g[['tx', 'ty']].to_numpy(float)
    for link in (50.0, 30.0):
        lab = list(range(len(xy)))
        for i in range(len(xy)):
            for j in range(len(xy)):
                if np.hypot(*(xy[i] - xy[j])) < link:
                    a, b = lab[i], lab[j]
                    lab = [a if v == b else v for v in lab]
        res[f'city_false_places_{int(link)}m'] = dict(answers=len(xy), places=len(set(lab)), drives=int(g['seq'].nunique()))
    # (f) NCLT near answers of ours (single scan): within 2 m (angle above 5 deg) or 2-15 m
    c = pd.read_parquet(CAR / 'nclt_ours_uf.parquet')
    nr = c[c['acc'] & c['own'] & ~((c['te'] <= 2) & (c['re'] <= 5)) & (c['te'] <= 15)]
    res['nclt_near'] = dict(near=len(nr), within_2m=int((nr['te'] <= 2).sum()), re_median=round(float(nr['re'].median()), 2))
    # (g) DCC01 truth offset of the Outram sample: share of counted queries with offset below 5 m
    t = pd.read_parquet(Path('/media/leonard/T9/ellipse-recog/outram_protocol/truth/samples.parquet'))
    t = t[(t['seq'] == 'DCC01') & t['same'] & (t['start_b'] == 'ours_uf')]
    off = np.hypot(t['off_x'], t['off_y'])
    res['dcc01_offset'] = dict(counted=len(t), below_5m=int((off < 5).sum()), pct=round(100 * float((off < 5).mean()), 1),
                               median=round(float(off.median()), 2), p90=round(float(off.quantile(0.9)), 2))
    return res


def part_stamps():
    """Rows record no code state (no commit in the rows or the .meta.json files): the write times of the row files
    per table are the only record. Also: query sequence never equal to its map sequence in the across-session sets."""
    import datetime as dt
    lb = ROOT / 'data' / 'work' / 'demos' / 'lidar_benchmarks'
    kb = ROOT / 'data' / 'work' / 'demos' / 'kitti_baselines' / 'sem' / 'runs'
    groups = {f'{d}/{m}': sorted(p for p in (lb / d / 'runs' / m).glob('*.jsonl') if '_time' not in p.name)
              for d in ('kitti_lc', 'mulran_lc', 'mulran_xs', 'nclt_xs') for m in ('ours_uf', 'ours_ufa')}
    groups.update({f'kitti_global/{m}': sorted(p for p in (kb / m).glob('*.jsonl')) for m in ('ours_uf', 'ours_ufa')})
    groups['rt_single_old'] = sorted(RT_OLD.glob('*.jsonl'))
    groups['rt_single_full'] = sorted((RT_FULL / 'runs').glob('*.jsonl'))
    groups['rt_accumulation'] = sorted((RT_FULL / 'runs_acc').glob('*.jsonl'))
    groups['rt_baselines'] = sorted(RTB.glob('runs*/*.jsonl'))
    groups['key_ablation'] = sorted(Path('/media/leonard/T9/ellipse-recog/key_ablation/runs').glob('*/*/*.jsonl'))
    groups['outram'] = sorted(Path('/media/leonard/T9/ellipse-recog/outram_protocol/runs').glob('*/*.jsonl'))
    res = {}
    for k, fs in groups.items():
        if not fs:
            res[k] = 'no files'
            continue
        t = [p.stat().st_mtime for p in fs]
        res[k] = dict(files=len(fs), first=dt.datetime.fromtimestamp(min(t)).strftime('%F %T'),
                      last=dt.datetime.fromtimestamp(max(t)).strftime('%F %T'))
    same = {}
    for f in sorted(CAR.glob('*.parquet')):
        d = pd.read_parquet(f, columns=['own', 'seq', 'map'])
        o = d[d['own']]
        same[f.stem] = int((o['seq'].astype(str) == o['map'].astype(str)).sum())
    res['own_query_seq_equals_map_seq'] = same
    res['query_seqs'] = {f.stem: sorted(pd.read_parquet(f, columns=['own', 'seq']).query('own')['seq'].astype(str).unique().tolist())
                         for f in sorted(CAR.glob('*_ours_uf.parquet'))}
    return res


RTNAMES = {'Farm loop': 'farm', 'Farm loop, control (freeway map, scans on disk then)': 'farm_control_old',
           'Farm loop, control (full freeway map)': 'farm_control_full', 'Freeway': 'freeway', 'Glen Shields': 'glen',
           'Glen Shields, 2020 map': 'glen', 'Loop of 2024-12-04': 'l1204', 'Loop of 2025-07-18': 'l0718',
           'Loop of 2025-08-06': 'l0806', 'Short road': 'short'}
BANDS = [(0, 5, '0-5'), (5, 15, '5-15'), (15, 30, '15-30'), (30, 50, '30-50'), (50, 200, '50-200'), (200, np.inf, '>200')]


def part_cmp_falloff():
    """Fall-off tables (boreas_rt.md, single scan; summary.md of rt_night, both rows) against the rows."""
    d = pd.read_parquet(OUT / 'rt_rows.parquet')
    new = {}
    for lo, hi, b in BANDS:
        g = d[(d['d_map'] >= lo) & (d['d_map'] < hi)]
        for (row, route, dr), h in g.groupby(['row', 'route', 'direction']):
            new[(row, route, dr, b)] = (len(h), int((h['lab'] == 'found').sum()), int((h['lab'] == 'wrong').sum()))
    out, n = [], 0
    for path, has_row in ((ROOT / 'docs' / 'boreas_rt.md', False), (RT_FULL / 'summary.md', True)):
        txt = path.read_text().split('## Fall-off')[1].split('\n## ')[0]
        for ln in txt.splitlines():
            c = [x.strip() for x in ln.strip('|').split('|')]
            if len(c) < 7 or c[0] not in RTNAMES:
                continue
            if has_row:
                route, row, dr, b, q, f, _, w = RTNAMES[c[0]], c[1], c[2], c[3], num(c[4]), num(c[5]), c[6], num(c[7])
            else:
                route, row, dr, b, q, f, _, w = RTNAMES[c[0]], 'single', c[1], c[2], num(c[3]), num(c[4]), c[5], num(c[6])
                if route == 'farm' and False:
                    pass
            if not has_row and route.startswith('farm_control'):
                route = 'farm_control_old'
            v = new.get((row, route, dr, b))
            n += 1
            if v != (q, f, w):
                out.append(dict(doc=path.name, route=route, row=row, direction=dr, band=b, doc_value=[q, f, w], new=v))
    return dict(cells_compared=n, differences=out)


def part_odo():
    """Odometry repair A (odo_fix.md 5): accumulated rows with odometry A on loop 2024-12-04 and the short road;
    labels again from the stored estimate and the truth of our accumulated rows (matched by drive and stamp)."""
    truth = {}
    for key in ('rt_l1204_map', 'rt_short_map'):
        for f in (RT_FULL / 'runs_acc').glob(f'{key}__*.jsonl'):
            for x in jl(f):
                truth[(x['seq'], x['stamp'])] = np.asarray(x['truth'], float).reshape(4, 4)
    res = {}
    for name in ('l1204', 'short'):
        d = pd.read_pickle(Path('/media/leonard/T9/ellipse-recog/odo_fix/eval') / f'acc_{name}_A.pkl')
        lab = []
        for sq, st, e, a in zip(d['seq'], d['stamp'], d['est'], d['accept']):
            Tg = truth.get((sq, st))
            if Tg is None:
                lab.append('no truth')
                continue
            if e is None or not a or (isinstance(e, float) and np.isnan(e)):
                lab.append('refused')
                continue
            T = np.asarray(e, float).reshape(4, 4)
            lab.append(label(True, float(np.linalg.norm(T[:3, 3] - Tg[:3, 3])), rot_deg(Tg[:3, :3], T[:3, :3])))
        d['lab'] = lab
        for dr, g in [('all', d), *d.groupby('direction')]:
            c = g['lab'].value_counts()
            res[f'{name}|A|{dr}'] = dict(queries=len(g), found=int(c.get('found', 0)), near=int(c.get('near', 0)),
                                         wrong=int(c.get('wrong', 0)), refused=int(c.get('refused', 0)),
                                         no_truth=int(c.get('no truth', 0)),
                                         stored_label_differs=int((g['lab'].replace('refused', 'none') != g['label']).sum()))
    return res


def part_mc_rt():
    """MapClosures on the Road Trip, several scans per query: rows of runs_same / runs_native, truth of our rows."""
    d = pd.read_parquet(OUT / 'rt_rows.parquet')
    ours = pd.concat([d[d['row'] == 'accumulation'], d[(d['row'] == 'single') & (d['key'] == 'rt_farm_control_full')]])
    ours = ours.set_index(['key', 'stamp'])
    truth = {}
    for f in [*(RT_FULL / 'runs_acc').glob('*.jsonl'), *(RT_FULL / 'runs').glob('rt_farm_control_full__*.jsonl')]:
        for x in jl(f):
            truth[(f.stem.split('__')[0], x['stamp'])] = np.asarray(x['truth'], float).reshape(4, 4)
    res = {}
    for form, c in (('same', 4.0), ('native', 5.0)):
        rows = []
        for f in sorted((Path('/media/leonard/T9/ellipse-recog/mapclosures/rt') / f'runs_{form}').glob('*.jsonl')):
            for x in jl(f):
                e = x['mapclosures']
                k = (x['key'], x['stamp'])
                if k not in ours.index:
                    rows.append(dict(key=x['key'], stamp=x['stamp'], miss=True))
                    continue
                q = ours.loc[k]
                if e.get('est') is None or e.get('score') is None:
                    te = re = np.inf
                    sc = -np.inf
                else:
                    T = np.asarray(e['est'], float).reshape(4, 4)
                    Tg = truth[k]
                    te, re, sc = float(np.linalg.norm(T[:3, 3] - Tg[:3, 3])), rot_deg(Tg[:3, :3], T[:3, :3]), float(e['score'])
                rows.append(dict(key=x['key'], seq=x['seq'], stamp=x['stamp'], route=q['route'], direction=q['direction'],
                                 d_map=q['d_map'], te=te, re=re, score=sc, ours=q['lab'], miss=False))
        b = pd.DataFrame(rows)
        res[f'{form}|missing'] = int(b['miss'].sum())
        b = b[~b['miss']].copy()
        b['raw'] = [('found' if t <= 2 and r <= 5 else ('wrong' if t > 15 else 'near')) if np.isfinite(t) else 'none'
                    for t, r in zip(b['te'], b['re'])]
        thr = {}
        for r, g in b[b['key'] != 'rt_farm_control_full'].groupby('route'):
            w = g.loc[g['raw'] == 'wrong', 'score']
            thr[r] = float(w.max()) if len(w) else float(g['score'][np.isfinite(g['score'])].min()) - 1e-9
        res[f'{form}|B_thresholds'] = thr
        main = b[b['key'] != 'rt_farm_control_full']
        for row in ('K', 'C', 'B'):
            t = 5.0 if row == 'K' else (c if row == 'C' else main['route'].map(lambda r: thr[r]))
            acc = (main['score'] > t) & (main['raw'] != 'none')
            g2 = main.assign(lab=np.where(acc, main['raw'], 'refused'))
            for (dr,), h in g2.groupby(['direction']):
                res[f'{form}|{row}|all_routes|{dr}'] = counts(h)
            far = g2[(g2['route'] == 'glen') & (g2['d_map'] > 200)]
            res[f'{form}|{row}|glen_far200'] = counts(far)
        for (dr,), h in main.assign(lab=main['ours']).groupby(['direction']):
            res[f'{form}|ours_on_these_drives|all_routes|{dr}'] = counts(h)
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parts = sys.argv[1:] or ['all']
    if parts == ['all']:
        parts = ['rt', 'rtb', 'car', 'kgl_truth', 'cmp_paper', 'cmp_kb10', 'cmp_rtb', 'cmp_kb11', 'cmp_falloff', 'mc_car',
                 'mc_rt', 'same_car', 'outram', 'key', 'calib', 'disagree', 'odo', 'stamps']
    for p in parts:
        r = globals()[f'part_{p}']()
        (OUT / f'{p}.json').write_text(json.dumps(r, indent=1, default=float))
        print(p, 'done', flush=True)


if __name__ == '__main__':
    main()
