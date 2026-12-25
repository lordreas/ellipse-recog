"""Tables of docs/final_design_f.md: the design with two tests (stored rows) against the design with the third test F
(docs/map_null.md section 17), per set; every false answer that remains. Evaluation only (reads the ground truth).

  ff_table.py car        six car test sets, single scan (ours_uf3) and accumulated query (ours_ufa3)
  ff_table.py rt1        Road Trip, single scan, per route and direction (object counts of the audit's re-run)
  ff_table.py rtacc      Road Trip, accumulated query with the A odometry, per route and direction
Outputs: data/work/demos/final_f/tables/*.md, *.json, rows/*.parquet (the new rows: ours_uf3, ours_ufa3).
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
import ff  # noqa: E402
import map_null as MN  # noqa: E402
from ellipse_recog.core import map_statistics as MS  # noqa: E402

OUT = ff.OUT
TAB = OUT / 'tables'
NAMES = {'kgl': 'KITTI global localisation', 'klc': 'KITTI loop closure', 'mlc': 'MulRan loop closure',
         'mxs': 'MulRan across sessions', 'nclt': 'NCLT', 'sejong': 'MulRan Sejong'}
NEW = {'ours_uf': 'ours_uf3', 'ours_ufa': 'ours_ufa3'}


def labels(te, re_, acc):
    lab = np.where((te <= 2) & (re_ <= 5), 'found', np.where(te <= 15, 'near', 'wrong'))
    return np.where(acc, lab, 'none')


def counts(lab, own):
    lab, own = np.asarray(lab), np.asarray(own, bool)
    return dict(found=int(((lab == 'found') & own).sum()), near=int(((lab == 'near') & own).sum()),
                wrong=int(((lab == 'wrong') & own).sum()), control=int(((lab != 'none') & ~own).sum()))


def car_set(bench, meth):
    """Stored rows (two tests) and the re-decision with F: one row per stored query."""
    mode, mv, fmode = ff.MODE_OF[meth]
    if bench == 'sejong':
        import rows as R
        d = R.ours_sejong(meth).reset_index(drop=True)
        d['mkey'] = np.where(d['own'], 'ours_u_Sejong01', 'other')
        d['s'] = [(-np.inf if not isinstance(sc, list) or p is None or (isinstance(p, float) and np.isnan(p))
                   else float(sc[int(p)])) for sc, p in zip(d['lm_score'], d['lm_pick'])]
        d['g'] = pd.to_numeric(d['lm_margin'], errors='coerce').fillna(-np.inf).to_numpy()
    else:
        d = MN.rule_frame(bench, meth, mode, mv).reset_index(drop=True)
    d['seq'] = d['seq'].astype(str)
    d['frame'] = d['frame'].astype(int)
    files = sorted((OUT / 'q').glob(f'{bench}_{meth}.jsonl')) + sorted((OUT / 'q').glob(f'{bench}_{meth}_*.jsonl'))
    q = pd.DataFrame([json.loads(x) for f in files for x in f.read_text().splitlines() if x.strip()])
    if not len(q):
        return None, dict(missing=True)
    q['seq'] = q['seq'].astype(str)
    q = q.drop_duplicates(['seq', 'frame', 'own'])
    q['o'] = [float(ob[int(p)]) if isinstance(ob, list) and p is not None and not (isinstance(p, float) and np.isnan(p))
              else np.nan for ob, p in zip(q['lm_obj'], q['lm_pick'])]
    q['s_new'] = [float(sc[int(p)]) if isinstance(sc, list) and p is not None and not (isinstance(p, float) and np.isnan(p))
                  else np.nan for sc, p in zip(q['lm_score'], q['lm_pick'])]
    q['g_new'] = pd.to_numeric(q['lm_margin'], errors='coerce')
    d = d.merge(q[['seq', 'frame', 'own', 'o', 's_new', 'g_new']], on=['seq', 'frame', 'own'], how='left')
    acc = d['acc'].to_numpy(bool)
    info = dict(answered=int(acc.sum()), rerun=int((acc & d['s_new'].notna()).sum()),
                s_equal=int((acc & np.isclose(d['s_new'], d['s'])).sum()),
                g_equal=int((acc & np.isclose(d['g_new'], d['g'])).sum()))
    # statistics of the new map files (mode f3 / f3_accrw): b, l (check against the stored S, G) and o
    MN.set_mode(fmode)
    S, G, O, F = (np.zeros(len(d)) for _ in range(4))
    keys_missing = []
    for key, idx in d[acc].groupby('mkey').groups.items():
        if MN.src(ff.DATA[bench], key) is None:
            keys_missing.append(key)
            continue
        b = MN.bg(ff.DATA[bench], key)
        if len(b['best']) < mv:
            continue
        ii = d.index.get_indexer(idx)
        ob = b['obj'][np.isfinite(b['obj'])]
        s_, g_, o_ = (d.loc[idx, c].to_numpy(float) for c in ('s', 'g', 'o'))
        S[ii], G[ii], O[ii], F[ii], _ = MS.decide_f(s_, g_, o_, MS.tail_model(b['best']), MS.tail_model(b['lead']),
                                                    MS.tail_model(ob))
    MN.set_mode('')
    d['S3'], d['G3'], d['O'], d['F'] = S, G, O, F
    info['keys_missing'] = keys_missing
    info['max_abs_S'] = float(np.max(np.abs(S[acc] - d['S'].to_numpy(float)[acc]))) if acc.any() else 0.0
    info['max_abs_G'] = float(np.max(np.abs(G[acc] - d['G'].to_numpy(float)[acc]))) if acc.any() else 0.0
    info['no_object_count'] = int((acc & d['o'].isna()).sum())
    d['acc3'] = acc & (d['S3'] >= 3) & (d['G3'] >= 3) & (d['F'] >= MS.LEVEL_F)
    te, re_ = d['te'].to_numpy(float), d['re'].to_numpy(float)
    d['lab2'] = labels(te, re_, acc)
    d['lab3'] = labels(te, re_, d['acc3'].to_numpy(bool))
    return d, info


def cmd_car(a):
    TAB.mkdir(parents=True, exist_ok=True)
    (OUT / 'rows').mkdir(parents=True, exist_ok=True)
    res, lines, wrong = {}, [], []
    for bench in a.sets.split(','):
        for meth in ('ours_uf', 'ours_ufa'):
            d, info = car_set(bench, meth)
            if d is None:
                res[f'{bench}/{meth}'] = info
                lines.append(f'| {NAMES[bench]} | {meth} | not run | | | |')
                continue
            own = d['own'].to_numpy(bool)
            c2, c3 = counts(d['lab2'], own), counts(d['lab3'], own)
            lost = 100.0 * (c2['found'] - c3['found']) / max(c2['found'], 1)
            res[f'{bench}/{meth}'] = dict(info, queries=int(own.sum()), controls=int((~own).sum()), two=c2, three=c3,
                                          found_lost_pct=lost)
            lines.append(f"| {NAMES[bench]} | {'single' if meth == 'ours_uf' else 'accumulated'} | {int(own.sum())} | "
                         f"{c2['found']} / {c2['near']} / {c2['wrong']} / {c2['control']} | "
                         f"{c3['found']} / {c3['near']} / {c3['wrong']} / {c3['control']} | {lost:.2f} % |")
            for r in d[d['lab3'].isin(['wrong']) | (d['acc3'] & ~d['own'])].itertuples():
                wrong.append(dict(set=bench, row=NEW[meth], seq=r.seq, frame=int(r.frame), te=float(r.te),
                                  S=float(r.S3), G=float(r.G3), O=float(r.O), F=float(r.F)))
            for r in d[(d['lab2'] == 'wrong') & (d['lab3'] == 'none')].itertuples():
                res[f'{bench}/{meth}'].setdefault('removed_wrong', []).append(
                    dict(seq=r.seq, frame=int(r.frame), te=float(r.te), S=float(r.S3), G=float(r.G3), O=float(r.O),
                         F=float(r.F)))
            keep = ['own', 'seq', 'frame', 'mkey', 'te', 're', 's', 'g', 'o', 'S', 'G', 'S3', 'G3', 'O', 'F', 'acc',
                    'acc3', 'lab2', 'lab3']
            d[[c for c in keep if c in d]].to_parquet(OUT / 'rows' / f'{bench}_{NEW[meth]}.parquet')
            print(lines[-1], json.dumps(info), flush=True)
    md = ['| Set | Row | own queries | two tests: found / near / wrong / control answers | three tests (F >= 3.7) | found lost |',
          '|---|---|---|---|---|---|'] + lines
    (TAB / 'car.md').write_text('\n'.join(md) + '\n\nFalse answers that remain:\n' +
                                '\n'.join(json.dumps(w) for w in wrong) + '\n')
    old = json.loads((TAB / 'car.json').read_text()) if (TAB / 'car.json').exists() else {}
    old.update(res)
    (TAB / 'car.json').write_text(json.dumps(dict(old, remaining=wrong), indent=1, default=float))
    print('\n'.join(md))
    print('remaining false answers:', wrong)


# ---- Road Trip, single scan (audit re-run with the split counts; docs/fp_audit.md 7) -------------------------------
AUD = ff.AUD / 'obj'


def rt_single():
    with open(ff.AUD / 'frames.pkl', 'rb') as fh:
        f = pickle.load(fh)
    f = f[f['set'].str.startswith('rt_') & (f['row'] == 'ours_uf')].copy()
    out = []
    for key, g in f.groupby('mkey'):
        vf = AUD / f'{key}_views.npz'
        if not vf.exists():
            continue
        z = dict(np.load(vf))
        v = MS.view_statistics(dict(z, obj=z['split'][..., 1]))
        ok = np.isfinite(v['best'])
        tb, tl, to = (MS.tail_model(v[c][ok]) for c in ('best', 'lead', 'obj'))
        parts = []
        for qd, gg in g.groupby('seq'):
            p = AUD / f'{key}__{qd}_q.npy'
            if not p.exists():
                continue
            arr = np.load(p)
            m = pd.DataFrame(dict(frame=arr[:, 0].astype(int), o=arr[:, 6], s_rerun=arr[:, 3]))
            parts.append(gg.merge(m, on='frame', how='left'))
        x = pd.concat(parts, ignore_index=True)
        acc = x['acc'].to_numpy(bool)
        S, G, O, F, ok3 = MS.decide_f(x['s'].to_numpy(float), x['g'].to_numpy(float), x['o'].to_numpy(float), tb, tl, to)
        x['S3'], x['G3'], x['O'], x['F'] = S, G, O, F
        x['acc3'] = acc & ok3
        x['check_S'] = np.where(acc, np.abs(S - x['S'].to_numpy(float)), 0.0)
        x['lab3'] = np.where(x['acc3'], x['lab'], 'none')
        out.append(x)
    return pd.concat(out, ignore_index=True)


def rt_lines(x, lab2, lab3, title):
    lines = []
    for st, g in x.groupby('set'):
        for dr in ('same', 'opposite', 'all'):
            h = g if dr == 'all' else g[g['direction'] == dr]
            if not len(h):
                continue
            c2 = {k: int((h[lab2] == k).sum()) for k in ('found', 'near', 'wrong')}
            c3 = {k: int((h[lab3] == k).sum()) for k in ('found', 'near', 'wrong')}
            lost = 100.0 * (c2['found'] - c3['found']) / max(c2['found'], 1)
            lines.append(f"| {st} | {dr} | {len(h)} | {c2['found']} / {c2['near']} / {c2['wrong']} | "
                         f"{c3['found']} / {c3['near']} / {c3['wrong']} | {lost:.2f} % |")
    return [f'**{title}**', '', '| Set | Direction | queries | before: found / near / wrong | after: found / near / wrong | found lost |',
            '|---|---|---|---|---|---|'] + lines


def cmd_rt1(a):
    TAB.mkdir(parents=True, exist_ok=True)
    x = rt_single()
    x = x[~x['set'].str.startswith('rt_farm_control')]
    md = rt_lines(x, 'lab', 'lab3', 'Road Trip, single scan (two tests -> three tests)')
    w = x[(x['lab3'] == 'wrong')]
    rem = [dict(set=r.set, seq=r.seq, frame=int(r.frame), te=float(r.te), S=float(r.S3), G=float(r.G3), O=float(r.O),
                F=float(r.F)) for r in w.itertuples()]
    out_map = x[x['d_map'] > 200]
    cal = dict(glen_out200_n=int((out_map['set'] == 'rt_glen').sum()),
               glen_out200_false2=int(((out_map['set'] == 'rt_glen') & (out_map['lab'] != 'none')).sum()),
               glen_out200_false3=int(((out_map['set'] == 'rt_glen') & (out_map['lab3'] != 'none')).sum()),
               max_abs_S_check=float(x['check_S'].max()), no_object_count=int((x['acc'] & x['o'].isna()).sum()))
    (TAB / 'rt1.md').write_text('\n'.join(md) + '\n\nremaining false answers: ' + json.dumps(rem) + '\n' + json.dumps(cal) + '\n')
    (TAB / 'rt1.json').write_text(json.dumps(dict(remaining=rem, calibration=cal), indent=1))
    x[['set', 'seq', 'frame', 'direction', 'd_map', 'te', 're', 's', 'g', 'o', 'S', 'G', 'O', 'F', 'acc', 'acc3', 'lab',
       'lab3']].to_parquet(OUT / 'rows' / 'rt_ours_uf3.parquet')
    print('\n'.join(md))
    print(rem, cal)


def cmd_rtacc(a):
    TAB.mkdir(parents=True, exist_ok=True)
    rs = [json.loads(x) for f in sorted((OUT / 'rt_acc').glob('*.jsonl')) for x in f.read_text().splitlines() if x.strip()]
    x = pd.DataFrame(rs)
    route = {'rt_short_map': 'rt_short', 'rt_glen_map': 'rt_glen', 'rt_l1204_map': 'rt_l1204', 'rt_farm_map': 'rt_farm',
             'rt_freeway_map': 'rt_freeway', 'rt_l0718_map': 'rt_l0718', 'rt_l0806_map': 'rt_l0806'}
    x['set'] = x['map'].map(route)
    with open(ff.AUD / 'frames.pkl', 'rb') as fh:
        f = pickle.load(fh)
    f = f[f['set'].str.startswith('rt_') & (f['row'] == 'ours_ufa')][['set', 'seq', 'stamp', 'lab']]
    f['stamp'] = f['stamp'].astype(np.int64)
    x = x.merge(f.rename(columns={'lab': 'lab_stored'}), on=['set', 'seq', 'stamp'], how='left')
    md = rt_lines(x, 'lab_stored', 'label3', 'Road Trip, accumulated: stored row (two tests, stored odometry) -> three '
                  'tests with the A odometry')
    md += [''] + rt_lines(x, 'label2', 'label3', 'Road Trip, accumulated with the A odometry: two tests -> three tests '
                          '(the price of F alone)')
    w = x[x['label3'] == 'wrong']
    rem = [dict(set=r.set, seq=r.seq, frame=int(r.i), te=float(r.te), S=float(r.S), G=float(r.G), O=float(r.O),
                F=float(r.F)) for r in w.itertuples()]
    done = sorted(x['seq'].unique().tolist())
    cal = dict(glen_out200_n=int(((x['set'] == 'rt_glen') & (x['d_map'] > 200)).sum()),
               glen_out200_false_A2=int(((x['set'] == 'rt_glen') & (x['d_map'] > 200) & (x['label2'] != 'none')).sum()),
               glen_out200_false_A3=int(((x['set'] == 'rt_glen') & (x['d_map'] > 200) & (x['label3'] != 'none')).sum()),
               no_object_count=int((x['accept2'] & x['o'].isna()).sum()), drives=done)
    (TAB / 'rtacc.md').write_text('\n'.join(md) + '\n\nremaining false answers: ' + json.dumps(rem) + '\n' +
                                  json.dumps(cal) + '\n')
    (TAB / 'rtacc.json').write_text(json.dumps(dict(remaining=rem, calibration=cal), indent=1))
    x.drop(columns=[c for c in ('views',) if c in x]).to_parquet(OUT / 'rows' / 'rt_ours_ufa3.parquet')
    print('\n'.join(md))
    print(rem, cal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['car', 'rt1', 'rtacc'])
    ap.add_argument('--sets', default='kgl,klc,mlc,mxs,nclt,sejong')
    a = ap.parse_args()
    {'car': cmd_car, 'rt1': cmd_rt1, 'rtacc': cmd_rtacc}[a.cmd](a)


if __name__ == '__main__':
    main()
