"""False-answer audit (docs/fp_audit.md): one table of every stored query of the final design (single scan `ours_uf`
and accumulated query `ours_ufa`) with the map-null decision, for the offline re-decision of candidate rules.

  fp_frames.py build      write data/work/demos/fp_audit/frames.pkl (all sets) and fp_list.json (every false answer)

Sets: car test sets (KITTI global localisation, KITTI loop closure, MulRan loop closure, MulRan across sessions,
NCLT, MulRan Sejong), Boreas Road Trip (every route incl. freeway and farm control). Reads the ground truth
(evaluation only); the decision itself uses only the stored count, lead and the map statistics.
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
for p in ('lidar_benchmarks', 'farm_check', 'kitti_baselines', 'baseline_scale', 'spires'):
    sys.path.insert(0, str(HERE.parent / p))
import map_null as MN  # noqa: E402

MAIN = Path('/home/leonard/git/ellipse-recog')
OUT = MAIN / 'data' / 'work' / 'demos' / 'fp_audit'
RT_OLD = MAIN / 'data' / 'work' / 'demos' / 'boreas_rt'
RT_FULL = Path('/media/leonard/T9/ellipse-recog/work/boreas_rt_full')
BENCH = {'kgl': 'KITTI global localisation', 'klc': 'KITTI loop closure', 'mlc': 'MulRan loop closure',
         'mxs': 'MulRan across sessions', 'nclt': 'NCLT'}
ROUTE = {'rt_farm_map': 'farm', 'rt_farm_control': 'farm_control', 'rt_farm_control_full': 'farm_control_full',
         'rt_short_map': 'short', 'rt_glen_map': 'glen', 'rt_l0806_map': 'l0806', 'rt_l1204_map': 'l1204',
         'rt_l0718_map': 'l0718', 'rt_freeway_map': 'freeway'}
ROWS = {'ours_uf': ('final', 20), 'ours_ufa': ('final_accrw', 100)}


def _lab(acc, own, te, re_):
    lab = np.where(~acc, 'none', np.where((te <= 2) & (re_ <= 5), 'found', np.where(te <= 15, 'near', 'wrong')))
    return np.where(acc & ~own, 'control', lab)


def car_frames():
    out = []
    for method, (mode, mv) in ROWS.items():
        for bench in BENCH:
            d = MN.rule_frame(bench, method, mode, mv)
            sc = d['lm_score'] if 'lm_score' in d else pd.Series([None] * len(d))
            f = pd.DataFrame(dict(
                set=bench, row=method, seq=d.get('seq', pd.Series([''] * len(d))).astype(str).to_numpy(),
                frame=d['frame'].to_numpy(), own=d['own'].to_numpy(bool), mkey=d['mkey'].astype(str).to_numpy(),
                te=d['te'].to_numpy(float), re=d['re'].to_numpy(float), s=d['s'].to_numpy(float),
                g=d['g'].to_numpy(float), S=d['S'].to_numpy(float), G=d['G'].to_numpy(float),
                acc=d['acc'].to_numpy(bool), answered=d['est'].notna().to_numpy(bool)))
            f['scores'] = [list(x) if isinstance(x, list) else None for x in sc]
            f['pick'] = pd.to_numeric(d.get('lm_pick'), errors='coerce').to_numpy()
            f['est'] = d['est'].to_numpy()
            f['lab'] = _lab(f['acc'].to_numpy(), f['own'].to_numpy(), f['te'].to_numpy(), f['re'].to_numpy())
            out.append(f)
            MN.set_mode('')
            print(method, bench, len(f), f['lab'].value_counts().to_dict(), flush=True)
        out.append(sejong_frame(method))
    return pd.concat(out, ignore_index=True)


def sejong_frame(method):
    import sejong_eval as SE
    import data as Dm
    D = Dm.dataset('mulran')
    parts = []
    for name, key, own in (('Sejong02_own', 'ours_u_Sejong01', True), ('Sejong02_control', 'ours_u_DCC01', False),
                           ('DCC02_own_ctlSejong01', 'ours_u_Sejong01', False)):
        rs = SE.rows(method, name)
        if not rs:
            continue
        mode, mv = ROWS[method]
        MN.set_mode(mode)
        b = MN.bg('mulran', key)
        tb, tl = MN.tail_model(b['best']), MN.tail_model(b['lead'])
        seq = 'Sejong02' if name.startswith('Sejong02') else 'DCC02'
        te, re_ = SE.errors(D, seq, rs)
        s = np.array([float(r['lm_score'][int(r['lm_pick'])]) if isinstance(r.get('lm_score'), list)
                      and r.get('lm_pick') is not None else -np.inf for r in rs])
        g = np.array([float(r['lm_margin']) if r.get('lm_margin') is not None else -np.inf for r in rs])
        S = -np.log10(MN.tail_p(s, tb))
        G = -np.log10(MN.tail_p(g, tl))
        ans = np.array([r.get('est') is not None for r in rs])
        ok = len(b['best']) >= mv
        acc = ans & (S >= 3) & (G >= 3) & ok
        f = pd.DataFrame(dict(set='sejong', row=method, seq=name, frame=[int(r['frame']) for r in rs], own=own,
                              mkey=key, te=te, re=re_, s=s, g=g, S=S, G=G, acc=acc, answered=ans))
        f['scores'] = [r.get('lm_score') for r in rs]
        f['pick'] = [r.get('lm_pick') for r in rs]
        f['est'] = [r.get('est') for r in rs]
        f['lab'] = _lab(acc, np.full(len(f), own), te, re_)
        parts.append(f)
        MN.set_mode('')
    f = pd.concat(parts, ignore_index=True)
    print(method, 'sejong', len(f), f['lab'].value_counts().to_dict(), flush=True)
    return f


def rt_frames():
    out = []
    srcs = [('ours_uf', RT_OLD / 'runs'), ('ours_uf', RT_FULL / 'runs'), ('ours_ufa', RT_FULL / 'runs_acc')]
    for method, folder in srcs:
        for fn in sorted(folder.glob('*.jsonl')):
            mk, q = fn.stem.split('__')
            rs = [json.loads(x) for x in fn.read_text().splitlines() if x.strip()]
            f = pd.DataFrame(rs)
            g = pd.DataFrame(dict(set='rt_' + ROUTE[mk], row=method, seq=q, frame=f['i'].to_numpy(),
                                  own=(f['kind'] != 'control').to_numpy(), mkey=mk,
                                  te=f.get('te', pd.Series(np.nan, index=f.index)).to_numpy(float),
                                  re=f.get('re', pd.Series(np.nan, index=f.index)).to_numpy(float),
                                  s=f['count'].to_numpy(float), g=f['lead'].to_numpy(float),
                                  S=f['S'].to_numpy(float), G=f['G'].to_numpy(float),
                                  acc=f['accept'].to_numpy(bool), answered=f['est'].notna().to_numpy(bool)
                                  if 'est' in f else np.zeros(len(f), bool)))
            g['scores'], g['pick'] = None, np.nan
            g['est'] = f['est'].to_numpy() if 'est' in f else None
            g['truth'] = f['truth'].to_numpy()
            g['d_map'] = f['d_map'].to_numpy(float)
            g['direction'] = f['direction'].to_numpy()
            g['ans_d_map'] = f.get('ans_d_map', pd.Series(np.nan, index=f.index)).to_numpy(float)
            g['stamp'] = f['stamp'].to_numpy()
            lab = f['label'].to_numpy().astype(object)
            # control answers (farm on the freeway map) are judged like own queries (right only on the shared part)
            g['lab'] = lab
            out.append(g)
    f = pd.concat(out, ignore_index=True)
    for (s, r), x in f.groupby(['set', 'row']):
        print(r, s, len(x), x['lab'].value_counts().to_dict(), flush=True)
    return f


def cmd_build(a):
    OUT.mkdir(parents=True, exist_ok=True)
    car = car_frames()
    rt = rt_frames()
    f = pd.concat([car, rt], ignore_index=True)
    with open(OUT / 'frames.pkl', 'wb') as fh:
        pickle.dump(f, fh)
    w = f[f['lab'].isin(['wrong', 'control'])]
    cols = ['set', 'row', 'seq', 'frame', 'mkey', 'te', 're', 's', 'g', 'S', 'G', 'pick', 'd_map', 'ans_d_map']
    lst = w[[c for c in cols if c in w]].to_dict('records')
    (OUT / 'fp_list.json').write_text(json.dumps(lst, indent=1, default=float))
    for r in lst:
        print(json.dumps(r, default=float))


def cmd_dev(a):
    """Development sets of docs/map_null.md sections 14-15 with the final engine (KITTI loop closure dev, MulRan loop
    closure Riverside03 and across sessions Riverside01 -> 03 with controls, NCLT dev with control)."""
    data_of = {'kitti': 'kitti', 'mulran_lc': 'mulran', 'mulran_xs': 'mulran', 'nclt': 'nclt'}
    out = []
    for method, (mode, mv) in ROWS.items():
        sets = MN.acc_sets(MN.frames_acc(method))
        for k, f in sets.items():
            f = f.reset_index(drop=True)
            f['S'], f['G'], f['V'], _ = MN.scored(data_of[k], f, mode, mv)
            MN.set_mode('')
            own = f['own'].astype(bool)
            g = pd.DataFrame(dict(set='dev_' + k, row=method, seq=f['seq'].astype(str).to_numpy(),
                                  frame=f['frame'].to_numpy(), own=own.to_numpy(bool), mkey=f['mkey'].astype(str),
                                  te=f['te'].to_numpy(float), s=f['s'].to_numpy(float), g=f['g'].to_numpy(float),
                                  S=f['S'].to_numpy(float), G=f['G'].to_numpy(float), lab_dev=f['lab'].to_numpy()))
            g['acc'] = (g['S'] >= 3) & (g['G'] >= 3) & np.isfinite(g['s'])
            # labels of the evaluation of section 15 (evaluate(): true / near / wrong / control at the pick)
            g['answered'] = np.isfinite(g['s'])
            out.append(g)
            print(method, k, len(g), pd.crosstab(g['lab_dev'], g['acc']).to_dict(), flush=True)
    f = pd.concat(out, ignore_index=True)
    with open(OUT / 'dev.pkl', 'wb') as fh:
        pickle.dump(f, fh)


def load(name='frames'):
    with open(OUT / f'{name}.pkl', 'rb') as fh:
        return pickle.load(fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['build', 'dev'])
    a = ap.parse_args()
    {'build': cmd_build, 'dev': cmd_dev}[a.cmd](a)


if __name__ == '__main__':
    main()
