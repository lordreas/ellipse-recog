"""Experiment 1 input: per-query rows of every stored run with out-of-map queries, and the map-view samples of every
map they used (docs/calibration.md). Nothing is run again; evaluation only (reads the ground truth).

Rows (parquet under BIG/rows/): set, sub (data-set line of the table), kind (own / control), block (drive), seq, frame,
mkey (map), x, y (true position), dmin (true distance to the nearest map entry, m), s, g (count and lead of the pick),
S, G (-log10 of the two tail probabilities), has (the method gave a pose), te, re, lm_score (the stored counts of the
first 5 hypotheses, json), stat (folder of the map statistics). Views (npz under BIG/views/<stat>/<mkey>.npz): best and
lead of every map view (the frozen simulated rule), so that the rank form and other tails can be applied.

  rows.py car | rt | joint | all
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import common as C
import numpy as np
import pandas as pd

SETS = ('kgl', 'klc', 'mlc', 'mxs', 'nclt', 'sejong')
DATA = {'kgl': 'kitti', 'klc': 'kitti', 'mlc': 'mulran', 'mxs': 'mulran', 'nclt': 'nclt', 'sejong': 'mulran'}
MODES = {'ours_uf': ('final', 20), 'ours_ufa': ('final_accrw', 100)}


def save_views(stat, data, key, best, lead):
    f = C.BIG / 'views' / stat / data / f'{key}.npz'
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, best=np.asarray(best, float), lead=np.asarray(lead, float))


def _sg(d):
    s = np.array([(-np.inf if not isinstance(sc, list) or p is None or (isinstance(p, float) and np.isnan(p))
                   else float(sc[int(p)])) for sc, p in zip(d['lm_score'], d['lm_pick'])])
    g = pd.to_numeric(d['lm_margin'], errors='coerce').fillna(-np.inf).to_numpy()
    return s, g


def car(name, m):
    import data as Dm
    import map_null as M
    mode, mv = MODES[m]
    data = DATA[name]
    if name == 'sejong':
        import sejong_eval as SE
        import xs_eval as XE
        D = Dm.dataset('mulran')
        M.set_mode(SE.MODE[m][0])
        parts = []
        for nm, key, own in (('Sejong02_own', 'ours_u_Sejong01', True), ('Sejong02_control', 'ours_u_DCC01', False),
                             ('DCC02_own_ctlSejong01', 'ours_u_Sejong01', False)):
            d = XE.score_rows(D, pd.DataFrame(SE.rows(m, nm)))
            d['mkey'], d['own'] = key, own
            parts.append(d)
        d = pd.concat(parts, ignore_index=True)
        d['s'], d['g'] = _sg(d)
        S, G = np.zeros(len(d)), np.zeros(len(d))
        for key, idx in d.groupby('mkey').groups.items():
            b = M.bg('mulran', key)
            if len(b['best']) < mv:
                continue
            ii = d.index.get_indexer(idx)
            S[ii] = -np.log10(M.tail_p(d.loc[idx, 's'].to_numpy(float), M.tail_model(b['best'])))
            G[ii] = -np.log10(M.tail_p(d.loc[idx, 'g'].to_numpy(float), M.tail_model(b['lead'])))
        d['S'], d['G'] = S, G
    else:
        d = M.rule_frame(name, m, mode, mv)
    for key in d['mkey'].dropna().unique():
        b = M.bg(data, key)
        save_views(f'{mode}_{mv}', data, key, b['best'], b['lead'])
    # true positions (evaluation) and distance to the map (eval_overlap, the same for every method)
    import overlap as O
    x = np.full(len(d), np.nan)
    y = np.full(len(d), np.nan)
    d['seq'] = d['seq'].astype(str)
    for s, idx in d.groupby('seq').groups.items():
        D = Dm.dataset(data)
        try:
            P = D.poses(s)
        except Exception:                                  # noqa: BLE001  (query of another data set: control)
            continue
        ii = d.index.get_indexer(idx)
        fr = d.loc[idx, 'frame'].to_numpy(int)
        x[ii], y[ii] = P[fr, 0, 3], P[fr, 1, 3]
    d['x'], d['y'] = x, y
    ov = pd.concat([pd.read_parquet(f) for f in sorted(O.OUT.glob(f'{name}_*.parquet'))], ignore_index=True)
    ov['seq'] = ov['seq'].astype(str)
    ov = ov[['seq', 'frame', 'dmin']].drop_duplicates(['seq', 'frame'])
    own = d[d['own']].merge(ov, on=['seq', 'frame'], how='left')
    ctl = d[~d['own']].assign(dmin=np.nan)
    d = pd.concat([own, ctl], ignore_index=True)
    has = d['est'].notna().to_numpy() if 'est' in d else np.isfinite(d['s'].to_numpy())
    out = pd.DataFrame(dict(
        set=name, method=m, kind=np.where(d['own'], 'own', 'control'), seq=d['seq'].astype(str),
        frame=d['frame'].astype(int), mkey=d['mkey'].astype(str), x=d['x'], y=d['y'], dmin=d['dmin'],
        s=d['s'].astype(float), g=d['g'].astype(float), S=d['S'].astype(float), G=d['G'].astype(float), has=has,
        te=pd.to_numeric(d['te'], errors='coerce'), re=pd.to_numeric(d['re'], errors='coerce'),
        lm_score=[json.dumps(v if isinstance(v, list) else None) for v in d['lm_score']],
        n_lm=pd.to_numeric(d.get('n_lm', pd.Series(np.nan, index=d.index)), errors='coerce'),
        stat=f'{mode}_{mv}', data=data))
    out['map'] = d['map'].astype(str) if 'map' in d else ''
    out['block'] = out['seq'] + np.where(out['kind'] == 'control', '_c', '')
    return out


def cmd_car(a):
    for m in ('ours_uf', 'ours_ufa'):
        for name in SETS:
            f = C.BIG / 'rows' / f'car_{name}_{m}.parquet'
            if f.exists() and not a.force:
                continue
            d = car(name, m)
            f.parent.mkdir(parents=True, exist_ok=True)
            d.to_parquet(f)
            print(name, m, len(d), d.groupby('kind').size().to_dict(), flush=True)


def cmd_rt(a):
    """Road Trip rows (docs/boreas_rt.md): every query of every route, own map and the farm control (freeway map)."""
    import map_null as M
    R = C.ROOT / 'data' / 'work' / 'demos' / 'boreas_rt'
    rows = []
    for f in sorted((R / 'runs').glob('*.jsonl')):
        for ln in f.read_text().splitlines():
            r = json.loads(ln)
            T = np.asarray(r['truth']).reshape(4, 4)
            rows.append(dict(set='rt', method='ours_uf', kind=r['kind'], seq=r['seq'], frame=int(r['i']),
                             mkey=r['map'], x=T[0, 3], y=T[1, 3], dmin=r['d_map'], s=r['count'], g=r['lead'],
                             S=r['S'], G=r['G'], has=r.get('est') is not None, te=r.get('te', np.nan),
                             re=r.get('re', np.nan), lm_score=json.dumps(None), n_lm=r.get('n_lm'),
                             stat='rt_final_20', data='boreas', map=r['map'], direction=r['direction'],
                             block=r['seq'] + ('_c' if r['kind'] == 'control' else '')))
    d = pd.DataFrame(rows)
    for key in d['mkey'].unique():
        z = np.load(R / 'stats' / f'{key}_final.npz')
        r = M.file_rule(z)
        ok = np.isfinite(r['best'])
        save_views('rt_final_20', 'boreas', key, r['best'][ok], r['lead'][ok])
    (C.BIG / 'rows').mkdir(parents=True, exist_ok=True)
    d.to_parquet(C.BIG / 'rows' / 'rt.parquet')
    print('rt', len(d), d.groupby(['mkey', 'kind']).size().to_dict())


class _Bench:
    """The two values of scale_lookup/bench.py needed here (bench.py itself imports the Spires folder at load)."""
    OUT = C.ROOT / 'data' / 'work' / 'demos' / 'scale_lookup'
    QSETS = {'k13': dict(data='kitti', qseq='13'), 'n0526': dict(data='nclt', qseq='2012-05-26'),
             't_kitti00': dict(data='kitti', qseq='00'), 't_dcc02': dict(data='mulran', qseq='DCC02'),
             't_nclt0204': dict(data='nclt', qseq='2012-02-04')}


def cmd_joint(a):
    """Joint maps without the own map (docs/scale_lookup.md 13, steps x and xj): every answer is out of the map.
    Statistics: rule A, the own-map file of the same engine (null/<qset>_q256.npz)."""
    import map_null as M
    B = _Bench
    rows = []
    for qs in ('k13', 'n0526', 't_kitti00', 't_dcc02', 't_nclt0204'):
        nf = B.OUT / 'null' / f'{qs}_q256.npz'
        r = M.file_rule(np.load(nf))
        ok = np.isfinite(r['best'])
        save_views('joint_q256_20', B.QSETS[qs]['data'], qs, r['best'][ok], r['lead'][ok])
        tb, tl = M.tail_model(r['best'][ok]), M.tail_model(r['lead'][ok])
        q = B.QSETS[qs]
        import data as Dm
        P = Dm.dataset(q['data']).poses(q['qseq'])
        for st in sorted(p.name for p in (B.OUT / 'runs' / qs).iterdir() if p.name.startswith('x')):
            f = B.OUT / 'runs' / qs / st / 'member=65536+ccap=256_fin.jsonl'
            if not f.exists():
                continue
            rr = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            s, g, has = M.sg(rr)
            with np.errstate(all='ignore'):
                S, G = -np.log10(M.tail_p(s, tb)), -np.log10(M.tail_p(g, tl))
            for k, q_ in enumerate(rr):
                fr = int(q_['frame'])
                rows.append(dict(set='joint', method='ours_uf', kind='distractor', seq=q['qseq'], frame=fr,
                                 mkey=qs, x=P[fr, 0, 3], y=P[fr, 1, 3], dmin=np.inf, s=s[k], g=g[k], S=S[k], G=G[k],
                                 has=bool(has[k]), te=np.nan, re=np.nan, lm_score=json.dumps(q_.get('lm_score')),
                                 n_lm=q_.get('n_lm'), stat='joint_q256_20', data=q['data'], map=st,
                                 block=f'{qs}_{st}', step=st, qset=qs, dev=not qs.startswith('t_')))
    d = pd.DataFrame(rows)
    (C.BIG / 'rows').mkdir(parents=True, exist_ok=True)
    d.to_parquet(C.BIG / 'rows' / 'joint.parquet')
    print('joint', len(d), d.groupby(['qset', 'step']).size().to_dict())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['car', 'rt', 'joint', 'all'])
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    for w in (('car', 'rt', 'joint') if a.what == 'all' else (a.what,)):
        globals()[f'cmd_{w}'](a)


if __name__ == '__main__':
    main()
