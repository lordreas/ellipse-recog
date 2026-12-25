"""Critique check 3 (docs/proof/critique_checks.md): near answers on the Boreas Road Trip. Stored rows only.

  crit_near.py      error components of the near answers (horizontal, height, angle) per route and direction,
                    found with the horizontal error only, truth height of the query drive against the map drive at
                    the nearest map keyframe; accumulated query (stored odometry with poses, A odometry without)

Inputs: data/work/demos/fp_audit/frames.pkl (stored rows with answer pose and truth pose), final_f/rows/
rt_ours_ufa3.parquet (A odometry: te, re only), map keyframe truth poses (landmarks.npz of each Road Trip map).
Evaluation side only (reads the truth). Output: data/work/demos/proof/critique/near.json and printed tables.
"""
from __future__ import annotations

import json
import os
import pickle
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FF = ROOT / 'data' / 'work' / 'demos' / 'final_f'
OUT = ROOT / 'data' / 'work' / 'demos' / 'proof' / 'critique'
MAPS = {'rt_short': ROOT / 'data/work/demos/boreas_rt/maps/rt_short_map',
        'rt_glen': ROOT / 'data/work/demos/boreas_rt/maps/rt_glen_map',
        'rt_l1204': ROOT / 'data/work/demos/boreas_rt/maps/rt_l1204_map',
        'rt_farm': ROOT / 'data/work/demos/boreas_rt/maps/rt_farm_map',
        'rt_l0718': ROOT / 'data/work/demos/boreas_rt/maps/rt_l0718_map',
        'rt_l0806': ROOT / 'data/work/demos/boreas_rt/maps/rt_l0806_map',
        'rt_freeway': Path('/media/leonard/T9/ellipse-recog/work/boreas_rt_full/maps/rt_freeway_map')}
SETS = list(MAPS)


def pose(v):
    return np.asarray(v, float).reshape(4, 4)


def kf_tree(st):
    kf = np.load(MAPS[st] / 'map' / 'landmarks.npz')['keyframes']
    return cKDTree(kf[:, :2, 3]), kf[:, 2, 3]


def components(f):
    E = np.stack([pose(v) for v in f['est']])
    T = np.stack([pose(v) for v in f['truth']])
    d = E[:, :3, 3] - T[:, :3, 3]
    R = np.einsum('nji,njk->nik', E[:, :3, :3], T[:, :3, :3])
    ang = np.degrees(np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    yaw = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(E[:, 1, 0], E[:, 0, 0]) - np.arctan2(T[:, 1, 0], T[:, 0, 0]))))))
    return pd.DataFrame(dict(h=np.hypot(d[:, 0], d[:, 1]), dz=d[:, 2], ang=ang, yaw=yaw, x=T[:, 0, 3], y=T[:, 1, 3],
                             z=T[:, 2, 3], ez=E[:, 2, 3]), index=f.index)


def q(v, p):
    v = np.asarray(v, float)
    return float(np.quantile(v, p)) if len(v) else float('nan')


def table(f, title, res):
    print(f'\n**{title}** (near answers; median / 90 % value)\n')
    print('| Route | Direction | near | horizontal error (m) | height error, answer - truth (m) | absolute height error (m) | angle error (deg) '
          '| yaw error (deg) | found with horizontal error only | truth height, query - map keyframe (m) | same, found answers (m) |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for st in SETS:
        tr, kz = kf_tree(st)
        for dr in ('same', 'opposite'):
            g = f[(f['set'] == st) & (f['direction'] == dr)]
            nr = g[g['lab'] == 'near']
            fd = g[g['lab'] == 'found']
            if not len(nr):
                continue
            c = components(nr)
            _, j = tr.query(np.c_[c['x'], c['y']])
            dzt = c['z'].to_numpy() - kz[j]
            cf = components(fd)
            _, jf = tr.query(np.c_[cf['x'], cf['y']])
            dzf = cf['z'].to_numpy() - kz[jf]
            hfound = int(((c['h'] <= 2) & (nr['re'] <= 5)).sum())
            rec = dict(row=title, set=st, direction=dr, near=len(nr), found=len(fd),
                       h=[q(c['h'], .5), q(c['h'], .9)], dz=[q(c['dz'], .5), q(c['dz'], .9)],
                       adz=[q(np.abs(c['dz']), .5), q(np.abs(c['dz']), .9)], ang=[q(c['ang'], .5), q(c['ang'], .9)],
                       yaw=[q(c['yaw'], .5), q(c['yaw'], .9)], found_h_only=hfound,
                       dz_truth_near=[q(dzt, .5), q(dzt, .1), q(dzt, .9)], dz_truth_found=[q(dzf, .5), q(dzf, .1), q(dzf, .9)],
                       corr_dz_answer_vs_truth=float(np.corrcoef(c['dz'], dzt)[0, 1]) if len(c) > 2 else float('nan'),
                       te3d_check=float(np.max(np.abs(np.sqrt(c['h'] ** 2 + c['dz'] ** 2) - nr['te']))))
            # per drive: truth height offset of the query drive against the map drive (found + near answers)
            allc = pd.concat([c.assign(seq=nr['seq'].to_numpy(), lab='near'), cf.assign(seq=fd['seq'].to_numpy(), lab='found')])
            _, ja = tr.query(np.c_[allc['x'], allc['y']])
            allc['dzt'] = allc['z'].to_numpy() - kz[ja]
            rec['per_drive'] = {s: dict(near=int((h['lab'] == 'near').sum()), found=int((h['lab'] == 'found').sum()),
                                        dz_truth_median=float(h['dzt'].median()),
                                        dz_answer_median_near=float(h.loc[h['lab'] == 'near', 'dz'].median()) if (h['lab'] == 'near').any() else None)
                                for s, h in allc.groupby('seq')}
            res.append(rec)
            print(f"| {st} | {dr} | {len(nr)} | {rec['h'][0]:.2f} / {rec['h'][1]:.2f} | {rec['dz'][0]:.2f} / {rec['dz'][1]:.2f} | "
                  f"{rec['adz'][0]:.2f} / {rec['adz'][1]:.2f} | {rec['ang'][0]:.2f} / {rec['ang'][1]:.2f} | "
                  f"{rec['yaw'][0]:.2f} / {rec['yaw'][1]:.2f} | {hfound} | {rec['dz_truth_near'][0]:.2f} "
                  f"[{rec['dz_truth_near'][1]:.2f}, {rec['dz_truth_near'][2]:.2f}] | {rec['dz_truth_found'][0]:.2f} "
                  f"[{rec['dz_truth_found'][1]:.2f}, {rec['dz_truth_found'][2]:.2f}] |")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with open(ROOT / 'data' / 'work' / 'demos' / 'fp_audit' / 'frames.pkl', 'rb') as fh:
        f = pickle.load(fh)
    f = f[f['set'].isin(SETS)]
    res = []
    s1 = f[(f['row'] == 'ours_uf') & f['acc']]
    table(s1, 'single scan (two-test rule)', res)
    sa = f[(f['row'] == 'ours_ufa') & f['acc']]
    table(sa, 'accumulated, stored odometry (two-test rule)', res)
    # per drive, single scan, loops of 2025 and loop 2024-12-04
    print('\n**Per drive: median truth height of the query drive minus the map keyframe (found and near answers), near count**\n')
    print('| Route | Direction | row | drive | found | near | median truth height, query - map (m) | median height error of the near answers (m) |')
    print('|---|---|---|---|---|---|---|---|')
    for r in res:
        if r['direction'] != 'same' or r['near'] < 20:
            continue
        for s, v in r['per_drive'].items():
            dza = f"{v['dz_answer_median_near']:.2f}" if v['dz_answer_median_near'] is not None else '-'
            print(f"| {r['set']} | same | {r['row'].split(' (')[0]} | {s} | {v['found']} | {v['near']} | {v['dz_truth_median']:.2f} | {dza} |")
    # A odometry: only te (3D) and re; truth position from the stored row of the same drive and stamp
    a = pd.read_parquet(FF / 'rows' / 'rt_ours_ufa3.parquet')
    a['stamp'] = a['stamp'].astype(np.int64)
    vw = pd.DataFrame([json.loads(x) for fn in sorted((FF / 'rt_acc').glob('*.jsonl')) for x in fn.read_text().splitlines()
                       if x.strip()])[['map', 'seq', 'stamp', 'views']]          # keyframes in the window (dropped in the row)
    a = a.merge(vw.astype({'stamp': np.int64}), on=['map', 'seq', 'stamp'], how='left')
    a = a[a['accept2']].copy()
    fa = f[f['row'] == 'ours_ufa'][['set', 'seq', 'stamp', 'truth']].copy()      # lab_stored is in the A row
    fa['stamp'] = fa['stamp'].astype(np.int64)
    a = a.merge(fa, on=['set', 'seq', 'stamp'], how='left')
    print('\n**Accumulated, A odometry (two-test rule; rows hold te = 3D position error and re only)**\n')
    print('| Route | Direction | near (A) | te median / 90 % (m) | re median / 90 % (deg) | truth height, query - map keyframe, median (m) '
          '| near (A) that are near with the stored odometry | near (A) found with the stored odometry | near share by window views: 1-3 / 4-5 / 6-7 |')
    print('|---|---|---|---|---|---|---|---|---|')
    ares = []
    for st in SETS:
        tr, kz = kf_tree(st)
        for dr in ('same', 'opposite'):
            g = a[(a['set'] == st) & (a['direction'] == dr)]
            nr = g[g['label2'] == 'near']
            if not len(nr):
                continue
            T = np.stack([pose(v) for v in nr['truth']])
            _, j = tr.query(T[:, :2, 3])
            dzt = T[:, 2, 3] - kz[j]
            vb = pd.cut(g['views'], [0, 3, 5, 99], labels=['1-3', '4-5', '6-7'])
            share = g.assign(near=(g['label2'] == 'near'), vb=vb).groupby('vb', observed=False)['near'].agg(['sum', 'count'])
            sh = ' / '.join(f"{int(r['sum'])} of {int(r['count'])}" for _, r in share.iterrows())
            rec = dict(set=st, direction=dr, near=len(nr), te=[q(nr['te'], .5), q(nr['te'], .9)], re=[q(nr['re'], .5), q(nr['re'], .9)],
                       dz_truth=q(dzt, .5), near_stored=int((nr['lab_stored'] == 'near').sum()),
                       found_stored=int((nr['lab_stored'] == 'found').sum()), views_share=sh,
                       te_minus_abs_dzt=[q(nr['te'].to_numpy() - np.abs(dzt), .5), q(nr['te'].to_numpy() - np.abs(dzt), .9)])
            ares.append(rec)
            print(f"| {st} | {dr} | {len(nr)} | {rec['te'][0]:.2f} / {rec['te'][1]:.2f} | {rec['re'][0]:.2f} / {rec['re'][1]:.2f} | "
                  f"{rec['dz_truth']:.2f} | {rec['near_stored']} | {rec['found_stored']} | {sh} |")
    tot = sum(r['near'] for r in ares if r['direction'] == 'same')
    print('\nA odometry, near answers in the same direction, all routes:', tot,
          '| te - abs(truth height difference) median / 90 %:', [(r['set'], [round(v, 2) for v in r['te_minus_abs_dzt']]) for r in ares])
    # stored-odometry windows of the audit (fp_audit 10.1: view offset against the truth, path ratio): near answers
    w = pd.read_pickle(ROOT / 'data' / 'work' / 'demos' / 'fp_audit' / 'odo_windows.pkl')
    w['stamp'] = w['stamp'].astype(np.int64)
    sa2 = sa[['set', 'seq', 'stamp', 'lab', 'acc']].copy()
    sa2['stamp'] = sa2['stamp'].astype(np.int64)
    m = sa2.merge(w.drop(columns=['lab']), on=['set', 'seq', 'stamp'], how='left')
    print('\n**Accumulated, stored odometry: window of the near and found answers (view offset = largest distance of an earlier'
          ' scan of the window between odometry and truth, relative to the query scan; bad window: offset above 2 m)**\n')
    print('| Route | Direction | label | answers | bad windows | median view offset (m) | median path ratio odometry / truth | median window length by truth (m) |')
    print('|---|---|---|---|---|---|---|---|')
    wres = []
    for st in ('rt_l0718', 'rt_l0806', 'rt_l1204', 'rt_freeway', 'rt_farm'):
        for lab in ('near', 'found'):
            h = m[(m['set'] == st) & (m['direction'] == 'same') & (m['lab'] == lab)]
            rec = dict(set=st, lab=lab, n=len(h), bad=int((h['max_off'] > 2).sum()), off=float(h['max_off'].median()),
                       ratio=float(h['ratio'].median()), path=float(h['true_path'].median()))
            wres.append(rec)
            print(f"| {st} | same | {lab} | {rec['n']} | {rec['bad']} | {rec['off']:.2f} | {rec['ratio']:.3f} | {rec['path']:.1f} |")
    # which truth is off: at each near answer (single scan, loops of 2025), the truth heights of the OTHER query drives
    # within 3 m (horizontal) against the map keyframe; if they agree with the map, the query drive of the near answer
    # is the one that differs there; if they differ as well, the map drive differs
    print('\n**Single scan, loops of 2025: truth height of the other query drives at the place of each near answer**\n')
    print('| Route | near answers | with other drives within 3 m | median absolute truth height difference, near drive - map (m) | median absolute difference, other drives - map (m) '
          '| near answers where all other drives agree with the map (< 0.5 m) | where all other drives differ (> 1 m) | places of the near answers (50 m groups) per drive |')
    print('|---|---|---|---|---|---|---|---|')
    cres = []
    for st in ('rt_l0718', 'rt_l0806'):
        tr, kz = kf_tree(st)
        g = s1[(s1['set'] == st) & (s1['direction'] == 'same')]
        T = np.stack([pose(v) for v in g['truth']])
        _, j = tr.query(T[:, :2, 3])
        dzt = T[:, 2, 3] - kz[j]
        seq = g['seq'].to_numpy()
        isn = (g['lab'] == 'near').to_numpy()
        allp = cKDTree(T[:, :2, 3])
        n_with, agree, differ, own_d, oth_d = 0, 0, 0, [], []
        for i in np.flatnonzero(isn):
            nb = [k for k in allp.query_ball_point(T[i, :2, 3], 3.0) if seq[k] != seq[i]]
            if not nb:
                continue
            n_with += 1
            o = np.abs(dzt[nb])
            own_d.append(abs(dzt[i]))
            oth_d.append(float(np.median(o)))
            agree += int((o < 0.5).all())
            differ += int((o > 1.0).all())
        import sys as _s
        _s.path.insert(0, str(Path(__file__).resolve().parent))
        import tail_proof as TP
        pl = {d: len(TP.places(T[isn & (seq == d), :2])) for d in sorted(set(seq[isn]))}
        rec = dict(set=st, near=int(isn.sum()), with_other=n_with, own=float(np.median(own_d)), other=float(np.median(oth_d)),
                   all_agree=agree, all_differ=differ, places=pl)
        cres.append(rec)
        print(f"| {st} | {rec['near']} | {n_with} | {rec['own']:.2f} | {rec['other']:.2f} | {agree} | {differ} | "
              + ', '.join(f'{d[-5:]}: {v}' for d, v in pl.items()) + ' |')
    (OUT / 'near.json').write_text(json.dumps(dict(stored=res, A=ares, windows=wres, consensus=cres), indent=1, default=float))


if __name__ == '__main__':
    main()
