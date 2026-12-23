"""Per-query rows of every method on the six car test sets, from the stored runs (no method is run again).

One parquet per set and method under data/work/demos/paper_tables/rows/: columns own (query of the set, else control
query), seq, frame, te (m), re (deg, full 3-D angle between answer and truth rotation), acc (the method answers at its
frozen setting), sc (score of the sweep), pos (papers' positive), dmin (true distance to the nearest map entry, m,
from eval_overlap), ov (scan overlap with the map, eval_overlap variant a), and for ours S and G (count and lead
statistic of the map rule). The readers are those of the stored tables (overlap.method_rows, u_test_eval.frames,
map_null.rule_frame, sejong_eval.frame); evaluation only, reads the ground truth.

  rows.py [--sets kgl,klc,mlc,mxs,nclt,sejong] [--methods ...]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
os.environ.setdefault('KITTI_POSES', 'semantic')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
for p in ('scripts/lidar_benchmarks', 'scripts/kitti_baselines', 'scripts/baseline_scale'):
    sys.path.insert(0, str(ROOT / p))
import data as Dm  # noqa: E402

OUT = ROOT / 'data' / 'work' / 'demos' / 'paper_tables'
SETS = ('kgl', 'klc', 'mlc', 'mxs', 'nclt', 'sejong')
METHODS = ('ours_uf', 'ours_ufa', 'bevplace', 'egonn', 'imlpr', 'unilgl', 'unilgl_j10', 'sc', 'std', 'btc',
           'segmap_native', 'segmap_same', 'segmap_j10')
COLS = ['own', 'seq', 'frame', 'te', 're', 'acc', 'sc', 'pos', 'S', 'G', 'est', 'map']


def _est(d):
    if 'est' not in d:
        return [None] * len(d)
    return [None if e is None or (isinstance(e, float) and np.isnan(e)) else list(np.asarray(e, float).ravel())
            for e in d['est']]


def ours_sejong(m):
    """Ours on Sejong with S and G kept apart (the decision of overlap.generic_rows / sejong_eval.decide)."""
    import map_null as M
    import sejong_eval as SE
    import xs as X
    import xs_eval as XE
    D = Dm.dataset('mulran')
    mode, mv = SE.MODE[m]
    M.set_mode(mode)
    parts = []
    for name, key, own in (('Sejong02_own', 'ours_u_Sejong01', True), ('Sejong02_control', 'ours_u_DCC01', False),
                           ('DCC02_own_ctlSejong01', 'ours_u_Sejong01', False)):
        rs = SE.rows(m, name)
        d = XE.score_rows(D, pd.DataFrame(rs))
        b = M.bg('mulran', key)
        s = np.array([(-np.inf if not isinstance(sc, list) or p is None or (isinstance(p, float) and np.isnan(p))
                       else float(sc[int(p)])) for sc, p in zip(d['lm_score'], d['lm_pick'])])
        g = pd.to_numeric(d['lm_margin'], errors='coerce').fillna(-np.inf).to_numpy()
        if len(b['best']) >= mv:
            S = -np.log10(M.tail_p(s, M.tail_model(b['best'])))
            G = -np.log10(M.tail_p(g, M.tail_model(b['lead'])))
        else:
            S = G = np.zeros(len(d))
        has = d['est'].notna().to_numpy()
        d['S'], d['G'] = np.where(has, S, 0.0), np.where(has, G, 0.0)
        d['acc'] = has & (d['S'] >= 3) & (d['G'] >= 3)
        d['sc'] = np.where(has, np.minimum(d['S'], d['G']), -np.inf)
        d['own'] = own
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def load(name, m):
    import overlap as O
    import map_null as M
    import u_test_eval as UT
    UT.BASE = tuple(UT.BASE) + ('segmap_native', 'segmap_same')      # thresholds of the KITTI stage-1 file
    if name == 'sejong':
        import sejong_eval as SE
        if m in ('ours_uf', 'ours_ufa'):
            d = ours_sejong(m)
        else:                                        # sejong_eval.frame with every column kept
            import xs as X
            import xs_eval as XE
            spec = dict(data='mulran', kind='xs', seqs=['Sejong02'], maps={'Sejong02': 'Sejong01'})
            try:
                d = O.generic_rows(spec, m)
            except FileNotFoundError:
                return None
            c = XE.load(X.out_root('mulran'), m, 'DCC02', 'own', '_ctlSejong01')
            if c is not None:
                c = XE.score_rows(Dm.dataset('mulran'), c).assign(own=False, pos=False)
                thr = json.loads((Dm.OUT / 'mulran_xs' / 'thresholds.json').read_text())[m]['threshold']
                c['acc'] = c['acc'] & (c['sc'] > thr)
                d = pd.concat([d, c], ignore_index=True)
            del SE
    elif m == 'ours_uf':
        d = M.rule_frame(name, 'ours_uf', 'final')
    elif m == 'ours_ufa':
        d = M.rule_frame(name, 'ours_ufa', 'final_accrw', 100)
    else:
        M.set_mode('')
        fs = UT.frames(name, m)
        if not fs:
            return None
        d = pd.concat(fs, ignore_index=True)
    if not len(d) or not d['own'].any():
        return None
    d = d.copy()
    d['est'] = _est(d)
    if 'map' not in d:
        d['map'] = ''
    for c in ('S', 'G'):
        if c not in d:
            d[c] = np.nan
    if 'pos' not in d:
        d['pos'] = False
    d['seq'] = d['seq'].astype(str)
    d['map'] = d['map'].astype(str)
    d['pos'] = d['pos'].fillna(False).astype(bool)
    d['sc'] = pd.to_numeric(d['sc'], errors='coerce').fillna(-np.inf)
    d['acc'] = d['acc'].fillna(False).astype(bool)
    ov = pd.concat([pd.read_parquet(f) for f in sorted((O.OUT).glob(f'{name}_*.parquet'))], ignore_index=True)
    ov['seq'] = ov['seq'].astype(str)
    ov = ov[['seq', 'frame', 'dmin', 'ov_a']].drop_duplicates(['seq', 'frame']).rename(columns={'ov_a': 'ov'})
    d = d[COLS].copy()
    own = d[d['own']].merge(ov, on=['seq', 'frame'], how='left')
    ctl = d[~d['own']].assign(dmin=np.nan, ov=np.nan)
    return pd.concat([own, ctl], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', default=','.join(SETS))
    ap.add_argument('--methods', default=','.join(METHODS))
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    (OUT / 'rows').mkdir(parents=True, exist_ok=True)
    log = {}
    for name in a.sets.split(','):
        for m in a.methods.split(','):
            f = OUT / 'rows' / f'{name}_{m}.parquet'
            if f.exists() and not a.force:
                continue
            try:
                d = load(name, m)
            except Exception as e:                       # noqa: BLE001  (a method without rows on a set)
                log[f'{name}/{m}'] = f'{type(e).__name__}: {str(e)[:200]}'
                print(name, m, 'no rows:', log[f'{name}/{m}'], flush=True)
                continue
            if d is None:
                log[f'{name}/{m}'] = 'no rows'
                print(name, m, 'no rows', flush=True)
                continue
            d['est'] = d['est'].apply(lambda e: json.dumps(e) if e is not None else None)
            d.to_parquet(f)
            print(name, m, int(d['own'].sum()), 'own', int((~d['own']).sum()), 'control', flush=True)
    if log:
        p = OUT / 'rows_missing.json'
        old = json.loads(p.read_text()) if p.exists() else {}
        old.update(log)
        p.write_text(json.dumps(old, indent=1))


if __name__ == '__main__':
    main()
