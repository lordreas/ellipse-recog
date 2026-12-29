"""Forest rows of the final design with the third test F (docs/proof/f_forests_scale.md).

The stored forest rows (data/work/demos/baseline_scale/forest_final, scripts/baseline_scale/forest_mapnull.py with
--config ours_ufo_car) hold s, g, S, G but no object count o, and their map-only files hold no object count. So every
pair runs again, unchanged: the same maps (U's map builder, forest_mapnull/maps), the same config ours_ufo_car, the
same per-frame landmarks; the map-only step runs again (map_null.run_views now keeps the object count of every
hypothesis); every query runs again and keeps lm_obj. Decision: map_statistics.decide (two tests) and decide_f (three
tests), the functions of src. Checks: s, g of every query and best, lead of every view equal to the stored files.

  f_forest.py run --pair P      one pair (wp:q01_m02 ... df:m2_2024-07); writes OUT/<pair>.jsonl
  f_forest.py table             found / near / wrong / refused, two tests beside three tests; OUT/forest_f.json

Ground truth (pose of the query plus the session offset) is read only to label the rows.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'baseline_scale'))
import forest_mapnull as F  # noqa: E402
import forest_mapnull_table as T  # noqa: E402
import ellipse_recog.core.map_statistics as MS  # noqa: E402

STORED = F.OUT.parent / 'forest_final'
OUT = ROOT / 'data' / 'work' / 'demos' / 'f_forests_scale' / 'forest'


def cmd_run(pair):
    f = OUT / f'{pair.replace(":", "_")}.jsonl'
    if f.exists():
        print(f'{f} exists')
        return
    OUT.mkdir(parents=True, exist_ok=True)
    F.CONFIG['name'] = 'ours_ufo_car'
    qs, ms, rows, qids, inm, off = F.pair_sources(pair)
    m = F.method()
    wd = F.MAPS / ms.name / 'map'
    if not (wd / '.built').exists():
        raise SystemExit(f'{wd}: map not built (the stored map is used, not rebuilt)')
    t0 = time.perf_counter()
    m.load(wd)
    stat_f = OUT / 'mapstep' / f'{ms.name}.npz'
    if not stat_f.exists():
        top = m.m.lmrule['top']
        m.m.lmrule['top'] = 50
        nv, dt = F.MN.run_views(m.m, wd, stat_f, tag='ff3')
        m.m.lmrule['top'] = top
        print(f'{pair}: map {ms.name}, map-only step {nv} views in {dt:.0f} s', flush=True)
    out = []
    for k, qid, im in zip(rows, qids, inm):
        x = qs.sets[k]
        gt = qs.P[k].copy()
        gt[:3, 3] += off
        rec = dict(query=int(qid), in_map=bool(im), n=len(x))
        if len(x) >= 3:
            m.m._frame_uid = f'fmnq_{qs.name}_{k}'
            est = m.m._localize_vote(np.asarray(x, np.float64), F.landmarks(x), {})
            d = est.debug
            if 'lm_score' in d and est.T_map_lidar is not None:
                p = int(d['lm_pick'])
                T_ = np.asarray(est.T_map_lidar)
                rec.update(s=float(np.asarray(d['lm_score'])[p]), g=float(d['lm_margin']),
                           o=float(np.asarray(d['lm_obj'])[p]) if 'lm_obj' in d else None,
                           te=float(np.linalg.norm(T_[:3, 3] - gt[:3, 3])),
                           txy=float(np.linalg.norm(T_[:2, 3] - gt[:2, 3])),
                           re=float(np.degrees(np.arccos(np.clip((np.trace(T_[:3, :3].T @ gt[:3, :3]) - 1) / 2,
                                                                 -1, 1)))))
        out.append(rec)
    with open(f, 'w') as fh:
        for x in out:
            fh.write(json.dumps(x) + '\n')
    print(f'{pair}: {len(out)} queries in {time.perf_counter() - t0:.0f} s', flush=True)


def stats(path):
    z = np.load(path)
    return MS.view_statistics(z)


def decide_pair(pair):
    """Rows of one pair with both decisions, and the checks against the stored files."""
    rows = [json.loads(x) for x in (OUT / f'{pair.replace(":", "_")}.jsonl').read_text().splitlines()]
    old = [json.loads(x) for x in (STORED / f'{pair.replace(":", "_")}.jsonl').read_text().splitlines()]
    meta = json.loads((STORED / f'{pair.replace(":", "_")}.meta.json').read_text())
    new_v, old_v = stats(OUT / 'mapstep' / f'{meta["map"]}.npz'), stats(STORED / 'mapstep' / f'{meta["map"]}.npz')
    chk = dict(views_new=int(np.isfinite(new_v['best']).sum()), views_old=int(np.isfinite(old_v['best']).sum()))
    fb, fl = np.isfinite(new_v['best']), np.isfinite(old_v['best'])
    chk['view_best_lead_equal'] = bool(np.array_equal(fb, fl) and np.allclose(new_v['best'][fb], old_v['best'][fl])
                                       and np.allclose(new_v['lead'][fb], old_v['lead'][fl]))
    chk['views_obj_equal_best'] = bool(np.allclose(new_v['obj'][fb], new_v['best'][fb]))
    assert len(rows) == len(old) and all(a['query'] == b['query'] for a, b in zip(rows, old))
    s = np.array([r.get('s', -np.inf) for r in rows], float)
    g = np.array([r.get('g', -np.inf) for r in rows], float)
    o = np.array([np.nan if r.get('o') is None else r['o'] for r in rows], float)
    est = np.array(['s' in r for r in rows])
    so = np.array([r.get('s', -np.inf) for r in old], float)
    go = np.array([r.get('g', -np.inf) for r in old], float)
    chk['s_g_equal'] = bool(np.array_equal(s, so) and np.array_equal(g, go))
    chk['o_equal_s'] = int(np.sum(est & (o == s)))
    chk['answers'] = int(est.sum())
    V = chk['views_new']
    if V >= MS.MIN_VIEWS:
        tb, tl, to = MS.tail_model(new_v['best']), MS.tail_model(new_v['lead']), MS.object_tail(new_v)
        S, G, ok2 = MS.decide(s, g, tb, tl)
        oo = np.where(est, o, 0.0)
        _, _, O, Fv, _, ok3 = MS.decide_f(s, g, oo, tb, tl, to)
    else:
        S = G = O = Fv = np.zeros(len(rows))
        ok2 = ok3 = np.zeros(len(rows), bool)
    ok2, ok3 = est & ok2, est & ok3
    stored_ans = np.array([bool(r.get('answer', False)) for r in old])
    chk['two_test_equal_stored'] = bool(np.array_equal(ok2, stored_ans))
    passed = Fv[ok2]
    chk['F_min_of_two_test_answers'] = float(passed.min()) if len(passed) else None
    chk['S_min_of_two_test_answers'] = float(S[ok2].min()) if ok2.any() else None
    base = [dict(in_map=r['in_map'], te=r.get('te'), txy=r.get('txy'), re=r.get('re'),
                 score=min(a, b) if e else np.nan) for r, a, b, e in zip(rows, S, G, est)]
    d2 = T.frame([dict(b, answered=bool(a)) for b, a in zip(base, ok2)])
    d3 = T.frame([dict(b, answered=bool(a)) for b, a in zip(base, ok3)])
    return d2, d3, chk


def cmd_table():
    import pandas as pd
    res = {}
    groups = (('Wild-Places Venman, 11 test pairs', T.WP_TEST), ('DigiForests, 5 test sessions', T.DF_TEST),
              ('Venman development q04_m03', ['wp:q04_m03']), ('DigiForests development C1 2023-10', ['df:c1_2023-10']))
    for name, pairs in groups:
        ds2, ds3, checks = [], [], {}
        for p in pairs:
            d2, d3, c = decide_pair(p)
            ds2.append(d2), ds3.append(d3)
            checks[p] = c
        c2, c3 = T.forms(pd.concat(ds2, ignore_index=True)), T.forms(pd.concat(ds3, ignore_index=True))
        for c in (c2, c3):
            c['refused'] = c['n'] - c['found'] - c['near'] - c['wrong']
        res[name] = dict(two=c2, three=c3, checks=checks)
        print(name, 'two', {k: c2[k] for k in ('n', 'found', 'near', 'wrong', 'refused')},
              'three', {k: c3[k] for k in ('n', 'found', 'near', 'wrong', 'refused')}, flush=True)
        for p, c in checks.items():
            print('  ', p, json.dumps(c), flush=True)
    (OUT / 'forest_f.json').write_text(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'table'])
    ap.add_argument('--pair', default='')
    a = ap.parse_args()
    if a.cmd == 'run':
        for p in a.pair.split(','):
            cmd_run(p)
    else:
        cmd_table()


if __name__ == '__main__':
    main()
