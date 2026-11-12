"""Tune the engine values on the tune pair only (query V04, map V03; inter observations).

For each variant: run every query, keep every group (count, pose error to the offset-corrected truth). A group
is "true" if its pose is within 1 m and 5 deg of the truth. Then the acceptance line is calibrated as for
Boreas (``configs/boreas/vote.toml``): the line ``count >= a + b N`` must lie at least ``margin`` times above
the count of every false group of every query; among such lines the one that accepts most queries (best
group true and above the line) is kept.

Usage: env -u PYTHONPATH uv run python scripts/forest/tune_d3.py [--variants name ...]
"""
from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d3_treeloc import build_map, engine_config, make_engine, session_offset  # noqa: E402
from treeloc_data import FOREST, REPO, in_test_polygons, load_session  # noqa: E402
from vote_engine import VoteEngine  # noqa: E402

VARIANTS = {
    'boreas': {},
    'r05': dict(count_radius=0.5, pool_radii=[4.0, 0.5, 0.5], final_radius=0.3),
    'r04': dict(count_radius=0.4, pool_radii=[4.0, 0.4, 0.4], final_radius=0.25),
    'r03': dict(count_radius=0.3, pool_radii=[4.0, 0.3, 0.3], final_radius=0.2),
    'r04_h04': dict(count_radius=0.4, pool_radii=[4.0, 0.4, 0.4], final_radius=0.25, hash_radius=0.4, fit_radius=0.3),
    'r04_h06': dict(count_radius=0.4, pool_radii=[4.0, 0.4, 0.4], final_radius=0.25, hash_radius=0.6, fit_radius=0.4),
    # with configs/forest/d3_gravity.toml as base (4-DoF fit)
    'g_r03': {},
    'g_r04': dict(count_radius=0.4, pool_radii=[4.0, 0.4, 0.4], final_radius=0.25),
    'g_r05': dict(count_radius=0.5, pool_radii=[4.0, 0.5, 0.5], final_radius=0.3),
    'g_r03_rg': dict(extra=dict(fit='gravity', regroup=1.0)),
}


def groups_of(eng, x, P):
    if hasattr(eng, 'vf'):                     # stand-in
        out = eng.vf.run(x, eng.pool(x, None, eng.desc, eng.scfg, 'geometry'))
        if not out.get('groups'):
            return np.zeros(0), np.zeros(0, bool)
    else:                                      # shared engine: all groups of the result
        from ellipse_recog.core.types import LandmarkSet
        res = eng.localize(LandmarkSet(x=x))
        if not res.groups or not len(res.groups.get('count', [])):
            return np.zeros(0), np.zeros(0, bool)
        out = dict(R=np.asarray(res.groups['R']), t=np.asarray(res.groups['t']), count=np.asarray(res.groups['count']))
    yaw = np.arctan2(out['R'][:, 1, 0], out['R'][:, 0, 0])
    tyaw = np.arctan2(P[1, 0], P[0, 0])
    dyaw = np.degrees(np.abs((yaw - tyaw + np.pi) % (2 * np.pi) - np.pi))
    dt = np.linalg.norm(out['t'] - P[:3, 3], axis=1)
    return out['count'].astype(float), (dt <= 1.0) & (dyaw <= 5.0)


def calibrate(df: pd.DataFrame, margin: float = 1.5):
    """Line a + b N with a + b N >= margin * false count for all queries; maximise accepted true best groups."""
    best = (-1, None)
    for b in np.arange(0.0, 0.61, 0.01):
        need = margin * df.false_max - b * df.n
        a = max(float(need.max()), 0.0)
        acc = int(((df.true_best) & (df.best >= a + b * df.n)).sum())
        if acc > best[0]:
            best = (acc, (a, float(b)))
    return best


def main(args):
    base = tomllib.loads((REPO / 'configs/forest' / args.base).read_text())
    Sq, Sm = load_session('inter', 'V04'), load_session('inter', 'V03')
    off = session_offset(Sq, Sm)
    lm = build_map(Sm, np.arange(len(Sm.index)), base['map']['merge_radius'], base['map']['min_obs'])
    qsel = np.flatnonzero(in_test_polygons(Sq.xy))[::args.stride]
    report = {}
    for name in args.variants:
        c = dict(base['engine'])
        c.update(VARIANTS[name])
        ec = engine_config(c)
        ec.extra['keep_votes'] = False
        eng = make_engine(lm, ec, args.engine)
        rows = []
        for qi in qsel:
            P = Sq.pose_lev(qi).copy()
            P[:3, 3] += off
            cnt, true = groups_of(eng, Sq.trees[qi], P)
            if not len(cnt):
                rows.append(dict(query=int(Sq.index[qi]), n=len(Sq.trees[qi]), best=0, true_best=False, true_max=0,
                                 false_max=0))
                continue
            b = int(np.argmax(cnt))
            rows.append(dict(query=int(Sq.index[qi]), n=len(Sq.trees[qi]), best=cnt[b], true_best=bool(true[b]),
                             true_max=cnt[true].max() if true.any() else 0, false_max=cnt[~true].max() if (~true).any() else 0))
        df = pd.DataFrame(rows)
        df.to_csv(FOREST / 'results' / f'tune_{name}.csv', index=False)
        acc, line = calibrate(df)
        thr_old = c['accept_count'] + c['accept_slope'] * df.n
        report[name] = dict(queries=len(df), true_best=int(df.true_best.sum()), calibrated_line=line, accepted_at_line=acc,
                            accepted_old_line=int((df.true_best & (df.best >= thr_old)).sum()),
                            false_above_old_line=int((df.false_max >= thr_old).sum()),
                            false_max=float(df.false_max.max()), true_min=float(df.true_max[df.true_best].min()),
                            ratio_false_n=float((df.false_max / df.n).max()), tuples=eng.n_tuples)
        print(name, report[name], flush=True)
        del eng
    (FOREST / 'results' / f'tune_d3{args.suffix}.json').write_text(json.dumps(report, indent=1, default=float))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', nargs='*', default=list(VARIANTS))
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--base', default='d3.toml')
    ap.add_argument('--engine', default='standin', choices=['standin', 'core'])
    ap.add_argument('--suffix', default='')
    main(ap.parse_args())
