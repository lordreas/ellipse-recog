"""Freeway, northbound drive (opposite heading): recall per band of the distance to the nearest map keyframe.

The two directions of the freeway are separated by a wide median, so the Glen Shields label ``opposite`` (a map
keyframe within 15 m) covers only 10% of the northbound drive (set FB). Set FC holds the frames between 15 and
50 m, set FE the frames beyond 50 m. This script joins the three sets on ``near_map_m`` of the split and writes
one row per method and band. Definitions as in ``freeway_report.py``: found = answered and within 2 m and 5 deg
before ICP; near = answered, not found, within 15 m; wrong place = answered, more than 15 m off; precise = within
(0.25 m, 2 deg), before and after ICP; lost by ICP = found before ICP and not within 2 m and 5 deg after it;
near / wrong place after ICP: the same limits applied to the pose after ICP. ICP fitness (share of scan points
within 0.5 m of the dense map after ICP), median, of the answers kept and lost by the ICP.
Engine time: ``backend_s`` (as in ``freeway_report.py``) and the same without ``t_votes_out_s``, the copy of all
votes to the host for the debug files (a host step whose speed depends on the machine state).

Route position (``route_km``): arc length of the nearest map keyframe (km along the southbound map drive, from
its start in the north), from the true query position. The same coordinate for FA and the northbound sets.
The distance to the map and the route position are confounded (the median width changes along the route).
Checks that try to separate them, on the northbound in-map sets FB + FC:
- cross table: coarse band x 5 km of the route;
- per 1 km of the route: found share, median distance, and the found share of FA (second southbound drive,
  same day as the northbound drive) at the same km as a measure of how hard the place is; rank correlations
  and partial rank correlations (each with the third variable removed by linear regression on the ranks);
- same distance, other place: spread of the found share over the km with at least 10 queries in a 5 m band;
- same place, other distance: inside each km, adjacent coarse bands with at least 5 queries each, pooled and
  per km.
All of this reads the ground truth: evaluator only.

  env -u PYTHONPATH uv run python scripts/boreas/freeway_bands.py freeway-tri freeway-quad freeway-tri-fc freeway-quad-fc
Output (data/work/demos/freeway/, and printed):
- bands.csv (5 m bands), bands_coarse.csv (0-15, 15-30, 30-40, 40-50, > 50 m): northbound sets FB, FC, FE;
- bands_route.csv: per 5 km of the route, FA and FB + FC;
- bands_cross.csv: coarse band x 5 km of the route, FB + FC;
- bands_km.csv: per 1 km of the route, FB + FC with the FA found share;
- bands_place.csv: the correlations, the same-distance spread and the same-place comparisons;
- bands_wrong.csv: every answer that is not found (near and wrong place, all sets), one row each.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from ellipse_recog.boreas import splits as splits_mod  # noqa: E402
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.eval.runner import load_results  # noqa: E402

OUT = work_root() / 'demos' / 'freeway'
SETS = ('FB', 'FC', 'FE')
REF = 'FA'
IN_MAP = ('FB', 'FC')
EDGES = [0, 15, 20, 25, 30, 35, 40, 45, 50, np.inf]
COARSE = [0, 15, 30, 40, 50, np.inf]
SEG_KM = 5
CAP = 400_000
MIN_KM_N = 20        # per-km correlations: km with at least this many FB + FC queries
MIN_BAND_KM_N = 10   # same-distance spread: km with at least this many queries in the 5 m band
MIN_PAIR_N = 5       # same-place comparison: each of the two bands in the km


def debug_fields(run: str, method: str, uid: str) -> dict:
    p = work_root() / 'runs' / run / 'debug' / method / f'{uid}.npz'
    try:
        text = str(np.load(p)['text'])
    except Exception:
        return {}
    out = {}
    for k in ('candidates', 'count', 'count_other'):
        m = re.search(rf'\b{k}=(\d+)', text)
        if m:
            out[k] = int(m.group(1))
    return out


def load(runs) -> pd.DataFrame:
    q = splits_mod.load_queries('freeway')[['sequence', 'lidar_stamp', 'near_map_m', 'x', 'y']]
    kf = splits_mod.load_map('freeway')
    tree, kf_s = cKDTree(kf[['x', 'y']].to_numpy()), kf['s'].to_numpy()
    parts = []
    for r in runs:
        d = load_results(work_root() / 'runs' / r)
        parts.append(d[d['set'].isin(SETS + (REF,))].assign(run=r))
    d = pd.concat(parts, ignore_index=True).drop_duplicates(['method', 'sequence', 'lidar_stamp'])
    d = d.merge(q, on=['sequence', 'lidar_stamp'], how='left', validate='many_to_one')
    assert d['near_map_m'].notna().all()
    d['route_km'] = kf_s[tree.query(d[['x', 'y']].to_numpy())[1]] / 1000
    for c in ('te', 're', 'te_icp', 're_icp', 'backend_s', 't_votes_out_s'):
        d[c] = d[c].astype(float) if c in d else np.nan
    d['answered'] = d['est'].notna()
    d['found'] = d['answered'] & (d['te'] <= 2) & (d['re'] <= 5)
    d['near'] = d['answered'] & ~d['found'] & (d['te'] <= 15)
    d['wrong'] = d['answered'] & (d['te'] > 15)
    d['precise'] = d['answered'] & (d['te'] <= 0.25) & (d['re'] <= 2)
    d['precise_icp'] = d['answered'] & (d['te_icp'] <= 0.25) & (d['re_icp'] <= 2)
    d['found_icp'] = d['answered'] & (d['te_icp'] <= 2) & (d['re_icp'] <= 5)
    d['lost_icp'] = d['found'] & ~d['found_icp']
    d['near_icp'] = d['answered'] & ~d['found_icp'] & (d['te_icp'] <= 15)
    d['wrong_icp'] = d['answered'] & (d['te_icp'] > 15)
    dbg = pd.DataFrame([debug_fields(r, m, u) for r, m, u in zip(d['run'], d['method'], d['uid'])], index=d.index)
    d = d.join(dbg)
    d['band_m'] = pd.cut(d['near_map_m'], EDGES, right=True)
    d['band_coarse_m'] = pd.cut(d['near_map_m'], COARSE, right=True)
    d['segment_km'] = (d['route_km'] // SEG_KM * SEG_KM).astype(int)
    d['km'] = d['route_km'].astype(int)
    return d


def rows(d: pd.DataFrame, keys) -> pd.DataFrame:
    out = []
    for k, g in d.groupby(keys, observed=True):
        k = k if isinstance(k, tuple) else (k,)
        f, b = g[g['found']], g['backend_s'] * 1e3
        b2 = b - g['t_votes_out_s'].fillna(0) * 1e3
        lost = g[g['lost_icp']]
        r = {c: (v if isinstance(v, (int, np.integer)) else str(v)) for c, v in zip(keys, k)}
        r.update(
            sets='+'.join(sorted(g['set'].unique())), n=len(g),
            answered=int(g['answered'].sum()), found=int(g['found'].sum()), found_pct=100 * g['found'].mean(),
            near=int(g['near'].sum()), wrong_place=int(g['wrong'].sum()),
            precise=int(g['precise'].sum()), precise_icp=int(g['precise_icp'].sum()),
            found_icp=int(g['found_icp'].sum()), lost_icp=int(g['lost_icp'].sum()),
            lost_icp_te_med_m=lost['te_icp'].median(), near_icp=int(g['near_icp'].sum()),
            wrong_place_icp=int(g['wrong_icp'].sum()),
            fitness_med_kept=g.loc[g['found_icp'], 'fitness'].astype(float).median() if 'fitness' in g else np.nan,
            fitness_med_lost=lost['fitness'].astype(float).median() if 'fitness' in g else np.nan,
            te_med_m=f['te'].median(), te_icp_med_m=f['te_icp'].median(),
            near_map_med_m=g['near_map_m'].median(),
            backend_ms_med=b.median(), backend_ms_p95=b.quantile(0.95),
            no_vote_copy_ms_med=b2.median(), no_vote_copy_ms_p95=b2.quantile(0.95),
            cand_med=g['candidates'].median() if 'candidates' in g else np.nan,
            cand_capped_pct=100 * (g['candidates'] >= CAP).mean() if 'candidates' in g else np.nan,
            errors=int((g['status'] == 'error').sum()), late=int((g['status'] == 'late').sum()))
        out.append(r)
    return pd.DataFrame(out)


def _rank_partial(y, x, z) -> float:
    """Rank correlation of y and x after removing z (linear regression on the ranks)."""
    def res(v):
        A = np.c_[np.ones(len(z)), rankdata(z)]
        return rankdata(v) - A @ np.linalg.lstsq(A, rankdata(v), rcond=None)[0]
    return float(np.corrcoef(res(y), res(x))[0, 1])


def place_check(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    km_rows, out = [], []
    for meth, g in d[d['set'].isin(IN_MAP)].groupby('method'):
        fa = d[(d['method'] == meth) & (d['set'] == REF)].groupby('km')['found'].mean().rename('fa_found_pct') * 100
        k = g.groupby('km').agg(n=('found', 'size'), found_pct=('found', 'mean'), near_map_med_m=('near_map_m', 'median'))
        k['found_pct'] *= 100
        k = k.join(fa, how='left').reset_index().assign(method=meth)
        km_rows.append(k)
        j = k[(k['n'] >= MIN_KM_N) & k['fa_found_pct'].notna()]
        f, dist, a = j['found_pct'].to_numpy(), j['near_map_med_m'].to_numpy(), j['fa_found_pct'].to_numpy()
        base = dict(method=meth, n_km=len(j))
        out += [dict(base, check='rank corr. found vs distance', value=f'{np.corrcoef(rankdata(f), rankdata(dist))[0, 1]:.2f}'),
                dict(base, check='rank corr. found vs FA found', value=f'{np.corrcoef(rankdata(f), rankdata(a))[0, 1]:.2f}'),
                dict(base, check='partial: found vs distance, FA removed', value=f'{_rank_partial(f, dist, a):.2f}'),
                dict(base, check='partial: found vs FA found, distance removed', value=f'{_rank_partial(f, a, dist):.2f}')]
        # same distance, other place
        for band, h in g[g['set'] == 'FC'].groupby('band_m', observed=True):
            s = h.groupby('km')['found'].agg(['mean', 'size'])
            s = s[s['size'] >= MIN_BAND_KM_N]['mean'] * 100
            if len(s) >= 3:
                out.append(dict(method=meth, check=f'same distance {band}: found % over km, p10 / p50 / p90',
                                n_km=len(s), value=f'{np.percentile(s, 10):.0f} / {np.percentile(s, 50):.0f} / '
                                                   f'{np.percentile(s, 90):.0f}'))
        # same place, other distance
        bands = list(g['band_coarse_m'].cat.categories)
        for b0, b1 in zip(bands[:-1], bands[1:]):
            x0, x1, per_km = [], [], []
            for km, h in g.groupby('km'):
                h0, h1 = h[h['band_coarse_m'] == b0], h[h['band_coarse_m'] == b1]
                if len(h0) >= MIN_PAIR_N and len(h1) >= MIN_PAIR_N:
                    x0.append(h0), x1.append(h1)
                    per_km.append(f'km {km}: {100 * h0["found"].mean():.0f} vs {100 * h1["found"].mean():.0f}')
            if per_km:
                x0, x1 = pd.concat(x0), pd.concat(x1)
                out.append(dict(method=meth, check=f'same km: {b0} vs {b1}', n_km=len(per_km),
                                value=f'{x0["found"].sum()}/{len(x0)} ({100 * x0["found"].mean():.0f}%, '
                                      f'{x0["near_map_m"].mean():.1f} m) vs {x1["found"].sum()}/{len(x1)} '
                                      f'({100 * x1["found"].mean():.0f}%, {x1["near_map_m"].mean():.1f} m); '
                                      + ', '.join(per_km)))
    return pd.concat(km_rows, ignore_index=True), pd.DataFrame(out)


def wrong_list(d: pd.DataFrame) -> pd.DataFrame:
    w = d[d['answered'] & ~d['found']].copy()
    cols = ['method', 'set', 'kind', 'run', 'uid', 'sequence', 'lidar_stamp', 'near_map_m', 'route_km', 'te', 're',
            'te_icp', 're_icp', 'score', 'count', 'count_other', 'candidates', 'est_route_km', 'est_near_map_m',
            'along_route_m']
    if not len(w):
        return pd.DataFrame(columns=cols)
    kf = splits_mod.load_map('freeway')
    tree, kf_s = cKDTree(kf[['x', 'y']].to_numpy()), kf['s'].to_numpy()
    est_xy = np.stack([np.asarray(e, float).reshape(4, 4)[:2, 3] for e in w['est']])
    dist, i = tree.query(est_xy)
    w['est_route_km'], w['est_near_map_m'] = kf_s[i] / 1000, dist
    w['along_route_m'] = (w['est_route_km'] - w['route_km']) * 1000
    w['kind'] = np.where(w['wrong'], 'wrong place', 'near')
    return w[[c for c in cols if c in w]].sort_values(['method', 'set', 'te'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    d = load(a.runs)
    north, inmap = d[d['set'].isin(SETS)], d[d['set'].isin(IN_MAP)]
    fine = rows(north, ['method', 'band_m'])
    coarse = rows(north, ['method', 'band_coarse_m'])
    route = pd.concat([rows(d[d['set'] == REF], ['method', 'segment_km']).assign(group=REF),
                       rows(inmap, ['method', 'segment_km']).assign(group='+'.join(IN_MAP))], ignore_index=True)
    cross = rows(inmap, ['method', 'band_coarse_m', 'segment_km'])
    per_km, place = place_check(d)
    wrong = wrong_list(d)
    for name, t in (('bands', fine), ('bands_coarse', coarse), ('bands_route', route), ('bands_cross', cross),
                    ('bands_km', per_km), ('bands_place', place), ('bands_wrong', wrong)):
        t.to_csv(OUT / f'{name}.csv', index=False)
    short = ['method', 'n', 'found', 'found_pct', 'near', 'wrong_place', 'precise', 'precise_icp', 'found_icp',
             'lost_icp', 'lost_icp_te_med_m', 'near_icp', 'wrong_place_icp', 'fitness_med_kept', 'fitness_med_lost',
             'backend_ms_med', 'backend_ms_p95', 'no_vote_copy_ms_med',
             'no_vote_copy_ms_p95', 'cand_med', 'cand_capped_pct', 'errors', 'late']
    with pd.option_context('display.width', 250, 'display.max_columns', 40, 'display.max_rows', 500,
                           'display.max_colwidth', None, 'display.float_format', '{:.1f}'.format):
        for name, t, cols in (('5 m bands, northbound', fine, ['band_m', 'sets'] + short),
                              ('coarse bands, northbound', coarse, ['band_coarse_m', 'sets'] + short),
                              ('per 5 km of the route', route, ['group', 'segment_km', 'near_map_med_m'] + short)):
            print(f'== {name}')
            print(t[cols].to_string(index=False))
        for meth, t in cross.groupby('method'):
            print(f'== {meth}, FB + FC: found % (n) per coarse band x 5 km of the route')
            cell = t.assign(cell=[f'{p:.0f} ({n})' for p, n in zip(t['found_pct'], t['n'])])
            print(cell.pivot(index='band_coarse_m', columns='segment_km', values='cell').fillna('').to_string())
        print('== distance or place, FB + FC')
        print(place.to_string(index=False))
        print(f'== answers not found: {len(wrong)}')
        if len(wrong):
            print(wrong.to_string(index=False))


if __name__ == '__main__':
    main()
