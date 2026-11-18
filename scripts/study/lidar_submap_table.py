"""Tables of the submap ablation from the runs of ``lidar_submap_run.py`` (docs/scale_submap.md).

Per run and decision rule: found (answered and within 2 m and 5 deg before ICP; % of all queries of the set and
count), wrong answers (near: within 15 m; wrong place: farther), not-in-map queries answered, found after the
common ICP; the oracle numbers (median share of query objects with a map object within 0.8 m; % of all query
triples with a true hit; true hits per query); query objects and triples (median), candidates (median), share
of queries at the query cap (1,024 triples) and at the candidate cap (400,000); map objects, triples, views,
GPU memory of the map and MB per km of map route.

  env -u PYTHONPATH uv run python scripts/study/lidar_submap_table.py --runs scale-s-val-scan-scan ... --out val
Output: printed markdown and ``data/work/demos/scale/submap/tables/<out>.csv``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas import splits as splits_mod  # noqa: E402
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.eval.runner import load_results  # noqa: E402

OUT = work_root() / 'demos' / 'scale' / 'submap' / 'tables'
BREAK_M = 20.0


def route_km(map_split: str) -> float:
    m = splits_mod.load_map(map_split)
    step = np.linalg.norm(np.diff(m[['x', 'y']].to_numpy(), axis=0), axis=1)
    return float(step[step <= BREAK_M].sum() / 1000)


def run_rows(rid: str) -> list[dict]:
    d = work_root() / 'runs' / rid
    man = json.loads((d / 'manifest.json').read_text())
    df = load_results(d)
    ofs = sorted(d.glob('oracle*.csv'))
    O = pd.concat([pd.read_csv(f) for f in ofs]) if ofs else None
    if O is not None:
        if 'variant' not in O:                    # runs with one query variant
            O['variant'] = None
        O = O.drop_duplicates(['uid', 'variant'])
    km = route_km(man['run']['map_split'])
    qs = splits_mod.load_queries(man['run']['map_split'])[['sequence', 'lidar_stamp', 'near_map_m']]
    df = df.merge(qs, on=['sequence', 'lidar_stamp'], how='left')
    fc = df['set'] == 'FC'
    if fc.any():                                  # far carriageway: one row per band of distance to the map drive
        band = pd.cut(df.loc[fc, 'near_map_m'], [15, 30, 40, 50], labels=['FC 15-30 m', 'FC 30-40 m', 'FC 40-50 m'])
        df['band'] = None
        df.loc[fc, 'band'] = band.astype(str)
    out = []
    for m, g in df.groupby('method'):
        g = g.drop_duplicates('uid').copy()
        ans = g['est'].notna()
        te, re = g['te'].astype(float), g['re'].astype(float)
        g['found'] = ans & (te <= 2) & (re <= 5)
        g['near'] = ans & ~g['found'] & (te <= 15)
        g['wrongp'] = ans & (te > 15)
        g['ans'] = ans
        if 'te_icp' in g:
            g['found_icp'] = ans & (g['te_icp'].astype(float) <= 2) & (g['re_icp'].astype(float) <= 5)
        groups = list(g.groupby('set')) + [('in-map', g[g['label'] != 'absent'])]
        if 'band' in g and g['band'].notna().any():
            groups += list(g[g['band'].notna()].groupby('band'))
        for s, h in groups:
            r = dict(run=rid, method=m, decision=m.rsplit('__', 1)[-1], query=m.split('__')[0], map=m.split('__')[1],
                     set=s, n=len(h), found=int(h['found'].sum()), found_pct=100 * h['found'].mean() if len(h) else np.nan,
                     near=int(h['near'].sum()), wrong_place=int(h['wrongp'].sum()), answered=int(h['ans'].sum()),
                     found_icp=int(h['found_icp'].sum()) if 'found_icp' in h else np.nan,
                     q_objects=float(h['n_obj'].median()), q_triples=float(h['tuples'].median()),
                     candidates=float(h['candidates'].median()), at_query_cap=100 * h['query_cap_hit'].mean(),
                     at_cand_cap=100 * h['cand_cap_hit'].mean(),
                     route_km=km)
            ms = man.get('map_stats', {}).get(m.rsplit('__', 1)[0])
            ms = ms or {k: man.get(k) for k in ('map_objects', 'map_triples', 'map_views', 'map_gpu_mb')}
            r.update(ms)
            if r['map_gpu_mb']:
                r['mb_per_km'] = r['map_gpu_mb'] / km
            if O is not None:
                v = m.rsplit('__', 1)[0]
                o = O[O['uid'].isin(h['uid']) & (O['variant'].isna() | (O['variant'] == v))]
                if len(o):
                    r.update(obj_08=100 * o['share_08'].median(), d_matched=o['d_med_matched'].median(),
                             tri_exists_pct=100 * o['tri_exists'].sum() / max(o['n_triples'].sum(), 1),
                             tri_hit_pct=100 * o['tri_hit_fit'].sum() / max(o['n_triples'].sum(), 1),
                             hits=o['n_hit_fit'].median())
            out.append(r)
    return out


def object_rows(rid: str) -> list[dict]:
    """Query object statistics of a run (one row per query variant): objects, extent, voxels per object (form
    objects: of the largest observation), scans and points per submap; for one scan the frozen cached objects."""
    d = work_root() / 'runs' / rid
    df = load_results(d)
    df = df[df['method'].str.endswith('__nfa') & (df['label'] != 'absent')]
    out = []
    for m, g in df.groupby('method'):
        g = g.drop_duplicates('uid')
        r = dict(run=rid, query=m.split('__')[0], n=len(g), objects=g['n_obj'].median())
        if 'sub_scans' in g and g['sub_scans'].notna().any():
            r.update(scans=g['sub_scans'].median(), span_m=g['sub_span_m'].median(),
                     points_m=g['sub_points'].median() / 1e6 if 'sub_points' in g else np.nan,
                     raw_objects=g['sub_raw_objects'].median(), size_med=g['sub_size_med'].median(),
                     vox_med=g['sub_vox_med'].median())
        else:
            import tomllib
            from ellipse_recog.landmarks.base import CachedExtractor, Landmarks, make_extractor
            with open(REPO / 'configs' / 'boreas' / 'scale_submap.toml', 'rb') as f:
                lp = tomllib.load(f)['method']['landmark_params']
            ex = CachedExtractor(make_extractor('objects', **lp))
            sz, vx = [], []
            for uid in g['uid']:
                lm = Landmarks.load(ex.path(uid))
                sz.append(np.median(lm.size))
                vx.append(np.median(np.exp(lm.saliency)))
            r.update(scans=1, size_med=float(np.median(sz)), vox_med=float(np.median(vx)))
        out.append(r)
    return out


def map_label(m: str) -> str:
    """'scan map' or 'window map <length> m, <k> keyframes' (form objects) / 'points window map <length> m'."""
    if m == 'scan':
        return 'scan map'
    p = m.split('-')
    if 'pts' in m:
        return f'points window map {p[0][1:]} m'
    return f'window map {p[0][1:]} m, {p[2][3:]} keyframes'


def cells_of(T: pd.DataFrame) -> list:
    """(query kind, map, label) of every cell in the table: maps in order scan first, then by name."""
    maps = sorted(set(T['map']), key=lambda m: (m != 'scan', m))
    out = []
    for m in maps:
        for qk in ('scan', 'sub', 'odo'):
            if ((T['qk'] == qk) & (T['map'] == m)).any():
                q = {'scan': 'scan', 'sub': 'submap', 'odo': 'submap (ICP odometry)'}[qk]
                out.append((qk, m, f'{q} to {map_label(m)}'))
    return out


def two_by_two(T: pd.DataFrame) -> str:
    """Markdown of the 2 x 2 cells: per set found % (count) with wrong answers (near + wrong place), then one row of
    the other numbers per cell. Query ``scan`` / other = submap; map ``scan`` / other = submap map."""
    T = T.copy()
    base = T['query'].str.split('@').str[0]
    T['qk'] = np.where((base == 'scan') | base.str.startswith('scan-'), 'scan',
                       np.where(base.str.contains('odometry'), 'odo', 'sub'))
    sets = [s for s in ('A', 'B', 'B2', 'C', 'D', 'FA', 'FB', 'FC', 'FC 15-30 m', 'FC 30-40 m', 'FC 40-50 m', 'in-map')
            if s in set(T['set'])]
    absent = [s for s in ('E', 'FN') if s in set(T['set'])]
    out = []
    for dec in ('nfa', 'line'):
        D = T[T['decision'] == dec]
        if D.empty:
            continue
        out.append(f'Decision {"without a line" if dec == "nfa" else "line (frozen)"}: found % (count), wrong answers '
                   'in brackets when not 0; not-in-map sets: answered (of them wrong)')
        out.append('')
        out.append('| Cell | ' + ' | '.join(sets + absent) + ' |')
        out.append('|---|' + '---|' * (len(sets) + len(absent)))
        for qk, mk, label in cells_of(T):
            C = D[(D['qk'] == qk) & (D['map'] == mk)]
            if C.empty:
                continue
            cells = []
            for st in sets:
                r = C[C['set'] == st]
                if r.empty:
                    cells.append('')
                    continue
                r = r.iloc[0]
                w = int(r['near'] + r['wrong_place'])
                cells.append(f"{r['found_pct']:.1f}% ({int(r['found'])})" + (f' [{w} wrong]' if w else ''))
            for st in absent:
                r = C[C['set'] == st]
                if r.empty:
                    cells.append('')
                    continue
                r = r.iloc[0]
                w = int(r['near'] + r['wrong_place'])
                cells.append(f"{int(r['answered'])} of {int(r['n'])}" + (f' ({w} wrong)' if w else ''))
            out.append(f'| {label} | ' + ' | '.join(cells) + ' |')
        out.append('')
    D = T[(T['decision'] == 'nfa') & (T['set'] == 'in-map')]
    out.append('In-map queries, decision without a line: found before / after the common ICP; oracle at the true pose; '
               'query and map sizes (medians per query)')
    out.append('')
    out.append('| Cell | found before / after ICP | objects within 0.8 m | triples with a true hit | true hits | '
               'query objects | query triples | at query cap | candidates | at candidate cap | map objects | '
               'map triples | map MB per km |')
    out.append('|---|' + '---|' * 12)
    for qk, mk, label in cells_of(T):
        C = D[(D['qk'] == qk) & (D['map'] == mk)]
        if C.empty:
            continue
        r = C.iloc[0]
        icp = '' if not np.isfinite(r.get('found_icp', np.nan)) else f" / {int(r['found_icp'])}"
        mb = f"{r['mb_per_km']:.0f}" if 'mb_per_km' in r and np.isfinite(r['mb_per_km']) else ''
        out.append(f"| {label} | {int(r['found'])}{icp} | {r.get('obj_08', np.nan):.0f}% | "
                   f"{r.get('tri_hit_pct', np.nan):.1f}% | {r.get('hits', np.nan):.0f} | {r['q_objects']:.0f} | "
                   f"{r['q_triples']:.0f} | {r['at_query_cap']:.0f}% | {r['candidates'] / 1000:.0f}k | "
                   f"{r['at_cand_cap']:.0f}% | {int(r['map_objects']):,} | {r['map_triples'] / 1e6:.2f} M | {mb} |")
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--decision', default='nfa', choices=['nfa', 'line', 'both'])
    ap.add_argument('--out', default=None)
    ap.add_argument('--objects', action='store_true', help='query object statistics instead')
    ap.add_argument('--two-by-two', action='store_true', help='markdown of the 2 x 2 cells (both decisions)')
    a = ap.parse_args()
    if a.objects:
        T = pd.DataFrame([r for rid in a.runs for r in object_rows(rid)])
        print(T.round(2).to_string(index=False))
        if a.out:
            OUT.mkdir(parents=True, exist_ok=True)
            T.to_csv(OUT / f'{a.out}.csv', index=False)
        return
    T = pd.DataFrame([r for rid in a.runs for r in run_rows(rid)])
    if a.two_by_two:
        if a.out:
            OUT.mkdir(parents=True, exist_ok=True)
            T.to_csv(OUT / f'{a.out}.csv', index=False)
        print(two_by_two(T))
        return
    if a.decision != 'both':
        T = T[T['decision'] == a.decision]
    if a.out:
        OUT.mkdir(parents=True, exist_ok=True)
        T.to_csv(OUT / f'{a.out}.csv', index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 40)
    pd.set_option('display.max_rows', 400)
    cols = ['query', 'map', 'decision', 'set', 'n', 'found', 'found_pct', 'near', 'wrong_place', 'answered', 'found_icp',
            'obj_08', 'tri_hit_pct', 'hits', 'q_objects', 'q_triples', 'candidates', 'at_query_cap', 'at_cand_cap',
            'map_objects', 'map_triples', 'map_views', 'mb_per_km']
    print(T[[c for c in cols if c in T]].round(2).to_string(index=False))


if __name__ == '__main__':
    main()
