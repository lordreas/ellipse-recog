"""Tables of the SegMatch baseline on the freeway, by direction and distance band, next to the reference.

Reads the rows of sg_run.py (``<SEG_ROOT>/runs/<run id>/rows.jsonl``), writes one per-scan table per form and
setting to ``data/work/demos/limits/tables/sg-<name>.csv`` and a summary in Markdown to
``<SEG_ROOT>/sg-<name>.md``. Direction and distance to the map drive come from
``tables/fw-direction-perscan.csv`` (scripts/boreas/freeway_direction.py); the reference class per scan from its
column ``obj`` (``ours_gpu_tri_comb`` with the object check, single scan) or, for the submap form, from the
reference's submap run ``runs/scale-s-k-fw`` (``ours_gpu_tri_comb``, 40 m before the query, 4 m apart, oracle
odometry, decision without a line; no object check). Found = within 2 m and 5 deg; near = other answers within
15 m; wrong place = beyond 15 m; none = no answer.

  env -u PYTHONPATH uv run python scripts/boreas/sg_table.py --name scan --runs sg-fw-scan-FA sg-fw-scan-NB \
      --guard sg-fw-scan-E --gc 4 6
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sg_lib import SEG_ROOT, TABLES, work_root  # noqa: E402

BANDS = [(0, 15), (15, 30), (30, 50), (50, np.inf)]
CLS = ['found', 'near', 'wrong', 'none']
REF_SUBMAP = work_root() / 'runs' / 'scale-s-k-fw' / 'results'


def load_rows(run_id: str) -> pd.DataFrame:
    p = SEG_ROOT / 'runs' / run_id / 'rows.jsonl'
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    return df.drop_duplicates('uid', keep='last')


def ref_submap() -> pd.Series:
    out = {}
    for f in sorted(REF_SUBMAP.glob('L40-s4-obj2-oracle@ours_gpu_tri_comb__scan__nfa.*.jsonl')):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            ok = r.get('status') == 'ok'
            te, re = r.get('te'), r.get('re')
            if not ok:
                c = 'none'
            elif te <= 2 and re <= 5:
                c = 'found'
            elif te <= 15:
                c = 'near'
            else:
                c = 'wrong'
            out[r['uid']] = c
    return pd.Series(out, name='ref')


def band_of(d: float) -> str:
    for a, b in BANDS:
        if a <= d < b:
            return f'{a}-{b:g}' if np.isfinite(b) else f'over {a}'
    return 'nan'


def counts(s: pd.Series) -> dict:
    n = len(s)
    return {c: int((s == c).sum()) for c in CLS} | {'n': n}


def fmt(c: dict, key: str) -> str:
    return f'{c[key]:,} ({100 * c[key] / c["n"]:.1f}%)' if c['n'] else '-'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--guard', nargs='*', default=[])
    ap.add_argument('--gc', type=int, nargs='+', default=[4], help='least cluster sizes to report')
    ap.add_argument('--ref', choices=['scan', 'submap'], default='scan')
    a = ap.parse_args()
    df = pd.concat([load_rows(r) for r in a.runs], ignore_index=True)
    dirt = pd.read_csv(TABLES / 'fw-direction-perscan.csv')
    df = df.drop(columns=[c for c in ('near_map_m', 's') if c in df]).merge(
        dirt[['uid', 'direction', 'near_map_m', 's', 'route_km', 'obj']], on='uid', how='left')
    df['band'] = [band_of(d) for d in df['near_map_m']]
    df['ref'] = df['obj'] if a.ref == 'scan' else df['uid'].map(ref_submap())
    stages = ['t_cloud_s', 't_segment_s', 't_describe_s', 't_knn_s', 't_rf_s', 't_gc_s']
    df['t_method_s'] = df[stages].sum(axis=1, min_count=1)        # one decision (one geometric consistency call)
    keep = ['uid', 'sequence', 'lidar_stamp', 'set', 'direction', 'near_map_m', 'band', 's', 'route_km', 'ref',
            'status', 'score', 'te', 're', 'scans', 'span_m', 'voxels', 'seg_clusters', 'segments', 'n_first',
            'n_cand', 'gc_size', 'ransac_failed', 'o_seg_true', 'o_knn_true', 'o_rf_true', 'o_cand_true',
            'o_cand_pass', 'o_members_true', 'load_s', 't_method_s', 't_cloud_s', 't_segment_s', 't_describe_s',
            't_knn_s', 't_rf_s', 't_gc_s', 'window_segments']
    gcols = [c for c in df.columns if c.startswith('gc') and (c.endswith('_cls') or c.endswith('_te') or
                                                              c.endswith('_re') or c.endswith('_size'))]
    out = df[[c for c in keep if c in df] + gcols]
    TABLES.mkdir(parents=True, exist_ok=True)
    out.sort_values(['set', 'sequence', 'lidar_stamp']).to_csv(TABLES / f'sg-{a.name}.csv', index=False)
    if a.guard:
        gd = pd.concat([load_rows(g) for g in a.guard], ignore_index=True)
        gd[[c for c in keep + gcols if c in gd]].to_csv(TABLES / f'sg-{a.name}-guard.csv', index=False)

    L = [f'# SegMatch on the freeway: {a.name}', '',
         f'Runs: {", ".join(a.runs)}; guard: {", ".join(a.guard) or "-"}. Per-scan table: '
         f'`data/work/demos/limits/tables/sg-{a.name}.csv`. Reference: '
         + ('`ours_gpu_tri_comb` with the object check, single scan (column `obj` of fw-direction-perscan.csv).'
            if a.ref == 'scan' else '`ours_gpu_tri_comb` submap, oracle odometry (runs/scale-s-k-fw, nfa).'), '']
    for g in a.gc:
        col = f'gc{g}_cls'
        if col not in df:
            continue
        L += [f'## Least cluster size {g}', '',
              '| direction | distance to map drive (m) | scans | found | near | wrong place | none | reference found | '
              'reference near / wrong |', '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for d in ('same', 'opposite'):
            sub = df[df['direction'] == d]
            groups = [('total', sub)] if d == 'same' else [(band_of(lo + 0.1), sub[sub['band'] == band_of(lo + 0.1)])
                                                          for lo, _ in BANDS] + [('total', sub)]
            for name, s in groups:
                c, r = counts(s[col]), counts(s['ref'].fillna('none'))
                L.append(f'| {d} | {name} | {c["n"]:,} | {fmt(c, "found")} | {fmt(c, "near")} | {fmt(c, "wrong")} | '
                         f'{fmt(c, "none")} | {fmt(r, "found")} | {r["near"]} / {r["wrong"]} |')
        L.append('')
        for gname in a.guard:
            gdf = load_rows(gname)
            if col in gdf:
                ans = int((gdf[col] != 'none').sum())
                L.append(f'Guard {gname}: {ans} of {len(gdf)} scans answered (every answer is a wrong place).')
        L.append('')
    tcols = [c for c in stages + ['t_method_s', 'load_s'] if c in df]
    L += ['## Time per query (processor, one thread per query; seconds)', '',
          't_cloud_s = input filter, placing the scans and voxel grid; t_method_s = sum of the steps for one least '
          'cluster size (the runs repeat the consistency grouping for every reported size; that repeat is not '
          'counted); load_s = reading and de-skewing the scans (data layer, not the method).', '',
          '| step | median | p95 | max |', '|---|---:|---:|---:|']
    for c in tcols:
        v = df[c].dropna().values
        L.append(f'| {c} | {np.median(v):.3f} | {np.percentile(v, 95):.3f} | {v.max():.3f} |')
    L += ['', '## Segments per query and ORACLE retrieval numbers (medians; sums in brackets)', '']
    for c in ('voxels', 'segments', 'o_seg_true', 'o_knn_true', 'o_rf_true', 'n_cand', 'gc_size'):
        if c in df:
            L.append(f'- {c}: median {np.median(df[c].dropna()):.0f}, sum {int(df[c].dropna().sum()):,}')
    if 'o_seg_true' in df:
        S, T, K, R = (int(df[c].sum()) for c in ('segments', 'o_seg_true', 'o_knn_true', 'o_rf_true'))
        L += ['', 'Funnel (ORACLE, sums over the queries, per direction):', '',
              '| direction | queries | query segments | with a map segment within 1 m at the truth | true map segment '
              'among the k nearest | true pair passes the forest | queries with at least 4 true pairs after the '
              'forest |', '|---|---:|---:|---:|---:|---:|---:|']
        for d in ('same', 'opposite', 'all'):
            s = df if d == 'all' else df[df['direction'] == d]
            if not len(s):
                continue
            S, T, K, R = (int(s[c].sum()) for c in ('segments', 'o_seg_true', 'o_knn_true', 'o_rf_true'))
            L.append(f'| {d} | {len(s):,} | {S:,} | {T:,} ({100 * T / max(S, 1):.1f}%) | {K:,} '
                     f'({100 * K / max(T, 1):.1f}%) | {R:,} ({100 * R / max(K, 1):.1f}%) | '
                     f'{int((s["o_rf_true"] >= 4).sum()):,} |')
    errs = int((df['status'] == 'error').sum())
    L += ['', f'Errors: {errs} of {len(df)} queries.']
    (SEG_ROOT / f'sg-{a.name}.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
