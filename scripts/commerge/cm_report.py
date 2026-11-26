"""Summary tables of task C2 (Commerge front part on the Boreas freeway) from the per-query tables cm-*.csv.

Every number is a count over the per-query tables (data/work/demos/commerge/tables/cm-<pack>.csv), so the lead can
recount it. Freeway numbers are split by direction; the opposite direction also by the distance to the map drive.

    env -u PYTHONPATH uv run python scripts/commerge/cm_report.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import cm_lib as L  # noqa: E402

T = L.WORK / 'tables'
BANDS = [(0, 15), (15, 30), (30, 50), (50, np.inf)]
REF_RUN = L.DATA / 'work/runs/lv-ho-fw/results.parquet'
REF_METHOD = 'ours_gpu_tri_comb_lv2o3'


def counts(cls: pd.Series) -> str:
    c = cls.value_counts()
    return ' / '.join(str(int(c.get(k, 0))) for k in ('found', 'near', 'wrong', 'none'))


def recall(t: pd.DataFrame, r: str) -> str:
    n = int(t[f'gt_{r}'].sum())
    k = int((t[f'r1_{r}'] & t[f'gt_{r}']).sum())
    return f'{k} / {n} = {k / n:.3f}' if n else f'- (0 queries with a keyframe within {r} m)'


def band_of(d):
    for a, b in BANDS:
        if a <= d < b:
            return f'{a}-{b:g} m' if np.isfinite(b) else f'over {a} m'
    return 'n/a'


def rows_for(name: str, t: pd.DataFrame, ours: bool = True) -> list[str]:
    rp = f'{int(t.r1_place.sum())} / {len(t)} = {t.r1_place.mean():.3f}'
    line = (f'| {name} | {len(t)} | {recall(t, "5")} | {recall(t, "15")} | {rp} | {counts(t.cls_kiss)} | '
            f'{counts(t.cls_gicp)} | {counts(t.cls_conv)} |')
    if ours:
        line += f' {counts(t.ours.fillna("none"))} |'
    return [line]


def timing_table(tabs: dict) -> list[str]:
    out = ['| Pack | SOLiD descriptor, ms | retrieval (brute force over the map), ms | KISS-Matcher, ms | GICP, ms | '
           'sum, ms (median of the per-query sums) |', '|---|---|---|---|---|---|']
    for name, t in tabs.items():
        s = (t.t_desc + t.t_ret + t.t_kiss + t.t_gicp) * 1e3
        def f(c):
            x = t.loc[t.reg_ok == 1, c] if c == 't_gicp' else t[c]       # GICP runs only after a valid KISS-Matcher
            return f'{np.median(x) * 1e3:.1f} ({np.percentile(x, 95) * 1e3:.1f})'
        out.append(f'| {name} | {f("t_desc")} | {f("t_ret")} | {f("t_kiss")} | {f("t_gicp")} | '
                   f'{np.median(s):.0f} ({np.percentile(s, 95):.0f}) |')
    return out


def ours_timing() -> list[str]:
    d = pd.read_parquet(REF_RUN, columns=['method', 'set', 'backend_s', 't_frontend_s'])
    d = d[d.method == REF_METHOD]
    out = []
    for name, sets in [('same direction (FA)', ['FA']), ('opposite direction (FB, FC, FE)', ['FB', 'FC', 'FE'])]:
        x = d[d.set.isin(sets)]
        out.append(f'| ours, {name} | {np.median(x.t_frontend_s) * 1e3:.0f} ({np.percentile(x.t_frontend_s, 95) * 1e3:.0f}) '
                   f'| {np.median(x.backend_s) * 1e3:.1f} ({np.percentile(x.backend_s, 95) * 1e3:.1f}) |')
    return out


def storage() -> list[str]:
    z = np.load(L.WORK / 'maps' / 'freeway.npz', allow_pickle=True)
    n = len(z['rsolid'])
    km = float(np.linalg.norm(np.diff(z['T'][:, :3, 3], axis=0), axis=1).sum() / 1000)
    desc = n * L.SOLID_BYTES
    scans = int(z['n_reg'].sum()) * 12
    lm = np.load(L.DATA / 'work/maps/freeway/ours-681279b46ff1/landmarks.npz')
    obj = len(lm['xyz']) * 12
    obs = len(lm['obs_kf']) * 8
    kf = len(lm['keyframes']) * 48
    return [
        f'Map drive {km:.1f} km, {n} keyframes (one per 2 m).',
        '',
        '| Method | What the map holds | Size | per km |',
        '|---|---|---|---|',
        f'| Commerge front part | SOLiD descriptors, {L.SOLID_BYTES} B each | {desc / 1e6:.1f} MB | {desc / 1e6 / km:.2f} MB |',
        f'| Commerge front part | keyframe scans for the registration (beyond 3 m, voxel 0.5 m, 12 B per point; median '
        f'{np.median(z["n_reg"]):.0f} points per keyframe) | {scans / 1e9:.2f} GB | {scans / 1e6 / km:.0f} MB |',
        f'| ours | objects: {len(lm["xyz"])} positions (12 B) + {len(lm["obs_kf"])} keyframe observations (8 B) + '
        f'keyframe poses (48 B) | {(obj + obs + kf) / 1e6:.1f} MB | {(obj + obs + kf) / 1e6 / km:.2f} MB |',
        '| ours | the triple index built from them on the GPU (docs/scale_plan.md 10.2) | 357 MB | 6.2 MB |',
    ]


def oracle_table() -> list[str]:
    """ORACLE diagnosis (every 10th opposite-direction scan): retrieval rank of the true place and registration against
    the nearest map keyframe as if the retrieval were perfect."""
    rows = []
    for p in sorted((L.WORK / 'raw' / 'oracle-fw-opp').glob('*.jsonl')):
        rows += [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
    if not rows:
        return []
    o = pd.DataFrame(rows)
    ps = pd.read_csv(L.DATA / 'work/demos/limits/tables/fw-direction-perscan.csv', dtype={'uid': str})
    o = o.merge(ps[['uid', 'near_map_m']], on='uid', how='left')
    o['band'] = o.near_map_m.map(band_of)
    o['found'] = (o.te_kiss <= 2) & (o.re_kiss <= 5)
    thr = json.loads((L.WORK / 'thresholds.json').read_text())
    o['found_acc'] = o.found & (o.inliers >= thr['inliers'])
    o.to_csv(T / 'cm-oracle-fw-opp.csv', index=False, float_format='%.6g')
    out = ['| Opposite direction, distance to the map drive | scans | nearest map keyframe, median distance (m) | its rank '
           'in the SOLiD order of 22,003, median | nearest keyframe in the SOLiD top 1 / top 10 / top 100 | '
           'KISS-Matcher against the nearest keyframe: found (2 m, 5 deg) | of these, with at least the inlier threshold |',
           '|---|---|---|---|---|---|---|']
    for a, b in BANDS:
        name = f'{a}-{b:g} m' if np.isfinite(b) else f'over {a} m'
        x = o[o.band == name]
        if not len(x):
            continue
        r = x.rank_kf
        out.append(f'| {name} | {len(x)} | {x.kf_dist.median():.1f} | {r.median():.0f} | '
                   f'{int((r < 1).sum())} / {int((r < 10).sum())} / {int((r < 100).sum())} | '
                   f'{int(x.found.sum())} | {int(x.found_acc.sum())} |')
    return out


def main():
    tabs = {p: pd.read_csv(T / f'cm-{p}.csv', dtype={'uid': str}) for p in ('fw-same', 'fw-opp', 'fw-gse', 'gs-val')
            if (T / f'cm-{p}.csv').exists()}
    thr = json.loads((L.WORK / 'thresholds.json').read_text())
    md = [f'Thresholds (Glen Shields validation): SOLiD similarity >= {thr["sim"]:.4f}, KISS-Matcher inliers >= '
          f'{thr["inliers"]}.', '']
    head = ('| Queries | n | Recall@1, 5 m rule (top 1 within 5 m / queries with a keyframe within 5 m) | '
            'Recall@1, 15 m rule | top 1 at the right place (within 15 m of the map keyframe nearest to the truth) / '
            'all queries | Commerge front part, KISS-Matcher pose: found / near / wrong / no answer | '
            'with GICP | with GICP, only if GICP converged (post hoc) | '
            'ours (stored reference): found / near / wrong / no answer |')
    md += [head, '|---|---|---|---|---|---|---|---|---|']
    if 'fw-same' in tabs:
        md += rows_for('freeway, same direction (FA)', tabs['fw-same'])
    if 'fw-opp' in tabs:
        o = tabs['fw-opp']
        md += rows_for('freeway, opposite direction (all)', o)
        o = o.assign(band=o.near_map_m.map(band_of))
        for a, b in BANDS:
            name = f'{a}-{b:g} m' if np.isfinite(b) else f'over {a} m'
            md += rows_for(f'opposite, {name} from the map drive', o[o.band == name])
    if 'fw-gse' in tabs:
        g = tabs['fw-gse']
        md += ['', f'Guard (Glen Shields set E against the freeway map, every answer is false): Commerge front part '
               f'answers {int(g.acc.sum())} of {len(g)}; ours {int((g.ours != "none").sum())} of {len(g)}.']
    if 'gs-val' in tabs:
        v = tabs['gs-val']
        inm = v[v.set != 'E']
        md += ['', f'Glen Shields validation (threshold choice): in map {len(inm)}: {counts(inm.cls_kiss)} (KISS), '
               f'{counts(inm.cls_gicp)} (GICP); not in map (E) answered {int(v[v.set == "E"].acc.sum())} of '
               f'{int((v.set == "E").sum())}.']
    md += ['', 'Time per query, median (95th percentile), one process with 4 threads for KISS-Matcher and GICP, '
           'machine shared with other agents:', '']
    md += timing_table({k: v for k, v in tabs.items() if k != 'gs-val'})
    md += ['', '| Method | object extraction from the scan, ms | engine, ms |', '|---|---|---|'] + ours_timing()
    md += ['', 'Map storage (freeway):', ''] + storage()
    ot = oracle_table()
    if ot:
        md += ['', 'ORACLE diagnosis (uses the truth; every 10th scan of the opposite direction):', ''] + ot
    txt = '\n'.join(md)
    (T / 'cm-summary-c2.md').write_text(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
