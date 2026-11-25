"""Boreas RT freeway split: results split by the direction of travel against the map drive (tables).

    env -u PYTHONPATH uv run python scripts/boreas/freeway_direction.py

Direction per scan (evaluation side only: truth poses): the heading (`yaw`) of the query in
`runs/lv-ho-fw/queries.csv` against the heading of the nearest map keyframe in the xy plane (map split `freeway`,
map drive boreas-2025-07-18-16-24, southbound). Difference under 90 deg = `same`, 90 deg or more = `opposite`. The set
name is not used for this label. A scan more than 50 m from the map drive takes the direction of its drive. Set FN (Glen Shields drives of 2020-2022, not on the freeway) = `other drives`,
in neither direction group.

Classes per scan (found = within 2 m and 5 deg of the truth, near = not found and within 15 m, wrong place = beyond
15 m, none = no answer):
- triples reference and triples with the object check: `cls_ref`, `cls_obj` of
  `demos/limits/tables/lv-ho-fw-perquery.csv`;
- quads: `runs/ref2-gpu-fw/results/v3_quat_nb_q8.jsonl`, recomputed from `est` and `gt`;
- two-scan rule on top of the object check: `class_after_t2` of `demos/limits/tables/ls-fw-obj-causal-D200-odo.csv`.
The totals are checked against the expected counts; the script stops if one differs.

Outputs in `demos/limits/tables/`:
- `fw-direction.csv`, `fw-direction.md`: direction x band of `near_map_m` (distance to the nearest map keyframe),
  total per direction, other drives, all scans;
- `fw-direction-route.csv`: per direction and 5 km of the map drive (arc length of the nearest map keyframe; 0 km =
  north end, where the southbound map drive starts): scans, found and not found with the object check, longest run of
  consecutive scans not found (m along the query drive);
- `fw-direction-perscan.csv`: per scan: set, direction, heading difference, distance, route position, the four classes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas import splits as splits_mod  # noqa: E402
from ellipse_recog.boreas.paths import work_root  # noqa: E402

W = work_root()
TABLES = W / 'demos' / 'limits' / 'tables'
FOUND_M, FOUND_DEG, WRONG_M = 2.0, 5.0, 15.0
BANDS = [0, 5, 15, 30, 50, np.inf]
BAND_NAMES = ['0-5', '5-15', '15-30', '30-50', 'beyond 50']
DIRS = ('same', 'opposite')
OTHER = 'other drives'
METHODS = {'ref': 'triples', 'obj': 'triples, object check', 'quad': 'quads', 'two': 'two-scan rule (object check)'}
CLASSES = ('found', 'near', 'wrong')
# expected: found over all sets per method, found per set with the object check
EXPECT_FOUND = {'ref': 8354, 'obj': 8500, 'two': 8687}
EXPECT_OBJ_SET = {'FA': 5520, 'FB': 559, 'FC': 2349, 'FE': 30, 'FN': 42}


def cls_of(te: float, re_: float) -> str:
    if not np.isfinite(te):
        return 'none'
    return 'found' if te <= FOUND_M and re_ <= FOUND_DEG else ('near' if te <= WRONG_M else 'wrong')


def quad_classes() -> dict:
    """{(sequence, lidar_stamp): class} of the quad reference (as `freeway_distance_plot.py` reads it)."""
    out = {}
    for line in open(W / 'runs' / 'ref2-gpu-fw' / 'results' / 'v3_quat_nb_q8.jsonl'):
        r = json.loads(line)
        te = re_ = np.nan
        if r.get('est') is not None:
            E, G = np.array(r['est'], float).reshape(4, 4), np.array(r['gt'], float).reshape(4, 4)
            te = float(np.linalg.norm(E[:3, 3] - G[:3, 3]))
            re_ = float(np.degrees(np.arccos(np.clip((np.trace(E[:3, :3].T @ G[:3, :3]) - 1) / 2, -1, 1))))
        key = (r['sequence'], int(r['lidar_stamp']))
        assert key not in out, f'quads: {key} twice'
        out[key] = cls_of(te, re_)
    return out


def direction(q: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    """Heading difference (deg) to the nearest map keyframe, its arc length (km) and the direction label."""
    _, i = cKDTree(m[['x', 'y']].to_numpy(float)).query(q[['x', 'y']].to_numpy(float))
    hd = np.degrees(np.abs((q['yaw'].to_numpy(float) - m['yaw'].to_numpy(float)[i] + np.pi) % (2 * np.pi) - np.pi))
    lab = np.where(q['set'].to_numpy() == 'FN', OTHER, np.where(hd < 90.0, 'same', 'opposite'))
    # A scan more than 50 m from the map drive (a ramp or a side road) is not on the mapped road: its heading against
    # the nearest map keyframe says nothing, so it takes the direction of its drive (the majority of the drive's scans
    # within 50 m). 22 scans of the northbound drive on a loop ramp are concerned.
    far = q['near_map_m'].to_numpy(float) > 50.0
    for seq in pd.unique(q['sequence'][lab != OTHER]):
        s = (q['sequence'].to_numpy() == seq) & (lab != OTHER)
        near = lab[s & ~far]
        if len(near):
            lab[s & far] = 'same' if (near == 'same').mean() > 0.5 else 'opposite'
    return pd.DataFrame({'heading_diff_deg': hd, 'route_km': m['s'].to_numpy(float)[i] / 1000.0, 'direction': lab},
                        index=q.index)


def load() -> pd.DataFrame:
    """One row per query scan of the run lv-ho-fw (16,647): set, position, direction, classes of the four methods."""
    q = pd.read_csv(W / 'runs' / 'lv-ho-fw' / 'queries.csv')
    t = pd.read_csv(TABLES / 'lv-ho-fw-perquery.csv')
    ls = pd.read_csv(TABLES / 'ls-fw-obj-causal-D200-odo.csv')
    for name, d in (('per-query table', t), ('two-scan table', ls)):
        assert (d['uid'].to_numpy() == q['uid'].to_numpy()).all(), f'{name}: other query order'
        assert (d['set'].to_numpy() == q['set'].to_numpy()).all(), f'{name}: other sets'
    assert np.allclose(t['near_map_m'], q['near_map_m'])
    m = splits_mod.load_map('freeway')
    assert set(m['sequence']) == {'boreas-2025-07-18-16-24'}
    d = q[['uid', 'set', 'sequence', 'lidar_stamp', 'x', 'y', 's', 'near_map_m']].join(direction(q, m))
    quad = quad_classes()
    d['ref'] = t['cls_ref'].to_numpy()
    d['obj'] = t['cls_obj'].to_numpy()
    d['quad'] = [quad[(s, int(st))] for s, st in zip(d['sequence'], d['lidar_stamp'])]
    d['two'] = ls['class_after_t2'].to_numpy()
    d['band'] = pd.cut(d['near_map_m'], BANDS, right=False, labels=BAND_NAMES)
    return d


def counts(g: pd.DataFrame) -> dict:
    out = {'scans': len(g)}
    for k in METHODS:
        for c in CLASSES:
            out[f'{k}_{c}'] = int((g[k] == c).sum())
    return out


def check(d: pd.DataFrame):
    bad = []
    for k, n in EXPECT_FOUND.items():
        got = int((d[k] == 'found').sum())
        if got != n:
            bad.append(f'{METHODS[k]}: {got} found, expected {n}')
    for k in METHODS:
        if k != 'quad' and (d[k] == 'wrong').any():
            bad.append(f'{METHODS[k]}: {int((d[k] == "wrong").sum())} wrong place, expected 0')
    got = d[d['obj'] == 'found'].groupby('set').size().to_dict()
    if got != EXPECT_OBJ_SET:
        bad.append(f'object check found by set {got}, expected {EXPECT_OBJ_SET}')
    if bad:
        raise SystemExit('stop: ' + '; '.join(bad))


def band_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dn in DIRS:
        g = d[d['direction'] == dn]
        for b in BAND_NAMES:
            rows.append({'direction': dn, 'band_m': b, **counts(g[g['band'] == b])})
        rows.append({'direction': dn, 'band_m': 'total', **counts(g)})
    rows.append({'direction': OTHER, 'band_m': 'total (set FN)', **counts(d[d['direction'] == OTHER])})
    rows.append({'direction': 'all', 'band_m': 'total', **counts(d)})
    return pd.DataFrame(rows)


def pct(n: int, k: int) -> str:
    return f'{n:,} ({100.0 * n / k:.1f}%)' if k else '0'


def markdown(tab: pd.DataFrame) -> str:
    head = ['direction', 'distance to map drive (m)', 'scans'] + [f'found: {v}' for v in METHODS.values()] + \
           ['near (tri / obj / quad / two)', 'wrong place (tri / obj / quad / two)']
    lines = ['# Boreas RT freeway split by direction of travel', '',
             'Direction = heading of the query against the heading of the nearest map keyframe (same: under 90 deg; '
             'opposite: 90 deg or more; a scan more than 50 m from the map drive takes the direction of its drive). Found = within 2 m and 5 deg; near = not found, within 15 m; wrong place = '
             'beyond 15 m. Found share in brackets. Source: `scripts/boreas/freeway_direction.py`.', '',
             '| ' + ' | '.join(head) + ' |', '|' + '|'.join(['---'] * 2 + ['---:'] * (len(head) - 2)) + '|']
    for r in tab.itertuples(index=False):
        r = r._asdict()
        cells = [r['direction'], r['band_m'], f"{r['scans']:,}"] + [pct(r[f'{k}_found'], r['scans']) for k in METHODS]
        cells += [' / '.join(str(r[f'{k}_{c}']) for k in METHODS) for c in ('near', 'wrong')]
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines) + '\n'


def longest_run_m(d: pd.DataFrame, member: pd.Series) -> float:
    """Longest run of scans not found (object check) that follow each other in their query drive and all belong to
    ``member``; length in m along the query drive (first to last scan of the run)."""
    best = 0.0
    for _, h in d.sort_values('lidar_stamp').groupby('sequence'):
        miss = ((h['obj'] != 'found') & member[h.index]).to_numpy()
        s = h['s'].to_numpy(float)
        start = None
        for i, x in enumerate(np.r_[miss, False]):
            if x and start is None:
                start = i
            elif not x and start is not None:
                best = max(best, s[i - 1] - s[start])
                start = None
    return best


def route_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    edges = np.arange(0, np.ceil(d['route_km'].max() / 5) * 5 + 5, 5)
    b = pd.cut(d['route_km'], edges, right=False)
    for dn in DIRS:
        for iv in b.cat.categories:
            member = (d['direction'] == dn) & (b == iv)
            h = d[member]
            if not len(h):
                continue
            rows.append({'direction': dn, 'route_km': f'{int(iv.left)}-{int(iv.right)}', 'scans': len(h),
                         'found_obj': int((h['obj'] == 'found').sum()), 'not_found_obj': int((h['obj'] != 'found').sum()),
                         'median_near_map_m': round(float(h['near_map_m'].median()), 1),
                         'longest_miss_run_m': round(longest_run_m(d, member), 0)})
    return pd.DataFrame(rows)


def main():
    d = load()
    check(d)
    fw = d[d['set'] != 'FN']
    print('set x direction (heading against the nearest map keyframe):')
    print(pd.crosstab(fw['set'], fw['direction'], margins=True).to_string())
    want = {'FA': 'same', 'FB': 'opposite', 'FC': 'opposite', 'FE': 'opposite'}
    dis = fw[fw['direction'] != fw['set'].map(want)]
    print(f'{len(dis)} scans where the set name and the heading disagree:')
    print(dis[['set', 'sequence', 'lidar_stamp', 'x', 'y', 'near_map_m', 'heading_diff_deg', 'route_km', 'obj']]
          .round(2).to_string())
    o = d[d['direction'] == OTHER]
    print(f'other drives (set FN): {len(o)} scans, {int((o["obj"] == "found").sum())} found with the object check')
    tab = band_table(d)
    tab.to_csv(TABLES / 'fw-direction.csv', index=False)
    (TABLES / 'fw-direction.md').write_text(markdown(tab))
    print(markdown(tab))
    rt = route_table(d)
    rt.to_csv(TABLES / 'fw-direction-route.csv', index=False)
    print(rt.to_string(index=False))
    d.drop(columns=['band']).round({'heading_diff_deg': 3, 'route_km': 4}).to_csv(
        TABLES / 'fw-direction-perscan.csv', index=False)
    print('wrote', *(TABLES / f for f in ('fw-direction.csv', 'fw-direction.md', 'fw-direction-route.csv',
                                         'fw-direction-perscan.csv')))


if __name__ == '__main__':
    main()
