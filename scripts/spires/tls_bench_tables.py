"""Tables of docs/spires_tls_bench.md, recounted from the stored per-query tables (WORK_ROOT/demos/spires_tls/eval/).

  env -u PYTHONPATH uv run python scripts/spires/tls_bench_tables.py --split tune --dets objects,corners16,...

Pooled over all landmarks of the queries; found / chance / ratio at 1 m unless a column says otherwise.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tls_bench as B  # noqa: E402


def load(split, det, cloud, m):
    f = B.OUT / 'eval' / f'{split}_{det}_{cloud}_{m}.csv'
    return pd.read_csv(f) if f.exists() else None


def cell(r, rad=1.0):
    if r is None or not len(r) or r['n'].sum() == 0:
        return '-'
    P = B.pooled(r, rad)
    return f"{100 * P['found']:.1f} / {100 * P['chance']:.1f} / {P['ratio']:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='tune')
    ap.add_argument('--dets', default='objects,corners16,topview,ss_tsdf,ss_occ,ell,ellplane')
    a = ap.parse_args()
    dets = a.dets.split(',')
    out = [f'### Main table, split {a.split} (found % / chance % / ratio at 1 m)', '',
           '| detector | cloud | landmarks per query, median | TLS map (tiles) | TLS map (virtual scans) | mobile map |',
           '|---|---|---|---|---|---|']
    for det in dets:
        for cloud in ('scan', 'sub'):
            t = load(a.split, det, cloud, 'tls')
            if t is None:
                continue
            v, m = load(a.split, det, cloud, 'vscan'), load(a.split, det, cloud, 'mobile')
            out.append(f"| {det} | {cloud} | {t['n'].median():.0f} | {cell(t)} | {cell(v)} | {cell(m)} |")
    out += ['', f'### Indoor and outdoor, split {a.split} (found % / chance % / ratio at 1 m; queries)', '',
            '| detector | cloud | env | queries | landmarks per query | TLS map (tiles) | TLS map (virtual scans) | '
            'queries with a mobile map | mobile map |', '|---|---|---|---|---|---|---|---|---|']
    for det in dets:
        for cloud in ('scan', 'sub'):
            t = load(a.split, det, cloud, 'tls')
            if t is None:
                continue
            v, m = load(a.split, det, cloud, 'vscan'), load(a.split, det, cloud, 'mobile')
            for env in ('indoor', 'outdoor'):
                te = t[t['env'] == env]
                ve = None if v is None else v[v['env'] == env]
                me = None if m is None else m[m['env'] == env]
                out.append(f"| {det} | {cloud} | {env} | {len(te)} | {te['n'].median():.0f} | {cell(te)} | {cell(ve)} | "
                           f"{0 if me is None else len(me)} | {cell(me)} |")
    out += ['', f'### Same queries: within 2 m of the mobile map path, split {a.split} (found % / chance % / ratio at '
            '1 m)', '', '| detector | cloud | queries | TLS map (tiles) | TLS map (virtual scans) | mobile map | '
            'TLS ratio / mobile ratio |', '|---|---|---|---|---|---|---|']
    for det in dets:
        for cloud in ('scan', 'sub'):
            t, v, m = (load(a.split, det, cloud, k) for k in ('tls', 'vscan', 'mobile'))
            if t is None or m is None:
                continue
            near = set(m.loc[m['view_m'] <= 2.0, 'uid'])
            sel = [x[x['uid'].isin(near)] if x is not None else None for x in (t, v, m)]
            rt, rm = B.pooled(sel[0])['ratio'], B.pooled(sel[2])['ratio']
            out.append(f"| {det} | {cloud} | {len(near)} | {cell(sel[0])} | {cell(sel[1])} | {cell(sel[2])} | "
                       f"{rt / rm:.2f} |")
    out += ['', f'### Radii and position error, TLS map (tiles), split {a.split}', '',
            '| detector | cloud | found 0.5 / 1 / 2 m (%) | chance 0.5 / 1 / 2 m (%) | error of matched (<= 1 m), '
            'median (m) |', '|---|---|---|---|---|']
    for det in dets:
        for cloud in ('scan', 'sub'):
            f = B.OUT / 'eval' / f'{a.split}_{det}_{cloud}_tls.csv'
            if not f.exists():
                continue
            t = pd.read_csv(f)
            e = np.load(f.with_suffix('.err.npy'))
            n = max(t['n'].sum(), 1)
            fs = ' / '.join(f"{100 * t[f'found_{r}'].sum() / n:.1f}" for r in B.RADII)
            cs = ' / '.join(f"{100 * (t[f'chance_{r}'] * t['n']).sum() / n:.1f}" for r in B.RADII)
            out.append(f"| {det} | {cloud} | {fs} | {cs} | {np.median(e) if len(e) else float('nan'):.2f} |")
    txt = '\n'.join(out)
    (B.OUT / f'tables_{a.split}.md').write_text(txt)
    print(txt)


def cell3(r):
    """found / chance / ratio at 0.5, 1 and 2 m."""
    if r is None or not len(r) or r['n'].sum() == 0:
        return '- | - | -'
    return ' | '.join(cell(r, rad) for rad in B.RADII)


def map_size(det, variant):
    """Landmarks per site of a TLS map (virtual-scan maps after the merge of the map builder)."""
    out = []
    for site in (B.CC, B.KC, B.OQ):
        m = B.tls_map(det, site, variant)
        out.append('-' if m is None else f'{len(m):,}')
    return ' / '.join(out)


def round2(split, dets, sweep):
    out = [f'### Round 2, item 3: one query set for every column (split {split}): the queries within 2 m of the '
           'mobile map path, by environment (found % / chance % / ratio at 1 m)', '',
           '| detector | cloud | env | queries | TLS map (tiles) | TLS map (virtual, 5 m) | TLS map (virtual, 3 m) | '
           'mobile map |', '|---|---|---|---|---|---|---|---|']
    for det in dets:
        for cloud in ('scan', 'sub'):
            t, v, w, m = (load(split, det, cloud, k) for k in ('tls', f'v5{cloud}', f'v3{cloud}', 'mobile'))
            if t is None or m is None:
                continue
            near = m.loc[m['view_m'] <= 2.0, ['uid', 'env']]
            for env in ('all', 'indoor', 'outdoor'):
                u = set(near['uid'] if env == 'all' else near.loc[near['env'] == env, 'uid'])
                sel = [None if x is None else x[x['uid'].isin(u)] for x in (t, v, w, m)]
                out.append(f"| {det} | {cloud} | {env} | {len(u)} | " + ' | '.join(cell(x) for x in sel) + ' |')
    out += ['', f'### Round 2, item 1: TLS map from virtual scans (split {split}; all queries; found % / chance % / '
            'ratio at 0.5 | 1 | 2 m)', '',
            '| detector | cloud | env | map | landmarks per query | 0.5 m | 1 m | 2 m |', '|---|---|---|---|---|---|---|---|']
    for det in dets:
        for cloud in ('scan', 'sub'):
            for env in ('all', 'indoor', 'outdoor'):
                for mk in ('tls', 'vscan', f'v5{cloud}', f'v3{cloud}'):
                    r = load(split, det, cloud, mk)
                    if r is None:
                        continue
                    r = r if env == 'all' else r[r['env'] == env]
                    out.append(f"| {det} | {cloud} | {env} | {mk} | {r['n'].median():.0f} | {cell3(r)} |")
    out += ['', '### Round 2, map size: landmarks per site (Christ Church / Keble College / Observatory Quarter)', '',
            '| detector | tiles | virtual scans, 6 m (round 1) | 5 m scan | 5 m submap | 3 m scan | 3 m submap |',
            '|---|---|---|---|---|---|---|']
    for det in dets:
        out.append(f'| {det} | ' + ' | '.join(map_size(det, v) for v in ('tiles', 'vscan', 'v5scan', 'v5sub',
                                                                          'v3scan', 'v3sub')) + ' |')
    out += ['', f'### Round 2, item 2: selective scale space (split {split}, submaps; found % / chance % / ratio at '
            '1 m)', '', '| variant | landmarks per query, median | TLS map (tiles) | TLS map (virtual submaps, 5 m) |',
            '|---|---|---|---|']
    for det in sweep:
        t, v = load(split, det, 'sub', 'tls'), load(split, det, 'sub', 'v5sub')
        if t is None:
            continue
        out.append(f"| {det} | {t['n'].median():.0f} | {cell(t)} | {cell(v)} |")
    txt = '\n'.join(out)
    (B.OUT / f'tables_round2_{split}.md').write_text(txt)
    print(txt)


def round2_doc(split, dets):
    """Compact round-2 tables of the report: all queries of the split."""
    out = [f'### Round 2 main (split {split}; all queries; found % / chance % / ratio at 1 m)', '',
           '| detector | cloud | landmarks per query | TLS tiles (round 1) | TLS virtual, 5 m | TLS virtual, 3 m |',
           '|---|---|---|---|---|---|']
    for det in dets:
        for cloud in ('scan', 'sub'):
            t = load(split, det, cloud, 'tls')
            if t is None:
                continue
            out.append(f"| {det} | {cloud} | {t['n'].median():.0f} | {cell(t)} | "
                       f"{cell(load(split, det, cloud, f'v5{cloud}'))} | {cell(load(split, det, cloud, f'v3{cloud}'))} |")
    out += ['', f'### Round 2 radii, TLS virtual 5 m (split {split}; found % / chance % / ratio)', '',
            '| detector | cloud | 0.5 m | 1 m | 2 m |', '|---|---|---|---|---|']
    for det in dets:
        for cloud in ('scan', 'sub'):
            v = load(split, det, cloud, f'v5{cloud}')
            if v is not None:
                out.append(f'| {det} | {cloud} | {cell3(v)} |')
    out += ['', f'### Round 2 indoor / outdoor (split {split}; found % / chance % / ratio at 1 m)', '',
            '| detector | cloud | env | queries | landmarks per query | TLS tiles | TLS virtual, 5 m |',
            '|---|---|---|---|---|---|---|']
    for det in dets:
        for cloud in ('scan', 'sub'):
            t, v = load(split, det, cloud, 'tls'), load(split, det, cloud, f'v5{cloud}')
            if t is None:
                continue
            for env in ('indoor', 'outdoor'):
                te = t[t['env'] == env]
                ve = None if v is None else v[v['env'] == env]
                out.append(f"| {det} | {cloud} | {env} | {len(te)} | {te['n'].median():.0f} | {cell(te)} | {cell(ve)} |")
    txt = '\n'.join(out)
    (B.OUT / f'tables_round2doc_{split}.md').write_text(txt)
    print(txt)


def edges_tables(split):
    """Round 4: the edge landmarks (found % / chance % / ratio; median position error of the matched within 1 m)."""
    out = [f'### Edges, split {split}: TLS virtual scans (5 m) at 0.5 | 1 | 2 m, and the mobile map at 1 m', '',
           '| detector | part | cloud | landmarks per query | TLS virtual 0.5 m | 1 m | 2 m | error (m) | mobile map 1 m | '
           'error (m) |', '|---|---|---|---|---|---|---|---|---|---|']
    env_rows = []
    for e in B.EDGE_DETS:
        for part in B.EDGE_PARTS:
            det = f'{e}:{part}'
            for cloud in ('scan', 'sub'):
                v, m = load(split, det, cloud, f'v5{cloud}'), load(split, det, cloud, 'mobile')
                if v is None:
                    continue
                ev = np.load(B.OUT / 'eval' / f'{split}_{det}_{cloud}_v5{cloud}.err.npy')
                em = np.load(B.OUT / 'eval' / f'{split}_{det}_{cloud}_mobile.err.npy') if m is not None else []
                out.append(f"| {e} | {part} | {cloud} | {v['n'].median():.0f} | {cell3(v)} | "
                           f"{np.median(ev) if len(ev) else float('nan'):.2f} | {cell(m)} | "
                           f"{np.median(em) if len(em) else float('nan'):.2f} |")
                for env in ('indoor', 'outdoor'):
                    ve = v[v['env'] == env]
                    me = None if m is None else m[m['env'] == env]
                    env_rows.append(f"| {e} | {part} | {cloud} | {env} | {len(ve)} | {ve['n'].median():.0f} | "
                                    f"{cell(ve)} | {0 if me is None else len(me)} | {cell(me)} |")
    out += ['', f'### Edges by environment, split {split} (found % / chance % / ratio at 1 m)', '',
            '| detector | part | cloud | env | queries | landmarks per query | TLS virtual 5 m | queries with a mobile map '
            '| mobile map |', '|---|---|---|---|---|---|---|---|---|'] + env_rows
    txt = '\n'.join(out)
    (B.OUT / f'tables_edges_{split}.md').write_text(txt)
    print(txt)
    # compact tables of the report: the chosen detector (curvature threshold 0.01)
    doc = [f'#### Edges (curvature threshold 0.01), split {split}: found % / chance % / ratio', '',
           '| part | cloud | landmarks per query | TLS virtual 5 m: 0.5 m | 1 m | 2 m | error (m) | TLS virtual 1 m, '
           'indoor | outdoor | mobile map 1 m | error (m) |', '|---|---|---|---|---|---|---|---|---|---|---|']
    names = dict(occv='occlusion, near-vertical', curv='curvature, near-vertical', vert='both near-vertical',
                 occo='occlusion, other', curo='curvature, other', all='all edges')
    for part in ('occv', 'curv', 'vert', 'occo', 'curo', 'all'):
        for cloud in ('scan', 'sub'):
            det = f'edges:{part}'
            v, m = load(split, det, cloud, f'v5{cloud}'), load(split, det, cloud, 'mobile')
            if v is None:
                continue
            ev = np.load(B.OUT / 'eval' / f'{split}_{det}_{cloud}_v5{cloud}.err.npy')
            em = np.load(B.OUT / 'eval' / f'{split}_{det}_{cloud}_mobile.err.npy') if m is not None else []
            doc.append(f"| {names[part]} | {cloud} | {v['n'].median():.0f} | {cell3(v)} | {np.median(ev):.2f} | "
                       f"{cell(v[v['env'] == 'indoor'])} | {cell(v[v['env'] == 'outdoor'])} | {cell(m)} | "
                       f"{np.median(em) if len(em) else float('nan'):.2f} |")
    if split == 'tune':
        doc += ['', '#### Curvature threshold (near-vertical curvature edges, tuning; found % / chance % / ratio at 1 m; '
                'landmarks per query)', '', '| threshold | cloud | landmarks per query | TLS virtual 5 m | mobile map |',
                '|---|---|---|---|---|']
        for e, thr in (('edges@c05', '0.005'), ('edges', '0.01'), ('edges@c20', '0.02')):
            for cloud in ('scan', 'sub'):
                v, m = load(split, f'{e}:curv', cloud, f'v5{cloud}'), load(split, f'{e}:curv', cloud, 'mobile')
                doc.append(f"| {thr} | {cloud} | {v['n'].median():.0f} | {cell(v)} | {cell(m)} |")
    txt = '\n'.join(doc)
    (B.OUT / f'tables_edges_doc_{split}.md').write_text(txt)


if __name__ == '__main__':
    if '--edges' in sys.argv:
        sys.argv.remove('--edges')
        ap = argparse.ArgumentParser()
        ap.add_argument('--split', default='tune')
        edges_tables(ap.parse_args().split)
        sys.exit(0)
    if '--round2' in sys.argv:
        sys.argv.remove('--round2')
        ap = argparse.ArgumentParser()
        ap.add_argument('--split', default='tune')
        ap.add_argument('--dets', default='objects,corners16,topview@r03,ss_tsdf@t05,ss_occ,ss_tsdf@D030,ell,ellplane')
        ap.add_argument('--sweep', default=','.join(B.SWEEP2))
        a = ap.parse_args()
        round2(a.split, a.dets.split(','), a.sweep.split(','))
        round2_doc(a.split, a.dets.split(','))
    else:
        main()
