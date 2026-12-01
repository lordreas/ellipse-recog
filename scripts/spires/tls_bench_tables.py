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


if __name__ == '__main__':
    main()
