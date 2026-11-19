"""Tables of the Glen Shields part of docs/spires_e2e.md: identity of the frozen methods against stored runs, and
objects plus corners with the tag weight against the same method without corners.

Classes (user's decision of 2026-11-18): found = answered within 2 m and 5 deg; wrong place = answered beyond 15 m;
near = the other answers; E answered = answers on the not-in-map set E.

  env -u PYTHONPATH uv run python scripts/study/corners_report.py identity \
      scale-x-gs-val-ref:ours_gpu_quad_comb=scale-q-gs-val-comb:ours_gpu_quad_comb ...
  env -u PYTHONPATH uv run python scripts/study/corners_report.py table \
      scale-x-gs-val-ref:ours_gpu_tri_comb scale-x-gs-val-corners:tri_corners_w1 ...
  env -u PYTHONPATH uv run python scripts/study/corners_report.py counts --config configs/boreas/corners_gs.toml \
      --method tri_corners_w1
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
from ellipse_recog.boreas.paths import work_root  # noqa: E402

OUT = work_root() / 'demos' / 'spires_e2e'


def load(spec: str) -> pd.DataFrame:
    run, method = spec.split(':')
    d = pd.read_parquet(work_root() / 'runs' / run / 'results.parquet')
    d = d[d['method'] == method].copy()
    if d.empty:
        raise SystemExit(f'{spec}: no rows')
    ans = d['est'].notna()
    te, re = d['te'].astype(float), d['re'].astype(float)
    found = ans & (te <= 2.0) & (re <= 5.0)
    wrong = ans & (te > 15.0)
    d['cls'] = np.select([found, wrong, ans], ['found', 'wrong', 'near'], 'none')
    return d.set_index('uid')


def cmd_identity(a):
    lines = ['| New run: method | Stored run: method | Queries | Same status | Found new / stored | Largest pose '
             'difference of answers, m |', '|---|---|---|---|---|---|']
    for pair in a.pairs:
        new, old = pair.split('=')
        n, o = load(new), load(old)
        common = n.index.intersection(o.index)
        same = int((n.loc[common, 'cls'] == o.loc[common, 'cls']).sum())
        both = [u for u in common if n.at[u, 'est'] is not None and o.at[u, 'est'] is not None]
        dmax = max((float(np.abs(np.asarray(n.at[u, 'est']) - np.asarray(o.at[u, 'est'])).max()) for u in both),
                   default=0.0)
        lines.append(f"| {new} | {old} | {len(common)} | {same} | {int((n['cls'] == 'found').sum())} / "
                     f"{int((o['cls'] == 'found').sum())} | {dmax:.1e} |")
    txt = '\n'.join(lines) + '\n'
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'identity_gs.md').write_text(txt)
    print(txt)


def _stat(d: pd.DataFrame, key: str) -> pd.Series:
    """A key=value number of the debug text of every row (candidates, tuples, ...), from the run's debug files."""
    return d[key] if key in d else pd.Series(np.nan, index=d.index)


def debug_stats(run: str, method: str, uids) -> pd.DataFrame:
    rows = []
    for u in uids:
        p = work_root() / 'runs' / run / 'debug' / method / f'{u}.npz'
        st = {}
        if p.exists():
            z = np.load(p)
            for tok in str(z['text']).split() if 'text' in z.files else []:
                if '=' in tok:
                    k, v = tok.split('=', 1)
                    try:
                        st[k] = float(v)
                    except ValueError:
                        pass
        rows.append(dict(uid=u, **st))
    return pd.DataFrame(rows).set_index('uid')


def cmd_table(a):
    sets = ['A', 'B', 'B2', 'C', 'D']
    lines = ['| Run: method | ' + ' | '.join(sets) + ' | Found (of 414) | Near | Wrong place | E answered (of 109) | '
             'Candidates (median) | Query tuples (median) | Engine ms (median, p90) | Working MB (median / max) |',
             '|' + '---|' * (len(sets) + 9)]
    for spec in a.specs:
        d = load(spec)
        run, method = spec.split(':')
        st = debug_stats(run, method, d.index)
        inmap = d['set'] != 'E'
        cells = [str(int(((d['set'] == s) & (d['cls'] == 'found')).sum())) for s in sets]
        wm = d['t_gpu_peak_mb'] - d['t_gpu_resident_mb']
        lines.append(f"| {spec} | " + ' | '.join(cells) +
                     f" | {int((inmap & (d['cls'] == 'found')).sum())} | {int((inmap & (d['cls'] == 'near')).sum())} "
                     f"| {int((inmap & (d['cls'] == 'wrong')).sum())} | {int((~inmap & (d['cls'] != 'none')).sum())} | "
                     f"{st['candidates'].median():.0f} | {st['tuples'].median():.0f} | "
                     f"{1000 * d['t_backend_s'].median():.2f}, {1000 * d['t_backend_s'].quantile(0.9):.2f} | "
                     f"{wm.median():.1f} / {wm.max():.1f} |")
    if a.pairs:
        lines += ['', '| Without corners | With corners | Gained | Lost |', '|---|---|---|---|']
        for pair in a.pairs:
            x, y = pair.split('=')
            dx, dy = load(x), load(y)
            c = dx.index.intersection(dy.index)
            fx, fy = dx.loc[c, 'cls'] == 'found', dy.loc[c, 'cls'] == 'found'
            lines.append(f'| {x} | {y} | {int((fy & ~fx).sum())} | {int((fx & ~fy).sum())} |')
    txt = '\n'.join(lines) + '\n'
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / (a.out or 'table_gs.md')).write_text(txt)
    print(txt)


def cmd_counts(a):
    """Corners per query and query tuples with a corner (after the cap, w = 1, 2, 4; the CPU twin of the kernels'
    rule: tuple_pool's map rule for the quads, wide_pool with 8 neighbours for the triples, largest span first), and
    map tuples with a corner (engine caches of the run's maps)."""
    from ellipse_recog.core.tuples import weighted_cap
    from ellipse_recog.eval.runner import RunConfig, select_queries
    from ellipse_recog.landmarks.base import CachedExtractor, make_extractor
    from ellipse_recog.methods.ours import _map_rule_pool, wide_pool
    from ellipse_recog.tuplehash.descriptors import Descriptor, pairs
    from ellipse_recog.tuplehash.index import SpatialConfig
    cfg = RunConfig.load(Path(a.config))
    m = cfg.methods[a.method]
    ex = CachedExtractor(make_extractor('objects_corners', **m['landmark_params']))
    q = select_queries(cfg)
    scfg = SpatialConfig(noise=0.1, hash_radius=0.8, fit_radius=0.5, verification_radius=0.8,
                         neighborhood_radius=25.0, min_span=4.0, max_span=40.0)
    rows = []
    for r in q.itertuples():
        lm = ex.extractor.__class__  # noqa: F841 (the cache is read below; no extraction here)
        from ellipse_recog.landmarks.base import Landmarks
        lm = Landmarks.load(ex.path(r.uid))
        tag = lm.tag
        x = np.asarray(lm.xyz, np.float64)
        row = dict(uid=r.uid, set=r.set, n=len(x), corners=int((tag > 0).sum()))
        quads = _map_rule_pool(10 ** 9)(x, None, Descriptor('frame', 3, 4), scfg, 'geometry')
        tri = wide_pool(x, Descriptor('frame', 3, 3), scfg, 8)
        if len(tri):
            ij = pairs(3)
            span = np.linalg.norm(x[tri][:, ij[:, 0]] - x[tri][:, ij[:, 1]], axis=-1).max(1)
            tri = tri[np.argsort(-span, kind='stable')]
        for nm, pool in (('quads', quads), ('triples', tri)):
            has = (tag[pool] > 0).any(1) if len(pool) else np.zeros(0, bool)
            row[f'{nm}_all'] = len(pool)
            row[f'{nm}_all_tag'] = int(has.sum())
            for w in (1.0, 2.0, 4.0):
                k = weighted_cap(has, 1024, w)
                row[f'{nm}_tag_w{w:g}'] = int(has[k].sum())
        rows.append(row)
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / 'counts_gs.csv', index=False)
    inmap = d['set'] != 'E'
    print(f"queries {len(d)} (in map {int(inmap.sum())}); with >= 1 corner: {int((d.corners > 0).sum())} "
          f"(in map {int(((d.corners > 0) & inmap).sum())}); corners per query median {d.corners.median():.0f}, "
          f"mean {d.corners.mean():.2f}, max {d.corners.max()}")
    cols = [c for c in d.columns if c.startswith(('quads', 'triples'))]
    print(d[cols].describe(percentiles=[0.5, 0.9]).T[['mean', '50%', '90%', 'max']].round(1).to_string())
    for nm in ('quads', 'triples'):
        print(f"{nm}: queries above the cap of 1024: {int((d[f'{nm}_all'] > 1024).sum())}; queries with >= 1 kept "
              f"tuple with a corner (w = 1 / 2 / 4): " +
              ' / '.join(str(int((d[f'{nm}_tag_w{w}'] > 0).sum())) for w in ('1', '2', '4')) +
              '; kept tuples with a corner, total (w = 1 / 2 / 4): ' +
              ' / '.join(str(int(d[f'{nm}_tag_w{w}'].sum())) for w in ('1', '2', '4')))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['identity', 'table', 'counts'])
    ap.add_argument('specs', nargs='*')
    ap.add_argument('--pairs', nargs='*', default=[])
    ap.add_argument('--config')
    ap.add_argument('--method')
    ap.add_argument('--out')
    a = ap.parse_args()
    if a.cmd == 'identity':
        a.pairs = a.specs
    {'identity': cmd_identity, 'table': cmd_table, 'counts': cmd_counts}[a.cmd](a)


if __name__ == '__main__':
    main()
