"""Front-end study on Oxford Spires (docs/spires_frontend.md): repeatability of query landmarks against a TLS
landmark map at the count radius of the engine. ORACLE audit: reads the ground truth; no method reads it.

Per query landmark (scan frame, moved with the true pose): is there a map landmark of the same tag within r (3D:
``f3``; horizontal only: ``f2``)? Chance (``c3``, ``c2``): the same at false poses (turned about the site vertical
by a uniform angle and shifted horizontally by 3-20 m around the true position). Pooled over the landmarks of the
tuning queries, split by tag and indoor / outdoor. Use ``bench`` from other scripts; the command line reproduces
the reference of the final design (front-end C, stored caches and maps):

  fe_repeat.py [--spec objects+topview@r03] [--variant v5sub]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'src'))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'scripts' / 'study'))
import tls_bench as B  # noqa: E402

RADII = (0.3, 1.0)


def tuning_queries() -> pd.DataFrame:
    it = B.items()
    it = it[(it.role == 'query') & (it.split == 'tune')].drop_duplicates('uid')
    return it.merge(pd.read_csv(B.OUT / 'labels.csv')[['uid', 'env']], on='uid').reset_index(drop=True)


def bench(lm_fn, maps: dict, queries: pd.DataFrame | None = None, draws: int = 5, seed: int = 0) -> pd.DataFrame:
    """lm_fn(uid) -> (xyz (N, 3) in the scan frame, tag (N,)); maps[site] = (xyz (M, 3) site frame, tag (M,)).
    Returns one row per (tag, site, env) with the pooled shares and the median number of landmarks per query."""
    Q = tuning_queries() if queries is None else queries
    T = B.truth()
    rng = np.random.default_rng(seed)
    rows = []
    for site, g in Q.groupby('site'):
        mx, mt = maps[site]
        mx = np.asarray(mx, np.float64)
        trees = {int(t): (cKDTree(mx[mt == t]), cKDTree(mx[mt == t][:, :2])) for t in np.unique(mt)}
        for r in g.itertuples():
            x, tg = lm_fn(r.uid)
            x = np.asarray(x, np.float64).reshape(-1, 3)
            Tg = T[r.uid]
            xw = x @ Tg[:3, :3].T + Tg[:3, 3]
            for t in np.unique(tg):
                k = tg == t
                row = dict(tag=int(t), site=site, env=r.env, n=int(k.sum()))
                if int(t) not in trees:
                    rows.append(row)
                    continue
                t3, t2 = trees[int(t)]
                d3, d2 = t3.query(xw[k])[0], t2.query(xw[k, :2])[0]
                c3, c2 = [], []
                for _ in range(draws):
                    a = rng.uniform(0, 2 * np.pi)
                    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
                    sh, b = rng.uniform(3, 20), rng.uniform(0, 2 * np.pi)
                    xf = (xw[k] - Tg[:3, 3]) @ Rz.T + Tg[:3, 3] + [sh * np.cos(b), sh * np.sin(b), 0]
                    c3.append(t3.query(xf)[0]), c2.append(t2.query(xf[:, :2])[0])
                c3, c2 = np.concatenate(c3), np.concatenate(c2)
                for rad in RADII:
                    s = f'{rad:g}'
                    row.update({f'f3@{s}': (d3 < rad).sum(), f'f2@{s}': (d2 < rad).sum(),
                                f'c3@{s}': (c3 < rad).sum() / draws, f'c2@{s}': (c2 < rad).sum() / draws})
                rows.append(row)
    return pd.DataFrame(rows).fillna(0)


def table(d: pd.DataFrame, by=('tag', 'env')) -> pd.DataFrame:
    """Pooled shares per group: landmarks per query (median), found and chance at each radius, ratio at 0.3 m (3D)."""
    out = []
    for key, g in d.groupby(list(by)):
        n = g['n'].sum()
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        row.update(queries=len(g), per_query=float(g['n'].median()))
        for c in g.columns:
            if '@' in c:
                row[c] = round(float(g[c].sum() / max(n, 1)), 3)
        row['ratio3@0.3'] = round(row['f3@0.3'] / max(row['c3@0.3'], 1e-9), 1)
        out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--spec', default='objects+topview@r03')
    ap.add_argument('--variant', default='v5sub')
    a = ap.parse_args()
    import cand_cover as CC
    maps = {}
    for site in (B.CC, B.KC, B.OQ):
        z = np.load(CC.map_dir(a.spec, site, a.variant) / 'landmarks.npz')
        maps[site] = (z['xyz'], z['tag'])

    def lm_fn(uid):
        x, _, _, tg = CC.lm_raw(a.spec, 'sub', uid)
        return x, tg
    d = bench(lm_fn, maps)
    pd.set_option('display.width', 250)
    print(table(d).to_string(index=False))
    print(table(d, by=('tag', 'site', 'env')).to_string(index=False))


if __name__ == '__main__':
    main()
