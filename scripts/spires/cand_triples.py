"""ORACLE: are the true triples there? (docs/spires_candidates.md, part 2, item 4)

Per query (1 s submap, spec landmarks moved with the true pose): query triples by an approximation of the engine's
rule (each landmark with every 2 of its ``take`` nearest within 25 m, all sides >= 4 m and <= 40 m); a triple is
"found" if all three landmarks have a map landmark within 1 m, and "in one view" if the three map partners were seen
together in at least one map view (virtual submap). Only triples in one view can be in the map's triple table.

    env -u PYTHONPATH uv run python scripts/spires/cand_triples.py --spec objects+topview@r03 --variant v5sub
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cand_cover as C  # noqa: E402
import tls_bench as B  # noqa: E402
import tls_e2e as E  # noqa: E402


def query_triples(x: np.ndarray, take: int = 8, rmax: float = 25.0, smin: float = 4.0, smax: float = 40.0):
    if len(x) < 3:
        return np.zeros((0, 3), int)
    tree = cKDTree(x)
    k = min(take + 1, len(x))
    d, nn = tree.query(x, k)
    out = set()
    for i in range(len(x)):
        nb = [j for dj, j in zip(d[i, 1:], nn[i, 1:]) if dj <= rmax]
        for a, b in itertools.combinations(nb, 2):
            t = tuple(sorted((i, a, b)))
            p = x[list(t)]
            s = [np.linalg.norm(p[0] - p[1]), np.linalg.norm(p[0] - p[2]), np.linalg.norm(p[1] - p[2])]
            if min(s) >= smin and max(s) <= smax:
                out.add(t)
    return np.array(sorted(out), int).reshape(-1, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', default='objects+topview@r03')
    ap.add_argument('--variant', default='v5sub')
    ap.add_argument("--mtake", type=int, default=8)
    ap.add_argument("--qtake", type=int, default=8)
    a = ap.parse_args()
    Q = E.queries('tune')
    T = B.truth()
    rows = []
    for site, g in Q.groupby('site'):
        wd = C.build_map(a.spec, site, a.variant)
        z = np.load(wd / 'landmarks.npz')
        # the engine's map triples (after its tuple selection), if the map was loaded by a run with the triples
        table = set()
        for root in (C.B.OUT / 'demos' / 'boreas' / 'engine', C.B.OUT.parents[1] / 'demos' / 'boreas' / 'engine'):
            for f in root.glob(f'*-{wd.name}-*.npz'):
                if 'layout' in f.name:
                    continue
                zz = np.load(f)
                cfg = json.loads(str(zz['cfg']))
                if int(cfg.get('take', 8)) == a.mtake and cfg.get('extra', {}).get('tuple') == 'triple_gravity':
                    table = set(map(tuple, np.sort(zz['tuples'], axis=1).tolist()))
        xm, kf, own = z['xyz'], z['obs_kf'], z['obs_owner']
        ok = own >= 0
        views = {}
        for v, o in zip(kf[ok], own[ok]):
            views.setdefault(int(o), set()).add(int(v))
        tree = cKDTree(xm)
        for r in g.itertuples():
            Tg = T[r.uid]
            x = C.lm_raw(a.spec, 'sub', r.uid)[0] @ Tg[:3, :3].T + Tg[:3, 3]
            dd, nn = tree.query(x)
            hit = dd <= 1.0
            tri = query_triples(x, take=a.qtake)
            f = hit[tri].all(1) if len(tri) else np.zeros(0, bool)
            same = intab = 0
            for t in tri[f]:
                vs = [views.get(int(nn[i]), set()) for i in t]
                same += bool(vs[0] & vs[1] & vs[2])
                intab += tuple(sorted(int(nn[i]) for i in t)) in table
            zt = Tg[2, 3]
            pl = 'outdoor' if r.env == 'outdoor' else ('Keble indoor' if site != B.CC else
                                                       ('CC upper floor' if zt > 5.3 else 'CC ground floor'))
            rows.append(dict(place=pl, n=len(x), found=int(hit.sum()), tri=len(tri), tri_found=int(f.sum()),
                             tri_view=same, tri_table=intab))
    d = pd.DataFrame(rows)
    lines = [f'ORACLE, {a.spec}, map {a.variant}, tuning submaps: median per query (share of queries with >= 3 true '
             'triples in one view)', '',
             '| queries | number | landmarks | found again (1 m) | query triples | triples with 3 found | '
             'of them in one map view | queries with >= 3 such triples | of them in the engine map table |',
             '|---|---|---|---|---|---|---|---|---|']
    for pl, g in d.groupby('place'):
        lines.append(f'| {pl} | {len(g)} | {g.n.median():.0f} | {g.found.median():.0f} | {g.tri.median():.0f} | '
                     f'{g.tri_found.median():.0f} | {g.tri_view.median():.0f} | {100 * (g.tri_view >= 3).mean():.0f}% | '
                     f'{g.tri_table.median():.0f} (mean {g.tri_table.mean():.1f}) |')
    out = C.CAND / f'triples_{a.spec}_{a.variant}.md'
    out.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
