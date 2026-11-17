"""Freeway recall per 5 km of the route: frozen triples against a map variant (scale plan S4: does a stop list hurt
where the scene has only regular structures?). Evaluation only (reads the ground truth).

Route position = arc length of the nearest map keyframe to the true query position (km from the north end of
the southbound map drive), as in ``scripts/boreas/freeway_bands.py``. Found = answered and within 2 m and 5 deg
before ICP. Rows: per 5 km, FA and FB + FC; columns per (run, method): found / n and %.

  env -u PYTHONPATH uv run python scripts/study/map_route.py --ref freeway-tri:ours_engine_tri \
      freeway-tri-fc:ours_engine_tri --var scale-m-fw:tri_final --tag fw_final
Output: data/work/demos/scale/map/<tag>_route.csv and .md (also printed).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas import splits as splits_mod  # noqa: E402
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.eval.runner import load_results  # noqa: E402

OUT = work_root() / 'demos' / 'scale' / 'map'
SEG_KM = 5


def load(specs: list[str]) -> pd.DataFrame:
    parts = []
    for s in specs:
        run, meth = s.split(':')
        d = load_results(work_root() / 'runs' / run)
        parts.append(d[d['method'] == meth])
    d = pd.concat(parts, ignore_index=True).drop_duplicates('uid')
    d = d[d['set'].isin(['FA', 'FB', 'FC'])].copy()
    kf = splits_mod.load_map('freeway')
    tree, s = cKDTree(kf[['x', 'y']].to_numpy()), kf['s'].to_numpy()
    xy = np.stack([np.asarray(g, float).reshape(4, 4)[:2, 3] for g in d['gt']])
    d['seg'] = (s[tree.query(xy)[1]] / 1000 // SEG_KM * SEG_KM).astype(int)
    te, re_ = d['te'].astype(float), d['re'].astype(float)
    d['found'] = d['est'].notna() & (te <= 2) & (re_ <= 5)
    d['group'] = np.where(d['set'] == 'FA', 'FA', 'FB+FC')
    return d[['uid', 'group', 'seg', 'found']]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', nargs='+', required=True, help='run:method of the reference')
    ap.add_argument('--var', nargs='+', required=True, help='run:method of the variant')
    ap.add_argument('--tag', required=True)
    a = ap.parse_args()
    ref, var = load(a.ref), load(a.var)
    j = ref.merge(var[['uid', 'found']], on='uid', suffixes=('_ref', '_var'))   # same queries only
    rows = []
    for (g, seg), h in j.groupby(['group', 'seg']):
        rows.append(dict(group=g, km=f'{seg}-{seg + SEG_KM}', n=len(h), ref=int(h['found_ref'].sum()),
                         var=int(h['found_var'].sum()), ref_pct=100 * h['found_ref'].mean(),
                         var_pct=100 * h['found_var'].mean(), lost=int((h['found_ref'] & ~h['found_var']).sum()),
                         gained=int((~h['found_ref'] & h['found_var']).sum())))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f'{a.tag}_route.csv', index=False)
    md = ['| group | km | n | reference found | variant found | lost | gained |', '|---|---|---|---|---|---|---|']
    for _, r in t.iterrows():
        md.append(f"| {r['group']} | {r['km']} | {r['n']} | {r['ref']} ({r['ref_pct']:.0f}%) | {r['var']} "
                  f"({r['var_pct']:.0f}%) | {r['lost']} | {r['gained']} |")
    (OUT / f'{a.tag}_route.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
