"""ORACLE (agent "fwopp", diagnosis only): the second geometric check started from the TRUE pose of every tuning scan
(the satellite work's "what the map can reach"): if the true place were in the list, would the check pass its
threshold? Writes ``tables/fo-oracle-true-<tag>.csv`` (uid, score2, c08, fwd, rev at the refined true pose).

    env -u PYTHONPATH uv run python scripts/limits/fo_oracle_true.py --tag c1
    env -u PYTHONPATH uv run python scripts/limits/fo_oracle_true.py --tag c2 --prm '{"shape_lr": "default"}'
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fo_check as C  # noqa: E402
import fo_lib as L  # noqa: E402


def main():
    import pandas as pd
    from ellipse_recog.cross import data as D
    from ellipse_recog.landmarks.map import LandmarkMap
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='c1')
    ap.add_argument('--prm', default='')
    a = ap.parse_args()
    prm = json.loads(a.prm) if a.prm else {}
    shape = prm.get('shape_lr') is not None
    if shape and prm['shape_lr'] == 'default':
        prm['shape_lr'] = C.SHAPE_LR
    lm = LandmarkMap.load(D.MAPS['fw'] / 'landmarks.npz')
    maps = C.MapObjects(lm.xyz, np.load(D.MAPS['fw'] / 'landmarks.npz')['f_geom'] if shape else None)
    cache = D.frozen_cache_dir()
    rows = []
    for q in L.queries('tune'):
        qf = np.load(cache / q['uid'][:2] / f"{q['uid']}.npz")['f_geom'].astype(np.float64) if shape else None
        T = q['T']
        st = C.check(q['x'], maps, T[:3, :3], T[:3, 3], None, prm, qf=qf)
        te = float(np.linalg.norm(st['t'] - T[:3, 3]))
        rows.append(dict(uid=q['uid'], s=q['s'], score2=st['score2'], fwd=st['fwd'], rev=st['rev'], c08=st['c08'],
                         n=len(q['x']), refit_te=te))
    df = pd.DataFrame(rows)
    out = L.TABLES / f'fo-oracle-true-{a.tag}.csv'
    df.to_csv(out, index=False)
    print(df.score2.describe().round(1).to_dict())
    print(f'-> {out}')


if __name__ == '__main__':
    main()
