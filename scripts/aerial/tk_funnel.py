"""ORACLE funnel of the true tuples per form (brief "tuples"; tune part, diagnosis only: uses the ground truth).

    env -u PYTHONPATH uv run python scripts/aerial/tk_funnel.py --forms k2-rel01-key k3-fit k4 k4-rel0123 k5 \
        [--every 4] [--radius 2.5 3.5] [--out tk-funnel.csv]

Per query and form: query tuples (the 1,024 of largest span), of these the tuples whose k corners all have a map
corner within 3 m at the true pose (nearest, one map corner per query corner), of these the tuples whose set of map
corners the map also built (the map rule on the map corners within 400 m of the true position), of these the tuples
with a query ordering whose geometric numbers lie within the lookup tolerance of the map tuple, and of these the
tuples that also pass the direction test of the form (rel / diff numbers 10 deg; 'fit' = the three directions under
the true heading). Medians and quartiles over the queries; per-query rows to results/<out>.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import tomllib

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pc_run import queries  # noqa: E402
from run import REPO, load_config  # noqa: E402

from ellipse_recog.aerial import ktuples as KT  # noqa: E402
from ellipse_recog.aerial import pieces as PC  # noqa: E402
from ellipse_recog.aerial.data import OUT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--forms', nargs='+', required=True)
    ap.add_argument('--radius', type=float, nargs='+', default=[2.5])
    ap.add_argument('--every', type=int, default=4)
    ap.add_argument('--config', default='configs/aerial/ft/c64_h25_f10n10.toml')
    ap.add_argument('--map', default='big_d_harris05_d5k_z19')
    ap.add_argument('--half', type=float, default=5000.0)
    ap.add_argument('--out', default='tk-funnel')
    a = ap.parse_args()
    cfg, run = load_config(a.config)
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    Qs = queries('tune', [0], V['d_harris05_d5k_ow4_z19'], float(run.get('height', 80.0)),
                 run.get('height_source', 'nominal'), every=a.every, with_dir=True)[0]
    xm = PC.box_landmarks(a.map, a.half)
    md = PC.box_dirs(a.map, a.half, 'harris05_d5k_ow4')
    tree = cKDTree(xm)
    rows = []
    for r in Qs:
        q, qd = np.asarray(r['q'])[:, :2], np.asarray(r['qdir'])
        R, t, s = np.asarray(r['R']), np.asarray(r['t']), float(r['s'])
        head = math.atan2(R[1, 0], R[0, 0])
        pm = s * q @ R.T + t
        d, j = tree.query(pm)
        hit = d <= 3.0
        win = np.flatnonzero(np.abs(xm - t).max(1) <= 400.0)          # map corners around the place
        xw, mw = xm[win], md[win]
        pos = {int(g): i for i, g in enumerate(win)}
        for spec in a.forms:
            for rad in a.radius:
                f = KT.parse_form(spec)
                qs = KT.query_side(q, qd, f, cfg)
                sets = np.unique(np.sort(qs['idx'], 1), axis=0) if len(qs['idx']) else np.zeros((0, f.k), int)
                allhit = hit[sets].all(1) if len(sets) else np.zeros(0, bool)
                found = sets[allhit]
                mset = j[found]                                              # map corners of the found tuples
                ok_win = np.array([all(int(v) in pos for v in m) for m in mset], bool) if len(mset) else np.zeros(0, bool)
                found, mset = found[ok_win], mset[ok_win]
                ms = KT.map_side(xw, mw, f, cfg)                             # map tuples of the window (no stop list)
                key = {}
                for i, row in enumerate(ms['T']):                            # pairs: both orderings of a set
                    key.setdefault(tuple(sorted(int(win[v]) for v in row)), []).append(i)
                built, desc, dirs = 0, 0, 0
                for qset, mm in zip(found, mset):
                    k = tuple(sorted(int(v) for v in mm))
                    if len(set(k)) < f.k or k not in key:
                        continue
                    built += 1
                    # query orderings of this set (the query side's) that map onto the map tuple's order
                    sel = np.flatnonzero((np.sort(qs['idx'], 1) == np.sort(qset)).all(1))
                    best_d, best_dir = False, False
                    for i, o in ((i, o) for i in key[k] for o in sel):
                        mrow = ms['T'][i]
                        mg = np.delete(ms['geo'][i], list(f.drop)) if f.drop else ms['geo'][i]
                        if not np.array_equal(win[mrow], j[qs['idx'][o]]):
                            continue                                         # another correspondence of the points
                        qg = np.delete(qs['geo'][o], list(f.drop)) if f.drop else qs['geo'][o]
                        if np.sqrt(((qg - mg) ** 2).sum()) <= rad:
                            best_d = True
                            if f.dmode in ('rel', 'diff'):
                                dd = np.remainder(qs['dn'][o] - ms['dn'][i], KT.PERIOD)
                                dd = np.minimum(dd, KT.PERIOD - dd)
                                ok = np.isnan(dd) | (dd <= math.radians(f.dtol))
                                best_dir |= bool(ok.all())
                            elif f.dmode == 'fit':
                                a3 = qd[qs['idx'][o][:3]] + head - mw[mrow[:3]]
                                dd = np.remainder(a3, KT.PERIOD)
                                dd = np.minimum(dd, KT.PERIOD - dd)
                                best_dir |= bool((np.isnan(dd) | (dd <= math.radians(f.dtol))).all())
                            else:
                                best_dir = True
                    desc += best_d
                    dirs += best_dir
                rows.append(dict(frame=r['frame'], form=spec, radius=rad, query=len(sets), all_found=int(len(found)),
                                 built=built, descriptor=desc, direction=dirs))
        print(r['frame'], rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f'{OUT}/results/{a.out}.csv', index=False)
    g = df.groupby(['form', 'radius'])
    print(g[['query', 'all_found', 'built', 'descriptor', 'direction']].median().to_string())
    print(g[['query', 'all_found', 'built', 'descriptor', 'direction']].quantile(0.25).to_string())
    print(g[['query', 'all_found', 'built', 'descriptor', 'direction']].quantile(0.75).to_string())


if __name__ == '__main__':
    main()
