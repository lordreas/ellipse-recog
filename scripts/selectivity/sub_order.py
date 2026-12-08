"""Map-only orders of the entries inside a sub-cell (docs/tuple_selectivity.md section 5.1). Development only.

  sub_order.py build --qset k13|n0526 --steps own,10,30,100,m300 --orders stabmin,stabsum,spread,objfirst

For every map: a folder of links under OUT/maps/link (landmark map, engine cache) and one ordered layout per order
(``layout_cache.reorder_layout_sub`` from the map's plain sub-cell layout, read only). Orders (map only; higher = read
first):
- ``stabmin``: the triple's weakest landmark by the number of map keyframes that observed it (ties: the sum);
- ``stabsum``: the sum of the three observation counts;
- ``spread``: places first: the entries of one sub-cell are taken in turns from their places (the 30 m cell of the
  triple's centroid), the most stable first inside a place, so a capped read covers as many places as it can;
- ``objfirst``: triples with fewer top-view corners first (objects are found again with a higher ratio, section 3),
  then ``stabmin``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

sys.path.insert(0, str(C.REPO / 'scripts' / 'scale_lookup'))
import bench as B  # noqa: E402

LINK = C.OUT / 'maps' / 'link'
PLACE = 30.0


def scores(name, nobs, tag, xyz):
    nobs = np.asarray(nobs, np.float64)

    def stab(t):
        n = nobs[t]
        return n.min(1) + 1e-3 * n.sum(1)

    if name == 'stabmin':
        return lambda t, sid: stab(t)
    if name == 'stabsum':
        return lambda t, sid: nobs[t].sum(1)
    if name == 'objfirst':
        return lambda t, sid: -1e6 * tag[t].sum(1) + stab(t)
    if name == 'spread':
        def f(t, sid):
            st = stab(t)
            c = xyz[t][:, :, :2].mean(1)
            pl = np.floor(c / PLACE).astype(np.int64)
            key = (pl[:, 0] * 1_000_003 + pl[:, 1])
            o = np.lexsort((-st, key, sid))                     # by sub-cell, place, stability desc
            ks, ss = key[o], sid[o]
            new = np.r_[True, (ks[1:] != ks[:-1]) | (ss[1:] != ss[:-1])]
            grp = np.cumsum(new) - 1
            start = np.flatnonzero(new)
            turn = np.empty(len(t), np.int64)
            turn[o] = np.arange(len(t)) - start[grp]            # rank inside the place
            return -1e6 * turn + st
        return f
    raise ValueError(name)


def cmd_build(a):
    from ellipse_recog.gpu.layout_cache import layout_path, reorder_layout_sub, valid
    from ellipse_recog.landmarks.map import LandmarkMap
    from ellipse_recog.methods.ours_engine import engine_cache_path
    qs = a.qset
    m = B.method(qs)
    ecfg, sel = m.m.ecfg, m.m._map_select()
    for st in a.steps.split(','):
        wd = B.step_dir(qs, st)
        if B.MS in wd.parents:
            wd = B.link_dir(wd, ecfg, sel)                   # the scaling study's links (its plain layouts)
        src_cache = engine_cache_path(wd, ecfg, sel)
        base = layout_path(src_cache, 0.8, 'sub')
        if not valid(base, src_cache, 0.8):
            print(f'{qs} {st}: no plain sub-cell layout {base}; skipped', flush=True)
            continue
        lw = B.link_dir(wd, ecfg, sel, root=LINK)
        cache = engine_cache_path(lw, ecfg, sel)
        lm = LandmarkMap.load(lw / 'landmarks.npz')
        tag = np.zeros(len(lm.xyz), np.int64) if lm.tag is None else np.asarray(lm.tag, np.int64)
        for o in a.orders.split(','):
            out = layout_path(cache, 0.8, f'sub-{o}')
            if valid(out, cache, 0.8):
                print(f'{out.name} exists', flush=True)
                continue
            reorder_layout_sub(base, out, scores(o, lm.n_obs, tag, lm.xyz))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('build')
    p.add_argument('--qset', required=True)
    p.add_argument('--steps', default='own,10,30,100')
    p.add_argument('--orders', default='stabmin,stabsum,spread,objfirst')
    a = ap.parse_args()
    {'build': cmd_build}[a.cmd](a)


if __name__ == '__main__':
    main()
