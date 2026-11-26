"""Map side of the Terlizzi-Fathian baseline on our corners (agent "tfbase", docs/sat_baseline_tf.md; no truth).

Delaunay triangulation of the 11,838,151 map corners of the 2,460 km2 box (tile by tile on the 100 pieces of 5 km,
margin 300 m: exact for every triangle with a circumradius below 300 m), the neighbour table and the star table
(baseline_tf.stars). Per star the piece range (rows and columns of the pieces of its six vertices), so that a nested
map of P pieces (sc_global.nested) keeps exactly the stars whose six vertices lie in its pieces.

    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/aerial/tf_map.py [--landmarks buildings]

``--landmarks buildings``: the centroids of the Microsoft Global ML Building Footprints inside the same box (their
landmark type; aerial/buildings.py cache), one Delaunay triangulation (no tiles).

Output: data/work/demos/aerial/baselines/tf/map[_buildings]/{tri.npy, x.npy, stars.npz, info.json}.
"""
from __future__ import annotations

import json
import os
import resource
import time

import numpy as np

from ellipse_recog.aerial import baseline_tf as TF
from ellipse_recog.aerial import pieces as PC
from ellipse_recog.aerial.data import OUT

MAP, HALF, SIZE = 'big_d_harris05_d5k_z19', 24800.0, 5000.0


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--landmarks', default='corners', choices=['corners', 'buildings'])
    a = ap.parse_args()
    DIR = f'{OUT}/baselines/tf/map' + ('_buildings' if a.landmarks == 'buildings' else '')
    os.makedirs(DIR, exist_ok=True)
    t0 = time.time()
    log = lambda s: print(f'[{time.time() - t0:7.1f} s] {s}', flush=True)  # noqa: E731
    lo, hi = PC.box_of(MAP, HALF)
    grid = PC.PieceGrid(lo, hi, SIZE)
    if a.landmarks == 'buildings':
        zb = np.load(f'{OUT}/buildings_ms_enu.npz')
        c = zb['centroid']
        x = c[(c[:, 0] >= lo[0]) & (c[:, 0] < hi[0]) & (c[:, 1] >= lo[1]) & (c[:, 1] < hi[1])]
        tri = TF.delaunay(x)
        cc, r = TF.circumcircle(x[tri])
        info = dict(dropped_large=0, tiles=1)
    else:
        x = PC.box_landmarks(MAP, HALF)
        tri, info = TF.tiled_delaunay(x, grid, 300.0, log)
    np.save(f'{DIR}/x.npy', x)
    log(f'{len(x)} landmarks, {len(grid)} pieces')
    log(f'{len(tri)} triangles, {info["dropped_large"]} dropped (circumradius >= 300 m)')
    nbr, bad = TF.adjacency(tri, len(x))
    info['edges_on_3_or_more'] = int(bad)
    info['triangles'] = int(len(tri))
    info['with_3_neighbours'] = int((nbr >= 0).all(1).sum())
    log(f'adjacency: {bad} edges shared by 3 or more triangles; {info["with_3_neighbours"]} stars')
    np.save(f'{DIR}/tri.npy', tri.astype(np.int32))
    st = TF.stars(x, tri, nbr)
    del nbr
    log('stars done')
    pid = grid.index(x)
    pi, pj = (pid // grid.n[1]).astype(np.int8), (pid % grid.n[1]).astype(np.int8)
    six = np.concatenate([st['cv'], st['ov']], 1)
    pr = np.stack([pi[six].min(1), pi[six].max(1), pj[six].min(1), pj[six].max(1)], 1).astype(np.int8)
    np.savez(f'{DIR}/stars.npz', tid=st['tid'].astype(np.int32), desc=st['desc'], cv=st['cv'].astype(np.int32),
             ov=st['ov'].astype(np.int32), cen=st['cen'].astype(np.float32), prange=pr)
    info.update(n_corners=int(len(x)), stars=int(len(st['tid'])), map=MAP, half=HALF, piece=SIZE, margin=300.0,
                build_s=time.time() - t0, peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                stars_bytes=int(os.path.getsize(f'{DIR}/stars.npz')))
    json.dump(info, open(f'{DIR}/info.json', 'w'), indent=1)
    log(json.dumps(info))


if __name__ == '__main__':
    main()
