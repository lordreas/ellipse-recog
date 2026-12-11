"""Landmark heights of real maps of the final design against the synthetic worlds (docs/synth_saturation.md, part 2).
Read only; processor only.

  realmaps.py                 -> BASE/checks/real_heights.json

Per real map (``landmarks.npz`` of the map folder; its engine cache of the final design, key cfce6e24, for the map
triples): height difference dz of every landmark to its 8 nearest landmarks, the neighbours taken in x, y (horizontal)
and in 3-D (the neighbour rule of the map triples): standard deviation, median |dz|, share |dz| <= 1 m; the standard
deviation of z; the occupied sub-cells of the quota lookup table (the rule of ``layout_cache.build_layout_quota``:
float32 descriptors, grid origin = minimum - 2 r, sub-cells of edge r = 0.8 m) over the map triples of the cache, the
table entries with 256 per sub-cell and the share of the sub-cells at the quota. The same numbers for the synthetic
worlds on their map of radius 61 tiles (464,832 landmarks; triples from the streamed build), and the dz numbers on the
map of radius 28 tiles.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import world as W  # noqa: E402

D = C.MAIN / 'data' / 'work' / 'demos'
REAL = {
    'KITTI 00': (D / 'lidar_benchmarks' / 'matrix_kitti00' / 'map',
                 D / 'demos' / 'boreas' / 'engine' / 'matrix_kitti00-map-cfce6e24.npz'),
    'KITTI 13': (D / 'selectivity' / 'maps' / 'ours_u_kitti13' / 'map',
                 D / 'selectivity' / 'demos' / 'boreas' / 'engine' / 'ours_u_kitti13-map-cfce6e24.npz'),
    'KITTI (runtime map)': (D / 'runtime' / 'maps' / 'rt_kitti_gpu' / 'map',
                            D / 'runtime' / 'demos' / 'boreas' / 'engine' / 'rt_kitti_gpu-map-cfce6e24.npz'),
    'MulRan (runtime map)': (D / 'runtime' / 'maps' / 'rt_mulran_gpu' / 'map',
                             D / 'runtime' / 'demos' / 'boreas' / 'engine' / 'rt_mulran_gpu-map-cfce6e24.npz'),
    'NCLT (runtime map)': (D / 'runtime' / 'maps' / 'rt_nclt_gpu' / 'map',
                           D / 'runtime' / 'demos' / 'boreas' / 'engine' / 'rt_nclt_gpu-map-cfce6e24.npz'),
}
K_NN = 8
QUOTA = 256


def dz_stats(xyz: np.ndarray) -> dict:
    from scipy.spatial import cKDTree
    out = dict(landmarks=int(len(xyz)), z_std=float(xyz[:, 2].std()))
    for name, pts in (('2d', xyz[:, :2]), ('3d', xyz)):
        _, nn = cKDTree(pts).query(pts, k=K_NN + 1)
        dz = (xyz[nn[:, 1:], 2] - xyz[:, 2:3]).ravel()
        out[name] = dict(dz_std=float(dz.std()), dz_abs_median=float(np.median(np.abs(dz))),
                         share_abs_le_1m=float((np.abs(dz) <= 1.0).mean()))
    return out


def subcells(h: np.ndarray, radius: float = 0.8) -> dict:
    """Occupied sub-cells of the quota table over descriptors h (M, 5): the grid of build_layout_quota (torch, CPU)."""
    import torch
    from ellipse_recog.gpu.layout_cache import _sub_comb
    hh = torch.as_tensor(np.asarray(h, np.float32))
    c, half = 2.0 * radius, radius
    lo = hh.min(0).values - c
    imax = int(torch.floor((hh.max(0).values.reshape(1, -1) - lo) / c).long().max().item())
    bits = int(imax + 2).bit_length()
    D = hh.shape[1]
    comb = _sub_comb(hh, lo, lo.double(), bits, D, half, c, (1 << bits) - 1, torch, 'cpu').numpy()
    _, n = np.unique(comb, return_counts=True)
    kept = np.minimum(n, QUOTA)
    return dict(triples=int(len(h)), subcells=int(len(n)), table_entries=int(kept.sum()),
                table_share=float(kept.sum() / max(len(h), 1)), subcells_at_quota_share=float((n >= QUOTA).mean()),
                cells=int(len(np.unique(comb >> D))))


def synth(world: str, R_dz: int = 28, R_sub: int = 61) -> dict:
    import build as B
    from multiprocessing import Pool
    ecfg, _ = C.ecfg_sel()
    c = np.asarray(B.counts())
    L = W.MapLayout(R_dz, c, height=W.HEIGHTS[world])
    xyz = np.concatenate([W.block_points(L.task(bj, bi), own_only=True)[0] for bj, bi in L.blocks()])
    out = dz_stats(xyz)
    out['R_dz'] = R_dz
    L = W.MapLayout(R_sub, c, height=W.HEIGHTS[world])
    with Pool(4) as p:
        parts = p.starmap(W.block_triples, [(L.task(bj, bi), ecfg) for bj, bi in L.blocks()])
    out['table_all_triples'] = subcells(np.concatenate([q[1] for q in parts]))
    out['table_all_triples'].update(R=R_sub, landmarks=int(L.N))
    return out


def main():
    res = dict(real={}, synthetic={})
    for name, (wd, cache) in REAL.items():
        xyz = np.load(wd / 'landmarks.npz')['xyz']
        r = dz_stats(np.asarray(xyz, np.float64))
        r['map'] = str(wd)
        if cache.exists():
            with np.load(cache) as z:
                r['table_selected_triples'] = subcells(z['hashes'])
            r['cache'] = str(cache)
        res['real'][name] = r
        print(name, json.dumps(r), flush=True)
    for w in ('plane', 'h1', 'h2'):
        res['synthetic'][w] = synth(w)
        print(w, json.dumps(res['synthetic'][w]), flush=True)
    C.write_json(C.BASE / 'checks' / 'real_heights.json', res)


if __name__ == '__main__':
    main()
