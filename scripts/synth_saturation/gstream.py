"""Map triples of a block on the GPU (docs/synth_saturation.md, "Faster map triple stream"): the triples and float64
descriptors of ``world.block_triples`` (the reference, kept) with the same operations in the same order on the GPU.

``block_triples_gpu(task, ecfg)`` = ``world.block_triples(task, ecfg)``: the same rows (global ids in canonical order, in
the order of the stock enumeration) and bit-equal float64 descriptors (checked on test blocks of every world:
``gstream.py verify``).

Rule of ``methods/ours.wide_pool`` (take = 8) and ``core/triples.canonical``, on the landmarks of the block and its halo
(``world.block_points``):
1. the 8 nearest landmarks of every landmark (3-D distance) among the landmarks of the 3 x 3 tiles of 50 m around its
   tile. Every landmark within 50 m lies in these tiles, so for a landmark with at least 8 others within 50 m (all
   landmarks within 25 m of the block in every map of this study; the expected count within 50 m is 98) these are the 8
   nearest of the k-d tree; for any other landmark they differ at most in landmarks beyond 25 m, which form no triple
   (neighbourhood radius 25 m);
2. every 2 of the 8 with both squared distances (x, y, z differences squared and summed in that order, as numpy) at most
   25^2, and the largest of the three 3-D pair distances (sqrt of the summed squares) in [4, 40] m;
3. the rows sorted, made unique (packed 64-bit keys a n^2 + b n + c: the lexicographic order of ``np.unique(axis=0)``),
   kept when their smallest id lies in the block;
4. canonical order and descriptor [L, along, across, dz_B, dz_C] with the float64 operations of
   ``core/triples._descriptor`` (each operation IEEE-rounded on the GPU as on the processor; no fused multiply-add: every
   torch operation is its own kernel).
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import world as W  # noqa: E402

COMB = np.array(list(combinations(range(8), 2)))                # (28, 2): the pairs of the 8 neighbours
PAIRS = ((0, 1), (0, 2), (1, 2))


def _sq3(e):
    """Sum of squares of the last axis (3) in numpy's order: (e0^2 + e1^2) + e2^2."""
    return (e[..., 0] * e[..., 0] + e[..., 1] * e[..., 1]) + e[..., 2] * e[..., 2]


def neighbours(X: torch.Tensor, take: int, chunk: int = 8192):
    """The ``take`` nearest landmarks of every landmark among those of the 3 x 3 tiles around its tile: indices (n, take)
    (-1: none) and squared distances (n, take) (inf: none), ascending."""
    dev = X.device
    n = len(X)
    ti = torch.floor(X[:, 0] / W.TILE).long()
    tj = torch.floor(X[:, 1] / W.TILE).long()
    ti, tj = ti - ti.min(), tj - tj.min()
    nti, ntj = int(ti.max()) + 1, int(tj.max()) + 1
    cell = tj * nti + ti
    order = torch.argsort(cell, stable=True)
    cnt = torch.bincount(cell, minlength=nti * ntj)
    m = int(cnt.max())
    start = torch.cumsum(cnt, 0) - cnt
    cs = cell[order]
    tab = torch.full((nti * ntj + 1, m), -1, dtype=torch.long, device=dev)       # last row: outside the tiles
    tab[cs, torch.arange(n, device=dev) - start[cs]] = order
    di = torch.tensor([-1, 0, 1, -1, 0, 1, -1, 0, 1], device=dev)
    dj = torch.tensor([-1, -1, -1, 0, 0, 0, 1, 1, 1], device=dev)
    near = torch.empty((n, take), dtype=torch.long, device=dev)
    nd2 = torch.empty((n, take), dtype=torch.float64, device=dev)
    inf = torch.tensor(float('inf'), dtype=torch.float64, device=dev)
    for a in range(0, n, chunk):
        p = torch.arange(a, min(a + chunk, n), device=dev)
        ii, jj = ti[p, None] + di, tj[p, None] + dj
        ok = (ii >= 0) & (ii < nti) & (jj >= 0) & (jj < ntj)
        nb = torch.where(ok, jj * nti + ii, nti * ntj)
        cand = tab[nb].reshape(len(p), -1)                                       # (c, 9 m)
        valid = (cand >= 0) & (cand != p[:, None])
        e = X[cand.clamp(min=0)] - X[p][:, None]                                 # x[near] - x[:, None] (wide_pool)
        d2 = torch.where(valid, _sq3(e), inf)
        v, k = torch.topk(d2, take, dim=1, largest=False, sorted=True)
        near[p] = torch.where(torch.isfinite(v), torch.gather(cand, 1, k), -1)
        nd2[p] = v
    return near, nd2


def pool(X: torch.Tensor, take: int, nbr: float, min_span: float, max_span: float):
    """Sorted unique local triples (T, 3) of ``wide_pool`` (lexicographic row order)."""
    dev = X.device
    n = len(X)
    near, nd2 = neighbours(X, take)
    c0 = torch.as_tensor(COMB[:, 0], device=dev)
    c1 = torch.as_tensor(COMB[:, 1], device=dev)
    ok = (nd2[:, c0] <= nbr * nbr) & (nd2[:, c1] <= nbr * nbr)                   # (n, 28)
    tup = torch.stack([torch.arange(n, device=dev)[:, None].expand(n, len(COMB)), near[:, c0], near[:, c1]], -1)
    tup = tup[ok]                                                                # (t, 3)
    pts = X[tup]                                                                 # (t, 3, 3)
    span = None
    for i, j in PAIRS:
        s = torch.sqrt(_sq3(pts[:, i] - pts[:, j]))
        span = s if span is None else torch.maximum(span, s)
    tup = tup[(span >= min_span) & (span <= max_span)]
    tup = torch.sort(tup, dim=1).values
    key = (tup[:, 0] * n + tup[:, 1]) * n + tup[:, 2]
    key = torch.unique(key, sorted=True)
    return torch.stack([key // (n * n), (key // n) % n, key % n], 1)


def canonical(P: torch.Tensor):
    """``core.triples.canonical`` on the GPU: descriptors (T, 5) float64, canonical order (T, 3), validity (T,)."""
    dev = P.device
    T = len(P)

    def hd(i, j):
        d0 = P[:, i, 0] - P[:, j, 0]
        d1 = P[:, i, 1] - P[:, j, 1]
        return torch.sqrt(d0 * d0 + d1 * d1)
    H = torch.zeros((T, 3, 3), dtype=torch.float64, device=dev)
    for i, j in PAIRS:
        v = hd(i, j)
        H[:, i, j] = v
        H[:, j, i] = v
    pairs = torch.tensor(PAIRS, device=dev)
    base = pairs[torch.argmax(torch.stack([H[:, 0, 1], H[:, 0, 2], H[:, 1, 2]], 1), dim=1)].clone()
    third = 3 - base.sum(1)
    row = torch.arange(T, device=dev)
    flip = H[row, base[:, 0], third] > H[row, base[:, 1], third]
    base[flip] = base[flip].flip(1)
    order = torch.cat([base, third[:, None]], 1)
    Po = torch.gather(P, 1, order[:, :, None].expand(T, 3, 3))
    a, b, c = Po[:, 0], Po[:, 1], Po[:, 2]
    d0, d1 = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
    L = torch.sqrt(d0 * d0 + d1 * d1)
    Lc = torch.clamp_min(L, 1e-30)
    ux, uy = d0 / Lc, d1 / Lc
    rx, ry = c[:, 0] - a[:, 0], c[:, 1] - a[:, 1]
    along = rx * ux + ry * uy
    across = (-rx) * uy + ry * ux
    h = torch.stack([L, along, across, b[:, 2] - a[:, 2], c[:, 2] - a[:, 2]], -1)
    valid = torch.isfinite(h).all(1) & (L > 1e-6)
    return h, order, valid


def block_triples_gpu(task: dict, ecfg, dev: str = 'cuda', pts=None):
    """``world.block_triples`` on the GPU: (global ids (T, 3) int64 in canonical order, descriptors (T, 5) float64), torch
    tensors on ``dev``. ``pts``: the (positions, ids) of ``world.block_points(task)`` when already made."""
    from ellipse_recog.core.tuples import _take, spatial_config
    x, g = pts if pts is not None else W.block_points(task)
    if len(x) < 3:
        return torch.zeros((0, 3), dtype=torch.long, device=dev), torch.zeros((0, 5), dtype=torch.float64, device=dev)
    scfg = spatial_config(ecfg)
    X = torch.as_tensor(np.ascontiguousarray(x, np.float64), device=dev)
    G = torch.as_tensor(np.asarray(g, np.int64), device=dev)
    local = pool(X, _take(ecfg), float(scfg.neighborhood_radius), float(scfg.min_span), float(scfg.max_span))
    gl = G[local]
    own = (gl[:, 0] >= task['lo']) & (gl[:, 0] < task['hi'])
    local, gl = local[own], gl[own]
    h, order, valid = canonical(X[local])
    return torch.gather(gl, 1, order)[valid], h[valid]


# ---- check -------------------------------------------------------------------------------------------------------
def verify(worlds=('plane', 'h1', 'h2'), R: int = 90, log=print) -> dict:
    """Test blocks of every world (corner, edge and inner blocks of the map of radius R): ids, row order and float64
    descriptors of the GPU function against ``world.block_triples``; times of both."""
    import time
    import build as B
    import common as C
    ecfg, _ = C.ecfg_sel()
    c = np.asarray(B.counts())
    out = {}
    for w in worlds:
        L = W.MapLayout(R, c, height=W.HEIGHTS[w])
        nb = L.nb
        picks = sorted({(0, 0), (0, nb // 2), (nb // 2, nb // 2), (nb - 1, nb - 1), (nb // 2, 0), (1, 1)})
        res = []
        for bj, bi in picks:
            task = L.task(bj, bi)
            pts = W.block_points(task)
            t0 = time.perf_counter()
            tc, hc = W.block_triples(task, ecfg)
            t1 = time.perf_counter()
            tg, hg = block_triples_gpu(task, ecfg, pts=pts)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            tg, hg = tg.cpu().numpy(), hg.cpu().numpy()
            same_t = tc.shape == tg.shape and np.array_equal(tc, tg)
            same_h = hc.shape == hg.shape and np.array_equal(hc.view(np.int64), hg.view(np.int64))
            nd = int(np.count_nonzero(hc != hg)) if hc.shape == hg.shape else -1
            md = float(np.abs(hc - hg).max()) if hc.shape == hg.shape and len(hc) else 0.0
            res.append(dict(block=[bj, bi], triples=len(tc), ids_equal=bool(same_t), desc_bits_equal=bool(same_h),
                            desc_values_differ=nd, desc_max_diff=md, cpu_s=t1 - t0, gpu_s=t2 - t1))
            log(f'{w} block {bj},{bi}: {len(tc)} triples, ids equal {same_t}, descriptors bit-equal {same_h} '
                f'(differ {nd}, max {md:.3g}), cpu {t1 - t0:.2f} s, gpu {t2 - t1:.3f} s')
        out[w] = res
    out['all_equal'] = all(r['ids_equal'] and r['desc_bits_equal'] for w in worlds for r in out[w])
    return out


def main():
    import argparse
    import json
    import common as C
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['verify'])
    ap.add_argument('--R', type=int, default=90)
    a = ap.parse_args()
    res = verify(R=a.R)
    C.write_json(C.BASE / 'checks' / f'gstream_verify_R{a.R}.json', res)
    print(json.dumps(dict(all_equal=res['all_equal'])))


if __name__ == '__main__':
    main()
