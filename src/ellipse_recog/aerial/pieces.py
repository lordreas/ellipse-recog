"""The map in square pieces: the vote of a query over ALL candidates of a large map with bounded host and GPU memory
(brief "pieces", docs/sat_pieces.md). Exploratory code; the engine stages are those of
``gpu/backend_tri.TripleBackend.run_compact`` (called stage by stage, no new matching rule) with two options:

- no candidate cap (every candidate of a piece is fitted and voted);
- ``B``, the number of vote bins verified per piece (members, pooled fit, regroup, count, final fit). The kernels
  hold at most 64 groups, so the bins are verified in batches of 64 in choose order. A candidate joins the first
  group of its batch that fits (the rule of ``regroup``); group g of a batch depends only on groups 0..g-1 of the
  same batch, so the first B <= 64 groups equal those of the engine with ``groups = B``, and the results for every
  B' < B are the first B' groups of one run with B.

Piece: a square core of the map area (``size`` metres; the last row and column end at the map border). It owns
the map triples whose first landmark (canonical order) lies in its core, and holds the landmarks of the core plus
a margin (members of triples across the border; the count of a query that reaches over the border). Each piece has
its own stop list (``cap_random``, same drop share, computed inside the piece on the global landmark ids, so that the
pseudo-random choice in a cell is that of the single map) and its own lookup layout.

Choose order: the engine takes ``torch.topk`` of the bin votes of each grid (order of equal votes not specified);
``order='stable'`` sorts the votes (descending, equal votes by bin key), so that the choice for a small B is the
start of the choice for a large B. ``order='topk'`` repeats the engine (identity check).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time

import numpy as np

from .data import OUT

PIECES = f'{OUT}/pieces'
BATCH = 64       # groups per verification batch: the choose kernels hold 64; the others take up to 255 (8 bits of the keys)


def lift(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    return np.c_[x, np.zeros(len(x))] if x.shape[1] == 2 else x


# ---- grid of pieces ----------------------------------------------------------------------------------------------
class PieceGrid:
    """Square pieces of ``size`` metres from the lower corner ``lo`` of the map box (lo, hi); the last row and column
    end at ``hi``. ``index(x)``: the piece of every point (clipped to the grid, so every map point has one piece)."""

    def __init__(self, lo, hi, size: float):
        self.lo, self.hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
        self.size = float(size)
        self.n = np.maximum(1, np.ceil((self.hi - self.lo) / self.size - 1e-9).astype(int))

    def __len__(self):
        return int(self.n[0] * self.n[1])

    def ij(self, p: int):
        return divmod(int(p), int(self.n[1]))

    def index(self, x: np.ndarray) -> np.ndarray:
        ij = np.floor((np.asarray(x)[:, :2] - self.lo) / self.size).astype(np.int64)
        ij = np.clip(ij, 0, self.n - 1)
        return ij[:, 0] * self.n[1] + ij[:, 1]

    def box(self, p: int):
        i, j = self.ij(p)
        c0 = self.lo + np.array([i, j]) * self.size
        c1 = np.minimum(c0 + self.size, self.hi)
        c1 = np.where(np.array([i, j]) == self.n - 1, self.hi, c1)
        return c0, c1


# ---- build -------------------------------------------------------------------------------------------------------
def piece_tuples(x: np.ndarray, pid: np.ndarray, p: int, c0, c1, cfg, block_m: float = 1000.0, overlap: float = 0.0):
    """Map triples owned by piece ``p`` (first landmark in canonical order in its core), with the rule of
    ``blocktuples.block_tuples`` (each anchor with every pair of its ``take`` nearest within the neighbourhood
    radius, span limits). A triple whose first landmark lies in the core has its anchor within the neighbourhood
    radius of the core, so the anchors of the core plus 81 m are enough, on a window 81 m wider still.
    ``x`` (N, 3) all map landmarks (lifted), ``pid`` the piece of every landmark. Returns (tuples (T, 3) int32 global
    ids in canonical order, hashes (T, 5) float32). ``overlap`` > 0: the piece owns the triples whose first landmark
    lies in the core widened by ``overlap`` metres (pieces overlap; a triple can belong to several pieces)."""
    from ..core.tuples import _take, descriptor, spatial_config
    from .blocktuples import _anchor_pool, canonical_fn
    desc, scfg, take = descriptor(cfg), spatial_config(cfg), _take(cfg)
    grow = float(scfg.neighborhood_radius) + 1.0
    e0, e1 = np.asarray(c0, np.float64) - overlap, np.asarray(c1, np.float64) + overlap     # the owning area
    a0, a1 = e0 - grow, e1 + grow
    w = np.flatnonzero((x[:, 0] >= a0[0] - grow) & (x[:, 0] < a1[0] + grow) &
                       (x[:, 1] >= a0[1] - grow) & (x[:, 1] < a1[1] + grow))
    xw = x[w]
    nb = np.maximum(1, np.ceil((a1 - a0) / block_m).astype(int))
    T = []
    for bi in range(nb[0]):
        for bj in range(nb[1]):
            b0 = a0 + np.array([bi, bj]) * block_m
            b1 = np.minimum(b0 + block_m, a1)
            sub = np.flatnonzero((xw[:, 0] >= b0[0] - grow) & (xw[:, 0] < b1[0] + grow) &
                                 (xw[:, 1] >= b0[1] - grow) & (xw[:, 1] < b1[1] + grow))
            if len(sub) < desc.points:
                continue
            xs = xw[sub]
            core = np.flatnonzero((xs[:, 0] >= b0[0]) & (xs[:, 0] < b1[0]) & (xs[:, 1] >= b0[1]) & (xs[:, 1] < b1[1]))
            local = _anchor_pool(xs, core, desc, scfg, take)
            if len(local):
                T.append(w[sub[local]].astype(np.int32))
    if not T:
        return np.zeros((0, 3), np.int32), np.zeros((0, 5), np.float32)
    pool = np.concatenate(T)
    del T
    pool = pool[np.lexsort(pool.T[::-1])]
    keep = np.ones(len(pool), bool)
    keep[1:] = (pool[1:] != pool[:-1]).any(1)
    pool = pool[keep]
    canonical = canonical_fn(cfg)
    TS, HS = [], []
    for s in range(0, len(pool), 1 << 20):
        tt = pool[s:s + (1 << 20)]
        h, order, valid = canonical(x[tt])
        ts = np.take_along_axis(tt, order, axis=1)[valid]
        hs = np.asarray(h[valid], np.float32)
        if overlap > 0:
            f = x[ts[:, 0]]
            own = (f[:, 0] >= e0[0]) & (f[:, 0] < e1[0]) & (f[:, 1] >= e0[1]) & (f[:, 1] < e1[1])
        else:
            own = pid[ts[:, 0]] == p
        TS.append(ts[own].astype(np.int32))
        HS.append(hs[own])
    return np.concatenate(TS), np.concatenate(HS)


def _area(area):
    """The map definition (``aerial/mapdef.py``; None = AMtown, whose products keep their old folders and names)."""
    from . import mapdef as MD
    return MD.get(area)


def map_dir(map_name: str, half_m: float | None, size: float, margin: float, cfg, area=None) -> str:
    from ..core.engine import map_key
    md = _area(area)
    if md.is_amtown:                                   # md.pieces = PIECES unless the folders are redirected
        key = hashlib.sha1(json.dumps([map_name, float(half_m), float(size), float(margin), map_key(cfg)],
                                      sort_keys=True, default=str).encode()).hexdigest()[:12]
        return f'{md.pieces}/{map_name}_h{int(half_m)}_s{int(size)}_m{int(margin)}_{key}'
    key = hashlib.sha1(json.dumps([md.name, list(md.box_for(half_m)), map_name, float(size), float(margin),
                                   map_key(cfg)], sort_keys=True, default=str).encode()).hexdigest()[:12]
    return f'{md.pieces}/{map_name}_{md.tag(half_m)}_s{int(size)}_m{int(margin)}_{key}'


def box_landmarks(map_name: str, half_m: float | None, area=None) -> np.ndarray:
    """All landmarks of the map box (N, 2), cached as one file (the order of ``maps.build_map``)."""
    md = _area(area)
    path = f'{md.pieces}/landmarks_{map_name}_{md.tag(half_m)}.npy'
    if os.path.exists(path):
        return np.load(path)
    import tomllib
    from . import maps as MP
    from .satmap import REPO
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    x = np.asarray(MP.build_map(map_name, half_m, V, area=area).x, np.float64)
    os.makedirs(md.pieces, exist_ok=True)
    np.save(path + '.tmp.npy', x)
    os.replace(path + '.tmp.npy', path)
    return x


def box_dirs(map_name: str, half_m: float | None, det: str, area=None) -> np.ndarray:
    """Directions of the map landmarks of the box (``satmap.map_dirs``: detector ``det`` at the same points, same
    order as :func:`box_landmarks`), cached as one file."""
    md = _area(area)
    path = f'{md.pieces}/dirs_{map_name}_{md.tag(half_m)}_{det}.npy'
    if os.path.exists(path):
        return np.load(path)
    import tomllib
    from .satmap import REPO, big_points
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    x0 = box_landmarks(map_name, half_m, area)
    x1, d1 = big_points({**V[map_name[4:]], 'det': det}, None if not half_m else half_m / 1000.0, with_dir=True,
                        area=area)
    # the same points in the same order except where a chunk of the detector differs (2026-11-24: one chunk of the
    # +-12.5 km box, 75 against 74 points): exact match by coordinates, NaN (no direction) where there is none
    if x0.shape == x1.shape and np.array_equal(x0, x1):
        d = np.asarray(d1, np.float64)
    else:
        import pandas as pd
        a = pd.DataFrame({'x': x0[:, 0], 'y': x0[:, 1], 'i': np.arange(len(x0))})
        b = pd.DataFrame({'x': x1[:, 0], 'y': x1[:, 1], 'd': np.asarray(d1, np.float64)}).drop_duplicates(['x', 'y'])
        m = a.merge(b, on=['x', 'y'], how='left').sort_values('i')
        d = m['d'].to_numpy()
        hit = a.merge(b.assign(h=1), on=['x', 'y'], how='left').sort_values('i')['h'].notna().to_numpy()
        print(f'box_dirs: {int((~hit).sum())} of {len(x0)} map points without a direction point (NaN)', flush=True)
    os.makedirs(md.pieces, exist_ok=True)
    np.save(path + '.tmp.npy', d)
    os.replace(path + '.tmp.npy', path)
    return d


def piece_dirs(xp: np.ndarray, map_name: str, half_m: float | None, det: str, area=None):
    """Directions of the landmarks ``xp`` (N, 2) of one piece from the chunk files of detector ``det`` that cover
    them (exact match by coordinates, NaN where there is none), or None if a chunk of the box that the piece needs is
    not on disk yet (the extraction of the directions may still run)."""
    import tomllib
    import pandas as pd
    from .queries import det_select
    from .satmap import REPO
    md = _area(area)
    var = {**tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))[map_name[4:]], 'det': det}
    shift = md.shift()
    lo, hi = xp.min(0) + shift, xp.max(0) + shift
    box = set(md.chunk_list(half_m))
    X, D = [], []
    for (i, j) in md.chunk_range(lo, hi):
        if (i, j) not in box:
            continue
        f = f'{md.bigmap}/{det}/{i}_{j}.npz'
        if not os.path.exists(f):
            return None
        z = np.load(f)
        k = det_select(z, var)
        X.append(z['x'][k] - shift)
        D.append(z['dir1'][k])
    a = pd.DataFrame({'x': xp[:, 0], 'y': xp[:, 1], 'i': np.arange(len(xp))})
    b = pd.DataFrame({'x': np.concatenate(X)[:, 0], 'y': np.concatenate(X)[:, 1], 'd': np.concatenate(D)}) \
        .drop_duplicates(['x', 'y'])
    m = a.merge(b, on=['x', 'y'], how='left').sort_values('i')
    return m['d'].to_numpy(np.float64)


def piece_count_set(c0, c1, margin: float, half_m: float | None, variant: str, area=None):
    """The count set of one piece (option of the features work, 2026-11-24: a denser landmark set used only in the
    count): the points of the 'det' variant ``variant`` (with their directions ``dir1``) inside the map box and inside
    the piece core plus ``margin``, read from the chunk files that cover it. None if a needed chunk is missing."""
    import tomllib
    from .queries import det_select
    from .satmap import REPO
    md = _area(area)
    var = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))[variant]
    shift = md.shift()
    w0, w1 = np.asarray(c0, np.float64) - margin, np.asarray(c1, np.float64) + margin
    lo, hi = w0 + shift, w1 + shift
    box = set(md.chunk_list(half_m))
    X, D = [], []
    for (i, j) in md.chunk_range(lo, hi):
        if (i, j) not in box:
            continue
        f = f"{md.bigmap}/{var['det']}/{i}_{j}.npz"
        if not os.path.exists(f):
            return None
        z = np.load(f)
        k = det_select(z, var)
        x = z['x'][k]
        inb = md.in_box(x, half_m)                                                       # big_points' box
        X.append(x[inb] - shift)
        D.append(z['dir1'][k][inb])
    x = np.concatenate(X).reshape(-1, 2) if X else np.zeros((0, 2))
    d = np.concatenate(D) if D else np.zeros(0)
    keep = (x[:, 0] >= w0[0]) & (x[:, 0] < w1[0]) & (x[:, 1] >= w0[1]) & (x[:, 1] < w1[1])
    return x[keep], np.asarray(d[keep], np.float64)


def box_of(map_name: str, half_m: float | None, area=None):
    """The map box (lo, hi) of ``maps.build_map`` for the real larger maps (centre of ``satmap.big_points``, or the
    fixed box of the map area)."""
    if not map_name.startswith('big_'):
        raise ValueError('pieces: the real larger maps (big_*) only')
    md = _area(area)
    if md.is_amtown:
        c = np.array([285.4, 234.6])
        return c - half_m, c + half_m
    e0, n0, e1, n1 = md.box_for(half_m)
    return np.array([e0, n0]), np.array([e1, n1])


def build_piece(x3: np.ndarray, grid: PieceGrid, pid: np.ndarray, p: int, cfg, margin: float, path: str, log=print,
                single=None, overlap: float = 0.0):
    """Build and save piece ``p``. ``single`` = (tuples, hashes) of the single map: the piece takes those whose first
    landmark lies in its core (a check of the method without the differences of the build)."""
    t0 = time.perf_counter()
    c0, c1 = grid.box(p)
    if single is None:
        tu, hs = piece_tuples(x3, pid, p, c0, c1, cfg, overlap=overlap)
    else:
        own = pid[single[0][:, 0]] == p
        tu, hs = single[0][own], single[1][own]
    gid = np.flatnonzero((x3[:, 0] >= c0[0] - margin) & (x3[:, 0] < c1[0] + margin) &
                         (x3[:, 1] >= c0[1] - margin) & (x3[:, 1] < c1[1] + margin)).astype(np.int64)
    if len(tu) and not np.isin(tu, gid).all():
        raise ValueError(f'piece {p}: a triple member lies outside the margin of {margin} m')
    np.savez(path + '.tmp.npz', gid=gid, x=x3[gid, :2], tuples=tu, hashes=hs, c0=c0, c1=c1, p=p, overlap=overlap,
             n_core=int((pid == p).sum()))
    os.replace(path + '.tmp.npz', path)
    log(f'piece {p} {grid.ij(p)}: {int((pid == p).sum())} core landmarks, {len(gid)} with margin, {len(tu)} triples, '
        f'{time.perf_counter() - t0:.1f} s')


# ---- the choose kernel (s2_choose with any number of groups) -----------------------------------------------------
_CHOOSE = r'''
typedef long long i64;
#define TRI_OX (1LL << 21)
#define TRI_OZ (1LL << 11)
// s2_choose of scale.cu (same order, same suppression test) for any number of groups: the bins of both grids in
// vote order (grid 0 first at equal votes), a bin within one cell in x, y, z and one step in heading of a chosen bin
// is skipped. One block; thread 0 walks the bins, all threads test against the chosen ones.
extern "C" __global__ void pc_choose(const i64* __restrict__ v0, const i64* __restrict__ i0, int n0,
                                     const i64* __restrict__ v1, const i64* __restrict__ i1, int n1,
                                     const i64* __restrict__ ub0, const i64* __restrict__ ub1, int groups,
                                     double cell, double ang, double* __restrict__ kc, i64* __restrict__ gkey,
                                     i64* __restrict__ gvotes, int* __restrict__ ngroups)
{
    __shared__ int nk, a, b, keep, done;
    __shared__ double c[4];
    __shared__ i64 full, v;
    const double two_pi = 2 * 3.141592653589793;
    const double lim_c = cell - 1e-9, lim_a = ang - 1e-9;
    if (threadIdx.x == 0) { nk = 0; a = 0; b = 0; }
    __syncthreads();
    while (true) {
        if (threadIdx.x == 0) {
            done = !((a < n0 || b < n1) && nk < groups);
            if (!done) {
                const bool from0 = b >= n1 || (a < n0 && v0[a] >= v1[b]);
                v = from0 ? v0[a] : v1[b];
                full = from0 ? ub0[i0[a]] : ub1[i1[b]];
                const double shift = from0 ? 0.0 : 0.5;
                if (from0) ++a; else ++b;
                const i64 key = full & ~(1LL << 62);
                const i64 kx = ((key >> 40) & ((1LL << 22) - 1)) - TRI_OX, ky = ((key >> 18) & ((1LL << 22) - 1)) - TRI_OX;
                const i64 kz = ((key >> 6) & ((1LL << 12) - 1)) - TRI_OZ, ka = key & 63;
                c[0] = ((double)kx - shift + 0.5) * cell; c[1] = ((double)ky - shift + 0.5) * cell;
                c[2] = ((double)kz - shift + 0.5) * cell; c[3] = ((double)ka - shift + 0.5) * ang;
                keep = 1;
            }
        }
        __syncthreads();
        if (done) break;
        for (int j = threadIdx.x; j < nk; j += blockDim.x) {
            const double* q = kc + 4 * (i64)j;
            double d3 = fabs(c[3] - q[3]);
            d3 = fmin(d3, two_pi - d3);
            if (fabs(c[0] - q[0]) < lim_c && fabs(c[1] - q[1]) < lim_c && fabs(c[2] - q[2]) < lim_c && d3 < lim_a)
                keep = 0;
        }
        __syncthreads();
        if (threadIdx.x == 0 && keep) {
            double* q = kc + 4 * (i64)nk;
            q[0] = c[0]; q[1] = c[1]; q[2] = c[2]; q[3] = c[3];
            gkey[nk] = full; gvotes[nk] = v; ++nk;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *ngroups = nk;
}
'''


_KERNEL = []

# Bin keys of both grids of every candidate (the rule of s2_bins without the twin test: the members of a bin are all
# candidates of the bin that pass the gate, as s2_members) and the first map object of its triple (the filter of the
# regroup). Compiled after scale.cu (fit4, bin_key, S2_SENT, the Tup accessor).
_KEYS = r'''
extern "C" __global__ void pc_keys(const i64* __restrict__ cand, int n, const int* __restrict__ pool,
                                   const double* __restrict__ xq, TUP_ARGS, const double* __restrict__ xm,
                                   double fit_radius, double inv_cell, double inv_ang, int nang,
                                   i64* __restrict__ k0, i64* __restrict__ k1, int* __restrict__ m0)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    TUP_MAKE(tup);
    const i64 c = cand[i];
    const int slot = (int)((c >> 32) & 0xffff);
    const i64 row = c & 0xffffffffLL;
    double tq[4];
    const bool good = fit4(slot, row, pool, xq, tup, xm, tq) <= fit_radius;
    k0[i] = good ? bin_key(tq, 0, inv_cell, inv_ang, nang) : S2_SENT;
    k1[i] = good ? bin_key(tq, 1, inv_cell, inv_ang, nang) : S2_SENT;
    int mm[3];
    tri_objs(tup, row, mm);
    m0[i] = mm[0];
}
'''


def _choose_kernel():
    if not _KERNEL:
        import cupy as cp
        from ..gpu import kernels as K
        from ..gpu import kernels_scale as KS
        from ..gpu.kernels_tri import PERM3
        _KERNEL.append(cp.RawModule(code=_CHOOSE, options=('--std=c++17', '--fmad=false')).get_function('pc_choose'))
        code = K._table('PERM3', PERM3) + KS._CODE + _KEYS
        _KERNEL.append(cp.RawModule(code=code, options=('--std=c++17', '--fmad=false')).get_function('pc_keys'))
    return _KERNEL[0]


def _keys_kernel():
    _choose_kernel()
    return _KERNEL[1]


def _launch(fn, grid: int, block: int, *args):
    import cupy as cp
    import torch
    from ..gpu.kernels import _arg
    with cp.cuda.Stream.from_external(torch.cuda.current_stream()):
        fn((max(int(grid), 1),), (int(block),), tuple(_arg(a) for a in args))


def cand_keys(be, cand, pool, x):
    """(k0, k1, m0): bin keys of both grids (S2_SENT if the candidate fails the gate) and first map object."""
    import torch
    from ..gpu.kernels import _blocks, f64, i32
    cfg = be.cfg
    n = len(cand)
    k0 = torch.empty(n, dtype=torch.int64, device=cand.device)
    k1 = torch.empty(n, dtype=torch.int64, device=cand.device)
    m0 = torch.empty(n, dtype=torch.int32, device=cand.device)
    _launch(_keys_kernel(), _blocks(n, 128), 128, cand, i32(n), pool, x, *be.grid.tup, be.xm, f64(cfg.fit_radius),
            f64(1.0 / float(cfg.vote_cell)), f64(1.0 / be.ang_step), i32(be.n_ang), k0, k1, m0)
    return k0, k1, m0


def choose(ub0, v0, ub1, v1, L: int, cell: float, ang: float, order: str = 'stable'):
    """Up to ``L`` chosen bins (keys with the grid bit, votes) in choose order. ``order``: 'topk' (the engine:
    torch.topk of 4 L votes per grid) or 'stable' (sorted, equal votes by bin key)."""
    import cupy as cp
    import torch
    from ..gpu.kernels import _arg, f64, i32
    dev = ub0.device
    tops = []
    for v in (v0, v1):
        k = min(4 * L, len(v))
        if order == 'topk':
            t = torch.topk(v, k)
            tops.append((t.values.contiguous(), t.indices.contiguous()))
        else:
            vs, ix = torch.sort(v, descending=True, stable=True)
            tops.append((vs[:k].contiguous(), ix[:k].contiguous()))
    kc = torch.empty((L, 4), dtype=torch.float64, device=dev)
    gkey = torch.full((L,), -1, dtype=torch.int64, device=dev)
    gvotes = torch.zeros(L, dtype=torch.int64, device=dev)
    ng = torch.zeros(1, dtype=torch.int32, device=dev)
    args = (tops[0][0], tops[0][1], i32(len(tops[0][0])), tops[1][0], tops[1][1], i32(len(tops[1][0])), ub0, ub1,
            i32(L), f64(cell), f64(ang), kc, gkey, gvotes, ng)
    fn = _choose_kernel()
    stream = torch.cuda.current_stream()
    with cp.cuda.Stream.from_external(stream):
        fn((1,), (256,), tuple(_arg(a) for a in args))
    n = int(ng.item())
    return gkey[:n], gvotes[:n]


def _lattice(keys):
    """Bin centres in half cells (x, y, z, heading; int64): grid 0 at odd, grid 1 at even values."""
    import torch
    g = (keys >> 62) & 1
    key = keys & ~(1 << 62)
    m22 = (1 << 22) - 1
    par = 1 - g
    return torch.stack([2 * (((key >> 40) & m22) - (1 << 21)) + par, 2 * (((key >> 18) & m22) - (1 << 21)) + par,
                        2 * (((key >> 6) & 4095) - (1 << 11)) + par, 2 * (key & 63) + par], 1)


def choose_lattice(ub0, v0, ub1, v1, L: int, nang: int, order: str = 'stable'):
    """``choose`` without the sequential walk: the same bins in the same order. Two bin centres are closer than one
    cell (heading: one step, circular) in every number iff they differ by at most one half cell, so the test of
    s2_choose is an integer test on the half-cell lattice; the greedy rule (a bin is skipped if a KEPT earlier bin is
    near) is the fixed point of keep[j] = not any(keep[i] and near(i, j), i < j), reached by iteration (each round
    fixes at least the next bin of the order)."""
    import torch
    vals, keys, grid, pos = [], [], [], []
    for g, (ub, v) in enumerate(((ub0, v0), (ub1, v1))):
        k = min(4 * L, len(v))
        if order == 'topk':
            t = torch.topk(v, k)
            vs, ix = t.values, t.indices
        else:                                          # votes descending, equal votes by bin index (= key order)
            comp = (v << 32) | ((1 << 32) - 1 - torch.arange(len(v), device=v.device))
            ix = (((1 << 32) - 1) - (torch.topk(comp, k).values & ((1 << 32) - 1)))
            vs = v[ix]
        vals.append(vs)
        keys.append(ub[ix])
        grid.append(torch.full((k,), g, dtype=torch.int64, device=v.device))
        pos.append(torch.arange(k, device=v.device))
    vals, keys, grid, pos = (torch.cat(a) for a in (vals, keys, grid, pos))
    # merge order of s2_choose: votes descending, grid 0 first at equal votes, then the position in its list
    o = torch.argsort((-vals) * (2 * (8 * L + 1)) + grid * (8 * L + 1) + pos)
    vals, keys = vals[o], keys[o]
    n = len(keys)
    P = _lattice(keys).to(torch.int32)
    col = torch.arange(n, device=keys.device)
    parts = []
    for r0 in range(0, n, 1024):                       # the near pairs (i < j), in blocks of rows (memory)
        Pr = P[r0:r0 + 1024]
        near = col[None, :] > (col[r0:r0 + len(Pr)])[:, None]
        for d in range(3):
            near &= (Pr[:, None, d] - P[None, :, d]).abs() <= 1
        da = (Pr[:, None, 3] - P[None, :, 3]).abs()
        near &= torch.minimum(da, 2 * nang - da) <= 1
        ij = torch.nonzero(near)
        ij[:, 0] += r0
        parts.append(ij)
    ij = torch.cat(parts)                              # few
    keep = torch.ones(n, dtype=torch.bool, device=keys.device)
    if len(ij):
        i, j = ij[:, 0], ij[:, 1]
        for _ in range(n + 1):
            sup = torch.zeros(n, dtype=torch.bool, device=keys.device)
            sup[j[keep[i]]] = True
            new = ~sup
            if torch.equal(new, keep):
                break
            keep = new
    idx = torch.nonzero(keep)[:L, 0]
    return keys[idx].contiguous(), vals[idx].contiguous()


def _member(k, sorted_keys):
    """k (n,) in sorted_keys (m,) (torch.isin by a binary search)."""
    import torch
    at = torch.searchsorted(sorted_keys, k).clamp_(max=len(sorted_keys) - 1)
    return sorted_keys[at] == k


def bin_centres(keys, cell: float, ang: float):
    """(n, 4) centres (x, y, z, heading) of bin keys with the grid bit (torch, float64)."""
    import torch
    g = (keys >> 62) & 1
    key = keys & ~(1 << 62)
    m22 = (1 << 22) - 1
    kx = ((key >> 40) & m22) - (1 << 21)
    ky = ((key >> 18) & m22) - (1 << 21)
    kz = ((key >> 6) & 4095) - (1 << 11)
    ka = key & 63
    sh = g.double() * 0.5
    return torch.stack([(kx.double() - sh + 0.5) * cell, (ky.double() - sh + 0.5) * cell,
                        (kz.double() - sh + 0.5) * cell, (ka.double() - sh + 0.5) * ang], 1)


def near_truth(c, t_true, head_true: float, cell: float, ang: float):
    """Bins (centres c) within one cell in x, y and one step in heading of the true pose (evaluation only)."""
    import torch
    d = torch.remainder(c[:, 3] - head_true, 2 * math.pi)
    d = torch.minimum(d, 2 * math.pi - d)
    return ((c[:, 0] - t_true[0]).abs() <= cell) & ((c[:, 1] - t_true[1]).abs() <= cell) & (d <= ang)


# ---- the count with the direction test, on the GPU ------------------------------------------------------------------
class GpuCount:
    """``aerial/tri_gpu.DirCount`` (the features work, option of 2026-11-23) for many poses at once on the GPU: per
    pose, each query object takes its nearest map object within the count radius among those whose direction agrees
    (query direction turned by the pose heading against the map direction, modulo the period, within ``tol``; NaN =
    no direction, always agrees), ties by map index; each map object keeps one query object; the count is the number
    of matched map objects. ``tol = None``: the geometric count. float64 (as DirCount)."""

    def __init__(self, xm: np.ndarray, mdir, radius: float, period: float):
        import torch
        self.r, self.period = float(radius), float(period)
        self.cs = 2 * self.r
        xy = np.asarray(xm, np.float64)[:, :2]
        self.lo = xy.min(0) - self.cs
        ij = np.floor((xy - self.lo) / self.cs).astype(np.int64)
        self.n = ij.max(0) + 2
        cid = ij[:, 0] * self.n[1] + ij[:, 1]
        order = np.argsort(cid, kind='stable')
        cnt = np.bincount(cid, minlength=int(self.n[0] * self.n[1]))
        self.K = int(cnt.max())
        dev = 'cuda'
        self.obj = torch.as_tensor(order, device=dev)
        self.start = torch.as_tensor(np.cumsum(cnt) - cnt, device=dev)
        self.cnt = torch.as_tensor(cnt.astype(np.int64), device=dev)
        self.xy = torch.as_tensor(xy, device=dev)
        self.mdir = None if mdir is None else torch.as_tensor(np.asarray(mdir, np.float64), device=dev)
        self.M = len(xy)

    def count(self, R, t, xq, qdir=None, tol=None, chunk: int = 128):
        """R (G, 3, 3), t (G, 3) numpy or torch; xq (N, 3) torch; qdir (N,) torch or None. Returns (G,) numpy."""
        import torch
        dev = self.xy.device
        R = torch.as_tensor(np.asarray(R, np.float64) if not torch.is_tensor(R) else R, device=dev).reshape(-1, 3, 3)
        t = torch.as_tensor(np.asarray(t, np.float64) if not torch.is_tensor(t) else t, device=dev).reshape(-1, 3)
        out = []
        for s in range(0, len(R), chunk):
            out.append(self._count(R[s:s + chunk], t[s:s + chunk], xq, qdir, tol))
        return torch.cat(out).cpu().numpy() if out else np.zeros(0, np.int64)

    def _count(self, R, t, xq, qdir, tol):
        import torch
        G, N = len(R), len(xq)
        p = torch.einsum('gij,nj->gni', R, xq)[..., :2] + t[:, None, :2]           # (G, N, 2)
        lo = torch.as_tensor(self.lo, device=p.device)
        b = torch.floor((p - self.r - lo) / self.cs).long()
        nx, ny = int(self.n[0]), int(self.n[1])
        k = torch.arange(max(self.K, 1), device=p.device)
        objs, oks = [], []
        for a in (0, 1):
            for c in (0, 1):
                cx, cy = b[..., 0] + a, b[..., 1] + c
                inside = (cx >= 0) & (cx < nx) & (cy >= 0) & (cy < ny)
                cid = torch.where(inside, cx * ny + cy, torch.zeros_like(cx))
                st, ct = self.start[cid], torch.where(inside, self.cnt[cid], torch.zeros_like(cid))
                idx = (st[..., None] + k).clamp_(max=self.M - 1)
                objs.append(self.obj[idx])
                oks.append(k < ct[..., None])
        o = torch.cat(objs, -1)                                                     # (G, N, 4K)
        ok = torch.cat(oks, -1)
        d2 = ((self.xy[o] - p[:, :, None, :]) ** 2).sum(-1)
        ok &= d2 <= self.r * self.r
        if tol is not None and qdir is not None and self.mdir is not None:
            head = torch.atan2(R[:, 1, 0], R[:, 0, 0])
            md = self.mdir[o]
            d = torch.remainder(qdir[None, :, None] + head[:, None, None] - md, self.period)
            d = torch.minimum(d, self.period - d)
            ok &= torch.isnan(md) | torch.isnan(qdir)[None, :, None] | (d <= tol)
        d2 = torch.where(ok, d2, torch.full_like(d2, float('inf')))
        dmin = d2.min(-1).values
        has = torch.isfinite(dmin)
        big = torch.full_like(o, self.M)
        m = torch.where(ok & (d2 == dmin[..., None]), o, big).min(-1).values          # nearest, ties by index
        g = torch.arange(G, device=p.device)[:, None].expand(G, N)
        key = (g * (self.M + 1) + m)[has]
        u = torch.unique(key)
        return torch.bincount(u // (self.M + 1), minlength=G)


# ---- one piece on the GPU ----------------------------------------------------------------------------------------
class PieceEngine:
    """The engine of one piece: the stop list, the backend (in-place lookup, compact pipeline), the chance table."""

    def __init__(self, x: np.ndarray, tuples: np.ndarray, hashes: np.ndarray, cfg, map_select: dict | None = None,
                 gid: np.ndarray | None = None, chance: bool = True, warmup: bool = False, mdir=None,
                 count_x: np.ndarray | None = None, count_dir: np.ndarray | None = None):
        from ..core.decision import chance_table
        from ..core.tuples import select_map_tuples
        from ..gpu.backend_tri import TripleBackend
        from ..gpu.lookup_inplace import parse_spec
        t0 = time.perf_counter()
        self.cfg = cfg
        self.select = None
        if map_select and len(tuples):
            rows, self.select = select_map_tuples(tuples, hashes, map_select, cfg.hash_radius)   # global ids
            tuples, hashes = tuples[rows], hashes[rows]
        if gid is not None:                            # global ids -> rows of this piece
            tuples = np.searchsorted(gid, tuples).astype(np.int32)
        self.gid = gid
        self.n_tuples = len(tuples)
        self.xm = lift(x)
        # option (agent key, 2026-11-24): extra['lookup'], e.g. 'inplace:sub=1,fmt=f32' (stored descriptors, sub-cells)
        self.backend = TripleBackend(self.xm, tuples, hashes, cfg,
                                     lookup=parse_spec(str(cfg.extra.get('lookup', 'inplace:fmt=none'))))
        self.map_bytes = int(self.xm.nbytes + 12 * len(tuples))
        # option count set (features work): a second, denser landmark set used only in the count, its chance table
        # and its local term; the triples, votes and groups use the landmarks above
        self.count_set = count_x is not None
        cx = lift(count_x) if self.count_set else self.xm
        self.chance = chance_table(cx, float(cfg.count_radius)) if chance else None
        # cells of the map objects for the regroup filter (cell id of every object on the GPU)
        import torch
        self.fcell = 20.0
        self.flo = self.xm[:, :2].min(0) - 1.0
        ij = np.floor((self.xm[:, :2] - self.flo) / self.fcell).astype(np.int64)
        self.fn = ij.max(0) + 1
        self.objcell = torch.as_tensor((ij[:, 0] * self.fn[1] + ij[:, 1]).astype(np.int32), device='cuda')
        # direction options of the features work (2026-11-23; off by default): filter of the candidates (backend),
        # count with the direction test (GpuCount); map directions per piece landmark (radians, NaN = none)
        ex = cfg.extra
        self.dir_period = math.radians(float(ex.get('dir_period_deg', 180.0)))
        self.dir_filter = float(ex.get('dir_filter_deg', 0.0) or 0.0)
        self.dir_count = float(ex.get('dir_count_deg', 0.0) or 0.0)
        if (self.dir_filter > 0 or self.dir_count > 0) and mdir is None:
            raise ValueError('the direction options need the map directions')
        if self.dir_filter > 0:
            self.backend.set_directions(mdir, self.dir_filter, math.degrees(self.dir_period))
            if ex.get('dir_key'):                      # option (agent key, 2026-11-24): the directions in the key
                self.backend.set_dir_key(str(ex['dir_key']), float(ex.get('dir_key_deg', 0.0) or 0.0))
        if self.count_set:
            self.counter = GpuCount(cx, count_dir, float(cfg.count_radius), self.dir_period)
        else:
            self.counter = GpuCount(self.xm, mdir, float(cfg.count_radius), self.dir_period) if self.dir_count > 0 else None
        if warmup:
            self.backend.warmup(compact=True)
        torch.cuda.empty_cache()                       # the build's temporaries back to the shared GPU (agent key)
        self.load_s = time.perf_counter() - t0

    def cell_mask(self, centres: np.ndarray, D: float, local: bool = False):
        """(cells,) bool on the GPU: the filter cells within D of one of the centres (x, y), conservatively (cell
        centre within D plus half the cell diagonal).

        ``local`` (option, off by default; agent "speed", 2026-11-26): the same test on the cells of a square around
        each centre only (side 2 r plus 4 cells: every cell whose centre is within r lies inside it), all centres in
        one set of kernels instead of a test of every cell of the piece per 16 centres. The test is the same float64
        expression on the same cell centres, so the mask is the same."""
        import torch
        nx, ny = int(self.fn[0]), int(self.fn[1])
        r = D + self.fcell * 0.7072
        if not hasattr(self, '_cc'):
            ci = self.flo[0] + (np.arange(nx) + 0.5) * self.fcell
            cj = self.flo[1] + (np.arange(ny) + 0.5) * self.fcell
            self._cc = (torch.as_tensor(np.repeat(ci, ny), device='cuda'), torch.as_tensor(np.tile(cj, nx), device='cuda'))
        cen = np.asarray(centres, np.float64).reshape(-1, 2)
        c = torch.as_tensor(cen, device='cuda')
        m = torch.zeros(nx * ny, dtype=torch.bool, device='cuda')
        if local:
            k = int(math.ceil(2 * r / self.fcell)) + 4
            i0 = np.floor((cen[:, 0] - r - self.flo[0]) / self.fcell - 0.5).astype(np.int64) - 1
            j0 = np.floor((cen[:, 1] - r - self.flo[1]) / self.fcell - 0.5).astype(np.int64) - 1
            d = np.arange(k)
            ii = i0[:, None, None] + d[None, :, None] + np.zeros((1, 1, k), np.int64)          # (n, k, k)
            jj = j0[:, None, None] + d[None, None, :] + np.zeros((1, k, 1), np.int64)
            inb = (ii >= 0) & (ii < nx) & (jj >= 0) & (jj < ny)
            cid = torch.as_tensor((np.clip(ii, 0, nx - 1) * ny + np.clip(jj, 0, ny - 1))[inb], device='cuda')
            own = torch.as_tensor(np.nonzero(inb)[0], device='cuda')                            # centre of each test
            hit = ((self._cc[0][cid] - c[own, 0]) ** 2 + (self._cc[1][cid] - c[own, 1]) ** 2) <= r * r
            m[cid[hit]] = True
            return m
        for k in range(0, len(c), 16):
            cc = c[k:k + 16]
            m |= (((self._cc[0][None] - cc[:, :1]) ** 2 + (self._cc[1][None] - cc[:, 1:]) ** 2) <= r * r).any(0)
        return m

    @classmethod
    def from_file(cls, path: str, cfg, map_select=None, mdir_all=None, mdir_piece=None, count=None, **kw):
        z = np.load(path)
        md = mdir_piece if mdir_piece is not None else (None if mdir_all is None else mdir_all[z['gid']])
        pe = cls(z['x'], z['tuples'], z['hashes'], cfg, map_select, gid=z['gid'], mdir=md,
                 count_x=None if count is None else count[0], count_dir=None if count is None else count[1], **kw)
        pe.c0, pe.c1, pe.p = z['c0'], z['c1'], int(z['p'])
        return pe

    def free(self):
        import torch
        del self.backend
        torch.cuda.empty_cache()


def _verify(pe, x, pool, cand, ok, gk, N: int, mem=None, cid=None, D: float = 0.0, local_mask: bool = False):
    """Members, pooled fit, regroup, count and final fit of the bins ``gk`` (at most 64), as ``run_compact``.
    Compacted lists (same result, the stages do not depend on the order of the candidates): ``mem`` the candidates
    of the chosen bins (rows of cand), ``cid`` the filter cell of the first map object of every candidate; the regroup
    then sees only the candidates whose first map object lies within ``D`` (largest query radius plus the regroup
    radius) of a group position: a candidate outside cannot fit the group pose within the regroup radius.
    Returns (out (G, 27) numpy, regroup votes (G,) numpy, matches, sizes (members list, regroup list))."""
    import torch
    from ..gpu import kernels_scale as KS
    from ..gpu import kernels_tri as KT
    be = pe.backend
    cfg, opt = be.cfg, be.opt
    G = len(gk)
    ng = torch.tensor([G], dtype=torch.int32, device=x.device)
    inv_cell, inv_ang = 1.0 / float(cfg.vote_cell), 1.0 / be.ang_step
    cm, om = (cand, ok) if mem is None else (cand[mem], ok[mem])
    mcap = max(1, min(len(cm), be.member_cap))
    gpose = None
    while True:
        pairs, cnt1 = KS.members(cm, om, pool, x, be.grid.tup, be.xm, inv_cell, inv_ang, be.n_ang, gk, ng, mcap)
        bestq, bestm = KT.best(pairs, G, N, len(be.xm))
        gpose = KT.group_pool(pairs, bestq, bestm, ng, G, x, be.xm, be.radii)
        c1 = int(cnt1.item())
        if c1 > 3 * mcap:
            mcap = c1 // 3 + 1
            continue
        break
    if cid is None:
        cr, orr = cand, ok
    else:
        gp = gpose.cpu().numpy()
        use = gp[:, 0] >= 3
        sel = pe.cell_mask(gp[use][:, 10:12], D, local_mask)[cid] if use.any() else \
            torch.zeros(len(cand), dtype=torch.bool, device=cand.device)
        cr, orr = cand[sel], ok[sel]
    rcap = max(1, min(len(cr), be.member_cap))
    while True:
        pairs, gvotes, cnt2 = KS.regroup(cr, orr, pool, x, be.grid.tup, be.xm, gpose, ng, float(opt['regroup']), be.T,
                                         G, rcap)
        c2 = int(cnt2.item())
        if c2 > rcap:                                  # member tables too small: once more with room for all
            rcap = c2 + 1
            continue
        break
    bestq, bestm = KT.best(pairs, G, N, len(be.xm))
    gout, matches = KT.group_solve(pairs, bestq, bestm, ng, G, x, be.xm, be.objects, be.radii,
                                   float(cfg.final_radius or 0.0))
    return gout.cpu().numpy(), gvotes.cpu().numpy(), matches, (len(cm), len(cr))


def _oracle_count(pe, x, pool, cand, ok, R3, t3, N: int, cid=None, D: float = 0.0, counter=None, qdir=None, tol=None,
                  xcount=None):
    """Count of the engine's pooled and final fit started from the TRUE pose (oracle, evaluation only): every
    candidate whose three pairs fit the true pose within the regroup radius is a member (``regroup`` with one group
    at the true pose), then ``group_solve`` (pooled fit, count, final fit). Returns (pairs, count, t, heading)."""
    import torch
    from ..gpu import kernels_scale as KS
    from ..gpu import kernels_tri as KT
    be = pe.backend
    cfg, opt = be.cfg, be.opt
    ng = torch.tensor([1], dtype=torch.int32, device=x.device)
    gpose = torch.as_tensor(np.r_[99.0, np.asarray(R3, np.float64).ravel(), np.asarray(t3, np.float64)][None],
                            device=x.device).contiguous()
    if cid is not None:
        sel = pe.cell_mask(np.asarray(t3)[None, :2], D)[cid]
        cand, ok = cand[sel], ok[sel]
    mcap = max(1, min(len(cand), be.member_cap))
    while True:
        pairs, gvotes, cnt2 = KS.regroup(cand, ok, pool, x, be.grid.tup, be.xm, gpose, ng, float(opt['regroup']), be.T,
                                         1, mcap)
        c = int(cnt2.cpu().numpy()[0])
        if c > mcap:
            mcap = c + 1
            continue
        break
    if c < 1:
        return 0, 0, np.full(3, np.nan), np.nan
    bestq, bestm = KT.best(pairs, 1, N, len(be.xm))
    gout, _ = KT.group_solve(pairs, bestq, bestm, ng, 1, x, be.xm, be.objects, be.radii, float(cfg.final_radius or 0.0))
    o = gout.cpu().numpy()[0]
    R = o[15:24].reshape(3, 3)
    cnt = int(o[1])
    if counter is not None:                            # count with the direction test at the pooled pose
        cnt = int(counter.count(o[3:12].reshape(1, 3, 3), o[12:15].reshape(1, 3), x if xcount is None else xcount,
                                qdir, tol)[0])
    return int(o[0]), cnt, o[24:27].copy(), float(math.atan2(R[1, 0], R[0, 0]))


def query_sig(be) -> tuple:
    """What the query side of :class:`QuerySide` depends on besides the query: the query triples (cap, neighbours,
    tag weight), the descriptors (order slack) and the code ranges of the direction key (its specs and radius)."""
    cfg = be.cfg
    key = None
    if be.akey is not None:
        key = (repr(be.akey.key.specs), float(be.akey.key.radius), bool(be.akey_dir))
    return (int(be.cap), int(cfg.take), int(cfg.extra.get('query_take', 0) or 0), float(cfg.order_slack),
            be.query_tag is None, float(be.tag_weight), key)


class QuerySide:
    """The query side of one query: the query points on the GPU, the query triples (``be.pool``), their descriptors,
    the code ranges of the direction key, the query directions and the count-set tensors. None of these depends on
    the map: the triples and the descriptors depend on the query and the config, the code ranges on the key spec
    (config only); :func:`query_sig` lists what they depend on.

    ``run_piece`` builds one for every piece by default (the behaviour of the stored runs). Option (off by default;
    agent "speed", 2026-11-26, docs/sat_scaling.md section 9): build it once per query and pass it to every piece
    (``run_piece(query=...)``); the same tensors enter every stage, so the groups are the same. ``ms``: its time."""

    def __init__(self, be, x_np: np.ndarray, qdir=None, count_q=None, sync: bool = True):
        import torch
        if sync:                                       # ms is the time of this step only with sync
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.sig = query_sig(be)
        x = be.upload(np.asarray(x_np, np.float64))
        self.x = x
        self.pool, self.ntup = be.pool(x)
        self.h, self.good = be.descriptors(x, self.pool, self.ntup)
        self.qd = None if qdir is None else torch.as_tensor(np.asarray(qdir, np.float64), device=x.device)
        self.qd32 = None if self.qd is None else self.qd.float().contiguous()
        self.rng = None                                # code ranges of the direction key (the lookup of be.lookup)
        if be.akey is not None and be.akey_dir:
            if self.qd32 is None:
                raise ValueError('the direction key needs the query directions')
            self.rng = be.akey.key.probe_ranges(x, self.pool[:(len(self.good) + 5) // 6],
                                                self.qd32.reshape(-1, 1))[:len(self.good)]
        self.xcnt = self.qcnt = None                   # the count set of the query (option of the features work)
        if count_q is not None:
            self.xcnt = torch.as_tensor(lift(count_q[0]), device=x.device)          # not be.upload: one pinned buffer
            self.qcnt = torch.as_tensor(np.asarray(count_q[1], np.float64), device=x.device)
        if sync:
            torch.cuda.synchronize()
        self.ms = (time.perf_counter() - t0) * 1e3

    def nbytes(self) -> int:
        import torch
        return int(sum(t.numel() * t.element_size() for t in (self.x, self.pool, self.ntup, self.h, self.good, self.qd,
                                                            self.qd32, self.rng, self.xcnt, self.qcnt)
                       if torch.is_tensor(t)))


def run_piece(pe: PieceEngine, x_np: np.ndarray, B: int, order: str = 'stable', prefixes=(8, 32, 128, 512),
              truth=None, oracle_count: bool = False, compact: bool = True, chooser: str = 'lattice',
              qdir: np.ndarray | None = None, n_running: int = 32, count_q=None, batch: int = BATCH,
              terms: bool = True, query: QuerySide | None = None, local_mask: bool = False,
              stage_ms: dict | None = None) -> dict:
    """One query on one piece: all candidates, both vote grids, ``B`` chosen bins verified in batches of 64.
    ``truth`` = (R_true (2, 2), t_true (2,)) for the oracle numbers (never used by the method's steps): the votes of
    the true bin (the best bin within one cell and one heading step of the truth), the number of bins with more votes,
    the position of the first chosen bin near the truth; with ``oracle_count`` the count of the fit started from the
    true pose. Returns numbers and per-group arrays (choose order).

    Options (agent "speed", 2026-11-26; off by default; the groups do not change):
    - ``terms=False``: the decision terms of today's rule are not computed (the chance and the local term of the top
      group of every prefix, the running tops: ``top*`` and ``rt_*`` stay -1 / NaN / 0). The tail order of the lists
      does not read them. The chance table of the piece is then not needed either (``PieceEngine(chance=False)``).
    - ``query``: the query side made once for this query (:class:`QuerySide`, built with any piece of the same
      config); ``qdir`` and ``count_q`` are then not read. ``ms`` then does not hold the query side (``query.ms``).
    - ``local_mask``: the cell mask of the regroup filter tests only the cells near each group
      (``PieceEngine.cell_mask(local=True)``; the same mask).
    - ``stage_ms``: a dict; the time of every stage (ms) is added to it, with a synchronisation after each stage
      (measurement only; about 2% slower)."""
    import torch
    from ..core.decision import NFA_SHIFTS, chance_at
    from ..gpu import kernels_scale as KS
    from ..gpu.kernels_tri import shift_counts
    be = pe.backend
    cfg, opt = be.cfg, be.opt
    N = len(x_np)
    out = dict(n=N, candidates=0, fits=0, bins=0, chosen=0, ms=0.0, ms_vote=0.0, ms_choose=0.0, ms_verify=0.0,
               gpu_peak=0.0, g_count=np.zeros(0, np.int64), g_votes=np.zeros(0, np.int64), g_pairs=np.zeros(0, np.int64),
               g_t=np.zeros((0, 3)), g_head=np.zeros(0), g_bvotes=np.zeros(0, np.int64), g_key=np.zeros(0, np.int64),
               top=np.full(len(prefixes), -1), top_p=np.full(len(prefixes), np.nan),
               top_shc=np.zeros((len(prefixes), len(NFA_SHIFTS)), np.int64),
               votes_true=0, n_more=-1, rank_chosen=-1, oc_pairs=-1, oc_count=-1, oc_t=np.full(3, np.nan),
               oc_head=np.nan, count_at_true=-1, n_members_list=0, n_regroup_list=0, candidates_dir=-1,
               g_count_geo=np.zeros(0, np.int64), rt_idx=np.full(n_running, -1), rt_p=np.full(n_running, np.nan),
               rt_shc=np.zeros((n_running, len(NFA_SHIFTS)), np.int64))
    if N < max(int(opt['min_landmarks']), 4) or be.T == 0:
        return out
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    tl = [t0]

    def tick(name):                                    # stage timers (option stage_ms)
        if stage_ms is not None:
            torch.cuda.synchronize()
            t = time.perf_counter()
            stage_ms[name] = stage_ms.get(name, 0.0) + (t - tl[0]) * 1e3
            tl[0] = t
    use_dir = pe.dir_filter > 0 or pe.dir_count > 0
    if query is None:                                  # the query side, made for this piece (default)
        qs = QuerySide(be, x_np, qdir if use_dir else None, count_q if pe.count_set else None, sync=False)
    else:                                              # option: made once for the query
        if query.sig != query_sig(be):
            raise ValueError('run_piece: the query side was made with another configuration')
        qs = query
    x, pool, h, good = qs.x, qs.pool, qs.h, qs.good
    qd = qs.qd if use_dir else None
    tol = math.radians(pe.dir_count) if use_dir and pe.dir_count > 0 else None
    tick('query')
    if be.akey is None:
        cand, n_all = be.grid.candidates(h, good, None, nper=6)
    else:                                              # option: the attribute key of the lookup (agent key)
        be.qdir = qs.qd32
        if qs.rng is None:                             # attribute key with qattr: be.lookup makes the code ranges
            cand, n_all = be.lookup(h, good, pool, x, None)
        else:                                          # the steps of be.lookup with the code ranges of the query side
            cand, n_all = be.akey.candidates(h, good, qs.rng, None, nper=6)
    del h, good
    out['candidates'] = int(n_all)
    tick('lookup')
    xcnt, qcnt = x, qd                                  # the query landmarks that count (option: the count set)
    if pe.count_set:
        xcnt, qcnt = qs.xcnt, qs.qcnt
    if pe.dir_filter > 0:                              # option: direction test of the candidates (features work)
        be.qdir = qs.qd32
        cand = KS.dir_filter(cand, pool, x, be.grid.tup, be.xm, be.qdir, be.mdir, be.dir_period, be.dir_tol)
        out['candidates_dir'] = len(cand)
    tick('dirtest')
    n = len(cand)
    if not n:
        out['ms'] = (time.perf_counter() - t0) * 1e3
        return out
    ok = torch.empty(n, dtype=torch.int32, device=x.device)
    nfits = torch.zeros(1, dtype=torch.int64, device=x.device)
    inv_cell, inv_ang = 1.0 / float(cfg.vote_cell), 1.0 / be.ang_step
    (ub0, v0), (ub1, v1) = [KS.grid_votes(cand, ok, nfits, g, g == 1, pool, x, be.grid.tup, be.xm,
                                          float(cfg.fit_radius), inv_cell, inv_ang, be.n_ang) for g in (0, 1)]
    out['fits'] = int(nfits.item())
    out['bins'] = len(ub0) + len(ub1)
    tick('vote')
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    out['ms_vote'] = (t1 - t0) * 1e3
    if not len(ub0):
        out['ms'] = (t1 - t0) * 1e3
        return out
    cell, ang = float(cfg.vote_cell), be.ang_step
    if chooser == 'lattice':
        gkey, gv = choose_lattice(ub0, v0, ub1, v1, B, be.n_ang, order)
    elif chooser == 'check':                           # both, must agree
        gkey, gv = choose_lattice(ub0, v0, ub1, v1, B, be.n_ang, order)
        k2, v2 = choose(ub0, v0, ub1, v1, B, cell, ang, order)
        if not (torch.equal(gkey, k2) and torch.equal(gv, v2)):
            raise AssertionError('choose_lattice differs from the choose kernel')
    else:
        gkey, gv = choose(ub0, v0, ub1, v1, B, cell, ang, order)
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    out['ms_choose'] = (t2 - t1) * 1e3
    tl[0] = t2
    if stage_ms is not None:
        stage_ms['choose'] = stage_ms.get('choose', 0.0) + (t2 - t1) * 1e3
    G = len(gkey)
    outs, vts = [], []
    mem = cid = None
    D = float(np.sqrt((np.asarray(x_np, np.float64) ** 2).sum(1)).max()) + float(opt['regroup']) + 1e-6
    if compact:
        k0, k1, m0 = cand_keys(be, cand, pool, x)
        gs = torch.sort(gkey).values
        mem = torch.nonzero(_member(k0, gs) | _member(k1, gs))[:, 0]
        del k0, k1
        cid = pe.objcell[m0.long()]
        del m0
    tick('memlist')
    nm = nr = 0
    if not 1 <= batch <= 255:
        raise ValueError("batch: 1 to 255 groups")
    for s in range(0, G, batch):
        o, v, _, (a_, b_) = _verify(pe, x, pool, cand, ok, gkey[s:s + batch].contiguous(), N, mem, cid, D,
                                    local_mask)
        nm, nr = nm + a_, nr + b_
        outs.append(o)
        vts.append(v)
    go = np.concatenate(outs) if outs else np.zeros((0, 27))
    t3 = time.perf_counter()
    out['ms_verify'] = (t3 - t2) * 1e3
    tick('verify')
    out['n_members_list'], out['n_regroup_list'] = nm, nr
    cnt, vts = go[:, 1].astype(np.int64), np.concatenate(vts).astype(np.int64) if vts else np.zeros(0, np.int64)
    cnt_geo = cnt.copy()
    if pe.counter is not None and G:                   # option: the count with the direction test (pooled poses)
        cnt = pe.counter.count(go[:, 3:12].reshape(-1, 3, 3), go[:, 12:15], xcnt, qcnt, tol).astype(np.int64)
    pfac = min(1.0, 2 * tol / pe.dir_period) if tol is not None else 1.0   # chance of a direction agreement
    R = go[:, 15:24].reshape(-1, 3, 3)
    out.update(chosen=G, g_count=cnt, g_votes=vts, g_pairs=go[:, 0].astype(np.int64), g_t=go[:, 24:27].copy(),
               g_head=np.arctan2(R[:, 1, 0], R[:, 0, 0]), g_bvotes=gv.cpu().numpy(), g_key=gkey.cpu().numpy(),
               g_count_geo=cnt_geo)
    tick('count')
    if not terms:                                      # option: no decision terms of today's rule
        out['ms'] = (time.perf_counter() - t0) * 1e3
        out['gpu_peak'] = torch.cuda.max_memory_allocated() / 2 ** 20
        _oracle(out, pe, truth, oracle_count, ub0, v0, ub1, v1, gkey, cell, ang, x, pool, cand, ok, N, cid, D, xcnt,
                qcnt, tol)
        del cand, ok, ub0, v0, ub1, v1, pool, x, cid, mem
        return out

    def local_term(top):
        if not (bool(opt.get('nfa_local', False)) and cnt[top] > 0):
            return np.zeros(len(NFA_SHIFTS), np.int64)
        if pe.counter is not None:
            Rp = np.repeat(go[top, 3:12].reshape(1, 3, 3), len(NFA_SHIFTS), 0)
            tp = go[top, 12:15][None] + np.c_[NFA_SHIFTS, np.zeros(len(NFA_SHIFTS))]
            return pe.counter.count(Rp, tp, xcnt, qcnt, tol)
        return shift_counts(go[top, 3:12].reshape(3, 3), go[top, 12:15], NFA_SHIFTS, x, be.objects)

    # top group of every prefix: chance and local term (what the decision needs if it is the global top)
    for k, b in enumerate(prefixes):
        m = min(b, G)
        if not m:
            continue
        top = int(np.lexsort((-vts[:m], -cnt[:m]))[0])
        out['top'][k] = top
        out['top_p'][k] = chance_at(pe.chance, go[top, 24:27]) * pfac if pe.chance is not None else np.nan
        out['top_shc'][k] = local_term(top)
    # running tops (the top of every prefix is one of them): for a choice of the bins across pieces
    r = 0
    best = None
    for gi in range(G):
        if best is None or cnt[gi] > cnt[best] or (cnt[gi] == cnt[best] and vts[gi] > vts[best]):
            best = gi
            if r < n_running:
                out['rt_idx'][r] = gi
                out['rt_p'][r] = chance_at(pe.chance, go[gi, 24:27]) * pfac if pe.chance is not None else np.nan
                k = [j for j, b in enumerate(prefixes) if out['top'][j] == gi]
                out['rt_shc'][r] = out['top_shc'][k[0]] if k else local_term(gi)
            r += 1
    out['ms'] = (time.perf_counter() - t0) * 1e3          # the method's time (the oracle below is not included)
    out['gpu_peak'] = torch.cuda.max_memory_allocated() / 2 ** 20
    tick('terms')
    _oracle(out, pe, truth, oracle_count, ub0, v0, ub1, v1, gkey, cell, ang, x, pool, cand, ok, N, cid, D, xcnt, qcnt,
            tol)
    del cand, ok, ub0, v0, ub1, v1, pool, x, cid, mem
    return out


def _oracle(out, pe, truth, oracle_count, ub0, v0, ub1, v1, gkey, cell, ang, x, pool, cand, ok, N, cid, D, xcnt, qcnt,
            tol):
    """The oracle numbers of ``run_piece`` (evaluation only; after the method's timer)."""
    if truth is None:
        return
    import torch
    from ..gpu.kernels_tri import shift_counts
    be = pe.backend
    Rt, tt = truth
    ht = float(math.atan2(Rt[1, 0], Rt[0, 0]))
    best = 0
    for ub, v in ((ub0, v0), (ub1, v1)):
        nr = near_truth(bin_centres(ub, cell, ang), tt, ht, cell, ang)
        if bool(nr.any()):
            best = max(best, int(v[nr].max().item()))
    out['votes_true'] = best
    if best > 0:
        out['n_more'] = int((v0 > best).sum().item() + (v1 > best).sum().item())
        nr = near_truth(bin_centres(gkey, cell, ang), tt, ht, cell, ang)
        if bool(nr.any()):
            out['rank_chosen'] = int(torch.nonzero(nr)[0, 0].item())
    R3 = np.eye(3)
    R3[:2, :2] = Rt
    t3v = np.r_[tt, 0.0]
    if pe.counter is not None:
        out['count_at_true'] = int(pe.counter.count(R3[None], t3v[None], xcnt, qcnt, tol)[0])
    else:
        out['count_at_true'] = int(shift_counts(R3, t3v, np.zeros((1, 2)), x, be.objects)[0])
    if oracle_count:
        out['oc_pairs'], out['oc_count'], out['oc_t'], out['oc_head'] = _oracle_count(pe, x, pool, cand, ok, R3,
                                                                                     t3v, N, cid, D, pe.counter,
                                                                                     qcnt, tol, xcnt)
