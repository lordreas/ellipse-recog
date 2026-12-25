"""Custom CUDA kernels of the tuple-hash back-end, compiled at run time with NVRTC through CuPy.

The CUDA source is ``cuda/backend.cu``. Every wrapper takes and returns torch tensors on the GPU; the
kernels receive raw device pointers, so no copy happens between torch and CuPy. Kernels run on
torch's current stream.

Precision (measured against the processor code, see ``scripts/bench/kernels_bench.py``):

- tuple selection and descriptors: float64 without fused multiply-add, the operation order of numpy;
- lookup: float32 distances with a margin band, float64 for every entry inside the band;
- fits: float64 (the map coordinates span several kilometres);
- counts: float32 positions relative to the map centre with an error band, float64 in absolute
  coordinates for every query object whose decision falls inside the band;
- votes: float64;
- vote decision (``group_solve``): fits and passes in float64; the match count reproduces the float32
  arithmetic of ``vote_ops.match_objects`` operation by operation (torch evaluates a 3-element sum as
  (a0 + a2) + a1 and a division by a scalar as a multiplication by its float32 reciprocal; both measured).
"""
from __future__ import annotations

import functools
import math
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import torch

# key fields of the pooled pairs and of the match count (docs/scale_limits.md)
from .limits import CK_EBITS, PK_MBITS, PK_QBITS, check_key_limits  # noqa: F401

SRC = Path(__file__).with_name('cuda') / 'backend.cu'
PERM = np.array(list(permutations(range(4))), dtype=np.int32)          # (24, 4), itertools order
COMBO = np.array(list(combinations(range(5), 3)), dtype=np.int32)      # (10, 3)
EXACT = ('knn5', 'pool_tuples', 'pool_rank', 'descriptors')


def _table(name: str, a: np.ndarray) -> str:
    rows = ', '.join('{' + ', '.join(str(int(v)) for v in r) + '}' for r in a)
    return f'__constant__ int {name}[{a.shape[0]}][{a.shape[1]}] = {{{rows}}};\n'


@functools.lru_cache(None)
def _module(exact: bool):
    import cupy as cp
    code = _table('PERM', PERM) + _table('COMBO', COMBO) + SRC.with_name('item_math.cuh').read_text() + SRC.read_text()
    opts = ('--std=c++17', '--fmad=false' if exact else '--fmad=true')
    return cp.RawModule(code=code, options=opts)


@functools.lru_cache(None)
def kernel(name: str):
    return _module(name in EXACT).get_function(name)


def _arg(v):
    if isinstance(v, torch.Tensor):
        assert v.is_cuda and v.is_contiguous(), 'kernel arguments must be contiguous GPU tensors'
        return np.uint64(v.data_ptr())
    if v is None:
        return np.uint64(0)
    return v


def default_streams() -> bool:
    """True when torch's current stream and cupy's current stream are both the default stream (the test of
    ``torch.cuda.current_stream().cuda_stream == 0`` with the raw call: 0.2 instead of 4 microseconds per launch)."""
    import cupy as cp
    return torch._C._cuda_getCurrentStream(torch._C._cuda_getDevice())[0] == 0 and cp.cuda.get_current_stream().ptr == 0


def run_on_torch_stream(call) -> None:
    """Run ``call`` (a kernel launch) on torch's current stream."""
    import cupy as cp
    if default_streams():
        call()
    else:
        with cp.cuda.Stream.from_external(torch.cuda.current_stream()):
            call()


def launch(name: str, grid: int, block: int, *args, shared: int = 0):
    """Launch on torch's current stream (directly when both libraries use the default stream)."""
    run_on_torch_stream(lambda: kernel(name)((max(int(grid), 1),), (int(block),), tuple(_arg(a) for a in args),
                                             shared_mem=int(shared)))


def i32(v): return np.int32(v)
def f32(v): return np.float32(v)
def f64(v): return np.float64(v)


def _blocks(n, block):
    return (int(n) + block - 1) // block


def _count_warps(n: int) -> int:
    """Warps per block of the counting kernels: each warp keeps n match ids in shared memory (48 KB)."""
    warps = min(4, 12288 // max(n, 1))
    if warps < 1:
        raise ValueError(f'{n} query objects exceed the shared memory of the counting kernel (12288)')
    return warps


# ---- stage 1: query tuple selection ------------------------------------------------------------
def tag_cap(full: torch.Tensor, nvalid: torch.Tensor, cap: int, tag: torch.Tensor, weight: float):
    """The query cap with the tag weight (``core.tuples.weighted_cap``, docs/spires_e2e.md) on the GPU. ``full``
    (M, k) int32: the whole ranked pool (largest span first; the first ``nvalid`` rows are valid); ``tag`` (N,) bool:
    the tagged query landmarks. A tuple with a tagged landmark takes the rank r / w; the ``cap`` tuples with the
    smallest such rank stay (ties by r), in their original rank order. Returns (pool (cap, k) int32, nvalid): the
    number of tuples before the cap, as without the weight."""
    m = int(nvalid[0])
    out = torch.empty((cap, full.shape[1]), dtype=torch.int32, device=full.device)
    if m <= cap:
        out[:m] = full[:m]
        return out, nvalid
    has = tag[full[:m].long()].any(1)
    r = torch.arange(m, dtype=torch.float64, device=full.device)
    eff = torch.where(has, r / float(weight), r)
    keep = torch.sort(torch.argsort(eff, stable=True)[:cap]).values
    out[:] = full[keep]
    return out, nvalid


def pool(x: torch.Tensor, cfg, cap: int, take: int | None = None, tag: torch.Tensor | None = None,
         weight: float = 1.0):
    """x (N, 3) float64. Same tuples and order as ``_map_rule_pool(cap, take)``: ``take = None`` is
    ``tuple_pool``'s map rule (3 of the 5 nearest, distance test), an int is ``wide_pool`` (3 of the
    ``take`` nearest, squared-distance test; ``take <= 5`` here). ``tag`` (N,) bool and ``weight`` != 1: the cap
    with the tag weight (:func:`tag_cap`; off by default, the path without it is unchanged).

    Returns (pool (cap, 4) int32, number of tuples (1,) int32 on the GPU, rows beyond it undefined)."""
    n = len(x)
    assert n < 1 << 16, 'tuple keys pack 16 bits per object index'
    if take is not None and not 3 <= take <= 5:
        raise NotImplementedError('the tuple kernel supports wide_pool with 3 to 5 neighbours')
    nn = min(n - 1, 5 if take is None else take)
    dev = x.device
    near = torch.empty((n, 5), dtype=torch.int32, device=dev)
    key = torch.empty(10 * n, dtype=torch.int64, device=dev)
    span = torch.empty(10 * n, dtype=torch.float64, device=dev)
    nvalid = torch.zeros(1, dtype=torch.int32, device=dev)
    out = torch.empty((cap, 4), dtype=torch.int32, device=dev)
    if nn < 3:
        return out, nvalid
    launch('knn5', _blocks(32 * n, 128), 128, x, i32(n), i32(nn), near)
    rnb = cfg.neighborhood_radius if take is None else cfg.neighborhood_radius ** 2
    launch('pool_tuples', _blocks(10 * n, 128), 128, x, i32(n), i32(nn), near, f64(rnb), i32(take is not None),
           f64(cfg.min_span), f64(cfg.max_span), key, span, nvalid)
    if tag is not None and weight != 1.0:           # tag weight: the whole ranked pool, then the weighted cap
        full = torch.empty((10 * n, 4), dtype=torch.int32, device=dev)
        launch('pool_rank', _blocks(10 * n, 256), 256, key, span, nvalid, i32(10 * n), full, shared=256 * 16)
        return tag_cap(full, nvalid, cap, tag, weight)
    launch('pool_rank', _blocks(10 * n, 256), 256, key, span, nvalid, i32(cap), out, shared=256 * 16)
    return out, nvalid


# ---- stage 2: orderings and descriptors --------------------------------------------------------
def descriptors(x: torch.Tensor, pool_: torch.Tensor, ntuples: torch.Tensor, noise: float):
    """All 24 orderings of the first ``ntuples`` rows of ``pool_``. Returns (h (24 cap, 6) float64,
    good (24 cap,) uint8); slot = 24 * tuple + ordering (index into ``PERM``)."""
    cap = len(pool_)
    h = torch.empty((24 * cap, 6), dtype=torch.float64, device=x.device)
    good = torch.empty(24 * cap, dtype=torch.uint8, device=x.device)
    launch('descriptors', _blocks(24 * cap, 128), 128, x, pool_, ntuples, i32(cap), f64(noise), h, good)
    return h, good


# ---- stage 3: descriptor lookup ----------------------------------------------------------------
class HashGridK:
    """Radius search in descriptor space for the kernel ``grid_lookup``: cell = 2 x radius, sorted
    cell keys, binary search, 64 cells per probe (the structure of ``torch_ops.HashGrid``, with the
    cell index computed in float64)."""

    def __init__(self, hashes: np.ndarray, radius: float, device='cuda'):
        h = np.asarray(hashes, dtype=np.float64)
        self.r, self.c, self.dim, self.M = float(radius), 2.0 * float(radius), h.shape[1], len(h)
        assert self.dim == 6
        self.lo_np = h.min(0) - self.c
        idx = np.floor((h - self.lo_np) / self.c).astype(np.int64)
        self.bits = int(idx.max() + 2).bit_length()
        assert self.bits * self.dim <= 62
        key = np.zeros(len(h), dtype=np.int64)
        for d in range(self.dim):
            key = (key << self.bits) | idx[:, d]
        order = np.argsort(key, kind='stable')
        ukeys, start, count = np.unique(key[order], return_index=True, return_counts=True)
        hs = h[order]
        t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=device)  # noqa: E731
        self.h64 = t(hs, torch.float64)
        self.h32 = t(hs.T.astype(np.float32), torch.float32)          # (6, M), coalesced loads
        self.rows = t(order, torch.int32)
        self.ukeys, self.start, self.count = t(ukeys, torch.int64), t(start, torch.int32), t(count, torch.int32)
        self.lo = t(self.lo_np, torch.float64)
        self.ncells = len(ukeys)
        self.top_step = 1 << (self.ncells.bit_length() - 1)
        # float32 band: descriptor values up to |h|max, two roundings and the subtraction per number
        hmax = float(np.abs(h).max()) * 2 + 1.0
        err = 4 * 2.0 ** -24 * hmax
        band = 8 * (2 * self.r * math.sqrt(self.dim) * err + self.dim * err * err)
        self.r2 = self.r * self.r
        self.r2lo, self.r2hi = self.r2 - band, self.r2 + band
        self.capacity = 1 << 20
        # bits of the map tuple row in the keys with cell offset (26 up to 67 M tuples, as before)
        self.rowbits = max(26, int(self.M - 1).bit_length())
        assert self.rowbits + 6 + 17 <= 63

    def pairs(self, q: torch.Tensor, good: torch.Tensor | None = None, with_cell: bool = False) -> torch.Tensor:
        """q (P, 6) float64, good (P,) uint8 or None. Returns sorted int64 keys (probe << 32 | map row); with
        ``with_cell`` (probe << (rowbits + 6) | cell offset << rowbits | map row), the order of
        ``torch_ops.HashGrid.query``."""
        P = len(q)
        while True:
            out = torch.empty(self.capacity, dtype=torch.int64, device=q.device)
            nout = torch.zeros(1, dtype=torch.int32, device=q.device)
            warps = min(P, 170 * 64)
            launch('grid_lookup', _blocks(32 * warps, 256), 256, q, good, i32(P), self.h32, self.h64, self.rows,
                   self.ukeys, self.start, self.count, i32(self.ncells), i32(self.top_step), i32(self.M), self.lo,
                   f64(self.c), f64(self.r), i32(self.bits), f64(self.r2), f32(self.r2lo), f32(self.r2hi),
                   i32(with_cell), i32(self.rowbits), out, nout, np.uint32(self.capacity))
            n = int(nout.item())
            if n <= self.capacity:
                return torch.sort(out[:n]).values
            self.capacity = 1 << n.bit_length()

    def query(self, q: torch.Tensor):
        """Interface of the exchangeable lookups: q (Q, 6) -> (query row, map tuple row), int64."""
        k = self.pairs(q.to(torch.float64).contiguous())
        return k >> 32, k & 0xffffffff


# ---- stages 4 and 5: fits and match counts -----------------------------------------------------
class ObjectGridK:
    """Map objects in a dense 2D grid (cell = 2 x radius), float32 relative to the map centre and float64
    absolute, for the counting kernels."""

    def __init__(self, xyz: np.ndarray, radius: float, query_reach: float = 150.0, device='cuda'):
        xyz = np.asarray(xyz, dtype=np.float64)
        self.center = xyz.mean(0)
        x = xyz - self.center
        self.r, self.c, self.n = float(radius), 2.0 * float(radius), len(x)
        self.lo = x[:, :2].min(0) - self.c
        ij = np.floor((x[:, :2] - self.lo) / self.c).astype(np.int64)
        self.nx, self.ny = (int(v) + 2 for v in ij.max(0))
        cell = ij[:, 0] * self.ny + ij[:, 1]
        order = np.argsort(cell, kind='stable')
        count = np.bincount(cell, minlength=self.nx * self.ny)
        start = np.cumsum(count) - count
        g32 = np.zeros((self.n, 4), dtype=np.float32)
        g32[:, :3] = x[order]
        t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=device)  # noqa: E731
        self.g32, self.g64, self.gid = t(g32, torch.float32), t(xyz[order], torch.float64), t(order, torch.int32)
        self.cells = t(np.stack([start, count], 1), torch.int32)
        # float32 error bound of a transformed point and an object position: a few units in the last
        # place of the largest coordinate relative to the centre; decisions within 16 of them go to float64
        reach = float(np.abs(x).max()) + query_reach
        self.delta = max(1e-4, 16 * 2.0 ** -24 * reach)

    def args(self):
        return (self.g32, self.g64, self.gid, self.cells, i32(self.nx), i32(self.ny), f32(self.lo[0]),
                f32(self.lo[1]), f32(self.c), f32(self.r), f32(self.delta), f64(self.r * self.r),
                f64(self.center[0]), f64(self.center[1]), f64(self.center[2]))


def fit_pairs(keys, pool_, xq, mtuples, xm, fit_radius):
    """Fit of every pair. Returns (Rt (K, 12) float64, rms (K,), count (K,) int32: 0 = passes the gate, -1 = not)."""
    K = len(keys)
    Rt = torch.empty((K, 12), dtype=torch.float64, device=xq.device)
    rms = torch.empty(K, dtype=torch.float64, device=xq.device)
    count = torch.empty(K, dtype=torch.int32, device=xq.device)
    launch('fit_pairs', _blocks(K, 128), 128, keys, i32(K), pool_, xq, mtuples, xm, f64(fit_radius), Rt, rms, count)
    return Rt, rms, count


def count_pairs(keys, pool_, mtuples, Rt, xq, objects: ObjectGridK, count):
    """Match counts of the pairs with count == 0 (in place). Rt from ``fit_pairs``."""
    K, n = len(keys), len(xq)
    xq32 = xq.float().contiguous()
    warps = _count_warps(n)
    launch('count_pairs', _blocks(K * 32, 32 * warps), 32 * warps, keys, i32(K), pool_, mtuples, Rt, xq32, xq,
           i32(n), *objects.args(), count, shared=warps * n * 4)
    return count


def fit_count(keys, pool_, xq, mtuples, xm, fit_radius, objects: ObjectGridK):
    """Fused stages 4 and 5. Returns (Rt (K, 12), rms (K,), count (K,) int32, -1 = fails the residual gate)."""
    K, n = len(keys), len(xq)
    dev = xq.device
    Rt = torch.empty((K, 12), dtype=torch.float64, device=dev)
    rms = torch.empty(K, dtype=torch.float64, device=dev)
    count = torch.empty(K, dtype=torch.int32, device=dev)
    xq32 = xq.float().contiguous()
    warps = _count_warps(n)
    launch('fit_count', _blocks(K, 32 * warps), 32 * warps, keys, i32(K), pool_, xq, xq32, i32(n), mtuples, xm,
           f64(fit_radius), *objects.args(), Rt, rms, count, shared=warps * n * 4)
    return Rt, rms, count


# ---- stage 6: pose votes -----------------------------------------------------------------------
def vote_keys(Rt, count, cell=3.0, yaw_step=math.radians(10), shift=0.0):
    """Bin key per pair (x, y, yaw bins), -1 for pairs without a pose."""
    K = len(count)
    key = torch.empty(K, dtype=torch.int64, device=count.device)
    nyaw = int(round(2 * math.pi / yaw_step))
    launch('vote_keys', _blocks(K, 256), 256, Rt, count, i32(K), f64(cell), f64(yaw_step), f64(shift), i32(nyaw), key)
    return key


# ---- vote-first decision -----------------------------------------------------------------------
def vote_bins(Rt, keys, kept, n_map_tuples: int, cell: float, yaw_step: float, nyaw: int):
    """Bin keys of both grids and the (query tuple, map tuple) pair of the kept candidates."""
    n = len(kept)
    dev = Rt.device
    b0, b1, pair = (torch.empty(n, dtype=torch.int64, device=dev) for _ in range(3))
    launch('vote_bins', _blocks(n, 256), 256, Rt, keys, kept, i32(n), np.int64(n_map_tuples), f64(cell), f64(yaw_step),
           i32(nyaw), b0, b1, pair)
    return b0, b1, pair


def vote_select(center, grid_id, bin_id, groups: int, cell: float, yaw_step: float, n0: int, n1: int):
    """Greedy group selection; returns (keep (groups,) int32, number of groups (1,), bin tables of both grids)."""
    dev = center.device
    t0 = torch.full((n0,), -1, dtype=torch.int64, device=dev)
    t1 = torch.full((n1,), -1, dtype=torch.int64, device=dev)
    keep = torch.zeros(groups, dtype=torch.int32, device=dev)
    ng = torch.zeros(1, dtype=torch.int32, device=dev)
    launch('vote_select', 1, 32, center, grid_id, bin_id, i32(len(center)), i32(groups), f64(cell), f64(yaw_step),
           t0, t1, keep, ng)
    return keep, ng, t0, t1


def vote_members(inv0, inv1, t0, t1, keys, kept, pool_, mtuples):
    n = len(kept)
    gid = torch.empty(n, dtype=torch.int64, device=keys.device)
    pkey = torch.empty(4 * n, dtype=torch.int64, device=keys.device)
    launch('vote_members', _blocks(n, 256), 256, inv0, inv1, t0, t1, keys, kept, i32(n), pool_, mtuples, gid, pkey)
    return gid, pkey


def pool_runs(skey, groups: int, nq: int, nm: int):
    check_key_limits(nq, nm)
    n = len(skey)
    dev = skey.device
    packed = torch.empty(n, dtype=torch.int64, device=dev)
    bestq = torch.zeros(groups * nq, dtype=torch.int64, device=dev)
    bestm = torch.zeros(groups * nm, dtype=torch.int64, device=dev)
    launch('pool_runs', _blocks(n, 256), 256, skey, i32(n), i32(nq), i32(nm), packed, bestq, bestm)
    return packed, bestq, bestm


class ObjectGridT:
    """Kernel arguments of a ``torch_ops.ObjectGrid`` (float32 matching of ``vote_ops.match_objects``)."""

    def __init__(self, og):
        self.og = og
        self.ox = og.x.contiguous()
        self.ids = og.ids.contiguous()
        if isinstance(og.count, torch.Tensor):          # dense cells (torch_ops.ObjectGrid)
            self.start, self.count = og.start.contiguous(), og.count.contiguous()
            self.okeys, self.nkeys = None, 0
        else:                                           # occupied cells only (core.lookup.SparseObjectGrid)
            self.start, self.count = og.start.values.contiguous(), og.count.values.contiguous()
            self.okeys, self.nkeys = og.count.keys.contiguous(), len(og.count.keys)
        lo = og.lo.cpu().numpy()
        r, c = og.r, og.c
        # scalar operands as torch evaluates them on float32 tensors: the scalar in float32, a division
        # as a multiplication by the float32 reciprocal
        self.scalars = (i32(og.nx), i32(og.ny), np.float32(lo[0]), np.float32(lo[1]),
                        np.float32(1.0) / np.float32(c), np.float32(r), np.float32(r * r),
                        np.float32(1.0) / np.float32(r * r), *(f64(v) for v in og.center.cpu().numpy()),
                        *LOCAL_OFF)
        self.local = False


# the kernel arguments of the option count_local when it is off: olocal, lo x, lo y, cell, radius, xm
LOCAL_OFF = (i32(0), f64(0.0), f64(0.0), f64(0.0), f64(0.0), None)


class ObjectGridL:
    """Kernel arguments of the count grid of the option ``count_local`` (``count_grid.local_grid``; docs/scale_limits.md):
    no float32 positions (``ox`` is null), the kernels read the float64 map objects ``xm`` (the back-end's GPU copy)
    through the entry's object id. The float32 scalars of the radius test are those of ``ObjectGridT``."""

    def __init__(self, xyz: np.ndarray, radius: float, xm: torch.Tensor):
        from .count_grid import local_grid
        g = local_grid(np.asarray(xyz, np.float64), radius)
        dev = xm.device
        t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.int64, device=dev)  # noqa: E731
        self.og = None
        self.ox = None
        self.ids, self.start, self.count = t(g['oid']), t(g['ostart']), t(g['ocount'])
        self.okeys, self.nkeys = (None, 0) if g['okeys'] is None else (t(g['okeys']), len(g['okeys']))
        self.xm = xm
        r = float(radius)
        self.scalars = (i32(g['nx']), i32(g['ny']), np.float32(0.0), np.float32(0.0), np.float32(0.0), np.float32(r),
                        g['orad2'], g['oinv_r2'], f64(0.0), f64(0.0), f64(0.0),
                        i32(1), f64(g['lo'][0]), f64(g['lo'][1]), f64(g['c']), f64(g['r']), xm)
        self.local = True

    def nbytes(self) -> int:
        return sum(a.nbytes for a in (self.ids, self.start, self.count, self.okeys) if a is not None)


def count_grid(xyz: np.ndarray, radius: float, xm: torch.Tensor | None = None, local: bool = False,
               center=None):
    """The count grid of the back-ends: the reference (``ObjectGridT`` of ``core.lookup.object_grid``: float32 positions
    relative to the map centre; ``center`` replaces the mean of the map objects, a test of the precision) or, with
    ``local``, the grid of the option ``count_local`` (``ObjectGridL``; needs ``xm``, the float64 map objects on the GPU,
    in the order of ``xyz``)."""
    from ..core.lookup import object_grid
    if local:
        if center is not None:
            raise ValueError('count_center is a test of the reference count (count_local off)')
        return ObjectGridL(xyz, radius, xm)
    if center is None:
        return ObjectGridT(object_grid(np.asarray(xyz, np.float64), radius))
    return ObjectGridT(object_grid(np.asarray(xyz, np.float64), radius, center=np.asarray(center, np.float64)))


def group_solve(skey, packed, bestq, bestm, ng, groups: int, xq, xm, grid, radii, final_radius: float):
    """One block per group: pooled fit, passes, match count, final fits. Returns (out (groups, 27) float64,
    matches (groups, nq, 2) int32)."""
    nq, nm = len(xq), len(xm)
    dev = xq.device
    out = torch.zeros((groups, 27), dtype=torch.float64, device=dev)
    matches = torch.empty((groups, nq, 2), dtype=torch.int32, device=dev)
    shared = (3 * nq + 1) * 4 + 8 * nq + nq + 16
    if shared > 48 * 1024:
        raise ValueError(f'{nq} query objects exceed the shared memory of group_solve')
    launch('group_solve', groups, 256, skey, packed, bestq, bestm, i32(len(skey)), ng, xq, i32(nq), xm, i32(nm),
           grid.ox, grid.ids, grid.start, grid.count, grid.okeys, i32(grid.nkeys), *grid.scalars, radii, i32(len(radii)),
           f64(final_radius), out, matches, shared=shared)
    return out, matches


# ---- fused vote stage ----------------------------------------------------------------------------
def vote_bins2(Rt, keys, kept, n_map_tuples: int, cell: float, yaw_step: float, nyaw: int):
    """Bin keys of both grids in one array (grid 0, then grid 1 with bit 62) and the pair of every kept candidate."""
    n = len(kept)
    bins = torch.empty(2 * n, dtype=torch.int64, device=Rt.device)
    pair = torch.empty(n, dtype=torch.int64, device=Rt.device)
    launch('vote_bins2', _blocks(n, 256), 256, Rt, keys, kept, i32(n), np.int64(n_map_tuples), f64(cell), f64(yaw_step),
           i32(nyaw), bins, pair)
    return bins, pair


def run_starts(s):
    first = torch.empty(len(s), dtype=torch.int64, device=s.device)
    launch('run_starts', _blocks(len(s), 256), 256, s, i32(len(s)), first)
    return first


def bin_scatter(sb, order, rank, n: int, pair, sh: int):
    n2, dev = len(sb), sb.device
    inv, ub, k2 = (torch.empty(n2, dtype=torch.int64, device=dev) for _ in range(3))
    nb = torch.zeros(2, dtype=torch.int64, device=dev)
    launch('bin_scatter', _blocks(n2, 256), 256, sb, order, rank, i32(n2), i32(n), pair, i32(sh), inv, ub, k2, nb)
    return inv, ub, k2, nb


def bin_votes(s2, sh: int):
    votes = torch.zeros(len(s2), dtype=torch.int64, device=s2.device)
    launch('bin_votes', _blocks(len(s2), 256), 256, s2, i32(len(s2)), i32(sh), votes)
    return votes


def vote_choose(top0, top1, ub, u0: int, groups: int, cell: float, yaw_step: float, nbins: int):
    assert groups <= 64
    dev = ub.device
    table = torch.full((nbins,), -1, dtype=torch.int64, device=dev)
    gvotes = torch.zeros(groups, dtype=torch.int64, device=dev)
    ng = torch.zeros(1, dtype=torch.int32, device=dev)
    launch('vote_choose', 1, 32, top0.values.contiguous(), top0.indices.contiguous(), i32(len(top0.values)),
           top1.values.contiguous(), top1.indices.contiguous(), i32(len(top1.values)), ub, np.int64(u0), i32(groups),
           f64(cell), f64(yaw_step), table, gvotes, ng)
    return table, gvotes, ng


def vote_bins3(Rt, keys, count, n_map_tuples: int, cell: float, yaw_step: float, nyaw: int):
    """``vote_bins2`` over all candidates; sentinel keys for candidates that failed the gate; number of fits."""
    n = len(keys)
    bins = torch.empty(2 * n, dtype=torch.int64, device=Rt.device)
    pair = torch.empty(n, dtype=torch.int64, device=Rt.device)
    nfits = torch.zeros(1, dtype=torch.int64, device=Rt.device)
    launch('vote_bins3', _blocks(n, 256), 256, Rt, keys, count, i32(n), np.int64(n_map_tuples), f64(cell),
           f64(yaw_step), i32(nyaw), bins, pair, nfits)
    return bins, pair, nfits


def cap_order_keys(keys, q, hm, lo, cell: float, r: float, rowbits: int):
    """Keys (probe, cell offset of the 2 x radius grid, row) of pairs from any lookup (see ``grid_lookup``)."""
    out = torch.empty_like(keys)
    launch('cap_order_keys', _blocks(len(keys), 256), 256, keys, i32(len(keys)), q, hm, lo, f64(cell), f64(r),
           i32(rowbits), out)
    return out


# ---- compact quads (docs/scale_quads.md: item S2 for the quads) -----------------------------------------------------
def q2_bins(cand, twin, pool_, xq, tup, xm, fit_radius: float, cell: float, yaw_step: float, nyaw: int, g: int,
            nfits):
    """Bin key of grid ``g`` of every candidate key (sentinel: fails the gate, or a twin in the same bin); grid 0
    adds the number of fits to ``nfits``. ``tup``: the map quads as the kernels read them (``InplaceGrid.tup``:
    plain or 8-byte form). Returns keys (n,) int64."""
    n = len(cand)
    keys = torch.empty(n, dtype=torch.int64, device=cand.device)
    launch('q2_bins', _blocks(n, 128), 128, cand, twin, i32(n), pool_, xq, *tup, xm, f64(fit_radius), f64(cell),
           f64(yaw_step), i32(nyaw), i32(g), keys, nfits)
    return keys


def q2_choose(top0, top1, ub0, ub1, groups: int, cell: float, yaw_step: float):
    """``vote_choose`` on the unique bins of the two grids; returns (chosen bin keys, group votes, number of groups)."""
    assert groups <= 64
    dev = ub0.device
    gkey = torch.full((groups,), -1, dtype=torch.int64, device=dev)
    gvotes = torch.zeros(groups, dtype=torch.int64, device=dev)
    ng = torch.zeros(1, dtype=torch.int32, device=dev)
    launch('q2_choose', 1, 32, top0.values.contiguous(), top0.indices.contiguous(), i32(len(top0.values)),
           top1.values.contiguous(), top1.indices.contiguous(), i32(len(top1.values)), ub0, ub1, i32(groups),
           f64(cell), f64(yaw_step), gkey, gvotes, ng)
    return gkey, gvotes, ng


def q2_members(cand, pool_, xq, tup, xm, fit_radius: float, cell: float, yaw_step: float, nyaw: int, gkey, ng,
               capacity: int):
    """Pooled-pair keys of the members of the chosen bins (unused entries: the sentinel). Returns (keys (capacity,),
    number of keys wanted (1,) int32)."""
    n, dev = len(cand), cand.device
    mkey = torch.full((capacity,), 0x7fffffffffffffff, dtype=torch.int64, device=dev)
    cnt = torch.zeros(1, dtype=torch.int32, device=dev)
    launch('q2_members', _blocks(n, 128), 128, cand, i32(n), pool_, xq, *tup, xm, f64(fit_radius), f64(cell),
           f64(yaw_step), i32(nyaw), gkey, ng, mkey, cnt, np.uint32(capacity))
    return mkey, cnt


def q2_pool_runs(skey, groups: int, nq: int):
    """``pool_runs`` with the per-map-object maxima in a hash table. Returns (packed, bestq, table keys, values,
    table bits)."""
    check_key_limits(nq)
    n, dev = len(skey), skey.device
    tbits = max(10, int(2 * n).bit_length())
    packed = torch.empty(n, dtype=torch.int64, device=dev)
    bestq = torch.zeros(groups * nq, dtype=torch.int64, device=dev)
    hk = torch.full((1 << tbits,), -1, dtype=torch.int64, device=dev)
    hv = torch.zeros(1 << tbits, dtype=torch.int64, device=dev)
    launch('q2_pool_runs', _blocks(n, 256), 256, skey, i32(n), i32(nq), packed, bestq, hk, hv, i32(tbits))
    return packed, bestq, hk, hv, tbits


def q2_group_solve(skey, packed, bestq, hk, hv, tbits: int, ng, groups: int, xq, xm, grid, radii,
                   final_radius: float):
    """``group_solve`` with the hash table of ``q2_pool_runs``."""
    nq, nm = len(xq), len(xm)
    dev = xq.device
    out = torch.zeros((groups, 27), dtype=torch.float64, device=dev)
    matches = torch.empty((groups, nq, 2), dtype=torch.int32, device=dev)
    shared = (3 * nq + 1) * 4 + 8 * nq + nq + 16
    if shared > 48 * 1024:
        raise ValueError(f'{nq} query objects exceed the shared memory of group_solve')
    launch('q2_group_solve', groups, 256, skey, packed, bestq, hk, hv, i32(tbits), i32(len(skey)), ng, xq, i32(nq), xm,
           i32(nm), grid.ox, grid.ids, grid.start, grid.count, grid.okeys, i32(grid.nkeys), *grid.scalars, radii,
           i32(len(radii)), f64(final_radius), out, matches, shared=shared)
    return out, matches


def q2_fit_rt(cand, pool_, xq, tup, xm, fit_radius: float):
    """Test: (Rt (n, 12), ok (n,)) of every candidate key by the fit code of the compact kernels."""
    n, dev = len(cand), cand.device
    Rt = torch.empty((n, 12), dtype=torch.float64, device=dev)
    ok = torch.empty(n, dtype=torch.int32, device=dev)
    launch('q2_fit_rt', _blocks(n, 128), 128, cand, i32(n), pool_, xq, *tup, xm, f64(fit_radius), Rt, ok)
    return Rt, ok
