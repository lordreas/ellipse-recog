"""Wrappers of the triple kernels (``cuda/triples.cu``), compiled together with ``cuda/backend.cu``.

The module source is the tables of ``kernels.py`` (PERM, COMBO), the tables of the triples (PERM3: the 6
orderings of 3 points; COMBO2: the 28 pairs of 8 neighbours, itertools order), ``backend.cu`` and
``triples.cu``, so the triple kernels use the device functions of the quads (Horn's rotation, block_select,
the pooled-fit sums); the kernels of ``backend.cu`` reused unchanged (``run_starts``, ``bin_scatter``) run from
``kernels.py`` as before. Like ``kernels.py``, every wrapper takes and returns torch tensors and launches on
torch's current stream.

Precision: the kernels of ``EXACT`` (tuple selection, descriptors, candidate fits, vote bins) are compiled
without fused multiply-add and follow torch's operation order; the lookup reproduces the float32 test of
``torch_ops.HashGrid`` with explicit float32 intrinsics.
"""
from __future__ import annotations

import functools
from itertools import combinations, permutations

import numpy as np
import torch

from . import kernels as K
from .kernels import _arg, _blocks, f32, f64, i32

SRC = K.SRC.with_name('triples.cu')
PERM3 = np.array(list(permutations(range(3))), dtype=np.int32)          # (6, 3), itertools order
COMBO2 = np.array(list(combinations(range(8), 2)), dtype=np.int32)      # (28, 2)
EXACT = ('knn8', 'pool_triples', 'pool_rank3', 'pool_write3', 'tri_descriptors', 'tri_fit', 'tri_vote_bins')


@functools.lru_cache(None)
def _module(exact: bool):
    import cupy as cp
    code = (K._table('PERM', K.PERM) + K._table('COMBO', K.COMBO) + K._table('PERM3', PERM3)
            + K._table('COMBO2', COMBO2) + SRC.with_name('item_math.cuh').read_text() + K.SRC.read_text()
            + SRC.read_text())
    opts = ('--std=c++17', '--fmad=false' if exact else '--fmad=true')
    return cp.RawModule(code=code, options=opts)


@functools.lru_cache(None)
def kernel(name: str):
    return _module(name in EXACT).get_function(name)


def launch(name: str, grid: int, block: int, *args, shared: int = 0):
    """Launch on torch's current stream (as ``kernels.launch``)."""
    K.run_on_torch_stream(lambda: kernel(name)((max(int(grid), 1),), (int(block),), tuple(_arg(a) for a in args),
                                               shared_mem=int(shared)))


# ---- stage 1: query triples ----------------------------------------------------------------------
def pool(x: torch.Tensor, cfg, cap: int, take: int, tag: torch.Tensor | None = None, weight: float = 1.0):
    """x (N, 3) float64. Same triples and order as ``core.tuples.query_pool`` (``wide_pool`` with 3 points and
    ``take`` neighbours, largest span first, at most ``cap``). Returns (pool (cap, 3) int32, number of triples
    (1,) int32 on the GPU; rows beyond it undefined). ``tag`` (N,) bool and ``weight`` != 1: the cap with the tag
    weight (``kernels.tag_cap``; off by default, the path without it is unchanged)."""
    n = len(x)
    # the one limit on the query size: 8,191 landmarks (13 bits of the query object in the pooled-pair keys, gpu/limits.py;
    # the triple keys hold 16 bits); a clear error here, before any work (the group kernels hold any size since 2026-12-30)
    K.check_key_limits(n_query=n)
    if not 2 <= take <= 8:
        raise NotImplementedError('the triple kernel supports 2 to 8 neighbours')
    nn = min(n - 1, take)
    dev = x.device
    out = torch.empty((cap, 3), dtype=torch.int32, device=dev)
    nvalid = torch.zeros(1, dtype=torch.int32, device=dev)
    if nn < 2:
        return out, nvalid
    near = torch.empty((n, 8), dtype=torch.int32, device=dev)
    key = torch.empty(28 * n, dtype=torch.int64, device=dev)
    span = torch.empty(28 * n, dtype=torch.float64, device=dev)
    launch('knn8', _blocks(32 * n, 128), 128, x, i32(n), i32(nn), near)
    rnb = float(cfg.neighborhood_radius) if cfg.neighborhood_radius else 1e12
    lo = float(cfg.min_span) if cfg.min_span else 1e-9
    hi = float(cfg.max_span) if cfg.max_span else 1e12
    launch('pool_triples', _blocks(28 * n, 128), 128, x, i32(n), i32(nn), near, f64(rnb ** 2), f64(lo), f64(hi), key,
           span, nvalid)
    G = _blocks(28 * n, 256)
    rank = torch.zeros(28 * n, dtype=torch.int32, device=dev)
    launch('pool_rank3', G * G, 256, key, span, nvalid, i32(G), rank)
    if tag is not None and weight != 1.0:           # tag weight: the whole ranked pool, then the weighted cap
        from .kernels import tag_cap
        full = torch.empty((28 * n, 3), dtype=torch.int32, device=dev)
        launch('pool_write3', G, 256, key, nvalid, rank, i32(28 * n), full)
        return tag_cap(full, nvalid, cap, tag, weight)
    launch('pool_write3', G, 256, key, nvalid, rank, i32(cap), out)
    return out, nvalid


# ---- stage 2: orderings and descriptors -----------------------------------------------------------
def descriptors(x: torch.Tensor, pool_: torch.Tensor, ntuples: torch.Tensor, slack: float):
    """All 6 orderings of the first ``ntuples`` rows. Returns (h (6 cap, 5) float64, good (6 cap,) uint8);
    slot = 6 * triple + ordering (index into ``PERM3``)."""
    cap = len(pool_)
    h = torch.empty((6 * cap, 5), dtype=torch.float64, device=x.device)
    good = torch.empty(6 * cap, dtype=torch.uint8, device=x.device)
    launch('tri_descriptors', _blocks(6 * cap, 128), 128, x, pool_, ntuples, i32(cap), f64(slack), f64(3 * slack), h,
           good)
    return h, good


# ---- stage 3: lookup ---------------------------------------------------------------------------------
class TripleGrid:
    """The lookup of the engine (``torch_ops.HashGrid`` over the float32 map descriptors, cells of twice the
    radius) for ``tri_lookup``: the same sorted arrays, cell keys and scalars, so the pairs and their order are
    those of ``HashGrid.query``."""

    def __init__(self, hashes: np.ndarray, radius: float):
        from .torch_ops import HashGrid
        g = HashGrid(np.asarray(hashes), radius)
        assert g.dim == 5
        self.M, self.bits = len(g.h), g.bits
        self.h32 = g.h.T.contiguous()                               # (5, M) float32, coalesced loads
        self.rows = g.rows.to(torch.int32).contiguous()
        self.ukeys, self.start, self.count = g.ukeys.contiguous(), g.start.contiguous(), g.count.contiguous()
        self.lo = g.lo.contiguous()
        self.ncells = len(self.ukeys)
        self.top_step = 1 << (self.ncells.bit_length() - 1)
        # scalars as torch evaluates them on float32 tensors: q - r, then * (1 / c) with a float32 reciprocal;
        # the radius test against float32(r * r)
        self.r = np.float32(g.r)
        self.cinv = np.float32(1.0) / np.float32(g.c)
        self.r2 = np.float32(g.r * g.r)
        self.ebits = max(23, int(self.M - 1).bit_length())
        self.capacity = 1 << 20
        self.wpp = 8                                                # warps per probe (4 of its 32 cells each)
        del g

    def keys(self, h: torch.Tensor, good: torch.Tensor, sort_above: int = 0):
        """Keys (slot << (ebits + 5) | cell << ebits | entry) of all pairs within the radius, sorted (the order of
        ``HashGrid.query``) when there are more than ``sort_above``; else in no particular order."""
        P = len(h)
        assert int(P - 1).bit_length() + 5 + self.ebits <= 62
        while True:
            out = torch.empty(self.capacity, dtype=torch.int64, device=h.device)
            nout = torch.zeros(1, dtype=torch.int32, device=h.device)
            warps = min(max(P * self.wpp, 1), 170 * 64)
            launch('tri_lookup', _blocks(32 * warps, 256), 256, h, good, i32(P), self.h32, i32(self.M), self.ukeys,
                   self.start, self.count, i32(self.ncells), i32(self.top_step), self.lo, f32(self.r), f32(self.cinv),
                   i32(self.bits), f32(self.r2), i32(self.ebits), i32(self.wpp), out, nout, np.uint32(self.capacity))
            n = int(nout.item())
            if n <= self.capacity:
                return torch.sort(out[:n]).values if n > sort_above else out[:n]
            self.capacity = 1 << n.bit_length()


# ---- stage 4: candidate fits -------------------------------------------------------------------------
def fit(keys, ebits: int, rows, pool_, xq, mtup, xm, fit_radius: float):
    """4-DoF fit of every candidate. Returns (cand (n,) slot << 32 | map row, tq (n, 4) = t, heading,
    ok (n,) int32: 0 = passes the residual gate, -1 = not)."""
    n, dev = len(keys), xq.device
    cand = torch.empty(n, dtype=torch.int64, device=dev)
    tq = torch.empty((n, 4), dtype=torch.float64, device=dev)
    ok = torch.empty(n, dtype=torch.int32, device=dev)
    launch('tri_fit', _blocks(n, 128), 128, keys, i32(n), i32(ebits), rows, pool_, xq, mtup, xm, f64(fit_radius),
           cand, tq, ok)
    return cand, tq, ok


# ---- stage 5: votes --------------------------------------------------------------------------------
def vote_bins(tq, ok, cand, n_map_tuples: int, cell: float, ang_step: float, nang: int):
    n, dev = len(cand), cand.device
    bins = torch.empty(2 * n, dtype=torch.int64, device=dev)
    pair = torch.empty(n, dtype=torch.int64, device=dev)
    nfits = torch.zeros(1, dtype=torch.int64, device=dev)
    launch('tri_vote_bins', _blocks(n, 256), 256, tq, ok, cand, i32(n), np.int64(n_map_tuples), f64(1.0 / cell),
           f64(1.0 / ang_step), i32(nang), bins, pair, nfits)
    return bins, pair, nfits


def vote_choose(top0, top1, ub, u0: int, groups: int, cell: float, ang_step: float, nbins: int):
    assert groups <= 64
    dev = ub.device
    table = torch.full((nbins,), -1, dtype=torch.int64, device=dev)
    gvotes = torch.zeros(groups, dtype=torch.int64, device=dev)
    ng = torch.zeros(1, dtype=torch.int32, device=dev)
    launch('vote_choose4', 1, 32, top0.values.contiguous(), top0.indices.contiguous(), i32(len(top0.values)),
           top1.values.contiguous(), top1.indices.contiguous(), i32(len(top1.values)), ub, np.int64(u0), i32(groups),
           f64(cell), f64(ang_step), table, gvotes, ng)
    return table, gvotes, ng


def _bits(n_inserts: int) -> int:
    """Table size (log2) for at most ``n_inserts`` keys: at least twice as many slots."""
    return max(6, int(2 * max(n_inserts, 1) - 1).bit_length())


class HashTable:
    """Keys (empty = all ones) and counts on 2^bits slots, for at most half as many inserts."""

    def __init__(self, n_inserts: int, device, counts: bool = True):
        self.bits = _bits(n_inserts)
        self.keys = torch.full((1 << self.bits,), -1, dtype=torch.int64, device=device)
        self.count = torch.zeros(1 << self.bits, dtype=torch.int32, device=device) if counts else None

    def __len__(self):
        return len(self.keys)


def vote_distinct(k2, sh: int):
    """Distinct-pair votes per bin from the (bin rank << sh | pair) keys of ``bin_scatter``; the tensor of
    ``bin_votes`` (2n entries, the first u are the bins), without sorting k2."""
    n2, dev = len(k2), k2.device
    t = HashTable(n2, dev, counts=False)
    votes = torch.zeros(n2, dtype=torch.int64, device=dev)
    launch('vote_distinct', _blocks(n2, 256), 256, k2, i32(n2), i32(sh), t.keys, i32(t.bits), votes)
    return votes


def members(inv0, inv1, table, cand, pool_, mtup, capacity: int):
    """Pooled pairs of the vote groups' members counted in a hash table (room for ``capacity`` members) and the
    number of inserts wanted (1,) (more than 3 x capacity: the table was too small, the caller repeats)."""
    n, dev = len(cand), cand.device
    t = HashTable(3 * capacity, dev)
    cnt = torch.zeros(1, dtype=torch.int32, device=dev)
    launch('tri_members', _blocks(n, 256), 256, inv0, inv1, table, cand, i32(n), pool_, mtup, t.keys, t.count,
           i32(t.bits), cnt, np.uint32(3 * capacity))
    return t, cnt


def best(t: HashTable, groups: int, nq: int, nm: int):
    """Best packed support per (group, query object) (dense, groups x query objects) and per (group, map object) (a
    hash table with room for every key of ``t``: (keys, values, bits); was a dense groups x map objects array, 64 bytes
    per map object per query) (as ``pool_runs``)."""
    K.check_key_limits(nq, nm)
    dev = t.keys.device
    bestq = torch.zeros(groups * nq, dtype=torch.int64, device=dev)
    mbits = _bits(len(t))
    mk = torch.full((1 << mbits,), -1, dtype=torch.int64, device=dev)
    mv = torch.zeros(1 << mbits, dtype=torch.int64, device=dev)
    launch('hash_best', _blocks(len(t), 256), 256, t.keys, t.count, i32(len(t)), i32(nq), i32(nm), bestq, mk, mv,
           i32(mbits))
    # the kept pooled pair of every (group, query object), one pass over the table (docs/runtime_engine.md, change E2)
    pm = torch.full((groups * nq,), -1, dtype=torch.int32, device=dev)
    launch('pool_pick', _blocks(len(t), 256), 256, t.keys, t.count, i32(len(t)), i32(nq), bestq, mk, mv, i32(mbits), pm)
    return bestq, (mk, mv, i32(mbits), pm)


# ---- stages 6 and 7: pooled fits, regroup ----------------------------------------------------------
def group_pool(t: HashTable, bestq, bestm, ng, groups: int, xq, xm, radii):
    """Pooled fit of every group (first part of ``group_solve``). Returns (groups, 13): npair, R, t."""
    nq, nm = len(xq), len(xm)
    out = torch.zeros((groups, 13), dtype=torch.float64, device=xq.device)
    shared = 3 * nq * 4 + nq + 16           # room as before (the kept pairs now come from pool_pick)
    scr, stride, sh = block_scratch(groups, shared, xq.device)
    launch('group_pool', groups, 256, bestm[3], ng, xq, i32(nq), xm, i32(nm), radii, i32(len(radii)), out, scr, stride,
           **sh)
    return out


SHARED_MAX = 44 * 1024      # dynamic shared memory of a block without the opt-in attribute (bytes)
# 2,144 query objects: the most that group_solve3 holds in shared memory; a larger query runs the same code on per-block
# scratch in global memory (block_scratch; the same results, slower). Also the size limit of the warm-up query.
GROUP_SOLVE3_MAX = (SHARED_MAX - 20) // 21


def block_scratch(blocks: int, need: int, dev) -> tuple:
    """The per-block arrays of a kernel (``need`` bytes per block): in shared memory if they fit (no scratch, stride 0,
    ``need`` bytes of dynamic shared memory), else in a global buffer of ``blocks`` x ``need`` bytes (rounded up to 16)
    and no dynamic shared memory. Returns (scratch tensor or None, stride, shared=...) for ``launch``; the kernel takes the
    first two as its last arguments. Before 2026-12-30 a larger query raised ValueError (more than 2,144 landmarks)."""
    if need <= SHARED_MAX:
        return None, np.int64(0), dict(shared=need)
    stride = (int(need) + 15) // 16 * 16
    return torch.empty(blocks * stride, dtype=torch.uint8, device=dev), np.int64(stride), dict(shared=0)


def group_solve(t: HashTable, bestq, bestm, ng, groups: int, xq, xm, grid, radii, final_radius: float):
    """The steps of ``kernels.group_solve`` (same outputs: (groups, 27) and the matches) on the pooled pairs of
    the hash table, with one reduction round per set of fit sums and the pairs and matches in query order
    (``group_solve3``)."""
    nq, nm = len(xq), len(xm)
    dev = xq.device
    out = torch.zeros((groups, 27), dtype=torch.float64, device=dev)
    matches = torch.empty((groups, nq, 2), dtype=torch.int32, device=dev)
    shared = (3 * nq + 1) * 4 + 8 * nq + nq + 16
    scr, stride, sh = block_scratch(groups, shared, dev)
    launch('group_solve3', groups, 256, bestm[3], ng, xq, i32(nq), xm, i32(nm),
           grid.ox, grid.ids, grid.start, grid.count, grid.okeys, i32(grid.nkeys), *grid.scalars, radii, i32(len(radii)),
           f64(final_radius), out, matches, *unique_tables(groups, nq, dev), scr, stride, **sh)
    return out, matches


def unique_tables(blocks: int, nq: int, dev):
    """Scratch hash tables of the unique-match step (``uq_fill`` of triples.cu): per block 2^tb slots, at least twice
    the query objects; keys -1, values all ones. Returns (keys, values, tb)."""
    tb = max(6, int(2 * max(nq, 1) - 1).bit_length())
    tk = torch.full((blocks << tb,), -1, dtype=torch.int32, device=dev)
    tv = torch.full((blocks << tb,), -1, dtype=torch.int64, device=dev)
    return tk, tv, i32(tb)


def regroup(cand, ok, pool_, xq, mtup, xm, gpose, ng, radius: float, n_map_tuples: int, groups: int, capacity: int):
    """Members after regroup: their pooled pairs counted in a hash table, the group votes (distinct pairs of the
    members), and the number of members (1,) (more than ``capacity``: the tables were too small)."""
    n, dev = len(cand), cand.device
    t = HashTable(3 * capacity, dev)
    d = HashTable(capacity, dev, counts=False)
    gvotes = torch.zeros(groups, dtype=torch.int64, device=dev)
    cnt = torch.zeros(1, dtype=torch.int32, device=dev)
    launch('tri_regroup', _blocks(n, 128), 128, cand, ok, i32(n), pool_, xq, mtup, xm, gpose, ng, f64(radius),
           np.int64(n_map_tuples), t.keys, t.count, i32(t.bits), d.keys, i32(d.bits), gvotes, cnt, np.uint32(capacity))
    return t, gvotes, cnt


# ---- local term of the decision without a line ----------------------------------------------------------------
def shift_counts(R, t, shifts, xq, grid):
    """Counts of ``group_solve3`` (unique matches) of the query objects ``xq`` at the pose (R, t + shift) for every
    horizontal shift (S, 2) in map x, y. R (3, 3), t (3,) float64 numpy; returns (S,) int numpy."""
    dev = xq.device
    rt = torch.as_tensor(np.r_[np.asarray(R, np.float64).ravel(), np.asarray(t, np.float64)], device=dev)
    sh = torch.as_tensor(np.ascontiguousarray(shifts, np.float64), device=dev)
    nq = len(xq)
    out = torch.zeros(len(sh), dtype=torch.int32, device=dev)
    shared = nq * 4 + 4 + nq * 8 + 16
    scr, stride, smem = block_scratch(len(sh), shared, dev)
    launch('shift_counts', len(sh), 256, rt, sh, i32(len(sh)), xq, i32(nq), grid.ox, grid.ids, grid.start, grid.count,
           grid.okeys, i32(grid.nkeys), *grid.scalars, out, *unique_tables(len(sh), nq, dev), scr, stride, **smem)
    return out.cpu().numpy()
