"""Uniform grid over the six descriptor numbers for fixed-radius lookup, as CUDA kernels.

Map descriptors are sorted by the packed key of their cell; a cell is a contiguous range of the
sorted array. A query visits every cell whose box lies within the radius (cells of ``cell`` x radius:
2 cells per axis at 2 x radius, 3 at 1 x radius) and tests the points of the occupied ones.

- ``GridSorted``: the cell is found by binary search over the sorted occupied keys.
- ``GridHash``: the cell is found in an open-addressing hash table (linear probing, load <= 0.5).

One thread per (query, cell combination of the first ``split`` axes); the thread walks the cells of
the remaining axes depth first and drops a branch as soon as the box distance exceeds the radius.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .lookup_base import DEV, Lookup, as_points, compile_module, ptr, sync

KERNEL = r'''
#define EMPTY 0xffffffffffffffffULL

__device__ __forceinline__ u64 mix64(u64 k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdULL; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL; k ^= k >> 33;
    return k;
}

// packed cell key of every map point (same arithmetic as the query side: single precision)
extern "C" __global__ void cell_keys(const float* __restrict__ pts, long long N, const float* __restrict__ geo,
                                     long long* key) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= N) return;
    float p[6];
    load6(pts, i, p);
    u64 k = 0;
#pragma unroll
    for (int d = 0; d < 6; ++d) k = (k << BITS) | (u64)(int)floorf((p[d] - geo[d]) / geo[6]);
    key[i] = (long long)k;
}

extern "C" __global__ void insert(const u64* __restrict__ keys, const int* __restrict__ cstart, int U,
                                  u64* table, u64 mask) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= U) return;
    u64 key = keys[i], h = mix64(key) & mask;
    while (true) {
        u64 prev = atomicCAS(table + 2 * h, EMPTY, key);
        if (prev == EMPTY) {
            table[2 * h + 1] = (u64)(unsigned)cstart[i] | ((u64)(unsigned)(cstart[i + 1] - cstart[i]) << 32);
            return;
        }
        h = (h + 1) & mask;
    }
}

struct Ctx {
    float q[6], lo[6];
    int base[6], ncell[6];
    float cs, re2, r2;
    int qi, qbase;
    const float* __restrict__ pts; const int* __restrict__ rows;
    const u64* __restrict__ ukeys; const int* __restrict__ cstart; int U;
    const ulonglong2* __restrict__ table; u64 mask;
    Sink sink;
    u64 probes, tested, hits;
};

__device__ __forceinline__ bool probe(Ctx& c, u64 key, int& s, int& e) {
#if HASHED
    u64 h = mix64(key) & c.mask;
    while (true) {
        ulonglong2 t = __ldg(c.table + h);
        if (t.x == key) { s = (int)(t.y & 0xffffffffULL); e = s + (int)(t.y >> 32); return true; }
        if (t.x == EMPTY) return false;
        h = (h + 1) & c.mask;
    }
#else
    int a = 0, b = c.U;
    while (a < b) { int m = (a + b) >> 1; if (__ldg(c.ukeys + m) < key) a = m + 1; else b = m; }
    if (a < c.U && __ldg(c.ukeys + a) == key) { s = __ldg(c.cstart + a); e = __ldg(c.cstart + a + 1); return true; }
    return false;
#endif
}

__device__ __forceinline__ void visit(Ctx& c, u64 key) {
    int s, e;
#if STAGE < 2
    c.probes++;
#endif
    if (!probe(c, key, s, e)) return;
#if STAGE == 0
    c.tested += e - s;
#else
    for (int j = s; j < e; ++j) {
        float p[6];
        load6(c.pts, j, p);
        if (dist2(p, c.q) <= c.r2) {
#if STAGE == 1
            c.hits++;
#else
            emit(c.qbase + c.qi, __ldg(c.rows + j), c.sink);
#endif
        }
    }
#if STAGE == 1
    c.tested += e - s;
#endif
#endif
}

// squared distance along axis D from the query to cell `cell`
template<int D> __device__ __forceinline__ float axis_d2(const Ctx& c, int cell) {
    float e0 = c.lo[D] + cell * c.cs;
    float t = fmaxf(fmaxf(e0 - c.q[D], c.q[D] - (e0 + c.cs)), 0.f);
    return t * t;
}

template<int D> __device__ __forceinline__ void walk(Ctx& c, float acc, u64 key) {
    if constexpr (D == 6) {
        visit(c, key);
    } else {
        for (int k = 0; k < NPER; ++k) {
            int cell = c.base[D] + k;
            if (cell < 0 || cell >= c.ncell[D]) continue;
            float a = acc + axis_d2<D>(c, cell);
            if (a > c.re2) continue;
            walk<D + 1>(c, a, (key << BITS) | (u64)cell);
        }
    }
}

template<int D> __device__ __forceinline__ bool fixed(Ctx& c, int j, float& acc, u64& key) {
    if constexpr (D == SPLIT) {
        return true;
    } else {
        int cell = c.base[D] + (j / POW_REST(D)) % NPER;
        if (cell < 0 || cell >= c.ncell[D]) return false;
        acc += axis_d2<D>(c, cell);
        if (acc > c.re2) return false;
        key = (key << BITS) | (u64)cell;
        return fixed<D + 1>(c, j, acc, key);
    }
}

extern "C" __global__ void lookup(const float* __restrict__ q, long long Q, const float* __restrict__ geo,
                                  const int* __restrict__ ncell,
                                  const float* __restrict__ pts, const int* __restrict__ rows,
                                  const u64* __restrict__ ukeys, const int* __restrict__ cstart, int U,
                                  const ulonglong2* __restrict__ table, u64 mask,
                                  float r2, float re, int* counter, int2* out, long long cap, u64* stats,
                                  int qbase, u64* work) {
    SINK(sink, counter, out, cap)
    Ctx c;
    c.pts = pts; c.rows = rows; c.ukeys = ukeys; c.cstart = cstart; c.U = U; c.table = table; c.mask = mask;
    c.sink = sink; c.r2 = r2; c.re2 = re * re; c.qbase = qbase;
    c.cs = geo[6];
    float inv = 1.f / c.cs;
#pragma unroll
    for (int d = 0; d < 6; ++d) { c.lo[d] = geo[d]; c.ncell[d] = ncell[d]; }
    c.probes = c.tested = c.hits = 0;
    const long long total = Q * NJ, stride = (long long)gridDim.x * blockDim.x;
    for (long long first = blockIdx.x * (long long)blockDim.x; first < total; first += stride) {
        long long it = first + threadIdx.x;
        if (it < total) {
            c.qi = (int)(it / NJ);
            int j = (int)(it - (long long)c.qi * NJ);
            load6(q, c.qi, c.q);
#pragma unroll
            for (int d = 0; d < 6; ++d) c.base[d] = (int)floorf((c.q[d] - re - c.lo[d]) * inv);
            float acc = 0.f; u64 key = 0;
#if STAGE < 2
            u64 p0 = c.probes, t0 = c.tested;
#endif
            if (fixed<0>(c, j, acc, key)) walk<SPLIT>(c, acc, key);
#if STAGE < 2
            if (work) work[it] = ((c.probes - p0) << 32) | (c.tested - t0);   // per item: probes, tested points
#endif
        }
#if STAGE == 2
        flush(c.sink);
#endif
    }
#if STAGE < 2
    add_stats(stats, c.probes, c.tested, c.hits);
#endif
}
'''


class _Grid(Lookup):
    hashed = 0

    def __init__(self, hashes, radius: float, cell: float = 1.0, split: int | None = None, block: int = 256,
                 blockbuf: bool = False):
        super().__init__(radius)
        t0 = sync()
        h = as_points(hashes)
        del hashes                          # a caller that drops its reference lets the copy go early
        self.n = len(h)
        self.cell = cell
        self.cs = float(cell * self.re)
        self.nper = math.ceil(2 / cell - 1e-9) + 1                       # cells per axis a ball can touch
        self.split = split if split is not None else {2: 6, 3: 5}.get(self.nper, 4)
        self.block = block
        lo = h.min(0).values - self.cs
        ncell = torch.floor((h.max(0).values - lo) / self.cs).long() + 2
        self.bits = int(ncell.max().item()).bit_length()
        if 6 * self.bits > 63:
            raise ValueError('grid too large for 64-bit cell keys')
        self.geo = torch.cat([lo, torch.tensor([self.cs], device=DEV)]).float().contiguous()
        self.ncell = ncell.int().contiguous()
        nj = self.nper ** self.split
        rest = ''.join(f'(D) == {d} ? {self.nper ** (self.split - 1 - d)} : ' for d in range(self.split))
        defines = {'NPER': self.nper, 'SPLIT': self.split, 'NJ': nj, 'BITS': self.bits, 'HASHED': self.hashed,
                   'POW_REST(D)': f'({rest}1)', 'BLOCKBUF': int(blockbuf)}
        tc = sync()
        self.mods = {s: compile_module(KERNEL, dict(defines, STAGE=s)) for s in (0, 1, 2)}
        self.kern = {s: m.get_function('lookup') for s, m in self.mods.items()}
        self.compile_s = sync() - tc
        key = torch.empty(len(h), dtype=torch.long, device=DEV)
        self.mods[2].get_function('cell_keys')(((len(h) + 255) // 256,), (256,),
                                               (ptr(h), np.int64(len(h)), ptr(self.geo), ptr(key)))
        key, order = torch.sort(key)
        self.ukeys, count = torch.unique_consecutive(key, return_counts=True)
        del key
        self.cstart = torch.zeros(len(count) + 1, dtype=torch.int32, device=DEV)
        self.cstart[1:] = torch.cumsum(count, 0)
        del count
        self.pts = h[order]
        self.rows = order.int()
        del h, order
        self.occupied = len(self.ukeys)
        self.table, self.mask = torch.zeros(2, dtype=torch.int64, device=DEV), 0
        if self.hashed:
            self._build_table()
            self.ukeys = torch.zeros(1, dtype=torch.int64, device=DEV)   # the table replaces the sorted keys
        self.build_s = sync() - t0 - self.compile_s

    def _build_table(self):
        u = len(self.ukeys)
        size = 1 << max(10, (2 * u - 1).bit_length())
        self.table = torch.full((2 * size,), -1, dtype=torch.int64, device=DEV)
        self.mask = size - 1
        f = self.mods[2].get_function('insert')
        f(((u + 255) // 256,), (256,), (ptr(self.ukeys), ptr(self.cstart), np.int32(u), ptr(self.table), np.uint64(self.mask)))

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in (self.pts, self.rows, self.cstart, self.geo, self.ncell, self.ukeys, self.table))

    def items(self, nq: int) -> int:
        return nq * self.nper ** self.split

    def _launch(self, stage, q, qbase):
        total = len(q) * self.nper ** self.split
        blocks = min((total + self.block - 1) // self.block, 1 << 16)
        self.kern[stage]((blocks,), (self.block,), (
            ptr(q), np.int64(len(q)), ptr(self.geo), ptr(self.ncell), ptr(self.pts), ptr(self.rows),
            ptr(self.ukeys), ptr(self.cstart), np.int32(self.occupied), ptr(self.table), np.uint64(self.mask),
            self.r2, self.re, ptr(self.counter), ptr(self.out), np.int64(self.cap), ptr(self.stats), np.int32(qbase),
            np.uint64(self.work.data_ptr() if self.work is not None else 0)))


class GridSorted(_Grid):
    """Grid, cell found by binary search over the sorted occupied cell keys."""
    name = 'grid_sorted'
    hashed = 0


class GridHash(_Grid):
    """Grid, cell found in a hash table over the occupied cell keys."""
    name = 'grid_hash'
    hashed = 1
