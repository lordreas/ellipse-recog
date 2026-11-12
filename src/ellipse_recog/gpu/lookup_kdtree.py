"""Left-balanced k-d tree in one flat array, fixed-radius lookup with stack-free traversal (CUDA).

Construction after I. Wald, "GPU-friendly, parallel, and (almost-)in-place construction of left-
balanced k-d trees" (arXiv 2211.00120): one 32-bit tag per point (the node of the sub-tree the point
is in), log2(N) rounds of one sort by (tag, coordinate of the round's axis) and one tag update. The
sort is a 64-bit radix sort (``torch.sort``) of tag << 32 | order-preserving bits of the coordinate,
the variant the paper suggests in section 7.1. Split axis: level mod 6 (round robin), nothing stored.

Traversal after I. Wald, "A stack-free traversal algorithm for left-balanced k-d trees" (arXiv
2210.12859): the state is the current and the previous node; node n has children 2n+1, 2n+2. For a
fixed radius the far child is entered when the query is within the radius of the split plane.

Own addition for parallelism: with ``start_level`` = s, each query is split into 2^s threads, one per
sub-tree at level s. A thread first tests the nodes above level s whose left-most descendant on level
s is its sub-tree root (so each upper node is tested once), drops its sub-tree if a split plane on
the path is farther than the radius, and otherwise walks the sub-tree stack-free.
"""
from __future__ import annotations

import numpy as np
import torch

from .lookup_base import DEV, Lookup, as_points, compile_module, ptr, sync

BUILD = r'''
__device__ __forceinline__ unsigned ordered(float f) {
    unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// key = tag << 32 | ordered coordinate of axis `dim` of the point now at position i
extern "C" __global__ void make_keys(long long* key, const int* __restrict__ perm, const float* __restrict__ pts,
                                     long long N, long long first, int dim) {
    long long i = first + blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= N) return;
    key[i] = (key[i] & ~0xffffffffLL) | (long long)ordered(pts[6 * (long long)perm[i] + dim]);
}

__device__ __forceinline__ long long subtree_size(long long s, long long N, int L) {
    int l = 63 - __clzll(s + 1);
    long long fllc = ((s + 1) << (L - l - 1)) - 1;                  // first child on the lowest level
    long long full = (1LL << (L - l - 1)) - 1;
    long long low = N - fllc;
    low = low < 0 ? 0 : (low > (1LL << (L - l - 1)) ? (1LL << (L - l - 1)) : low);
    return full + low;
}

__device__ __forceinline__ long long segment_begin(long long s, long long N, int L, int l) {
    long long nls = s - ((1LL << l) - 1);
    long long inner = nls * ((1LL << (L - l - 1)) - 1);
    long long low = nls * (1LL << (L - l - 1));
    long long cap = N - ((1LL << (L - 1)) - 1);
    return (1LL << l) - 1 + inner + (low < cap ? low : cap);
}

extern "C" __global__ void update_tags(long long* key, long long N, int L, int l) {
    long long first = (1LL << l) - 1;
    long long i = first + blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= N) return;
    long long s = key[i] >> 32;
    long long pivot = segment_begin(s, N, L, l) + subtree_size(2 * s + 1, N, L);
    long long t = i < pivot ? 2 * s + 1 : (i > pivot ? 2 * s + 2 : s);
    key[i] = t << 32;
}

extern "C" __global__ void place(const long long* __restrict__ key, const int* __restrict__ perm,
                                 const float* __restrict__ pts, long long N, float* tree, int* rows) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= N) return;
    long long t = key[i] >> 32;
    int p = perm[i];
    rows[t] = p;
#pragma unroll
    for (int d = 0; d < 6; ++d) tree[STRIDE * t + d] = pts[6 * (long long)p + d];
#if STRIDE == 8
    tree[8 * t + 6] = 0.f; tree[8 * t + 7] = 0.f;
#endif
}
'''

QUERY = r'''
__device__ __forceinline__ void load_node(const float* __restrict__ t, long long i, float* v) {
#if STRIDE == 8
    const float4* a = reinterpret_cast<const float4*>(t + 8 * i);
    float4 x = __ldg(a), y = __ldg(a + 1);
    v[0] = x.x; v[1] = x.y; v[2] = x.z; v[3] = x.w; v[4] = y.x; v[5] = y.y;
#else
    load6(t, i, v);
#endif
}

__device__ __forceinline__ float pick(const float* v, int d) {
    return d == 0 ? v[0] : d == 1 ? v[1] : d == 2 ? v[2] : d == 3 ? v[3] : d == 4 ? v[4] : v[5];
}

struct Acc { u64 visits, tests, hits; };

__device__ __forceinline__ void test_node(const float* __restrict__ tree, const int* __restrict__ rows, long long n,
                                          const float* qv, int qi, float r2, const Sink& sink, Acc& acc) {
    acc.tests++;
#if STAGE > 0
    float p[6];
    load_node(tree, n, p);
    if (dist2(p, qv) <= r2) {
#if STAGE == 1
        acc.hits++;
#else
        emit(qi, __ldg(rows + n), sink);
#endif
    }
#endif
}

// one (query, sub-tree on level L0) item
__device__ __forceinline__ void item(const float* __restrict__ tree, const int* __restrict__ rows, long long N, int L0,
                                     const float* qv, int qi, long long si, float r2, float re, const Sink& sink, Acc& acc) {
    long long s = (1LL << L0) - 1 + si;                              // sub-tree root on level L0
    bool reach = true;
    for (int l = 0; l < L0; ++l) {
        long long a = ((s + 1) >> (L0 - l)) - 1;                       // ancestor on level l
        int right = (int)(((s + 1) >> (L0 - l - 1)) & 1);
        float sd = pick(qv, l % 6) - __ldg(tree + STRIDE * a + l % 6);
        if (right ? sd < -re : sd > re) reach = false;
        if ((((a + 1) << (L0 - l)) - 1) == s) test_node(tree, rows, a, qv, qi, r2, sink, acc);  // s left-most below a
    }
    if (!reach || s >= N) return;
    // stack-free walk of the sub-tree under s (Wald 2022), fixed radius
    const long long stop = s == 0 ? -1 : (s - 1) >> 1;
    long long curr = s, prev = stop;
    int dim = L0 % 6;
    while (true) {
        const long long parent = ((curr + 1) >> 1) - 1;
        if (curr >= N) {                                               // child does not exist
            prev = curr; curr = parent; dim = dim == 0 ? 5 : dim - 1;
            continue;
        }
        acc.visits++;
        const bool from_parent = prev < curr;
        if (from_parent) test_node(tree, rows, curr, qv, qi, r2, sink, acc);
        const float sd = pick(qv, dim) - __ldg(tree + STRIDE * curr + dim);
        const long long close = 2 * curr + 1 + (sd > 0.f), far = 2 * curr + 2 - (sd > 0.f);
        long long next;
        if (from_parent) next = close;
        else if (prev == close) next = fabsf(sd) <= re ? far : parent;
        else next = parent;
        if (next == stop) break;
        if (next == parent) dim = dim == 0 ? 5 : dim - 1;
        else dim = dim == 5 ? 0 : dim + 1;
        prev = curr; curr = next;
    }
}

extern "C" __global__ void lookup(const float* __restrict__ q, long long Q, const float* __restrict__ tree,
                                  const int* __restrict__ rows, long long N, int L0,
                                  float r2, float re, int* counter, int2* out, long long cap, u64* stats,
                                  int qbase, u64* work) {
    SINK(sink, counter, out, cap)
    Acc acc{0, 0, 0};
    const long long nsub = 1LL << L0, total = Q * nsub, stride = (long long)gridDim.x * blockDim.x;
    for (long long first = blockIdx.x * (long long)blockDim.x; first < total; first += stride) {
        long long it = first + threadIdx.x;
        if (it < total) {
#if QMAJOR
            long long qi = it >> L0, si = it & (nsub - 1);
#else
            long long si = it / Q, qi = it - si * Q;
#endif
            float qv[6];
            load6(q, qi, qv);
#if STAGE < 2
            u64 v0 = acc.visits, t0 = acc.tests;
#endif
            item(tree, rows, N, L0, qv, qbase + (int)qi, si, r2, re, sink, acc);
#if STAGE < 2
            if (work) work[it] = ((acc.visits - v0) << 32) | (acc.tests - t0);   // per item: visits, tests
#endif
        }
#if STAGE == 2
        flush(sink);
#endif
    }
#if STAGE < 2
    add_stats(stats, acc.visits, acc.tests, acc.hits);
#endif
}
'''


def _sort_order(q: torch.Tensor, cell: float) -> torch.Tensor:
    """Order of the queries along a Morton curve of a grid with the given cell size (bits interleaved)."""
    idx = torch.floor((q - q.min(0).values) / cell).long().clamp(0, 1023)   # 10 bits per axis
    code = torch.zeros(len(q), dtype=torch.long, device=DEV)
    for b in range(9, -1, -1):
        for d in range(6):
            code = (code << 1) | ((idx[:, d] >> b) & 1)
    return torch.argsort(code)


class KDTree(Lookup):
    """Left-balanced k-d tree (round-robin axes), built on the GPU, stack-free fixed-radius traversal."""
    name = 'kdtree'

    def __init__(self, hashes, radius: float, start_level: int = 12, qmajor: bool = True,
                 sort_queries: bool = False, stride: int = 6, block: int = 128, blockbuf: bool = False):
        super().__init__(radius)
        if stride not in (6, 8):
            raise ValueError('stride is 6 or 8 floats')
        tc = sync()
        build = compile_module(BUILD, dict(STRIDE=stride))
        self.mods = {s: compile_module(QUERY, dict(STAGE=s, QMAJOR=int(qmajor), STRIDE=stride, BLOCKBUF=int(blockbuf)))
                     for s in (0, 1, 2)}
        self.kern = {s: m.get_function('lookup') for s, m in self.mods.items()}
        t0 = sync()
        self.compile_s = t0 - tc
        h = as_points(hashes)
        self.n = N = len(h)
        self.levels = L = N.bit_length()
        self.start_level = max(0, min(start_level, L - 2))
        self.sort_queries, self.stride, self.block = sort_queries, stride, block
        key = torch.zeros(N, dtype=torch.long, device=DEV)
        perm = torch.arange(N, dtype=torch.int32, device=DEV)
        mk, up = build.get_function('make_keys'), build.get_function('update_tags')
        for l in range(L - 1):
            # nodes above level l-1 are in place; level l-1 got its tags in the last round, unsorted
            first = (1 << (l - 1)) - 1 if l else 0
            grid = ((N - first + 255) // 256,)
            mk(grid, (256,), (ptr(key), ptr(perm), ptr(h), np.int64(N), np.int64(first), np.int32(l % 6)))
            sk, idx = torch.sort(key[first:])
            key[first:] = sk
            perm[first:] = perm[first:][idx]
            del sk, idx
            up(grid, (256,), (ptr(key), np.int64(N), np.int32(L), np.int32(l)))
        self.tree = torch.empty(N * stride, dtype=torch.float32, device=DEV)
        self.rows = torch.empty(N, dtype=torch.int32, device=DEV)
        build.get_function('place')(((N + 255) // 256,), (256,),
                                    (ptr(key), ptr(perm), ptr(h), np.int64(N), ptr(self.tree), ptr(self.rows)))
        del key, perm, h
        self.build_s = sync() - t0

    @property
    def nbytes(self) -> int:
        return self.tree.nbytes + self.rows.nbytes

    def items(self, nq: int) -> int:
        return nq << self.start_level

    def _launch(self, stage, q, qbase):
        total = len(q) << self.start_level
        blocks = min((total + self.block - 1) // self.block, 1 << 16)
        self.kern[stage]((blocks,), (self.block,), (
            ptr(q), np.int64(len(q)), ptr(self.tree), ptr(self.rows), np.int64(self.n), np.int32(self.start_level),
            self.r2, self.re, ptr(self.counter), ptr(self.out), np.int64(self.cap), ptr(self.stats), np.int32(qbase),
            np.uint64(self.work.data_ptr() if self.work is not None else 0)))

    def _prepare(self, q):
        if not self.sort_queries or not len(q):
            return q, None
        order = _sort_order(q, 2 * self.r)
        return q[order], order

    def check(self) -> bool:
        """k-d property of every node against its children's sub-tree bounds (small trees, tests)."""
        t = self.tree.view(-1, self.stride)[:, :6].cpu().numpy()
        n = len(t)

        def sub(i):
            out, todo = [], [i]
            while todo:
                j = todo.pop()
                if j < n:
                    out.append(j)
                    todo += [2 * j + 1, 2 * j + 2]
            return out
        for i in range(n):
            d = (i + 1).bit_length() - 1
            d %= 6
            left, right = sub(2 * i + 1), sub(2 * i + 2)
            if left and t[left, d].max() > t[i, d] or right and t[right, d].min() < t[i, d]:
                return False
            if len(left) < len(right):
                return False
        return True
