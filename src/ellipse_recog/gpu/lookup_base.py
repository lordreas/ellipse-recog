"""Fixed-radius lookup in descriptor space on the GPU: common interface and kernel helpers.

Every structure answers the question of ``cKDTree.query_ball_point``: for each query descriptor, all
map descriptors within the Euclidean radius. Kernels are CUDA source compiled at run time with CuPy
(``RawModule``); all memory is owned by PyTorch and the kernels get raw device pointers, so there is
no copy between the two libraries. Kernels run on the current PyTorch stream.

Output: one global pair counter, incremented once per coalesced group of hitting threads (warp-
aggregated atomic). Option ``blockbuf``: each thread block collects its pairs in shared memory and
copies them out with one atomic per round of its grid-stride loop; measured 2026-11-12, it was not
faster on the real map and slower for 2 x radius cells, so it is off by default. The pair buffer is
reused between calls; when it is too small the kernel runs again with a larger one. Reading the
counter is the one host synchronisation per call. Pair order is arbitrary.

Each kernel is compiled in three stages, so that the time can be split into its parts:
``probe`` (find the cells or walk the tree, no distance test), ``count`` (distance tests, pairs only
counted) and ``pairs`` (the normal lookup). The first two also count probes and tested points.
Distances are tested in single precision against the radius; the cell and tree pruning use the radius
plus ``MARGIN``, so rounding never prunes a pair that the distance test keeps.
"""
from __future__ import annotations

import time

import cupy as cp
import numpy as np
import torch

DEV = torch.device('cuda')
MARGIN = 1e-4                       # metres added to the radius for pruning (single-precision rounding)
STAGES = {'probe': 0, 'count': 1, 'pairs': 2}

COMMON = r'''
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
typedef unsigned long long u64;

__device__ __forceinline__ void load6(const float* __restrict__ p, long long i, float* v) {
    const float2* a = reinterpret_cast<const float2*>(p + 6 * i);
    float2 x = __ldg(a), y = __ldg(a + 1), z = __ldg(a + 2);
    v[0] = x.x; v[1] = x.y; v[2] = y.x; v[3] = y.y; v[4] = z.x; v[5] = z.y;
}

__device__ __forceinline__ float dist2(const float* a, const float* b) {
    float s = 0.f;
#pragma unroll
    for (int d = 0; d < 6; ++d) { float t = a[d] - b[d]; s += t * t; }
    return s;
}

#ifndef BLOCKBUF
#define BLOCKBUF 1
#endif
#define BUF 1024

// pair sink: a block collects its pairs in shared memory and copies them out with one global atomic
struct Sink { int2* sbuf; int* scount; int* sbase; int* counter; int2* out; long long cap; };

__device__ __forceinline__ void emit_global(int qi, int mi, const Sink& s) {
    cg::coalesced_group g = cg::coalesced_threads();
    int base = 0;
    if (g.thread_rank() == 0) base = atomicAdd(s.counter, (int)g.size());
    base = g.shfl(base, 0);
    long long pos = (long long)base + g.thread_rank();
    if (pos < s.cap) s.out[pos] = make_int2(qi, mi);
}

// one pair; pairs beyond the capacity are only counted
__device__ __forceinline__ void emit(int qi, int mi, const Sink& s) {
#if BLOCKBUF
    cg::coalesced_group g = cg::coalesced_threads();
    int base = 0;
    if (g.thread_rank() == 0) base = atomicAdd(s.scount, (int)g.size());
    base = g.shfl(base, 0);
    int slot = base + g.thread_rank();
    if (slot < BUF) s.sbuf[slot] = make_int2(qi, mi);
    else emit_global(qi, mi, s);                                     // block buffer full
#else
    emit_global(qi, mi, s);
#endif
}

// all threads of the block call this after each round of the grid-stride loop
__device__ __forceinline__ void flush(const Sink& s) {
#if BLOCKBUF
    __syncthreads();
    int n = min(*s.scount, BUF);
    if (threadIdx.x == 0 && n) *s.sbase = atomicAdd(s.counter, n);
    __syncthreads();
    if (n) {
        long long b = *s.sbase;
        for (int k = threadIdx.x; k < n; k += blockDim.x) if (b + k < s.cap) s.out[b + k] = s.sbuf[k];
    }
    __syncthreads();
    if (threadIdx.x == 0) *s.scount = 0;
    __syncthreads();
#endif
}

#if BLOCKBUF && STAGE == 2
#define SINK(s, counter, out, cap) \
    __shared__ int2 sbuf_[BUF]; __shared__ int scount_, sbase_; \
    if (threadIdx.x == 0) scount_ = 0; \
    __syncthreads(); \
    Sink s{sbuf_, &scount_, &sbase_, counter, out, cap};
#else
#define SINK(s, counter, out, cap) Sink s{nullptr, nullptr, nullptr, counter, out, cap};
#endif

// statistics of the probe and count stages: one atomic per warp
__device__ __forceinline__ void add_stats(u64* stats, u64 a, u64 b, u64 c) {
    for (int o = 16; o > 0; o >>= 1) {
        a += __shfl_down_sync(0xffffffffu, a, o);
        b += __shfl_down_sync(0xffffffffu, b, o);
        c += __shfl_down_sync(0xffffffffu, c, o);
    }
    if ((threadIdx.x & 31) == 0) { atomicAdd(stats, a); atomicAdd(stats + 1, b); atomicAdd(stats + 2, c); }
}
'''


def ptr(t: torch.Tensor) -> np.uint64:
    return np.uint64(t.data_ptr())


def sync() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


_MODULES: dict = {}


def compile_module(code: str, defines: dict) -> cp.RawModule:
    """Compiled and loaded once per process for each set of defines (CuPy also caches on disk)."""
    head = ''.join(f'#define {k} {v}\n' for k, v in defines.items())
    src = head + COMMON + code
    if src not in _MODULES:
        _MODULES[src] = cp.RawModule(code=src, options=('-std=c++17',))
        _MODULES[src].compile()
    return _MODULES[src]


def as_points(x) -> torch.Tensor:
    """(N, 6) float32 contiguous on the GPU from numpy or torch."""
    t = torch.as_tensor(x, device=DEV)
    if t.ndim != 2 or t.shape[1] != 6:
        raise ValueError('expected (N, 6) descriptors')
    return t.float().contiguous()


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class Lookup:
    """Base: fixed-radius 'report all' lookup. Subclasses build in ``__init__`` and implement ``_launch``.

    ``query(q)`` returns (query row, map row) as int64 tensors, pairs in no particular order. With
    ``int64=False`` they are int32 views of the reused output buffer: valid until the next call.
    ``build_s`` is the build time (without the one-time kernel compilation, ``compile_s``); ``nbytes``
    the GPU memory of the structure.
    """
    name = 'lookup'

    def __init__(self, radius: float):
        self.r = float(radius)
        self.r2 = np.float32(self.r * self.r)
        self.re = np.float32(self.r + MARGIN)
        self.cap = 1 << 20
        self.out = torch.empty((self.cap, 2), dtype=torch.int32, device=DEV)
        self.counter = torch.zeros(1, dtype=torch.int32, device=DEV)
        self.stats = torch.zeros(3, dtype=torch.int64, device=DEV)
        self.build_s = 0.0
        self.mods = {}
        self.timing = False                 # record CUDA events around the kernel of every call
        self.chunk = 1 << 18                # queries per kernel launch
        self.work = None                    # per-item work counts (``simt``)
        self.events = None

    # -- to implement ------------------------------------------------------------------------------
    def _launch(self, stage: int, q: torch.Tensor, qbase: int):
        """One kernel over the queries ``q``; their rows in the output start at ``qbase``."""
        raise NotImplementedError

    @property
    def nbytes(self) -> int:
        raise NotImplementedError

    # -- common ------------------------------------------------------------------------------------
    def _run(self, stage: int, q: torch.Tensor):
        if self.timing:
            self.events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            self.events[0].record()
        stream = torch.cuda.current_stream().cuda_stream
        with cp.cuda.ExternalStream(stream) if stream else _Null():
            for a in range(0, len(q), self.chunk):                   # short kernels: the display watchdog
                self._launch(stage, q[a:a + self.chunk], a)
        if self.timing:
            self.events[1].record()

    def kernel_ms(self) -> float:
        """GPU time of the last kernel (``timing`` on; call after a synchronisation)."""
        return self.events[0].elapsed_time(self.events[1])

    def _prepare(self, q: torch.Tensor):
        """Order of the queries for the kernel: (queries, permutation or None)."""
        return q, None

    def query(self, q, int64: bool = True):
        q, order = self._prepare(as_points(q))
        if not len(q):
            e = torch.empty(0, dtype=torch.int64 if int64 else torch.int32, device=DEV)
            return e, e.clone()
        while True:
            self.counter.zero_()
            self._run(2, q)
            n = int(self.counter.item())
            if n <= self.cap:
                break
            self.cap = int(n * 1.25) + 1024
            self.out = torch.empty((self.cap, 2), dtype=torch.int32, device=DEV)
        pairs = self.out[:n]
        if int64:
            pairs = pairs.long()
        qrow = pairs[:, 0] if order is None else order[pairs[:, 0].long()].to(pairs.dtype)
        return qrow, pairs[:, 1]

    def measure(self, q, stage: str) -> dict:
        """Run the probe or count stage; returns probes, tested points and pairs (count stage)."""
        q = self._prepare(as_points(q))[0]
        self.stats.zero_()
        self.counter.zero_()
        self._run(STAGES[stage], q)
        s = self.stats.tolist()
        return dict(probes=s[0], tested=s[1], pairs=s[2])

    def simt(self, q) -> dict:
        """Work per thread item and the share of lanes doing useful work in a warp (SIMT efficiency).

        Each item (one thread's share of one query) counts its probes (cell lookups, or k-d tree node
        visits) and tested points. A warp of 32 consecutive items takes as long as its busiest lane, so
        efficiency = sum of the work / (32 x sum over warps of the largest work in the warp).
        """
        q = self._prepare(as_points(q))[0]
        chunk, self.chunk = self.chunk, len(q)                        # one launch: item = thread order
        self.work = torch.zeros(self.items(len(q)), dtype=torch.int64, device=DEV)
        try:
            self.stats.zero_()
            self._run(1, q)
            w = self.work
        finally:
            self.work, self.chunk = None, chunk
        pad = (-len(w)) % 32
        out = {}
        for name, v in (('probe', w >> 32), ('test', w & 0xffffffff)):
            v = torch.cat([v, v.new_zeros(pad)]).view(-1, 32).double()
            out[f'{name}_simt'] = float(v.sum() / (32 * v.max(1).values.sum()).clamp_min(1))
            out[f'{name}_per_item_max'] = int(v.max())
        return out

    def release(self):
        """Free the output buffer (the structure keeps its arrays)."""
        self.cap = 1 << 10
        self.out = torch.empty((self.cap, 2), dtype=torch.int32, device=DEV)
