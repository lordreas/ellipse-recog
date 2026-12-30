"""GPU part of the landmark-map decision rules (``core/lmrules.py``; option ``lmrule`` of ``ours_gpu``).

``LmGrid`` holds the map landmarks in float64 with their type, sorted into square cells of ``cell`` metres in x, y
(``cell`` = half the density radius, a bucket size only: it changes no result; dense cells over the map extent;
occupied cells only for a wide map, DENSE_MAX). The count grid of the engine holds float32 positions relative to the map centre;
the rules compare offsets with 0.3 m and 3 sigma in float64 as the offline scripts (SciPy k-d trees) do, so the map
landmarks are kept here once more in float64 (24 bytes per landmark plus 4 per cell).

Per query, for P poses (the top groups and their moved copies) and n query landmarks:

1. ``lm_near``, one thread per (pose, query landmark): the landmark moved by the pose (``x @ R.T + t`` with NumPy's
   operation order), the nearest map landmark of the same type within ``reach`` in 3-D and in 2-D (x, y), and the
   number of map landmarks of the type within ``rho`` (ball and disc); ``reach`` is the largest offset that the rule
   reads (``core.lmrules.reach``: the count radius of test 2), so no value of its own;
2. ``lm_unique``, one block per pose: one-to-one assignment, each map landmark kept by the closest query landmark
   (ties: the lower query index, as the stable sort of the offline scripts).

Returned (P, n): assigned offsets d3, d2 (inf where none) and the counts n3, n2. CuPy only (no PyTorch).
"""
from __future__ import annotations

import functools
import math

import numpy as np

SOURCE = r'''
typedef long long i64;
#define INF __longlong_as_double(0x7ff0000000000000LL)

extern "C" __global__ void lm_near(const double* __restrict__ P, int np_, const double* __restrict__ xq,
                                   const int* __restrict__ qt, int n, const double* __restrict__ gx,
                                   const int* __restrict__ gt, const int* __restrict__ gid,
                                   const int* __restrict__ start, int nx, int ny, double lox, double loy, double cell,
                                   int rnear, int rdens, double reach, double rho,
                                   int* __restrict__ j3, double* __restrict__ d3, int* __restrict__ j2,
                                   double* __restrict__ d2, int* __restrict__ n3, int* __restrict__ n2) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= np_ * n) return;
    int p = k / n, i = k - p * n;
    const double* T = P + 12 * p;              // rows of the 3 x 4 pose
    double x = xq[3 * i], y = xq[3 * i + 1], z = xq[3 * i + 2];
    // x @ R.T + t as NumPy (OpenBLAS): fma(z, c, fma(y, b, x * a)), then + t
    double qx = __dadd_rn(__fma_rn(z, T[2], __fma_rn(y, T[1], __dmul_rn(x, T[0]))), T[3]);
    double qy = __dadd_rn(__fma_rn(z, T[6], __fma_rn(y, T[5], __dmul_rn(x, T[4]))), T[7]);
    double qz = __dadd_rn(__fma_rn(z, T[10], __fma_rn(y, T[9], __dmul_rn(x, T[8]))), T[11]);
    int typ = qt[i];
    int cx = (int)floor(__ddiv_rn(__dsub_rn(qx, lox), cell)), cy = (int)floor(__ddiv_rn(__dsub_rn(qy, loy), cell));
    double b3 = INF, b2 = INF, rho2 = __dmul_rn(rho, rho);
    int bj3 = -1, bj2 = -1, c3 = 0, c2 = 0;
    for (int a = cx - rdens; a <= cx + rdens; ++a) {
        if (a < 0 || a >= nx) continue;
        for (int b = cy - rdens; b <= cy + rdens; ++b) {
            if (b < 0 || b >= ny) continue;
            bool nearc = a >= cx - rnear && a <= cx + rnear && b >= cy - rnear && b <= cy + rnear;
            int c = a * ny + b;
            for (int e = start[c]; e < start[c + 1]; ++e) {
                if (gt[e] != typ) continue;
                double dx = __dsub_rn(qx, gx[3 * e]), dy = __dsub_rn(qy, gx[3 * e + 1]), dz = __dsub_rn(qz, gx[3 * e + 2]);
                double s2 = __dadd_rn(__dmul_rn(dx, dx), __dmul_rn(dy, dy));
                double s3 = __dadd_rn(s2, __dmul_rn(dz, dz));
                if (s3 <= rho2) ++c3;
                if (s2 <= rho2) ++c2;
                if (!nearc) continue;
                int id = gid[e];
                if (s3 < b3 || (s3 == b3 && id < bj3)) { b3 = s3; bj3 = id; }
                if (s2 < b2 || (s2 == b2 && id < bj2)) { b2 = s2; bj2 = id; }
            }
        }
    }
    double e3 = __dsqrt_rn(b3), e2 = __dsqrt_rn(b2);
    j3[k] = (bj3 >= 0 && e3 <= reach) ? bj3 : -1; d3[k] = (bj3 >= 0 && e3 <= reach) ? e3 : INF;
    j2[k] = (bj2 >= 0 && e2 <= reach) ? bj2 : -1; d2[k] = (bj2 >= 0 && e2 <= reach) ? e2 : INF;
    n3[k] = c3; n2[k] = c2;
}

// lm_near with occupied cells only (sorted cell keys a * ny + b, binary search): the same cells in the same order, the
// same landmarks in the same order, so the same results (LmGrid with a sparse table, docs/scale_lookup.md)
extern "C" __global__ void lm_near_sparse(const double* __restrict__ P, int np_, const double* __restrict__ xq,
                                   const int* __restrict__ qt, int n, const double* __restrict__ gx,
                                   const int* __restrict__ gt, const int* __restrict__ gid,
                                   const i64* __restrict__ ukey, const int* __restrict__ ustart, int nu,
                                   int nx, int ny, double lox, double loy, double cell,
                                   int rnear, int rdens, double reach, double rho,
                                   int* __restrict__ j3, double* __restrict__ d3, int* __restrict__ j2,
                                   double* __restrict__ d2, int* __restrict__ n3, int* __restrict__ n2) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= np_ * n) return;
    int p = k / n, i = k - p * n;
    const double* T = P + 12 * p;
    double x = xq[3 * i], y = xq[3 * i + 1], z = xq[3 * i + 2];
    double qx = __dadd_rn(__fma_rn(z, T[2], __fma_rn(y, T[1], __dmul_rn(x, T[0]))), T[3]);
    double qy = __dadd_rn(__fma_rn(z, T[6], __fma_rn(y, T[5], __dmul_rn(x, T[4]))), T[7]);
    double qz = __dadd_rn(__fma_rn(z, T[10], __fma_rn(y, T[9], __dmul_rn(x, T[8]))), T[11]);
    int typ = qt[i];
    int cx = (int)floor(__ddiv_rn(__dsub_rn(qx, lox), cell)), cy = (int)floor(__ddiv_rn(__dsub_rn(qy, loy), cell));
    double b3 = INF, b2 = INF, rho2 = __dmul_rn(rho, rho);
    int bj3 = -1, bj2 = -1, c3 = 0, c2 = 0;
    for (int a = cx - rdens; a <= cx + rdens; ++a) {
        if (a < 0 || a >= nx) continue;
        for (int b = cy - rdens; b <= cy + rdens; ++b) {
            if (b < 0 || b >= ny) continue;
            bool nearc = a >= cx - rnear && a <= cx + rnear && b >= cy - rnear && b <= cy + rnear;
            const i64 c = (i64)a * ny + b;
            int lo = 0, hi = nu;
            while (lo < hi) { int mid = (lo + hi) >> 1; if (ukey[mid] < c) lo = mid + 1; else hi = mid; }
            if (lo >= nu || ukey[lo] != c) continue;
            for (int e = ustart[lo]; e < ustart[lo + 1]; ++e) {
                if (gt[e] != typ) continue;
                double dx = __dsub_rn(qx, gx[3 * e]), dy = __dsub_rn(qy, gx[3 * e + 1]), dz = __dsub_rn(qz, gx[3 * e + 2]);
                double s2 = __dadd_rn(__dmul_rn(dx, dx), __dmul_rn(dy, dy));
                double s3 = __dadd_rn(s2, __dmul_rn(dz, dz));
                if (s3 <= rho2) ++c3;
                if (s2 <= rho2) ++c2;
                if (!nearc) continue;
                int id = gid[e];
                if (s3 < b3 || (s3 == b3 && id < bj3)) { b3 = s3; bj3 = id; }
                if (s2 < b2 || (s2 == b2 && id < bj2)) { b2 = s2; bj2 = id; }
            }
        }
    }
    double e3 = __dsqrt_rn(b3), e2 = __dsqrt_rn(b2);
    j3[k] = (bj3 >= 0 && e3 <= reach) ? bj3 : -1; d3[k] = (bj3 >= 0 && e3 <= reach) ? e3 : INF;
    j2[k] = (bj2 >= 0 && e2 <= reach) ? bj2 : -1; d2[k] = (bj2 >= 0 && e2 <= reach) ? e2 : INF;
    n3[k] = c3; n2[k] = c2;
}

// one-to-one: query landmark i keeps its map landmark unless another one is closer (or as close with a lower index)
// One-to-one assignment in O(n) per pose (was O(n^2)): a hash table per block (global scratch, 2^tb slots, at least
// twice n; keys -1 = empty) keeps per map landmark the smallest distance (bits of a non-negative double: their order
// as unsigned integers is the order of the values), then the smallest query index among the landmarks at that distance.
// Query landmark i is kept when it is that (distance, index) minimum: the pairwise test (d[q] < d[i] or (d[q] == d[i]
// and q < i)) gives the same set.
__device__ __forceinline__ unsigned int lu_slot(int m, int tb) {
    return (unsigned int)(((unsigned long long)(unsigned int)m * 0x9E3779B97F4A7C15ULL) >> (64 - tb));
}

__device__ unsigned int lu_find(int* __restrict__ tk, int tb, int m, bool insert) {
    const unsigned int mask = (1u << tb) - 1;
    unsigned int s = lu_slot(m, tb);
    while (true) {
        const int k = insert ? atomicCAS(tk + s, -1, m) : tk[s];
        if (k == m || (insert && k == -1)) return s;
        s = (s + 1) & mask;
    }
}

extern "C" __global__ void lm_unique(int n, const int* __restrict__ j, const double* __restrict__ d,
                                     double* __restrict__ out, int* __restrict__ utk,
                                     unsigned long long* __restrict__ utd, int* __restrict__ uti, int tb) {
    const int* jp = j + (i64)blockIdx.x * n;
    const double* dp = d + (i64)blockIdx.x * n;
    double* op = out + (i64)blockIdx.x * n;
    int* tk = utk + ((i64)blockIdx.x << tb);
    unsigned long long* td = utd + ((i64)blockIdx.x << tb);
    int* ti = uti + ((i64)blockIdx.x << tb);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (jp[i] >= 0) atomicMin(td + lu_find(tk, tb, jp[i], true), (unsigned long long)__double_as_longlong(dp[i]));
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (jp[i] >= 0) {
            const unsigned int s = lu_find(tk, tb, jp[i], false);
            if ((unsigned long long)__double_as_longlong(dp[i]) == td[s]) atomicMin(ti + s, i);
        }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int ji = jp[i];
        bool keep = false;
        if (ji >= 0) {
            const unsigned int s = lu_find(tk, tb, ji, false);
            keep = ti[s] == i;
        }
        op[i] = keep ? dp[i] : INF;
    }
}
'''


@functools.cache
def _kernels():
    import cupy as cp
    mod = cp.RawModule(code=SOURCE, options=('--std=c++17',))
    return mod.get_function('lm_near'), mod.get_function('lm_unique'), mod.get_function('lm_near_sparse')


# dense cell tables up to this many cells; a wider map keeps its occupied cells only (sorted keys, binary search in the
# kernel; the same results). The dense table grows with the area of the map's bounding box (joint maps of separate
# places: 14 GB of host memory for a 200 km x 20 km box), the sparse one with the landmarks (docs/scale_lookup.md)
DENSE_MAX = 1 << 26


class LmGrid:
    """Map landmarks (float64) and their type in x, y cells of ``cell`` = ``rho`` / 2 metres (dense table, or occupied
    cells only when the dense table would exceed ``DENSE_MAX`` cells). ``reach``: the nearest map landmark of the type
    is kept only within this offset (``core.lmrules.reach``); the search covers ``rnear`` cells around the query."""

    def __init__(self, xyz: np.ndarray, tag: np.ndarray | None, reach: float, rho: float):
        import cupy as cp
        xyz = np.asarray(xyz, np.float64)
        tag = np.zeros(len(xyz), np.int32) if tag is None else np.asarray(tag, np.int32)
        self.reach, self.rho = float(reach), float(rho)
        self.cell = self.rho / 2
        self.rnear = max(1, int(math.ceil(self.reach / self.cell)))
        self.rdens = max(self.rnear, int(math.ceil(self.rho / self.cell)))
        lo = xyz[:, :2].min(0) - self.cell
        ij = np.floor((xyz[:, :2] - lo) / self.cell).astype(np.int64)
        self.nx, self.ny = int(ij[:, 0].max()) + 2, int(ij[:, 1].max()) + 2
        c = ij[:, 0] * self.ny + ij[:, 1]
        order = np.argsort(c, kind='stable')
        self.lo = lo
        self.gx = cp.asarray(np.ascontiguousarray(xyz[order]))
        self.gt = cp.asarray(tag[order])
        self.gid = cp.asarray(order.astype(np.int32))
        self.sparse = self.nx * self.ny > DENSE_MAX
        if self.sparse:
            uk, cnt = np.unique(c[order], return_counts=True)
            self.ukey = cp.asarray(uk.astype(np.int64))
            self.ustart = cp.asarray(np.r_[0, np.cumsum(cnt)].astype(np.int32))
            self.start = None
        else:
            start = np.zeros(self.nx * self.ny + 1, np.int64)
            np.add.at(start, c + 1, 1)
            self.start = cp.asarray(np.cumsum(start).astype(np.int32))

    def assign(self, P: np.ndarray, x: np.ndarray, qtag: np.ndarray, two_d: bool = True,
               count_radius: float | None = None) -> dict:
        """P (np, 3, 4) poses, x (n, 3) levelled query landmarks, qtag (n,) types; dict of (np, n) numpy arrays.
        ``count_radius`` (test 2 only; docs/runtime_cuda.md section 10): only the number of assigned 3-D offsets within
        the radius per pose, counted on the GPU, comes back: dict(c3=(np,) int)."""
        import cupy as cp
        near, uniq, near_sp = _kernels()
        npo, n = len(P), len(x)
        Pd = cp.asarray(np.ascontiguousarray(P, np.float64).reshape(-1))
        xd = cp.asarray(np.ascontiguousarray(x, np.float64))
        td = cp.asarray(np.asarray(qtag, np.int32))
        j3, j2 = cp.empty((npo, n), cp.int32), cp.empty((npo, n), cp.int32)
        d3, d2 = cp.empty((npo, n), cp.float64), cp.empty((npo, n), cp.float64)
        n3, n2 = cp.empty((npo, n), cp.int32), cp.empty((npo, n), cp.int32)
        tot = npo * n
        tail = (np.int32(self.nx), np.int32(self.ny), np.float64(self.lo[0]), np.float64(self.lo[1]),
                np.float64(self.cell), np.int32(self.rnear), np.int32(self.rdens), np.float64(self.reach),
                np.float64(self.rho), j3, d3, j2, d2, n3, n2)
        if self.sparse:
            near_sp(((tot + 127) // 128,), (128,), (Pd, np.int32(npo), xd, td, np.int32(n), self.gx, self.gt, self.gid,
                                                    self.ukey, self.ustart, np.int32(len(self.ukey))) + tail)
        else:
            near(((tot + 127) // 128,), (128,), (Pd, np.int32(npo), xd, td, np.int32(n), self.gx, self.gt, self.gid,
                                                 self.start) + tail)
        a3 = cp.empty_like(d3)
        tb = max(6, int(2 * max(n, 1) - 1).bit_length())      # scratch of lm_unique: 2^tb slots per pose
        tk = cp.full((npo << tb,), -1, cp.int32)
        tdist = cp.full((npo << tb,), -1, cp.int64)          # not td: td holds the query types (c3_obj below)
        ti = cp.full((npo << tb,), 0x7fffffff, cp.int32)
        uniq((npo,), (128,), (np.int32(n), j3, d3, a3, tk, tdist, ti, np.int32(tb)))
        if count_radius is not None:                        # the test-2 counts only: npo numbers to the host
            hit = a3 <= float(count_radius)
            # c3_obj: the same count over the query objects only (tag 0; third test F, docs/map_null.md 17)
            return dict(c3=cp.count_nonzero(hit, axis=1).get(),
                        c3_obj=cp.count_nonzero(hit & (td == 0)[None, :], axis=1).get())
        a2 = d2
        if two_d:                                           # the 2-D form needs its own one-to-one assignment
            a2 = cp.empty_like(d2)
            tk.fill(-1)
            tdist.fill(-1)
            ti.fill(0x7fffffff)
            uniq((npo,), (128,), (np.int32(n), j2, d2, a2, tk, tdist, ti, np.int32(tb)))
        out = cp.stack([a3, a2])
        cnt = cp.stack([n3, n2])
        o, c = out.get(), cnt.get()                         # one wait
        return dict(d3=o[0], d2=o[1], n3=c[0], n2=c[1])
