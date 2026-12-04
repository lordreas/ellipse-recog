"""CUDA kernels of the CuPy-only front-end (``landmarks/frontend_cuda.py``; docs/runtime_cuda.md).

The object kernels are those of ``extract_kernels.py`` (unchanged source, compiled into the same module). New here:

- ``fe_join_level``: the submap join (``p @ T[:3, :3].T + T[:3, 3]`` per scan) and the levelling (``p @ R.T``) in
  float64 with the operation order of NumPy's matrix product on this workstation (OpenBLAS: ``fma(z, c, fma(y, b,
  x * a))``; measured bit-identical on 600,000 points, docs/runtime_cuda.md), plus the float32 copy that the object
  detector reads (``tls_bench._objects`` rounds the levelled cloud to float32);
- the top-view steps up to the two occupancy images (``topview_corners.TopviewCorners.run``): horizontal range
  crop and the minimum / maximum of x and y (``tv_select``), lowest z per ground cell (``tv_ground``), 3 x 3 cell
  minimum (``tv_ground3``), height above the ground and the band images (``tv_image``). Every deciding float operation
  is the NumPy expression in NumPy's order with round-to-nearest intrinsics (no fused multiply-add).

All kernels take CuPy arrays (device pointers) and run on CuPy's current stream.
"""
from __future__ import annotations

import functools

from .extract_kernels import SOURCE as OBJECT_SOURCE

SOURCE = r'''
// ---- front-end: join and levelling ------------------------------------------------------------------------------
// flags bit 0: move every point with the pose of its scan (T: nscan x 12, rows of the 3 x 4 matrix);
// bit 1: level with R (3 x 3, row-major). starts: first point of every scan (nscan + 1 entries).
extern "C" __global__ void fe_join_level(const float* __restrict__ pts, int n, const int* __restrict__ starts,
                                         int nscan, const double* __restrict__ T, const double* __restrict__ R,
                                         int flags, double* __restrict__ out64, float* __restrict__ out32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double x = (double)pts[3 * i], y = (double)pts[3 * i + 1], z = (double)pts[3 * i + 2];
    if (flags & 1) {
        int lo = 0, hi = nscan;
        while (hi - lo > 1) { int mid = (lo + hi) >> 1; if (starts[mid] <= i) lo = mid; else hi = mid; }
        const double* t = T + 12 * lo;
        double a = __dadd_rn(__fma_rn(z, t[2], __fma_rn(y, t[1], __dmul_rn(x, t[0]))), t[3]);
        double b = __dadd_rn(__fma_rn(z, t[6], __fma_rn(y, t[5], __dmul_rn(x, t[4]))), t[7]);
        double c = __dadd_rn(__fma_rn(z, t[10], __fma_rn(y, t[9], __dmul_rn(x, t[8]))), t[11]);
        x = a; y = b; z = c;
    }
    if (flags & 2) {
        double a = __fma_rn(z, R[2], __fma_rn(y, R[1], __dmul_rn(x, R[0])));
        double b = __fma_rn(z, R[5], __fma_rn(y, R[4], __dmul_rn(x, R[3])));
        double c = __fma_rn(z, R[8], __fma_rn(y, R[7], __dmul_rn(x, R[6])));
        x = a; y = b; z = c;
    }
    out64[3 * i] = x; out64[3 * i + 1] = y; out64[3 * i + 2] = z;
    out32[3 * i] = __double2float_rn(x); out32[3 * i + 1] = __double2float_rn(y); out32[3 * i + 2] = __double2float_rn(z);
}

// ---- front-end: top-view corners up to the occupancy images ----------------------------------------------------
// 1. horizontal range crop (np.hypot) and min / max of x and y of the kept points (mm: min x, min y, max x, max y as
//    order-preserving codes); empties the ground grid and the images
extern "C" __global__ void tv_select(const double* __restrict__ p, int n, double rmin, double rmax,
                                     unsigned char* __restrict__ sel, u64* __restrict__ mm, u64* __restrict__ grid,
                                     int gsize, unsigned int* __restrict__ img, int img_words) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    for (int l = i; l < gsize; l += gridDim.x * blockDim.x) grid[l] = EMPTY;
    for (int l = i; l < img_words; l += gridDim.x * blockDim.x) img[l] = 0u;
    bool s = false;
    u64 ex = EMPTY, ey = EMPTY, fx = 0, fy = 0;
    if (i < n) {
        double x = p[3 * i], y = p[3 * i + 1];
        double r = hypot(x, y);
        s = (r >= rmin) && (r <= rmax);
        sel[i] = s;
        if (s) { ex = fx = ord_enc(x); ey = fy = ord_enc(y); }
    }
    for (int o = 16; o > 0; o >>= 1) {
        u64 a = __shfl_down_sync(FULL, ex, o), b = __shfl_down_sync(FULL, ey, o);
        u64 c = __shfl_down_sync(FULL, fx, o), d = __shfl_down_sync(FULL, fy, o);
        ex = a < ex ? a : ex; ey = b < ey ? b : ey; fx = c > fx ? c : fx; fy = d > fy ? d : fy;
    }
    if ((threadIdx.x & 31) == 0 && fx != 0) {
        atomicMin(&mm[0], ex); atomicMin(&mm[1], ey); atomicMax(&mm[2], fx); atomicMax(&mm[3], fy);
    }
}

// 2. lowest z per ground cell (ground_grid: o = floor(min / cell) * cell, ij = floor((p - o) / cell)); dims = largest
//    cell index + 1 (the shape of the processor's grid)
extern "C" __global__ void tv_ground(const double* __restrict__ p, int n, const unsigned char* __restrict__ sel,
                                     const u64* __restrict__ mm, double cell, int gw, int gh, u64* __restrict__ grid,
                                     int* __restrict__ dims) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !sel[i]) return;
    double ox = __dmul_rn(floor(__ddiv_rn(ord_dec(mm[0]), cell)), cell);
    double oy = __dmul_rn(floor(__ddiv_rn(ord_dec(mm[1]), cell)), cell);
    long long a = (long long)floor(__ddiv_rn(__dsub_rn(p[3 * i], ox), cell));
    long long b = (long long)floor(__ddiv_rn(__dsub_rn(p[3 * i + 1], oy), cell));
    if (a < 0 || b < 0 || a >= gw || b >= gh) { atomicMax(&dims[2], 1); return; }     // grid too small: caller fails
    atomicMin(&grid[a * gh + b], ord_enc(p[3 * i + 2]));
    atomicMax(&dims[0], (int)a + 1);
    atomicMax(&dims[1], (int)b + 1);
}

// 3. ground height per cell: minimum of the 3 x 3 cells inside the grid shape (scipy minimum_filter, mode constant,
//    cval inf); NaN where no cell of the 3 x 3 has a point
extern "C" __global__ void tv_ground3(const u64* __restrict__ grid, int gw, int gh, const int* __restrict__ dims,
                                      double* __restrict__ g) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= gw * gh) return;
    int a = c / gh, b = c - a * gh, A = dims[0], Bd = dims[1];
    u64 low = EMPTY;
    if (a < A && b < Bd)
        for (int da = -1; da <= 1; ++da)
            for (int db = -1; db <= 1; ++db) {
                int u = a + da, v = b + db;
                if (u >= 0 && v >= 0 && u < A && v < Bd) { u64 w = grid[u * gh + v]; low = w < low ? w : low; }
            }
    g[c] = low == EMPTY ? __longlong_as_double(0x7ff8000000000000LL) : ord_dec(low);
}

// 4. height above the ground (ground_at of the point's own cell) and the two band images (one byte per pixel, band b
//    at img + b * S * S, row = x index); cnt = points per band
extern "C" __global__ void tv_image(const double* __restrict__ p, int n, const unsigned char* __restrict__ sel,
                                    const u64* __restrict__ mm, double cell, const double* __restrict__ g, int gh,
                                    double px, double lo0, double hi0, double lo1, double hi1, int S,
                                    unsigned char* __restrict__ img, int* __restrict__ cnt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !sel[i]) return;
    double x = p[3 * i], y = p[3 * i + 1], z = p[3 * i + 2];
    double mx = ord_dec(mm[0]), my = ord_dec(mm[1]);
    double ox = __dmul_rn(floor(__ddiv_rn(mx, cell)), cell), oy = __dmul_rn(floor(__ddiv_rn(my, cell)), cell);
    long long a = (long long)floor(__ddiv_rn(__dsub_rn(x, ox), cell));
    long long b = (long long)floor(__ddiv_rn(__dsub_rn(y, oy), cell));
    double h = __dsub_rn(z, g[a * gh + b]);                    // NaN ground: no band
    bool in0 = h >= lo0 && h < hi0, in1 = h >= lo1 && h < hi1;
    if (!in0 && !in1) return;
    double four = __dmul_rn(4.0, px);
    double ix = __dsub_rn(__dmul_rn(floor(__ddiv_rn(mx, px)), px), four);
    double iy = __dsub_rn(__dmul_rn(floor(__ddiv_rn(my, px)), px), four);
    long long u = (long long)floor(__ddiv_rn(__dsub_rn(x, ix), px));
    long long v = (long long)floor(__ddiv_rn(__dsub_rn(y, iy), px));
    if (u < 0 || v < 0 || u >= S || v >= S) { atomicAdd(&cnt[2], 1); return; }   // image too small: caller fails
    for (int band = 0; band < 2; ++band) {
        if (!(band ? in1 : in0)) continue;
        atomicAdd(&cnt[band], 1);
        img[(long long)band * S * S + u * S + v] = 1;          // every writer stores the same value
    }
}

// ---- option f32 (docs/jetson_bevplace.md): join, levelling and top-view steps in float32 (another detector) ------
extern "C" __global__ void fe_join_level_f(const float* __restrict__ pts, int n, const int* __restrict__ starts,
                                           int nscan, const float* __restrict__ T, const float* __restrict__ R,
                                           int flags, float* __restrict__ out32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = pts[3 * i], y = pts[3 * i + 1], z = pts[3 * i + 2];
    if (flags & 1) {
        int lo = 0, hi = nscan;
        while (hi - lo > 1) { int mid = (lo + hi) >> 1; if (starts[mid] <= i) lo = mid; else hi = mid; }
        const float* t = T + 12 * lo;
        float a = x * t[0] + y * t[1] + z * t[2] + t[3];
        float b = x * t[4] + y * t[5] + z * t[6] + t[7];
        float c = x * t[8] + y * t[9] + z * t[10] + t[11];
        x = a; y = b; z = c;
    }
    if (flags & 2) {
        float a = x * R[0] + y * R[1] + z * R[2];
        float b = x * R[3] + y * R[4] + z * R[5];
        float c = x * R[6] + y * R[7] + z * R[8];
        x = a; y = b; z = c;
    }
    out32[3 * i] = x; out32[3 * i + 1] = y; out32[3 * i + 2] = z;
}
extern "C" __global__ void tv_select_f(const float* __restrict__ p, int n, float rmin, float rmax,
                                       unsigned char* __restrict__ sel, u64* __restrict__ mm, u64* __restrict__ grid,
                                       int gsize, unsigned int* __restrict__ img, int img_words) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    for (int l = i; l < gsize; l += gridDim.x * blockDim.x) grid[l] = EMPTY;
    for (int l = i; l < img_words; l += gridDim.x * blockDim.x) img[l] = 0u;
    bool s = false;
    u64 ex = EMPTY, ey = EMPTY, fx = 0, fy = 0;
    if (i < n) {
        float x = p[3 * i], y = p[3 * i + 1];
        float r = hypotf(x, y);
        s = (r >= rmin) && (r <= rmax);
        sel[i] = s;
        if (s) { ex = fx = ord_enc((double)x); ey = fy = ord_enc((double)y); }
    }
    for (int o = 16; o > 0; o >>= 1) {
        u64 a = __shfl_down_sync(FULL, ex, o), b = __shfl_down_sync(FULL, ey, o);
        u64 c = __shfl_down_sync(FULL, fx, o), d = __shfl_down_sync(FULL, fy, o);
        ex = a < ex ? a : ex; ey = b < ey ? b : ey; fx = c > fx ? c : fx; fy = d > fy ? d : fy;
    }
    if ((threadIdx.x & 31) == 0 && fx != 0) {
        atomicMin(&mm[0], ex); atomicMin(&mm[1], ey); atomicMax(&mm[2], fx); atomicMax(&mm[3], fy);
    }
}
extern "C" __global__ void tv_ground_f(const float* __restrict__ p, int n, const unsigned char* __restrict__ sel,
                                       const u64* __restrict__ mm, float cell, int gw, int gh, u64* __restrict__ grid,
                                       int* __restrict__ dims) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !sel[i]) return;
    float ox = floorf((float)ord_dec(mm[0]) / cell) * cell, oy = floorf((float)ord_dec(mm[1]) / cell) * cell;
    int a = (int)floorf((p[3 * i] - ox) / cell), b = (int)floorf((p[3 * i + 1] - oy) / cell);
    if (a < 0 || b < 0 || a >= gw || b >= gh) { atomicMax(&dims[2], 1); return; }
    atomicMin(&grid[(long long)a * gh + b], ord_enc((double)p[3 * i + 2]));
    atomicMax(&dims[0], a + 1);
    atomicMax(&dims[1], b + 1);
}
extern "C" __global__ void tv_image_f(const float* __restrict__ p, int n, const unsigned char* __restrict__ sel,
                                      const u64* __restrict__ mm, float cell, const double* __restrict__ g, int gh,
                                      float px, float lo0, float hi0, float lo1, float hi1, int S,
                                      unsigned char* __restrict__ img, int* __restrict__ cnt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !sel[i]) return;
    float x = p[3 * i], y = p[3 * i + 1], z = p[3 * i + 2];
    float mx = (float)ord_dec(mm[0]), my = (float)ord_dec(mm[1]);
    float ox = floorf(mx / cell) * cell, oy = floorf(my / cell) * cell;
    int a = (int)floorf((x - ox) / cell), b = (int)floorf((y - oy) / cell);
    float h = z - (float)g[(long long)a * gh + b];
    bool in0 = h >= lo0 && h < hi0, in1 = h >= lo1 && h < hi1;
    if (!in0 && !in1) return;
    float ix = floorf(mx / px) * px - 4.f * px, iy = floorf(my / px) * px - 4.f * px;
    int u = (int)floorf((x - ix) / px), v = (int)floorf((y - iy) / px);
    if (u < 0 || v < 0 || u >= S || v >= S) { atomicAdd(&cnt[2], 1); return; }
    for (int band = 0; band < 2; ++band) {
        if (!(band ? in1 : in0)) continue;
        atomicAdd(&cnt[band], 1);
        img[(long long)band * S * S + u * S + v] = 1;
    }
}
'''

NAMES = ('fe_join_level', 'tv_select', 'tv_ground', 'tv_ground3', 'tv_image', 'fe_join_level_f', 'tv_select_f',
         'tv_ground_f', 'tv_image_f')
OBJECT_NAMES = ('range_cells', 'ground_min', 'height_voxel_key', 'voxel_flags', 'voxel_mean', 'gather_sorted',
                'link_union', 'flatten', 'cluster_bounds', 'cluster_stats')


@functools.cache
def kernels() -> dict:
    import cupy as cp
    mod = cp.RawModule(code=OBJECT_SOURCE + SOURCE, options=('--std=c++17',))
    return {n: mod.get_function(n) for n in NAMES + OBJECT_NAMES}
