"""CUDA kernels of the GPU object extractor (``landmarks/objects_gpu.py``), compiled with CuPy.

The kernels reproduce the float64 processor code of ``landmarks/objects.py`` step by step, so that
the GPU gives the same voxels, the same clusters and the same float32 positions bit for bit:

- every float operation that decides a filter or a link uses the round-to-nearest intrinsics
  (``__dmul_rn`` etc.), which the compiler never contracts to a fused multiply-add, in the order
  that NumPy evaluates the expression;
- voxel centroids are sums in the input order of the points (as ``np.add.at``), one thread per voxel;
- connected components are a union-find that always hooks the larger root under the smaller, so the
  root of a component is its smallest voxel index, which also gives SciPy's label order;
- cluster centroids are rounded to float32 exactly as NumPy's sequential ``mean(0)`` (see 8b).

Only covariances and eigenvalues are summed in another order; the features differ from NumPy and
LAPACK by float64 rounding.

Kernels take raw device pointers (``np.uint64(tensor.data_ptr())``) and run on the current stream,
which is the legacy default stream for both PyTorch and CuPy here.
"""
from __future__ import annotations

import functools

import numpy as np

SOURCE = r'''
#define INT_MAX_ 2147483647
#define INT_MIN_ (-2147483647 - 1)
#define KEY_SENT 0x7fffffffffffffffLL
#define EMPTY 0xffffffffffffffffULL
#define FULL 0xffffffffu

typedef long long i64;
typedef unsigned long long u64;

// order-preserving map of a double to an unsigned 64-bit integer (exact atomic min / max)
__device__ __forceinline__ u64 ord_enc(double v) {
    u64 u = (u64)__double_as_longlong(v);
    return (u & 0x8000000000000000ULL) ? ~u : (u | 0x8000000000000000ULL);
}
__device__ __forceinline__ double ord_dec(u64 u) {
    if (u == EMPTY) return __longlong_as_double(0x7ff0000000000000LL);     // +inf: empty
    return __longlong_as_double((i64)((u & 0x8000000000000000ULL) ? (u & 0x7fffffffffffffffULL) : ~u));
}
__device__ __forceinline__ double hyp2(double x, double y) {        // np.linalg.norm(p[:, :2], axis=1)
    return __dsqrt_rn(__dadd_rn(__dmul_rn(x, x), __dmul_rn(y, y)));
}

// 1. range filter and ground-grid cell of every point; bounds = [min kx, min ky, max ky, max kx, ...];
//    also empties the ground grid for kernel 2
extern "C" __global__ void range_cells(const float* __restrict__ pts, int n, double rmin, double rmax,
                                       double gcell, int* __restrict__ gk, int* __restrict__ bounds,
                                       u64* __restrict__ grid, int gsize) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    for (int l = i; l < gsize; l += gridDim.x * blockDim.x) grid[l] = EMPTY;
    bool sel = false;
    int kx = 0, ky = 0;
    if (i < n) {
        double x = pts[3 * i], y = pts[3 * i + 1];
        double r = hyp2(x, y);
        sel = (r > rmin) && (r < rmax);
        if (sel) {
            kx = (int)floor(__ddiv_rn(x, gcell));
            ky = (int)floor(__ddiv_rn(y, gcell));
        }
        gk[2 * i] = sel ? kx : INT_MIN_;
        gk[2 * i + 1] = ky;
    }
    int a = __reduce_min_sync(FULL, sel ? kx : INT_MAX_);
    int b = __reduce_min_sync(FULL, sel ? ky : INT_MAX_);
    int c = __reduce_max_sync(FULL, sel ? ky : INT_MIN_);
    int d = __reduce_max_sync(FULL, sel ? kx : INT_MIN_);
    if ((threadIdx.x & 31) == 0) {
        atomicMin(&bounds[0], a); atomicMin(&bounds[1], b);
        atomicMax(&bounds[2], c); atomicMax(&bounds[3], d);
    }
}

// 2. lowest z per ground cell; the linear cell index is the one of height_above_ground
extern "C" __global__ void ground_min(const float* __restrict__ pts, const int* __restrict__ gk, int n,
                                      const int* __restrict__ bounds, u64* __restrict__ grid) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || gk[2 * i] == INT_MIN_) return;
    i64 w = (i64)bounds[2] - bounds[1] + 1;
    i64 lin = ((i64)gk[2 * i] - bounds[0]) * w + ((i64)gk[2 * i + 1] - bounds[1]);
    atomicMin(&grid[lin], ord_enc((double)pts[3 * i + 2]));
}

// 3. height above ground (3 x 3 neighbourhood in the linear index, with its wrap at the row ends),
//    height filter, and the voxel key of every kept point, lexicographic in (kx, ky, kz) like
//    np.unique of the processor's linear key. ``wide`` = 0: 32-bit key (bxy bits for x and y around
//    the sensor, 9 bits for z, 4 radix passes instead of 8); a point that does not fit sets
//    bounds[4] and the caller repeats with ``wide`` = 1 (64-bit key)
extern "C" __global__ void height_voxel_key(const float* __restrict__ pts, const int* __restrict__ gk, int n,
                                            int* __restrict__ bounds, const u64* __restrict__ grid,
                                            int gsize, double hmin, double hmax, double voxel, int wide, int bxy,
                                            void* __restrict__ key) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    i64* k64 = (i64*)key;
    int* k32 = (int*)key;
    bool keep = gk[2 * i] != INT_MIN_;
    double z = (double)pts[3 * i + 2];
    if (keep) {
        i64 w = (i64)bounds[2] - bounds[1] + 1;
        i64 lin = ((i64)gk[2 * i] - bounds[0]) * w + ((i64)gk[2 * i + 1] - bounds[1]);
        u64 low = EMPTY;
        for (int di = -1; di <= 1; ++di)
            for (int dj = -1; dj <= 1; ++dj) {
                i64 l = lin + di * w + dj;
                if (l >= 0 && l < gsize) { u64 g = grid[l]; low = g < low ? g : low; }
            }
        double h = __dsub_rn(z, ord_dec(low));
        keep = h > hmin && h < hmax;
    }
    if (!keep) {
        if (wide) k64[i] = KEY_SENT; else k32[i] = INT_MAX_;
        return;
    }
    i64 kx = (i64)floor(__ddiv_rn((double)pts[3 * i], voxel));
    i64 ky = (i64)floor(__ddiv_rn((double)pts[3 * i + 1], voxel));
    i64 kz = (i64)floor(__ddiv_rn(z, voxel));
    if (wide) {
        const i64 o = 1LL << 20;
        k64[i] = ((kx + o) << 42) | ((ky + o) << 21) | (kz + o);
    } else {
        i64 hx = 1LL << (bxy - 1), ux = kx + hx, uy = ky + hx, uz = kz + 256;
        i64 top = (1LL << bxy) - 1;                     // all-ones x is excluded: the key stays < INT_MAX
        if (ux < 0 || ux >= top || uy < 0 || uy > top || uz < 0 || uz > 511) { bounds[4] = 1; k32[i] = 0; }
        else k32[i] = (int)((ux << (bxy + 9)) | (uy << 9) | uz);
    }
}

// 4. first point of every voxel in the sorted keys; bounds[5] = number of kept points
extern "C" __global__ void voxel_flags(const void* __restrict__ sk, int n, int wide,
                                       unsigned char* __restrict__ first, int* __restrict__ bounds) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    i64 sent = wide ? KEY_SENT : (i64)INT_MAX_;
    #define KEYAT(j) (wide ? ((const i64*)sk)[j] : (i64)((const int*)sk)[j])
    i64 a = KEYAT(k);
    bool valid = a != sent;
    first[k] = valid && (k == 0 || KEYAT(k - 1) != a);
    if (valid && (k + 1 == n || KEYAT(k + 1) == sent)) bounds[5] = k + 1;
    #undef KEYAT
}

// 5. voxel centroid: sum in input order (as np.add.at), then divide by the count; the range of the
//    centroid, its cell in the neighbour grid (cell edge >= the largest link distance) and the cell
//    count (ccount[cell + 1], an exclusive prefix sum later gives the start of every cell)
extern "C" __global__ void voxel_mean(const float* __restrict__ pts, const i64* __restrict__ perm,
                                      const i64* __restrict__ start, const int* __restrict__ bounds, int m,
                                      double cell, int gx, int gy, int gz, int ox, int oy, int oz,
                                      double* __restrict__ v, double* __restrict__ r, int* __restrict__ ckey,
                                      int* __restrict__ ccount) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= m) return;
    i64 s = start[j], e = j + 1 < m ? start[j + 1] : (i64)bounds[5];
    double sx = 0.0, sy = 0.0, sz = 0.0;
    for (i64 k = s; k < e; ++k) {
        i64 p = perm[k];
        sx = __dadd_rn(sx, (double)pts[3 * p]);
        sy = __dadd_rn(sy, (double)pts[3 * p + 1]);
        sz = __dadd_rn(sz, (double)pts[3 * p + 2]);
    }
    double c = (double)(e - s);
    double x = __ddiv_rn(sx, c), y = __ddiv_rn(sy, c), z = __ddiv_rn(sz, c);
    v[3 * j] = x; v[3 * j + 1] = y; v[3 * j + 2] = z;
    r[j] = hyp2(x, y);
    // clamping keeps cells of points within one link distance adjacent, so it never loses a pair
    int cx = min(max((int)floor(x / cell) + ox, 0), gx - 1);
    int cy = min(max((int)floor(y / cell) + oy, 0), gy - 1);
    int cz = min(max((int)floor(z / cell) + oz, 0), gz - 1);
    int ck = (cx * gy + cy) * gz + cz;
    ckey[j] = ck;
    atomicAdd(&ccount[ck + 1], 1);
}

// 6a. voxels in cell order: float64 copies for the exact test, float32 (x, y, z, range) for the
//     prefilter; also initialises the union-find and the cluster counts
extern "C" __global__ void gather_sorted(const double* __restrict__ v, const double* __restrict__ r,
                                         const i64* __restrict__ perm, int m, double* __restrict__ vs,
                                         double* __restrict__ rs, float4* __restrict__ vf,
                                         int* __restrict__ parent, int* __restrict__ cnt) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= m) return;
    i64 p = perm[k];
    double x = v[3 * p], y = v[3 * p + 1], z = v[3 * p + 2], rr = r[p];
    vs[3 * k] = x; vs[3 * k + 1] = y; vs[3 * k + 2] = z; rs[k] = rr;
    vf[k] = make_float4((float)x, (float)y, (float)z, (float)rr);
    parent[k] = k;
    cnt[k] = 0;
}

// parent[] is read through L2 (__ldcg): other blocks change it, and a stale L1 copy of a hooked root
// makes unite() fail its compare-and-swap again and again (measured: 10x slower link kernel)
__device__ __forceinline__ int find_root(int* parent, int x) {
    int p = __ldcg(&parent[x]);
    while (p != x) {
        int gp = __ldcg(&parent[p]);
        if (gp != p) parent[x] = gp;            // path halving; gp is an ancestor of x, the race is benign
        x = p; p = gp;
    }
    return x;
}

// join the trees of roots a and b; returns the root of the joined tree as far as this thread knows
__device__ __forceinline__ int unite(int* parent, int a, int b) {
    while (true) {
        a = find_root(parent, a); b = find_root(parent, b);
        if (a == b) return a;
        if (a < b) { int t = a; a = b; b = t; }
        int old = atomicCAS(&parent[a], a, b);   // hook the larger root under the smaller
        if (old == a) return b;
        a = old;
    }
}

// 6b. links: every pair of voxels within the range-dependent distance of objects.cluster, visited
//     once, joined in the union-find. The forward half of the 27 neighbour cells of a voxel are 5
//     columns of z-adjacent cells, each a contiguous run in cell order; one thread per (voxel, column)
//     (one thread per voxel was 3x slower: the threads with the most links set the run time). Columns
//     and z-cells farther than the largest link distance of the voxel are skipped. The test runs in
//     float32 and falls back to the float64 expression of NumPy within 1e-4 m of the limit (the
//     float32 error of coordinates below 128 m is under 3e-5 m).
#define BAND 1e-4f
extern "C" __global__ void link_union(const double* __restrict__ vs, const double* __restrict__ rs,
                                      const float4* __restrict__ vf, const int* __restrict__ cks,
                                      const i64* __restrict__ perm, const int* __restrict__ off, int m,
                                      int gx, int gy, int gz, int ox, int oy, int oz, double cell,
                                      double base, double halfslope, double cap, int* __restrict__ parent) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= 5 * m) return;
    int k = t / 5, q = t - 5 * k;
    const int dxs[5] = {0, 0, 1, 1, 1}, dys[5] = {0, 1, -1, 0, 1};
    int c = cks[k];
    int cz = c % gz, cy = (c / gz) % gy, cx = c / (gz * gy);
    int nx = cx + dxs[q], ny = cy + dys[q];
    if (nx >= gx || ny < 0 || ny >= gy) return;
    float4 pk = vf[k];
    float fb = (float)base, fh = (float)halfslope, fc = (float)cap;
    // largest link distance of this voxel: a linked voxel is at most cap farther from the sensor
    float L = fminf(fmaxf(fb + fh * (2.f * pk.w + fc), fb), fc) + BAND;
    float cf = (float)cell;
    float lx = (cx - ox) * cf, ly = (cy - oy) * cf, lz = (cz - oz) * cf;   // lower cell corner
    float ex = dxs[q] ? lx + cf - pk.x : 0.f;
    float ey = dys[q] > 0 ? ly + cf - pk.y : dys[q] < 0 ? pk.y - ly : 0.f;
    if (ex * ex + ey * ey > L * L) return;           // the whole column is beyond reach
    bool clampz = (cz == 0) || (cz == gz - 1);         // clamped cells hold points outside their box
    int zlo = (clampz || pk.z - L < lz) ? max(cz - 1, 0) : cz;
    int zhi = (clampz || pk.z + L >= lz + cf) ? min(cz + 1, gz - 1) : cz;
    i64 col = ((i64)nx * gy + ny) * gz;
    int j0 = q == 0 ? k + 1 : off[col + zlo];
    int j1 = off[col + zhi + 1];
    int ra = (int)perm[k];                             // root of this voxel as far as this thread knows
    for (int j = j0; j < j1; ++j) {
        float4 pj = vf[j];
        float dx = pk.x - pj.x, dy = pk.y - pj.y, dz = pk.z - pj.z;
        float d2 = dx * dx + dy * dy + dz * dz;
        float lim = fminf(fmaxf(fb + fh * (pk.w + pj.w), fb), fc);
        float hi = lim + BAND;
        if (d2 > hi * hi) continue;
        float lo = lim - BAND;
        if (d2 >= lo * lo) {                           // near the limit: NumPy's float64 expression
            double ddx = __dsub_rn(vs[3 * k], vs[3 * j]), ddy = __dsub_rn(vs[3 * k + 1], vs[3 * j + 1]);
            double ddz = __dsub_rn(vs[3 * k + 2], vs[3 * j + 2]);
            double d = __dsqrt_rn(__dadd_rn(__dadd_rn(__dmul_rn(ddx, ddx), __dmul_rn(ddy, ddy)), __dmul_rn(ddz, ddz)));
            double l = __dadd_rn(base, __dmul_rn(halfslope, __dadd_rn(rs[k], rs[j])));
            if (!(d <= fmin(fmax(l, base), cap))) continue;
        }
        // walk up from the linked voxel until ra or another root; parent[ra] itself is never read,
        // since every thread of a large component would read that one address (measured: 20% slower)
        int b = (int)perm[j], x = b;
        while (x != ra) {
            int p = __ldcg(&parent[x]);
            if (p == x || p == ra) { x = p; break; }
            int gp = __ldcg(&parent[p]);
            if (gp != p) parent[x] = gp;              // path halving
            x = gp;
        }
        if (x != ra) ra = unite(parent, ra, b);
    }
}

// 7. final labels: root = smallest voxel index of the component; voxels per root (one atomic per
//    root and warp); empties the cluster boxes of kernel 8a
extern "C" __global__ void flatten(int* __restrict__ parent, int m, int* __restrict__ label, int* __restrict__ cnt,
                                   u64* __restrict__ bmin, u64* __restrict__ bmax) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int r = i < m ? find_root(parent, i) : -1;
    unsigned grp = __match_any_sync(FULL, r);
    if (i >= m) return;
    label[i] = r;
    if ((threadIdx.x & 31) == __ffs(grp) - 1) atomicAdd(&cnt[r], __popc(grp));
    for (int t = 0; t < 3; ++t) { bmin[3 * i + t] = EMPTY; bmax[3 * i + t] = 0; }
}

// ---- 8. cluster statistics -------------------------------------------------------------------------
// 8a. voxels in cluster order (vm, members in index order) and the exact bounding box of every
//     cluster with at least min_points voxels, one thread per voxel; min / max are order-independent,
//     so atomics on the order-preserving integer code are exact. A warp inside one cluster reduces
//     first. (One cluster had 52,591 voxels: one block looping over it took 170 us.)
__device__ __forceinline__ u64 umin64(u64 a, u64 b) { return a < b ? a : b; }
__device__ __forceinline__ u64 umax64(u64 a, u64 b) { return a > b ? a : b; }
extern "C" __global__ void cluster_bounds(const double* __restrict__ v, const i64* __restrict__ members,
                                          const int* __restrict__ ls, const int* __restrict__ cnt, int m,
                                          int min_points, double* __restrict__ vm, u64* __restrict__ bmin,
                                          u64* __restrict__ bmax) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int lab = k < m ? ls[k] : -1;
    bool act = lab >= 0 && cnt[lab] >= min_points;
    u64 e[3] = {0, 0, 0};
    if (act) {
        i64 p = members[k];
        for (int t = 0; t < 3; ++t) {
            double x = v[3 * p + t];
            vm[3 * k + t] = x;
            e[t] = ord_enc(x);
        }
    }
    int l0 = __shfl_sync(FULL, lab, 0);
    if (__all_sync(FULL, act && lab == l0)) {
        for (int t = 0; t < 3; ++t) {
            u64 lo = e[t], hi = e[t];
            for (int o = 16; o > 0; o >>= 1) {
                lo = umin64(lo, __shfl_down_sync(FULL, lo, o));
                hi = umax64(hi, __shfl_down_sync(FULL, hi, o));
            }
            if ((threadIdx.x & 31) == 0) { atomicMin(&bmin[3 * lab + t], lo); atomicMax(&bmax[3 * lab + t], hi); }
        }
    } else if (act) {
        for (int t = 0; t < 3; ++t) { atomicMin(&bmin[3 * lab + t], e[t]); atomicMax(&bmax[3 * lab + t], e[t]); }
    }
}

#define NT 128            // threads per cluster; 128 was faster than 64, 256 and 512 (float64-bound)
__device__ __forceinline__ double warp_sum(double v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(FULL, v, o);
    return v;
}
__device__ __forceinline__ double warp_min(double v) {
    for (int o = 16; o > 0; o >>= 1) v = fmin(v, __shfl_down_sync(FULL, v, o));
    return v;
}
__device__ __forceinline__ double warp_max(double v) {
    for (int o = 16; o > 0; o >>= 1) v = fmax(v, __shfl_down_sync(FULL, v, o));
    return v;
}
// block reduction of NV values; op 0 = sum, 1 = min, 2 = max; result valid in every thread
template <int NV>
__device__ void block_reduce(double* val, const int* op, double* sh) {
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int t = 0; t < NV; ++t) {
        double v = op[t] == 0 ? warp_sum(val[t]) : op[t] == 1 ? warp_min(val[t]) : warp_max(val[t]);
        if (lane == 0) sh[wid * NV + t] = v;
    }
    __syncthreads();
    for (int t = 0; t < NV; ++t) {
        double v = sh[t];
        for (int w = 1; w < NT / 32; ++w) {
            double u = sh[w * NV + t];
            v = op[t] == 0 ? v + u : op[t] == 1 ? fmin(v, u) : fmax(v, u);
        }
        val[t] = v;
    }
    __syncthreads();
}

// symmetric 3 x 3 eigenvalues by cyclic Jacobi rotations (accurate also for small eigenvalues)
__device__ void eig3(double a[3][3], double w[3]) {
    for (int sweep = 0; sweep < 32; ++sweep) {
        double offd = fabs(a[0][1]) + fabs(a[0][2]) + fabs(a[1][2]);
        if (offd == 0.0) break;
        for (int p = 0; p < 2; ++p)
            for (int q = p + 1; q < 3; ++q) {
                double apq = a[p][q];
                if (apq == 0.0) continue;
                double theta = (a[q][q] - a[p][p]) / (2.0 * apq);
                double t = fabs(theta) > 1e150 ? 0.5 / theta
                         : (theta >= 0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
                double c = 1.0 / sqrt(t * t + 1.0), s = t * c;
                a[p][p] -= t * apq; a[q][q] += t * apq;
                a[p][q] = a[q][p] = 0.0;
                int r = 3 - p - q;
                double arp = a[r][p], arq = a[r][q];
                a[r][p] = a[p][r] = c * arp - s * arq;
                a[r][q] = a[q][r] = s * arp + c * arq;
            }
    }
    double e0 = a[0][0], e1 = a[1][1], e2 = a[2][2], t;
    if (e0 > e1) { t = e0; e0 = e1; e1 = t; }
    if (e1 > e2) { t = e1; e1 = e2; e2 = t; }
    if (e0 > e1) { t = e0; e0 = e1; e1 = t; }
    w[0] = e0; w[1] = e1; w[2] = e2;
}

// 8b. one block per cluster (roots in ascending order = SciPy's label order). Out row: n, mean x, y,
//     z, major, minor, extent z, eigenvalues (ascending, 3), min z. A cluster that fails a filter for
//     sure is not looked at further: extent z is exact (as in NumPy), and the footprint major >=
//     max(width x, width y) / sqrt(2) (any two orthogonal axes); ``reject_w`` is max_footprint *
//     sqrt(2) with a margin far above the rounding of the processor's major.
extern "C" __global__ void cluster_stats(const double* __restrict__ vm, const int* __restrict__ ls, int m,
                                         const i64* __restrict__ roots, const int* __restrict__ cnt,
                                         const u64* __restrict__ bmin, const u64* __restrict__ bmax,
                                         double min_ez, double reject_w, double* __restrict__ out) {
    __shared__ double sh[(NT / 32) * 9];
    __shared__ double rot[2], mean_sh[3];
    __shared__ int s_sh;
    int b = blockIdx.x;
    int rt = (int)roots[b];
    i64 n = cnt[rt];
    double* o = out + 11 * b;
    {
        double ez = ord_dec(bmax[3 * rt + 2]) - ord_dec(bmin[3 * rt + 2]);
        double wx = ord_dec(bmax[3 * rt]) - ord_dec(bmin[3 * rt]), wy = ord_dec(bmax[3 * rt + 1]) - ord_dec(bmin[3 * rt + 1]);
        if (ez < min_ez || fmax(wx, wy) > reject_w) {
            if (threadIdx.x == 0) {
                for (int t = 0; t < 11; ++t) o[t] = 0.0;
                o[0] = (double)n; o[4] = __longlong_as_double(0x7ff0000000000000LL); o[6] = ez;
            }
            return;
        }
    }
    if (threadIdx.x == 0) {                            // first member: lower bound of rt in the sorted labels
        int lo = 0, hi = m;
        while (lo < hi) { int mid = (lo + hi) >> 1; if (ls[mid] < rt) lo = mid + 1; else hi = mid; }
        s_sh = lo;
    }
    __syncthreads();
    i64 s = s_sh;
    double val[9];
    { // pass 1: sums, z range, footprint box
        const int op[9] = {0, 0, 0, 1, 2, 1, 2, 1, 2};
        val[0] = val[1] = val[2] = 0.0; val[3] = val[5] = val[7] = 1e300; val[4] = val[6] = val[8] = -1e300;
#pragma unroll 4
        for (i64 k = threadIdx.x; k < n; k += NT) {
            const double* q = vm + 3 * (s + k);
            double x = q[0], y = q[1], z = q[2];
            val[0] += x; val[1] += y; val[2] += z;
            val[3] = fmin(val[3], z); val[4] = fmax(val[4], z);
            val[5] = fmin(val[5], x); val[6] = fmax(val[6], x);
            val[7] = fmin(val[7], y); val[8] = fmax(val[8], y);
        }
        block_reduce<9>(val, op, sh);
    }
    double zmin = val[3], zmax = val[4];
    // the centroid as NumPy's mean(0) rounds it to float32: NumPy sums sequentially in member order.
    // The parallel sum differs from that by at most (n - 1) eps sum|x| (both orders); if the parallel
    // mean is farther than that from every float32 rounding midpoint, both give the same float32
    // value, otherwise (rare) thread t sums coordinate t sequentially. (Without this, 12 of 747
    // frames had a position one float32 step off; the sequential sum for every cluster cost 50 us.)
    if (threadIdx.x < 3) {
        int t = threadIdx.x;
        double par = val[t] / (double)n;
        double lo = t == 0 ? val[5] : t == 1 ? val[7] : val[3], hi = t == 0 ? val[6] : t == 1 ? val[8] : val[4];
        double tol = (2.0 * (double)n + 8.0) * 1.1102230246251565e-16 * fmax(fabs(lo), fabs(hi));
        float f = __double2float_rn(par);
        double up = 0.5 * ((double)f + (double)nextafterf(f, 3.0e38f));
        double dn = 0.5 * ((double)f + (double)nextafterf(f, -3.0e38f));
        if (par - dn > tol && up - par > tol) {
            mean_sh[t] = par;
        } else {
            double acc = 0.0;
            for (i64 k = 0; k < n; ++k) acc = __dadd_rn(acc, vm[3 * (s + k) + t]);
            mean_sh[t] = __ddiv_rn(acc, (double)n);
        }
    }
    __syncthreads();
    double mx = mean_sh[0], my = mean_sh[1], mz = mean_sh[2];
    { // pass 2: centred second moments
        const int op[6] = {0, 0, 0, 0, 0, 0};
        for (int t = 0; t < 6; ++t) val[t] = 0.0;
#pragma unroll 4
        for (i64 k = threadIdx.x; k < n; k += NT) {
            const double* q = vm + 3 * (s + k);
            double dx = q[0] - mx, dy = q[1] - my, dz = q[2] - mz;
            val[0] += dx * dx; val[1] += dx * dy; val[2] += dx * dz;
            val[3] += dy * dy; val[4] += dy * dz; val[5] += dz * dz;
        }
        block_reduce<6>(val, op, sh);
    }
    double dof = (double)(n - 1);
    double cxx = val[0] / dof, cxy = val[1] / dof, cxz = val[2] / dof;
    double cyy = val[3] / dof, cyz = val[4] / dof, czz = val[5] / dof;
    if (threadIdx.x == 0) {
        // 2 x 2 footprint covariance (+1e-9 I as in objects.py): one Jacobi rotation diagonalises it
        double a = cxx + 1e-9, bb = cxy, c = cyy + 1e-9, cs = 1.0, sn = 0.0;
        if (bb != 0.0) {
            double theta = (c - a) / (2.0 * bb);
            double t = fabs(theta) > 1e150 ? 0.5 / theta
                     : (theta >= 0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
            cs = 1.0 / sqrt(t * t + 1.0); sn = t * cs;
        }
        rot[0] = cs; rot[1] = sn;
    }
    __syncthreads();
    double cs = rot[0], sn = rot[1];
    { // pass 3: extents along the two footprint axes
        const int op[4] = {1, 2, 1, 2};
        val[0] = val[2] = 1e300; val[1] = val[3] = -1e300;
#pragma unroll 4
        for (i64 k = threadIdx.x; k < n; k += NT) {
            const double* q = vm + 3 * (s + k);
            double dx = q[0] - mx, dy = q[1] - my;
            double u0 = dx * cs - dy * sn, u1 = dx * sn + dy * cs;
            val[0] = fmin(val[0], u0); val[1] = fmax(val[1], u0);
            val[2] = fmin(val[2], u1); val[3] = fmax(val[3], u1);
        }
        block_reduce<4>(val, op, sh);
    }
    if (threadIdx.x == 0) {
        double e0 = val[1] - val[0], e1 = val[3] - val[2];
        double A[3][3] = {{cxx, cxy, cxz}, {cxy, cyy, cyz}, {cxz, cyz, czz}}, w[3];
        eig3(A, w);
        o[0] = (double)n; o[1] = mx; o[2] = my; o[3] = mz;
        o[4] = fmax(e0, e1); o[5] = fmin(e0, e1); o[6] = zmax - zmin;
        o[7] = w[0]; o[8] = w[1]; o[9] = w[2]; o[10] = zmin;
    }
}
'''

NAMES = ('range_cells', 'ground_min', 'height_voxel_key', 'voxel_flags', 'voxel_mean', 'gather_sorted', 'link_union',
         'flatten', 'cluster_bounds', 'cluster_stats')
CLUSTER_THREADS = 128     # NT in the source


@functools.cache
def kernels() -> dict:
    import cupy as cp
    mod = cp.RawModule(code=SOURCE, options=('--std=c++17',))
    return {n: mod.get_function(n) for n in NAMES}


def ptr(t) -> np.uint64:
    return np.uint64(t.data_ptr())
