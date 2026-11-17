// In-place fixed-radius lookup (item S1 of docs/scale_plan.md), loaded by ../lookup_inplace.py.
//
// The reference is torch_ops.HashGrid (cells of 2 x radius, 2^D cells per probe, float32 radius test): its pairs are
// ordered by (probe, cell offset, entry), and the engine's candidate cap keeps the first ones in this order. Here the
// unit of work is a bucket = (probe, cell offset o) of that reference grid, one warp per bucket:
//
//   pass 0 (count): the number of map tuples of the bucket within the radius (the float32 test of HashGrid);
//   prefix sum over the buckets (library scan) -> the bucket offsets, the number of all pairs, the bucket that
//   straddles the cap (ip_cut);
//   pass 1 (write): every bucket that starts below the cap writes its pairs at its offset, nothing else is written.
//
// So the working memory is the bucket counts and the kept pairs, not the examined tuples. Pairs are written as
// candidate keys (probe << 32 | layout row); the map arrays are stored in the layout order, so the layout row
// indexes the map tuples directly (no row array).
//
// SUB = 0: the layout is HashGrid's order (cell, then map row); a bucket writes its pairs in entry order, so the
//          written pairs are the reference pairs in the reference order.
// SUB = 1: cells of 1 x radius: inside each reference cell the map tuples are sorted by their sub-cell (one of 2^D
//          halves per axis) and the warp visits only the sub-cells whose box lies within the radius (plus MARGIN).
//          The same pairs; inside a bucket they come in (sub-cell, row) order, so the caller sorts the one bucket that
//          straddles the cap by the reference row (the order outside it does not matter: every later stage is
//          independent of the candidate order).
//
// Every visited cell / sub-cell is pruned by the distance of its box (float64, radius + MARGIN): rounding never
// prunes a pair that the float32 test keeps.
//
// FMT (storage of the map descriptors, structure-of-arrays (D, M)): 0 float32 (exact), 1 float16, 2 int16 fixed
// point (value = mid + code * step), 3 uint8 relative to its (sub-)cell (value = corner + (code + 0.5) * cell / 256),
// 4 none: recomputed from the three map objects (triples only, D = 5).
// PROJ: probes are projected by a (D x W) matrix before the lookup (4-number variants of the triples, W = 5).

typedef long long i64;
typedef unsigned long long u64;
#define FULL 0xffffffffu

#include <cuda_fp16.h>

// float32 sum of the squared differences in torch's order of a contiguous last dimension (measured)
template <int D> __device__ __forceinline__ float dsum(const float (&s)[D]);
template <> __device__ __forceinline__ float dsum<4>(const float (&s)[4])
{
    return __fadd_rn(__fadd_rn(s[0], s[2]), __fadd_rn(s[1], s[3]));
}
template <> __device__ __forceinline__ float dsum<5>(const float (&s)[5])
{
    return __fadd_rn(__fadd_rn(__fadd_rn(s[0], s[4]), s[2]), __fadd_rn(s[1], s[3]));
}
template <> __device__ __forceinline__ float dsum<6>(const float (&s)[6])
{
    return __fadd_rn(__fadd_rn(__fadd_rn(s[0], s[4]), s[2]), __fadd_rn(__fadd_rn(s[1], s[5]), s[3]));
}

struct Geo {
    const float* lo;        // (D,) float32 grid origin of HashGrid
    float r, cinv, r2;      // radius (float32), float32(1) / float32(2 r), float32(r * r)
    double cell, half;      // 2 r and r in float64 (boxes)
    double reach2;          // (r + MARGIN)^2
    int bits, ncells, top_step;
};

// descriptor of one map triple from its three objects (core/triples._descriptor, float64; FMT 4)
__device__ __forceinline__ void tri_desc(const double* __restrict__ xm, const Tup& tup, i64 e, float (&v)[5])
{
    int mm[3];
    tri_objs(tup, e, mm);
    const i64 a = mm[0], b = mm[1], c = mm[2];
    const double ax = xm[3 * a], ay = xm[3 * a + 1], az = xm[3 * a + 2];
    const double d0 = xm[3 * b] - ax, d1 = xm[3 * b + 1] - ay;
    const double L = sqrt(d0 * d0 + d1 * d1);
    const double Lc = fmax(L, 1e-30);
    const double ux = d0 / Lc, uy = d1 / Lc;
    const double rx = xm[3 * c] - ax, ry = xm[3 * c + 1] - ay;
    v[0] = (float)L;
    v[1] = (float)(rx * ux + ry * uy);
    v[2] = (float)((-rx) * uy + ry * ux);
    v[3] = (float)(xm[3 * b + 2] - az);
    v[4] = (float)(xm[3 * c + 2] - az);
}

// value of dimension d of map entry e (layout row) as float32
template <int D, int FMT>
__device__ __forceinline__ float load_d(const void* __restrict__ store, i64 M, int d, i64 e, const float* __restrict__ dpar,
                                        float corner, float step)
{
    if constexpr (FMT == 0) {
        return ((const float*)store)[(i64)d * M + e];
    } else if constexpr (FMT == 1) {
        return __half2float(((const __half*)store)[(i64)d * M + e]);
    } else if constexpr (FMT == 2) {
        const short c = ((const short*)store)[(i64)d * M + e];
        return __fadd_rn(dpar[d], __fmul_rn((float)c, dpar[D]));
    } else {
        const unsigned char c = ((const unsigned char*)store)[(i64)d * M + e];
        return __fadd_rn(corner, __fmul_rn(__fadd_rn((float)c, 0.5f), step));
    }
}

// float32 radius test of map entry e against probe qf
template <int D, int FMT>
__device__ __forceinline__ bool hit(const void* __restrict__ store, i64 M, i64 e, const float (&qf)[D],
                                    const float* __restrict__ dpar, const float (&corner)[D], float step, float r2,
                                    const double* __restrict__ xm, const Tup& tup, const float* __restrict__ proj)
{
    float s[D];
    if constexpr (FMT == 4) {
        float v[5];
        tri_desc(xm, tup, e, v);
        if (proj) {
#pragma unroll
            for (int d = 0; d < D; ++d) {
                double a = 0.0;
#pragma unroll
                for (int k = 0; k < 5; ++k) a += (double)proj[5 * d + k] * (double)v[k];
                const float df = __fsub_rn((float)a, qf[d]);
                s[d] = __fmul_rn(df, df);
            }
        } else {
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const float df = __fsub_rn(v[d < 5 ? d : 4], qf[d]);
                s[d] = __fmul_rn(df, df);
            }
        }
    } else {
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const float df = __fsub_rn(load_d<D, FMT>(store, M, d, e, dpar, corner[d], step), qf[d]);
            s[d] = __fmul_rn(df, df);
        }
    }
    return dsum<D>(s) <= r2;
}

// float32 probe descriptor (projected when proj is given)
template <int D>
__device__ __forceinline__ void load_probe(const double* __restrict__ q, int W, const float* __restrict__ proj, int p,
                                           float (&qf)[D])
{
    if (proj) {
#pragma unroll
        for (int d = 0; d < D; ++d) {
            double a = 0.0;
            for (int k = 0; k < W; ++k) a += (double)proj[W * d + k] * q[(i64)W * p + k];
            qf[d] = __double2float_rn(a);
        }
    } else {
#pragma unroll
        for (int d = 0; d < D; ++d) qf[d] = __double2float_rn(q[(i64)D * p + d]);
    }
}

// Twin mask of a written pair (item S2, nper > 0): bit o' (o' < o) is set when the earlier ordering o' of the same
// query tuple (probe nper * t + o') is a good probe and also hits map entry e. Such a pair precedes this one in
// the reference order, so it is kept whenever this one is; the vote stage counts a (tuple, map tuple) pair once
// per bin with it. Bits 48 and up of the candidate key.
template <int D, int FMT>
__device__ __forceinline__ i64 twin_bits(int nper, int p, i64 e, const double* __restrict__ q, int W,
                                         const unsigned char* __restrict__ qgood, const float* __restrict__ proj,
                                         const void* __restrict__ store, i64 M, const float* __restrict__ dpar,
                                         const float (&corner)[D], float step, float r2, const double* __restrict__ xm,
                                         const Tup& tup)
{
    if (nper <= 0) return 0;
    const int o = p % nper, p0 = p - o;
    i64 mask = 0;
    for (int k = 0; k < o; ++k) {
        if (!qgood[p0 + k]) continue;
        float q2[D];
        load_probe<D>(q, W, proj, p0 + k, q2);
        if (hit<D, FMT>(store, M, e, q2, dpar, corner, step, r2, xm, tup, proj)) mask |= 1LL << k;
    }
    return mask << 48;
}

// One warp per bucket (probe p, reference cell offset o). WRITE = 0: counts[bucket] = number of pairs within the
// radius. WRITE = 1: buckets with offset < limit write their pairs at their offset (offset = cum - count).
template <int D, int SUB, int FMT, int WRITE>
__device__ void ip_pass(const double* __restrict__ q, int W, const unsigned char* __restrict__ qgood, int P,
                        const float* __restrict__ proj, const void* __restrict__ store, i64 M,
                        const float* __restrict__ dpar, const i64* __restrict__ ukeys, const int* __restrict__ cstart,
                        const int* __restrict__ substart, Geo g, const double* __restrict__ xm,
                        const Tup tup, int* __restrict__ counts, const i64* __restrict__ cum, i64 limit,
                        i64* __restrict__ out, int nper)
{
    constexpr int NO = 1 << D;
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarp = (gridDim.x * blockDim.x) >> 5;
    const i64 side = 1LL << g.bits;
    const unsigned lt = (1u << lane) - 1;
    for (i64 item = warp; item < (i64)P * NO; item += nwarp) {
        const int p = (int)(item >> D), o = (int)(item & (NO - 1));
        i64 base_out = 0;
        if (WRITE) {
            const int cnt = counts[item];
            if (!cnt) continue;
            base_out = cum[item] - cnt;
            if (base_out >= limit) continue;
        }
        int n_hit = 0;
        if (qgood[p]) {
            float qf[D];
            load_probe<D>(q, W, proj, p, qf);
            // reference cell of this bucket (as tri_lookup / HashGrid.query), its box distance
            i64 key = 0, cidx[D];
            bool in = true;
            double box2 = 0.0;
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const i64 base = (i64)floorf(__fmul_rn(__fsub_rn(__fsub_rn(qf[d], g.r), g.lo[d]), g.cinv));
                const i64 c = base + ((o >> (D - 1 - d)) & 1);
                cidx[d] = c;
                in &= c >= 0 && c < side;
                key = (key << g.bits) | (c < 0 ? 0 : (c >= side ? side - 1 : c));
                const double b0 = (double)g.lo[d] + (double)c * g.cell, b1 = b0 + g.cell, qd = (double)qf[d];
                const double t = fmax(fmax(b0 - qd, qd - b1), 0.0);
                box2 += t * t;
            }
            int pos = -1;
            if (in && box2 <= g.reach2) {
                int a = 0;
                for (int step = g.top_step; step > 0; step >>= 1)
                    if (a + step <= g.ncells && ukeys[a + step - 1] < key) a += step;
                if (a < g.ncells && ukeys[a] == key) pos = a;
            }
            if (pos >= 0) {
                float corner[D];
                float step = 0.f;
                if constexpr (SUB == 0) {
                    if constexpr (FMT == 3) {
#pragma unroll
                        for (int d = 0; d < D; ++d) corner[d] = (float)((double)g.lo[d] + (double)cidx[d] * g.cell);
                        step = (float)(g.cell / 256.0);
                    }
                    const int st = cstart[pos], n = cstart[pos + 1] - st;
                    for (int e0 = 0; e0 < n; e0 += 32) {
                        const int e = e0 + lane;
                        const bool h = e < n && hit<D, FMT>(store, M, (i64)st + e, qf, dpar, corner, step, g.r2, xm,
                                                             tup, proj);
                        const unsigned msk = __ballot_sync(FULL, h);
                        if (WRITE && h) {
                            const i64 at = base_out + n_hit + __popc(msk & lt);
                            out[at] = ((i64)p << 32) | (i64)(st + e)
                                    | twin_bits<D, FMT>(nper, p, (i64)st + e, q, W, qgood, proj, store, M, dpar, corner,
                                                        step, g.r2, xm, tup);
                        }
                        n_hit += __popc(msk);
                    }
                } else {
                    // sub-cells: lane s (and s + 32 for D = 6) tests its sub-cell box
                    constexpr int NS = 1 << D;
                    for (int s0 = 0; s0 < NS; s0 += 32) {
                        const int s = s0 + lane;
                        int sst = 0, sn = 0;
                        if (s < NS) {
                            double b2 = 0.0;
#pragma unroll
                            for (int d = 0; d < D; ++d) {
                                const int sd = (s >> (D - 1 - d)) & 1;
                                const double b0 = (double)g.lo[d] + (double)(2 * cidx[d] + sd) * g.half, b1 = b0 + g.half;
                                const double qd = (double)qf[d];
                                const double t = fmax(fmax(b0 - qd, qd - b1), 0.0);
                                b2 += t * t;
                            }
                            if (b2 <= g.reach2) {
                                const i64 k = (i64)pos * NS + s;
                                sst = substart[k];
                                sn = substart[k + 1] - sst;
                            }
                        }
                        unsigned todo = __ballot_sync(FULL, sn > 0);
                        while (todo) {
                            const int src = __ffs(todo) - 1;
                            todo &= todo - 1;
                            const int st = __shfl_sync(FULL, sst, src), n = __shfl_sync(FULL, sn, src);
                            if constexpr (FMT == 3) {
                                const int ss = s0 + src;
#pragma unroll
                                for (int d = 0; d < D; ++d)
                                    corner[d] = (float)((double)g.lo[d] + (double)(2 * cidx[d] + ((ss >> (D - 1 - d)) & 1)) * g.half);
                                step = (float)(g.half / 256.0);
                            }
                            for (int e0 = 0; e0 < n; e0 += 32) {
                                const int e = e0 + lane;
                                const bool h = e < n && hit<D, FMT>(store, M, (i64)st + e, qf, dpar, corner, step, g.r2,
                                                                     xm, tup, proj);
                                const unsigned msk = __ballot_sync(FULL, h);
                                if (WRITE && h) {
                                    const i64 at = base_out + n_hit + __popc(msk & lt);
                                    out[at] = ((i64)p << 32) | (i64)(st + e)
                                            | twin_bits<D, FMT>(nper, p, (i64)st + e, q, W, qgood, proj, store, M, dpar,
                                                                corner, step, g.r2, xm, tup);
                                }
                                n_hit += __popc(msk);
                            }
                        }
                    }
                }
            }
        }
        if (!WRITE && lane == 0) counts[item] = n_hit;
    }
}

template <int D, int SUB, int FMT>
__global__ void ip_count(const double* __restrict__ q, int W, const unsigned char* __restrict__ qgood, int P,
                         const float* __restrict__ proj, const void* __restrict__ store, i64 M,
                         const float* __restrict__ dpar, const i64* __restrict__ ukeys, const int* __restrict__ cstart,
                         const int* __restrict__ substart, const float* __restrict__ lo, float r, float cinv, float r2,
                         double cell, double half, double reach2, int bits, int ncells, int top_step,
                         const double* __restrict__ xm, const int* __restrict__ mtup, const int2* __restrict__ pk,
                         const int* __restrict__ n2o, const i64* __restrict__ exrow, const int* __restrict__ ext, int nexc,
                         int* __restrict__ counts)
{
    const Geo g{lo, r, cinv, r2, cell, half, reach2, bits, ncells, top_step};
    const Tup tup{mtup, pk, n2o, exrow, ext, nexc};
    ip_pass<D, SUB, FMT, 0>(q, W, qgood, P, proj, store, M, dpar, ukeys, cstart, substart, g, xm, tup, counts, nullptr,
                            0, nullptr, 0);
}

template <int D, int SUB, int FMT>
__global__ void ip_write(const double* __restrict__ q, int W, const unsigned char* __restrict__ qgood, int P,
                         const float* __restrict__ proj, const void* __restrict__ store, i64 M,
                         const float* __restrict__ dpar, const i64* __restrict__ ukeys, const int* __restrict__ cstart,
                         const int* __restrict__ substart, const float* __restrict__ lo, float r, float cinv, float r2,
                         double cell, double half, double reach2, int bits, int ncells, int top_step,
                         const double* __restrict__ xm, const int* __restrict__ mtup, const int2* __restrict__ pk,
                         const int* __restrict__ n2o, const i64* __restrict__ exrow, const int* __restrict__ ext, int nexc,
                         int* __restrict__ counts, const i64* __restrict__ cum, i64 limit, i64* __restrict__ out, int nper)
{
    const Geo g{lo, r, cinv, r2, cell, half, reach2, bits, ncells, top_step};
    const Tup tup{mtup, pk, n2o, exrow, ext, nexc};
    ip_pass<D, SUB, FMT, 1>(q, W, qgood, P, proj, store, M, dpar, ukeys, cstart, substart, g, xm, tup, counts, cum,
                            limit, out, nper);
}

// After the scan: info = [all pairs, end of the bucket that straddles the cap, its start] (-1 if none).
extern "C" __global__ void ip_cut(const int* __restrict__ counts, const i64* __restrict__ cum, i64 nb, i64 cap,
                                  i64* __restrict__ info)
{
    const i64 b = blockIdx.x * (i64)blockDim.x + threadIdx.x;
    if (b == 0) info[0] = nb ? cum[nb - 1] : 0;
    if (b >= nb) return;
    const i64 end = cum[b], start = end - counts[b];
    if (start < cap && end > cap) { info[1] = end; info[2] = start; }
}

// Reference order key of the pairs of the straddling bucket (SUB = 1): the original map row, recomputed as the
// lexicographic key of the sorted object indices (the order of core/tuples.map_tuples, checked at build), or read
// from `orig` when given.
extern "C" __global__ void ip_rowkey(const i64* __restrict__ cand, i64 n, const int* __restrict__ mtup,
                                     const int2* __restrict__ pk, const int* __restrict__ n2o,
                                     const i64* __restrict__ exrow, const int* __restrict__ ext, int nexc,
                                     const int* __restrict__ orig, i64* __restrict__ key)
{
    const i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const i64 e = cand[i] & 0xffffffffLL;
    if (orig) { key[i] = orig[e]; return; }
    const Tup tup{mtup, pk, n2o, exrow, ext, nexc};
    int mm[3];
    tri_objs(tup, e, mm);
    i64 a = mm[0], b = mm[1], c = mm[2], t;
    if (a > b) { t = a; a = b; b = t; }
    if (b > c) { t = b; b = c; c = t; }
    if (a > b) { t = a; a = b; b = t; }
    key[i] = (a << 42) | (b << 21) | c;
}
