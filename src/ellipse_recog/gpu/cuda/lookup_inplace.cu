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

// Descriptor of one map quad from its four objects (FMT 4, D = 6): Descriptor.encode_ordered of the 3D frame descriptor
// of tuplehash in float64 with numpy's operation order (no fused multiply-add): np.linalg.norm sums the three squares
// in order, ((s0 + s1) + s2); np.einsum sums three products as (p0 + p2) + p1 (its SIMD horizontal sum; measured on
// the machine that built the map caches, numpy 2.4); np.cross is a1 b2 - a2 b1, ... The map quad rows hold the
// objects in canonical order (Descriptor.canonical), so the stored descriptor is encode_ordered(x[row]).
__device__ __forceinline__ double edot(const double (&a)[3], const double (&b)[3])
{
    return (a[0] * b[0] + a[2] * b[2]) + a[1] * b[1];
}
// float32 radius test of map quad e against the probe qf, the descriptor computed number by number:
// each squared difference is at most the float32 sum of all six (the terms are not negative and rounding is
// monotone), so the test stops as soon as one exceeds r2 (same result as the full test); the objects C and D are
// loaded only when the numbers before them pass. ip_quad_desc64 below computes the same numbers (check, tests).
__device__ __forceinline__ bool quad_hit(const double* __restrict__ xm, const int (&m)[4], const float (&qf)[6],
                                         float r2)
{
    float s[6];
    const i64 ia = m[0], ib = m[1];
    const double a0 = xm[3 * ia], a1 = xm[3 * ia + 1], a2 = xm[3 * ia + 2];
    double u[3] = {xm[3 * ib] - a0, xm[3 * ib + 1] - a1, xm[3 * ib + 2] - a2};
    const double length = sqrt((u[0] * u[0] + u[1] * u[1]) + u[2] * u[2]);
    float df = __fsub_rn((float)length, qf[0]);
    s[0] = __fmul_rn(df, df);
    if (s[0] > r2) return false;
    const double nu = fmax(length, 1e-30);
    u[0] = u[0] / nu; u[1] = u[1] / nu; u[2] = u[2] / nu;
    const i64 ic = m[2];
    const double r0[3] = {xm[3 * ic] - a0, xm[3 * ic + 1] - a1, xm[3 * ic + 2] - a2};
    const double al0 = edot(r0, u);
    df = __fsub_rn((float)al0, qf[1]);
    s[1] = __fmul_rn(df, df);
    if (s[1] > r2) return false;
    double n[3];
#pragma unroll
    for (int d = 0; d < 3; ++d) n[d] = r0[d] - al0 * u[d];
    const double hv = sqrt((n[0] * n[0] + n[1] * n[1]) + n[2] * n[2]);
    const double nv = fmax(hv, 1e-30);
    n[0] = n[0] / nv; n[1] = n[1] / nv; n[2] = n[2] / nv;
    df = __fsub_rn((float)edot(r0, n), qf[2]);
    s[2] = __fmul_rn(df, df);
    if (s[2] > r2) return false;
    const i64 id = m[3];
    const double r1[3] = {xm[3 * id] - a0, xm[3 * id + 1] - a1, xm[3 * id + 2] - a2};
    df = __fsub_rn((float)edot(r1, u), qf[3]);
    s[3] = __fmul_rn(df, df);
    if (s[3] > r2) return false;
    df = __fsub_rn((float)edot(r1, n), qf[4]);
    s[4] = __fmul_rn(df, df);
    if (s[4] > r2) return false;
    double w[3];
    w[0] = u[1] * n[2] - u[2] * n[1];
    w[1] = u[2] * n[0] - u[0] * n[2];
    w[2] = u[0] * n[1] - u[1] * n[0];
    df = __fsub_rn((float)edot(r1, w), qf[5]);
    s[5] = __fmul_rn(df, df);
    return dsum<6>(s) <= r2;
}

// Float32 pre-test of map quad e (only rejects; quad_hit decides every quad it keeps). The six numbers v'_k are
// computed in float32 from the float64 coordinate differences to A. With m_k a bound of the float32 error of number k,
// lb_k = max(|v'_k - q_k| - m_k, 0) is a lower bound of the real distance in that number, so sum lb_k^2 > (r + 1e-4)^2
// proves that the real distance exceeds r + 1e-4 m and the exact float32 test (rounding errors of a few micrometres)
// rejects the quad. The partial sum is tested after every number (it only grows). Error bounds, first order, with
// u = 2^-24 and M the largest of |AB|, |AC|, |AD| (float32, no fused multiply-add in this module): |AB| 4.5 u M, the
// along-AB numbers of C and D 13 u M, the height h of C 52 u M, the numbers of D on the unit normal n and on
// w = u x n 110 u M^2 / h + 19 u M. The margins below are 3.5 to 5 times these bounds; the sum is compared with
// (r + 1e-4)^2 (1 + 2e-5) to cover its own rounding. Degenerate quads (|AB| or h small against the error) skip the
// numbers that divide by them. QPRE = 0 switches the pre-test off.
#ifndef QPRE
#define QPRE 1
#endif
#define QP_ADD(v, k, m)                                                     \
    {                                                                       \
        const float dd_ = fabsf((v) - qf[k]) - (m);                          \
        if (dd_ > 0.f) acc += dd_ * dd_;                                    \
        if (acc > RR) return false;                                         \
    }
__device__ __forceinline__ bool quad_pre(const double* __restrict__ xm, const int (&m)[4], const float (&qf)[6],
                                         float r2)
{
    if (!QPRE) return true;
    const float U = 5.9604645e-08f;                          // 2^-24
    const float R = sqrtf(r2) + 1e-4f;
    const float RR = (R * R) * 1.00002f;
    float acc = 0.f;
    const i64 ia = m[0], ib = m[1];
    const double a0 = xm[3 * ia], a1 = xm[3 * ia + 1], a2 = xm[3 * ia + 2];
    const float d0 = (float)(xm[3 * ib] - a0), d1 = (float)(xm[3 * ib + 1] - a1), d2 = (float)(xm[3 * ib + 2] - a2);
    const float L = sqrtf((d0 * d0 + d1 * d1) + d2 * d2);
    float M = L;
    QP_ADD(L, 0, 16.f * U * M);
    if (!(L > 1e-3f)) return true;
    const float ux = d0 / L, uy = d1 / L, uz = d2 / L;
    const i64 ic = m[2];
    const float c0 = (float)(xm[3 * ic] - a0), c1 = (float)(xm[3 * ic + 1] - a1), c2 = (float)(xm[3 * ic + 2] - a2);
    M = fmaxf(M, sqrtf((c0 * c0 + c1 * c1) + c2 * c2));
    const float al0 = (c0 * ux + c1 * uy) + c2 * uz;
    QP_ADD(al0, 1, 64.f * U * M);
    float n0 = c0 - al0 * ux, n1 = c1 - al0 * uy, n2 = c2 - al0 * uz;
    const float hv = sqrtf((n0 * n0 + n1 * n1) + n2 * n2);
    QP_ADD(hv, 2, 256.f * U * M);
    const i64 id = m[3];
    const float f0 = (float)(xm[3 * id] - a0), f1 = (float)(xm[3 * id + 1] - a1), f2 = (float)(xm[3 * id + 2] - a2);
    M = fmaxf(M, sqrtf((f0 * f0 + f1 * f1) + f2 * f2));
    const float al1 = (f0 * ux + f1 * uy) + f2 * uz;
    QP_ADD(al1, 3, 64.f * U * M);
    if (!(hv > 0.01f) || !(hv > 4096.f * U * M)) return true;
    n0 = n0 / hv; n1 = n1 / hv; n2 = n2 / hv;
    const float m45 = U * (512.f * M * M / hv + 128.f * M);
    const float v4 = (f0 * n0 + f1 * n1) + f2 * n2;
    QP_ADD(v4, 4, m45);
    const float w0 = uy * n2 - uz * n1, w1 = uz * n0 - ux * n2, w2 = ux * n1 - uy * n0;
    const float v5 = (f0 * w0 + f1 * w1) + f2 * w2;
    QP_ADD(v5, 5, m45);
    return true;
}
#undef QP_ADD

// float64 descriptors of map quads (check of the arithmetic of quad_hit against the stored descriptors): out (n, 6)
extern "C" __global__ void ip_quad_desc64(const double* __restrict__ xm, const int* __restrict__ mtup, i64 n,
                                          double* __restrict__ out)
{
    const i64 e = blockIdx.x * (i64)blockDim.x + threadIdx.x;
    if (e >= n) return;
    double p[4][3];
    for (int k = 0; k < 4; ++k) {
        const i64 i = mtup[4 * e + k];
        for (int d = 0; d < 3; ++d) p[k][d] = xm[3 * i + d];
    }
    double u[3] = {p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]};
    const double length = sqrt((u[0] * u[0] + u[1] * u[1]) + u[2] * u[2]);
    const double nu = fmax(length, 1e-30);
    u[0] = u[0] / nu; u[1] = u[1] / nu; u[2] = u[2] / nu;
    double rel[2][3], along[2];
    for (int k = 0; k < 2; ++k) {
        for (int d = 0; d < 3; ++d) rel[k][d] = p[2 + k][d] - p[0][d];
        along[k] = edot(rel[k], u);
    }
    double w[3], nn[3];
    for (int d = 0; d < 3; ++d) nn[d] = rel[0][d] - along[0] * u[d];
    const double hv = sqrt((nn[0] * nn[0] + nn[1] * nn[1]) + nn[2] * nn[2]);
    const double nv = fmax(hv, 1e-30);
    nn[0] = nn[0] / nv; nn[1] = nn[1] / nv; nn[2] = nn[2] / nv;
    w[0] = u[1] * nn[2] - u[2] * nn[1];
    w[1] = u[2] * nn[0] - u[0] * nn[2];
    w[2] = u[0] * nn[1] - u[1] * nn[0];
    double* o = out + 6 * e;
    o[0] = length;
    o[1] = along[0];
    o[2] = edot(rel[0], nn);
    o[3] = along[1];
    o[4] = edot(rel[1], nn);
    o[5] = edot(rel[1], w);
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
    if constexpr (FMT == 4 && D == 6) {
        int m4[4];
        quad_objs(tup, e, m4);
        return quad_pre(xm, m4, qf, r2) && quad_hit(xm, m4, qf, r2);
    } else if constexpr (FMT == 4) {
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
// per bin with it. Triples (6 orderings): bits 48 and up of the candidate key; quads (24 orderings, up to 23 bits):
// the side array aux (int32 per written pair) when the caller gives it.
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
    return mask;
}

// a written pair: the key, and its twin mask in bits 48 and up (aux == nullptr) or in aux
__device__ __forceinline__ void put(i64* __restrict__ out, int* __restrict__ aux, i64 at, i64 key, i64 mask)
{
    if (aux) { out[at] = key; aux[at] = (int)mask; }
    else out[at] = key | (mask << 48);
}

// One warp per bucket (probe p, reference cell offset o). WRITE = 0: counts[bucket] = number of pairs within the
// radius. WRITE = 1: buckets with offset < limit write their pairs at their offset (offset = cum - count).
template <int D, int SUB, int FMT, int WRITE>
__device__ void ip_pass(const double* __restrict__ q, int W, const unsigned char* __restrict__ qgood, int P,
                        const float* __restrict__ proj, const void* __restrict__ store, i64 M,
                        const float* __restrict__ dpar, const i64* __restrict__ ukeys, const int* __restrict__ cstart,
                        const int* __restrict__ substart, Geo g, const double* __restrict__ xm,
                        const Tup tup, int* __restrict__ counts, const i64* __restrict__ cum, i64 limit,
                        i64* __restrict__ out, int nper, int* __restrict__ aux)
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
                            put(out, aux, at, ((i64)p << 32) | (i64)(st + e),
                                twin_bits<D, FMT>(nper, p, (i64)st + e, q, W, qgood, proj, store, M, dpar, corner, step,
                                                  g.r2, xm, tup));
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
                                    put(out, aux, at, ((i64)p << 32) | (i64)(st + e),
                                        twin_bits<D, FMT>(nper, p, (i64)st + e, q, W, qgood, proj, store, M, dpar,
                                                          corner, step, g.r2, xm, tup));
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

// ---- quads without stored descriptors (D = 6, FMT 4): the same buckets, pairs and order as ip_pass, but the entries
// that pass the float32 pre-test of a bucket are first collected in a per-warp buffer (shared memory, entry order), and
// the exact float64 test (quad_hit) runs on 32 of them at a time: one warp per bucket would otherwise wait for the
// float64 test of a single kept lane in most steps.
#define QB_WARPS 8                       // warps per block (blockDim 256)

// exact test of the first cnt buffered entries (entry order), count and (WRITE) write the hits
template <int WRITE>
__device__ __forceinline__ void qb_flush(const i64* __restrict__ qb, int cnt, int p, const float (&qf)[6], float r2,
                                         const double* __restrict__ xm, const Tup& tup, int& n_hit, i64 base_out,
                                         i64* __restrict__ out, int* __restrict__ aux, int nper,
                                         const double* __restrict__ q, const unsigned char* __restrict__ qgood)
{
    const int lane = threadIdx.x & 31;
    const unsigned lt = (1u << lane) - 1;
    const i64 e = lane < cnt ? qb[lane] : 0;
    int m4[4] = {0, 0, 0, 0};
    if (lane < cnt) quad_objs(tup, e, m4);
    const bool h = lane < cnt && quad_hit(xm, m4, qf, r2);
    const unsigned msk = __ballot_sync(FULL, h);
    if (WRITE && h) {
        const float corner[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        put(out, aux, base_out + n_hit + __popc(msk & lt), ((i64)p << 32) | e,
            twin_bits<6, 4>(nper, p, e, q, 6, qgood, nullptr, nullptr, 0, nullptr, corner, 0.f, r2, xm, tup));
    }
    n_hit += __popc(msk);
}

// one step of 32 entries (lane: entry e, ok = in range and passes the pre-test): append the kept ones to the buffer
// in entry order; flush 32 when the buffer holds 32 or more
template <int WRITE>
__device__ __forceinline__ void qb_add(i64* __restrict__ qb, int& nb, i64 e, bool ok, int p, const float (&qf)[6],
                                       float r2, const double* __restrict__ xm, const Tup& tup, int& n_hit,
                                       i64 base_out, i64* __restrict__ out, int* __restrict__ aux, int nper,
                                       const double* __restrict__ q, const unsigned char* __restrict__ qgood)
{
    const int lane = threadIdx.x & 31;
    const unsigned lt = (1u << lane) - 1;
    const unsigned sm = __ballot_sync(FULL, ok);
    if (ok) qb[nb + __popc(sm & lt)] = e;
    nb += __popc(sm);
    __syncwarp();
    if (nb >= 32) {
        qb_flush<WRITE>(qb, 32, p, qf, r2, xm, tup, n_hit, base_out, out, aux, nper, q, qgood);
        __syncwarp();
        const i64 v = lane + 32 < nb ? qb[lane + 32] : 0;
        __syncwarp();
        if (lane + 32 < nb) qb[lane] = v;
        nb -= 32;
        __syncwarp();
    }
}

template <int SUB, int WRITE>
__device__ void ip_pass_q(const double* __restrict__ q, const unsigned char* __restrict__ qgood, int P,
                          const i64* __restrict__ ukeys, const int* __restrict__ cstart,
                          const int* __restrict__ substart, Geo g, const double* __restrict__ xm,
                          const Tup tup, int* __restrict__ counts, const i64* __restrict__ cum, i64 limit,
                          i64* __restrict__ out, int nper, int* __restrict__ aux)
{
    constexpr int D = 6, NO = 1 << D;
    __shared__ i64 qbuf[QB_WARPS][64];
    const int lane = threadIdx.x & 31;
    i64* qb = qbuf[(threadIdx.x >> 5) % QB_WARPS];
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarp = (gridDim.x * blockDim.x) >> 5;
    const i64 side = 1LL << g.bits;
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
            load_probe<D>(q, D, nullptr, p, qf);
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
                int nb = 0;
                if constexpr (SUB == 0) {
                    const int st = cstart[pos], n = cstart[pos + 1] - st;
                    for (int e0 = 0; e0 < n; e0 += 32) {
                        const int e = e0 + lane;
                        int m4[4] = {0, 0, 0, 0};
                        if (e < n) quad_objs(tup, (i64)st + e, m4);
                        const bool ok = e < n && quad_pre(xm, m4, qf, g.r2);
                        qb_add<WRITE>(qb, nb, (i64)st + e, ok, p, qf, g.r2, xm, tup, n_hit, base_out, out, aux, nper,
                                      q, qgood);
                    }
                } else {
                    for (int s0 = 0; s0 < NO; s0 += 32) {
                        const int s = s0 + lane;
                        int sst = 0, sn = 0;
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
                            const i64 k = (i64)pos * NO + s;
                            sst = substart[k];
                            sn = substart[k + 1] - sst;
                        }
                        unsigned todo = __ballot_sync(FULL, sn > 0);
                        while (todo) {
                            const int src = __ffs(todo) - 1;
                            todo &= todo - 1;
                            const int st = __shfl_sync(FULL, sst, src), n = __shfl_sync(FULL, sn, src);
                            for (int e0 = 0; e0 < n; e0 += 32) {
                                const int e = e0 + lane;
                                int m4[4] = {0, 0, 0, 0};
                                if (e < n) quad_objs(tup, (i64)st + e, m4);
                                const bool ok = e < n && quad_pre(xm, m4, qf, g.r2);
                                qb_add<WRITE>(qb, nb, (i64)st + e, ok, p, qf, g.r2, xm, tup, n_hit, base_out, out, aux,
                                              nper, q, qgood);
                            }
                        }
                    }
                }
                if (nb) qb_flush<WRITE>(qb, nb, p, qf, g.r2, xm, tup, n_hit, base_out, out, aux, nper, q, qgood);
                __syncwarp();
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
    if constexpr (D == 6 && FMT == 4)
        ip_pass_q<SUB, 0>(q, qgood, P, ukeys, cstart, substart, g, xm, tup, counts, nullptr, 0, nullptr, 0, nullptr);
    else
        ip_pass<D, SUB, FMT, 0>(q, W, qgood, P, proj, store, M, dpar, ukeys, cstart, substart, g, xm, tup, counts,
                                nullptr, 0, nullptr, 0, nullptr);
}

template <int D, int SUB, int FMT>
__global__ void ip_write(const double* __restrict__ q, int W, const unsigned char* __restrict__ qgood, int P,
                         const float* __restrict__ proj, const void* __restrict__ store, i64 M,
                         const float* __restrict__ dpar, const i64* __restrict__ ukeys, const int* __restrict__ cstart,
                         const int* __restrict__ substart, const float* __restrict__ lo, float r, float cinv, float r2,
                         double cell, double half, double reach2, int bits, int ncells, int top_step,
                         const double* __restrict__ xm, const int* __restrict__ mtup, const int2* __restrict__ pk,
                         const int* __restrict__ n2o, const i64* __restrict__ exrow, const int* __restrict__ ext, int nexc,
                         int* __restrict__ counts, const i64* __restrict__ cum, i64 limit, i64* __restrict__ out, int nper,
                         int* __restrict__ aux)
{
    const Geo g{lo, r, cinv, r2, cell, half, reach2, bits, ncells, top_step};
    const Tup tup{mtup, pk, n2o, exrow, ext, nexc};
    if constexpr (D == 6 && FMT == 4)
        ip_pass_q<SUB, 1>(q, qgood, P, ukeys, cstart, substart, g, xm, tup, counts, cum, limit, out, nper, aux);
    else
        ip_pass<D, SUB, FMT, 1>(q, W, qgood, P, proj, store, M, dpar, ukeys, cstart, substart, g, xm, tup, counts, cum,
                                limit, out, nper, aux);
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

// Reference order key of the pairs of the straddling bucket for map quads (SUB = 1): the original map row is the
// lexicographic order of the sorted four object indices (core/tuples.map_tuples, checked at build); 21 bits per index
// give two keys, hi = (a << 21 | b) and lo = (c << 21 | d) (the caller sorts by lo, then stably by hi).
extern "C" __global__ void ip_rowkey4(const i64* __restrict__ cand, i64 n, const int* __restrict__ mtup,
                                      const int2* __restrict__ pk, const int* __restrict__ n2o,
                                      const i64* __restrict__ exrow, const int* __restrict__ ext, int nexc,
                                      i64* __restrict__ hi, i64* __restrict__ lo)
{
    const i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const i64 e = cand[i] & 0xffffffffLL;
    const Tup tup{mtup, pk, n2o, exrow, ext, nexc};
    int m4[4];
    quad_objs(tup, e, m4);
    i64 v[4], t;
    for (int k = 0; k < 4; ++k) v[k] = m4[k];
    // sorting network of four
    if (v[0] > v[1]) { t = v[0]; v[0] = v[1]; v[1] = t; }
    if (v[2] > v[3]) { t = v[2]; v[2] = v[3]; v[3] = t; }
    if (v[0] > v[2]) { t = v[0]; v[0] = v[2]; v[2] = t; }
    if (v[1] > v[3]) { t = v[1]; v[1] = v[3]; v[3] = t; }
    if (v[1] > v[2]) { t = v[1]; v[1] = v[2]; v[2] = t; }
    hi[i] = (v[0] << 21) | v[1];
    lo[i] = (v[2] << 21) | v[3];
}
