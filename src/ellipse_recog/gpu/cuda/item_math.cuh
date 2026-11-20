// Per-item maths of the kernels, shared by the CUDA modules and the CPU engine (docs/scale_cpu.md).
//
// The Python drivers prepend this file to the source of every module (kernels.py: backend.cu; kernels_tri.py:
// backend.cu + triples.cu; kernels_scale.py: scale.cu; lookup_inplace.py: lookup_inplace.cu), and the CPU engine
// (src/ellipse_recog/cpu/cpp/engine.cpp, g++ -ffp-contract=off) includes it. So both evaluate the same expressions in
// the same order: the query descriptors, the descriptor of a map tuple recomputed from its objects, the radius test
// of the lookup and its cells, the candidate fits and the vote bin keys. The functions were moved here unchanged
// from those files (2026-11-19).
//
// Contraction: lookup_inplace.cu and scale.cu are compiled with --fmad=false, as are the kernels of the EXACT lists of
// kernels.py and kernels_tri.py (query tuples and descriptors). The other kernels of backend.cu and triples.cu (among
// them fit_pairs and q2_bins, which call fit4 below for the quads) are compiled with --fmad=true, so there the GPU may
// fuse a multiply and an add where the CPU rounds twice. Transcendental functions (atan2, sin, cos) are those of each
// platform (CUDA's math library on the GPU, the C library on the CPU).
#ifndef ITEM_MATH_CUH
#define ITEM_MATH_CUH

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
#define IM_HD __device__ __forceinline__
#else
#include <math.h>
#include <cmath>
#define IM_HD inline
// the explicit round-to-nearest intrinsics of the kernels are plain IEEE operations on the CPU (SSE, no contraction)
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline double __dadd_rn(double a, double b) { return a + b; }
inline double __dmul_rn(double a, double b) { return a * b; }
inline float __double2float_rn(double a) { return (float)a; }
using std::isfinite;
#endif

typedef long long i64;

#ifndef TRI_OX
#define TRI_OX (1LL << 21)          // vote key fields of the triples: x, y 22 bits, z 12 bits, heading 6 bits
#define TRI_OZ (1LL << 11)
#endif

// Key fields of the pooled pairs and of the match count (docs/scale_limits.md; widened on 2026-11-20 from 23 bits of the
// map object, the values in Python: gpu/kernels.py PK_QBITS, PK_MBITS, CK_EBITS).
// - Pooled-pair support: support << 40 | (2^40 - 1 - (q << PK_MBITS | m)), support < 2^23 (bits 40-62), query object
//   q < 2^PK_QBITS, map object m < 2^PK_MBITS. Ties go to the lower (q, m) in lexicographic order for every split of
//   the 40 bits, so the split changes no choice.
// - Count key: (quantised squared distance, 20 bits) << CK_EBITS | entry of the object grid, entry < 2^CK_EBITS (the
//   object ids are int32: < 2^31). The order of (distance, entry) does not depend on CK_EBITS.
#define PK_QBITS 13
#define PK_MBITS 27
#define CK_EBITS 32
#define CK_EMASK ((1LL << CK_EBITS) - 1)
// Distinct (query triple, map triple) pairs of the regroup votes (triples): group << RK_GSHIFT | (t * map triples + row),
// t < query_cap; the pair field holds 2^56 (was 2^40: 1.07 G map triples at query_cap 1024)
#define RK_GSHIFT 56

// =============================================================================================
// lookup (lookup_inplace.cu): reference cells of 2 x radius, radius test in float32
// =============================================================================================

// float32 sum of the squared differences in torch's order of a contiguous last dimension (measured)
template <int D> IM_HD float dsum(const float (&s)[D]);
template <> IM_HD float dsum<4>(const float (&s)[4])
{
    return __fadd_rn(__fadd_rn(s[0], s[2]), __fadd_rn(s[1], s[3]));
}
template <> IM_HD float dsum<5>(const float (&s)[5])
{
    return __fadd_rn(__fadd_rn(__fadd_rn(s[0], s[4]), s[2]), __fadd_rn(s[1], s[3]));
}
template <> IM_HD float dsum<6>(const float (&s)[6])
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

// Reference cell of the bucket (probe qf, cell offset o) as tri_lookup / HashGrid.query computes it: index per axis
// (cidx), packed key (clamped to the grid of `side` = 2^bits cells per axis), whether it lies inside the grid, and the
// squared distance of the probe to its box (float64).
template <int D>
IM_HD void bucket_cell(const float (&qf)[D], int o, const Geo& g, i64 side, i64 (&cidx)[D], i64& key, bool& in,
                       double& box2)
{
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
}

// lower bound of the cell key in the sorted cell keys; pos = its position if the cell is occupied (else unchanged)
IM_HD void find_cell(const i64* __restrict__ ukeys, const Geo& g, i64 key, int& pos)
{
    int a = 0;
    for (int step = g.top_step; step > 0; step >>= 1)
        if (a + step <= g.ncells && ukeys[a + step - 1] < key) a += step;
    if (a < g.ncells && ukeys[a] == key) pos = a;
}

// descriptor of one map triple from its three objects mm (core/triples._descriptor, float64; FMT 4)
IM_HD void tri_desc_m(const double* __restrict__ xm, const int (&mm)[3], float (&v)[5])
{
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

// float32 radius test of a map triple (objects mm) against the probe qf: the descriptor recomputed (tri_desc_m)
IM_HD bool tri_hit_m(const double* __restrict__ xm, const int (&mm)[3], const float (&qf)[5], float r2)
{
    float v[5], s[5];
    tri_desc_m(xm, mm, v);
#pragma unroll
    for (int d = 0; d < 5; ++d) {
        const float df = __fsub_rn(v[d], qf[d]);
        s[d] = __fmul_rn(df, df);
    }
    return dsum<5>(s) <= r2;
}

// tri_hit_m with the numbers of tri_desc_m (same expressions) tested as they are computed: the numbers of B (L and
// zB - zA) before C is loaded. Same result: each squared difference is at most the float32 sum of all five (the
// terms are not negative and rounding is monotone), so a number whose square exceeds r2 rejects the triple.
IM_HD bool tri_hit_early(const double* __restrict__ xm, const int (&mm)[3], const float (&qf)[5], float r2)
{
    float s[5], df;
    const i64 a = mm[0], b = mm[1], c = mm[2];
    const double ax = xm[3 * a], ay = xm[3 * a + 1], az = xm[3 * a + 2];
    const double d0 = xm[3 * b] - ax, d1 = xm[3 * b + 1] - ay;
    const double L = sqrt(d0 * d0 + d1 * d1);
    df = __fsub_rn((float)L, qf[0]);
    s[0] = __fmul_rn(df, df);
    if (s[0] > r2) return false;
    df = __fsub_rn((float)(xm[3 * b + 2] - az), qf[3]);
    s[3] = __fmul_rn(df, df);
    if (s[3] > r2) return false;
    const double Lc = fmax(L, 1e-30);
    const double ux = d0 / Lc, uy = d1 / Lc;
    const double rx = xm[3 * c] - ax, ry = xm[3 * c + 1] - ay;
    df = __fsub_rn((float)(rx * ux + ry * uy), qf[1]);
    s[1] = __fmul_rn(df, df);
    df = __fsub_rn((float)((-rx) * uy + ry * ux), qf[2]);
    s[2] = __fmul_rn(df, df);
    df = __fsub_rn((float)(xm[3 * c + 2] - az), qf[4]);
    s[4] = __fmul_rn(df, df);
    return dsum<5>(s) <= r2;
}

// Descriptor of one map quad from its four objects (FMT 4, D = 6): Descriptor.encode_ordered of the 3D frame descriptor
// of tuplehash in float64 with numpy's operation order (no fused multiply-add): np.linalg.norm sums the three squares
// in order, ((s0 + s1) + s2); np.einsum sums three products as (p0 + p2) + p1 (its SIMD horizontal sum; measured on
// the machine that built the map caches, numpy 2.4); np.cross is a1 b2 - a2 b1, ... The map quad rows hold the
// objects in canonical order (Descriptor.canonical), so the stored descriptor is encode_ordered(x[row]).
IM_HD double edot(const double (&a)[3], const double (&b)[3])
{
    return (a[0] * b[0] + a[2] * b[2]) + a[1] * b[1];
}
// float32 radius test of map quad e against the probe qf, the descriptor computed number by number:
// each squared difference is at most the float32 sum of all six (the terms are not negative and rounding is
// monotone), so the test stops as soon as one exceeds r2 (same result as the full test); the objects C and D are
// loaded only when the numbers before them pass. ip_quad_desc64 (lookup_inplace.cu) computes the same numbers.
IM_HD bool quad_hit(const double* __restrict__ xm, const int (&m)[4], const float (&qf)[6], float r2)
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
IM_HD bool quad_pre(const double* __restrict__ xm, const int (&m)[4], const float (&qf)[6], float r2)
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

// =============================================================================================
// query descriptors (triples.cu tri_descriptors, backend.cu descriptors; --fmad=false)
// =============================================================================================

IM_HD double hdist(const double (&p)[3][3], int a, int b)
{
    const double dx = p[a][0] - p[b][0], dy = p[a][1] - p[b][1];
    return sqrt(dx * dx + dy * dy);
}

// h = [L, C along AB, C across AB, z_B - z_A, z_C - z_A] of one ordering p (horizontal frame of AB) and whether it
// passes the slack rule of core/triples.variants (the good flag of tri_descriptors)
IM_HD bool tri_query_desc(const double (&p)[3][3], double slack, double slack3, double (&v)[5])
{
    const double h01 = hdist(p, 0, 1), h02 = hdist(p, 0, 2), h12 = hdist(p, 1, 2);
    const double longest = fmax(fmax(h01, h02), h12);
    bool ok = h01 >= (longest - slack) - 1e-10;
    ok &= h02 <= (h12 + slack3) + 1e-10;
    const double d0 = p[1][0] - p[0][0], d1 = p[1][1] - p[0][1];
    const double L = sqrt(d0 * d0 + d1 * d1);
    const double Lc = fmax(L, 1e-30);
    const double ux = d0 / Lc, uy = d1 / Lc;
    const double rx = p[2][0] - p[0][0], ry = p[2][1] - p[0][1];
    v[0] = L;
    v[1] = rx * ux + ry * uy;
    v[2] = (-rx) * uy + ry * ux;
    v[3] = p[1][2] - p[0][2];
    v[4] = p[2][2] - p[0][2];
    bool finite = true;
#pragma unroll
    for (int d = 0; d < 5; ++d) finite &= isfinite(v[d]);
    return ok && L > 1e-6 && finite;
}

IM_HD double dot3(const double (&a)[3], const double (&b)[3])
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// The 6-number descriptor of one ordering p of a quad (Descriptor.variants and encode_ordered, frame 3D 4) and whether
// the ordering passes the rule of Descriptor.variants and is valid (the good flag of the descriptors kernel); finite:
// all twelve coordinates are finite.
IM_HD bool quad_query_desc(const double (&p)[4][3], bool finite, double noise, double (&h)[6])
{
    double dist[4][4], longest = 0.0;
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const double dx = p[a][0] - p[b][0], dy = p[a][1] - p[b][1], dz = p[a][2] - p[b][2];
            dist[a][b] = sqrt(dx * dx + dy * dy + dz * dz);
            longest = fmax(longest, dist[a][b]);
        }
    const double slack = 6 * noise + 1e-10;
    bool ok = dist[0][1] >= longest - slack;
    const double s0 = ((dist[0][0] + dist[0][1]) + dist[0][2]) + dist[0][3];
    const double s1 = ((dist[1][0] + dist[1][1]) + dist[1][2]) + dist[1][3];
    ok &= s0 <= s1 + 4 * slack;
    // u: unit base direction, as in variants and encode_ordered
    double u[3] = {p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]};
    const double length = sqrt(dot3(u, u));
    const double nu = fmax(length, 1e-30);
    u[0] = u[0] / nu; u[1] = u[1] / nu; u[2] = u[2] / nu;
    double rel[2][3], along[2], height[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
#pragma unroll
        for (int d = 0; d < 3; ++d) rel[k][d] = p[2 + k][d] - p[0][d];
        along[k] = dot3(rel[k], u);
        double e[3];
#pragma unroll
        for (int d = 0; d < 3; ++d) e[d] = rel[k][d] - along[k] * u[d];
        height[k] = sqrt(dot3(e, e));
    }
    ok &= height[0] >= fmax(height[0], height[1]) - slack;
    // encode_ordered
    bool valid = finite && length > 1e-8;
    double v[3];
#pragma unroll
    for (int d = 0; d < 3; ++d) v[d] = rel[0][d] - along[0] * u[d];
    const double hv = sqrt(dot3(v, v));
    valid &= hv > 1e-6 * length;
    const double nv = fmax(hv, 1e-30);
    v[0] = v[0] / nv; v[1] = v[1] / nv; v[2] = v[2] / nv;
    double w[3];
    w[0] = u[1] * v[2] - u[2] * v[1];
    w[1] = u[2] * v[0] - u[0] * v[2];
    w[2] = u[0] * v[1] - u[1] * v[0];
    h[0] = length;
    h[1] = along[0];
    h[2] = dot3(rel[0], v);
    h[3] = along[1];
    h[4] = dot3(rel[1], v);
    h[5] = dot3(rel[1], w);
    return ok && valid;
}

// =============================================================================================
// candidate fits and vote bins of the triples (scale.cu; --fmad=false)
// =============================================================================================

// 4-DoF fit (heading about z, 3D translation) of three query points S onto three map points T (tri_fit of triples.cu,
// core/fits.tuple_fit with gravity=True, in torch's operation order): tq = (t, heading); returns the rms residual.
IM_HD double tri_fit_pts(const double (&S)[3][3], const double (&T)[3][3], double (&tq)[4])
{
    const double third = 1.0 / 3.0;
    double sc[3], tc[3], a[3][3], b[3][3];
#pragma unroll
    for (int d = 0; d < 3; ++d) {
        sc[d] = ((S[0][d] + S[1][d]) + S[2][d]) * third;
        tc[d] = ((T[0][d] + T[1][d]) + T[2][d]) * third;
    }
#pragma unroll
    for (int k = 0; k < 3; ++k)
#pragma unroll
        for (int d = 0; d < 3; ++d) { a[k][d] = S[k][d] - sc[d]; b[k][d] = T[k][d] - tc[d]; }
    double p[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) p[k] = a[k][0] * b[k][1] - a[k][1] * b[k][0];
    const double num = (p[0] + p[2]) + p[1];
    const double e0 = a[0][0] * b[0][0], e1 = a[0][1] * b[0][1], e2 = a[1][0] * b[1][0], e3 = a[1][1] * b[1][1],
                 e4 = a[2][0] * b[2][0], e5 = a[2][1] * b[2][1];
    const double den = ((e0 + e4) + e2) + ((e1 + e5) + e3);
    const double ang = atan2(num, den);
    const double c = cos(ang), s = sin(ang);
    double tr[3];
    tr[0] = tc[0] - fma(-s, sc[1], c * sc[0]);
    tr[1] = tc[1] - fma(c, sc[1], s * sc[0]);
    tr[2] = tc[2] - sc[2];
    double q[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const double m0 = S[k][0] * c + S[k][1] * (-s), m1 = S[k][0] * s + S[k][1] * c, m2 = S[k][2];
        const double r0 = (m0 + tr[0]) - T[k][0], r1 = (m1 + tr[1]) - T[k][1], r2 = (m2 + tr[2]) - T[k][2];
        q[k] = (r0 * r0 + r2 * r2) + r1 * r1;
    }
    tq[0] = tr[0]; tq[1] = tr[1]; tq[2] = tr[2];
    tq[3] = atan2(s, c);
    return sqrt(((q[0] + q[2]) + q[1]) * third);
}

// bin key of grid g (tri_vote_bins of triples.cu, same arithmetic)
IM_HD i64 bin_key(const double (&p)[4], int g, double inv_cell, double inv_ang, int nang)
{
    const double shift = g ? 0.5 : 0.0;
    const i64 kx = (i64)floor(__dadd_rn(__dmul_rn(p[0], inv_cell), shift));
    const i64 ky = (i64)floor(__dadd_rn(__dmul_rn(p[1], inv_cell), shift));
    const i64 kz = (i64)floor(__dadd_rn(__dmul_rn(p[2], inv_cell), shift));
    i64 ka = (i64)floor(__dadd_rn(__dmul_rn(p[3], inv_ang), shift)) % nang;
    if (ka < 0) ka += nang;
    return ((i64)g << 62) | ((kx + TRI_OX) << 40) | ((ky + TRI_OX) << 18) | ((kz + TRI_OZ) << 6) | ka;
}

// =============================================================================================
// rigid fit from four point pairs of the quads (backend.cu: Horn's quaternion matrix, largest eigenvalue by
// Newton's method on its characteristic polynomial (QCP), eigenvector from the adjugate; cyclic Jacobi when the
// largest eigenvalue is not separated). Also the rotation of the pooled fits of both tuple kinds.
// =============================================================================================

template <int I, int J> IM_HD double cof(const double (&A)[4][4])
{
    constexpr int r0 = I == 0 ? 1 : 0, r1 = I <= 1 ? 2 : 1, r2 = I <= 2 ? 3 : 2;
    constexpr int c0 = J == 0 ? 1 : 0, c1 = J <= 1 ? 2 : 1, c2 = J <= 2 ? 3 : 2;
    const double m = A[r0][c0] * (A[r1][c1] * A[r2][c2] - A[r1][c2] * A[r2][c1])
                   - A[r0][c1] * (A[r1][c0] * A[r2][c2] - A[r1][c2] * A[r2][c0])
                   + A[r0][c2] * (A[r1][c0] * A[r2][c1] - A[r1][c1] * A[r2][c0]);
    return ((I + J) & 1) ? -m : m;
}

template <int J> IM_HD void adj_col(const double (&A)[4][4], double (&v)[4])
{
    v[0] = cof<0, J>(A); v[1] = cof<1, J>(A); v[2] = cof<2, J>(A); v[3] = cof<3, J>(A);
}

template <int P, int Q> IM_HD void jrot(double (&A)[4][4], double (&V)[4][4])
{
    const double apq = A[P][Q];
    if (apq == 0.0) return;
    const double theta = (A[Q][Q] - A[P][P]) / (2.0 * apq);
    const double tt = (theta >= 0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
    const double c = 1.0 / sqrt(tt * tt + 1.0), s = tt * c;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const double akp = A[k][P], akq = A[k][Q];
        A[k][P] = c * akp - s * akq; A[k][Q] = s * akp + c * akq;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const double apk = A[P][k], aqk = A[Q][k];
        A[P][k] = c * apk - s * aqk; A[Q][k] = s * apk + c * aqk;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const double vkp = V[k][P], vkq = V[k][Q];
        V[k][P] = c * vkp - s * vkq; V[k][Q] = s * vkp + c * vkq;
    }
}

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
#define IM_D __device__
#else
#define IM_D inline
#endif

IM_D void jacobi_top(const double (&N)[4][4], double (&v)[4])
{
    double A[4][4], V[4][4];
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) { A[a][b] = N[a][b]; V[a][b] = a == b; }
    for (int sweep = 0; sweep < 30; ++sweep) {
        const double off = A[0][1] * A[0][1] + A[0][2] * A[0][2] + A[0][3] * A[0][3]
                         + A[1][2] * A[1][2] + A[1][3] * A[1][3] + A[2][3] * A[2][3];
        const double dia = A[0][0] * A[0][0] + A[1][1] * A[1][1] + A[2][2] * A[2][2] + A[3][3] * A[3][3];
        if (off <= 1e-32 * dia) break;
        jrot<0, 1>(A, V); jrot<0, 2>(A, V); jrot<0, 3>(A, V);
        jrot<1, 2>(A, V); jrot<1, 3>(A, V); jrot<2, 3>(A, V);
    }
    int best = 0;
    double bv = A[0][0];
#pragma unroll
    for (int k = 1; k < 4; ++k)
        if (A[k][k] > bv) { bv = A[k][k]; best = k; }
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = best == 0 ? V[k][0] : best == 1 ? V[k][1] : best == 2 ? V[k][2] : V[k][3];
}

// One step of inverse iteration: v <- (A)^-1 v / |.|, LU with partial pivoting; pivots below `tiny`
// (A is singular up to rounding) are replaced by `tiny`.
IM_D void inverse_step(const double (&A)[4][4], double (&v)[4], double tiny)
{
    double L[4][4], b[4], rp[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        b[r] = v[r];
#pragma unroll
        for (int c = 0; c < 4; ++c) L[r][c] = A[r][c];
    }
#pragma unroll
    for (int col = 0; col < 4; ++col) {
        int p = col;
        double pm = fabs(L[col][col]);
#pragma unroll
        for (int r = col + 1; r < 4; ++r)
            if (fabs(L[r][col]) > pm) { pm = fabs(L[r][col]); p = r; }
#pragma unroll
        for (int r = col + 1; r < 4; ++r)
            if (r == p) {
#pragma unroll
                for (int c = 0; c < 4; ++c) { const double tmp = L[col][c]; L[col][c] = L[r][c]; L[r][c] = tmp; }
                const double tb = b[col]; b[col] = b[r]; b[r] = tb;
            }
        double piv = L[col][col];
        if (fabs(piv) < tiny) piv = piv < 0 ? -tiny : tiny;
        rp[col] = 1.0 / piv;
#pragma unroll
        for (int r = col + 1; r < 4; ++r) {
            const double f = L[r][col] * rp[col];
#pragma unroll
            for (int c = col + 1; c < 4; ++c) L[r][c] -= f * L[col][c];
            b[r] -= f * b[col];
        }
    }
#pragma unroll
    for (int r = 3; r >= 0; --r) {
        double acc = b[r];
#pragma unroll
        for (int c = r + 1; c < 4; ++c) acc -= L[r][c] * v[c];
        v[r] = acc * rp[r];
    }
    const double nv = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
#pragma unroll
    for (int r = 0; r < 4; ++r) v[r] = v[r] / nv;
}

// Rotation of Horn's solution from the cross-covariance m[a][b] = sum s_a t_b; l0 is an upper bound of
// the largest eigenvalue of Horn's matrix (Newton's method starts there).
IM_D void horn_rotation(const double (&m)[3][3], double l0, double (&R)[9])
{
    const double xx = m[0][0], xy = m[0][1], xz = m[0][2], yx = m[1][0], yy = m[1][1], yz = m[1][2],
                 zx = m[2][0], zy = m[2][1], zz = m[2][2];
    const double N[4][4] = {{xx + yy + zz, yz - zy, zx - xz, xy - yx},
                            {yz - zy, xx - yy - zz, xy + yx, zx + xz},
                            {zx - xz, xy + yx, -xx + yy - zz, yz + zy},
                            {xy - yx, zx + xz, yz + zy, -xx - yy + zz}};
    // characteristic polynomial l^4 + c2 l^2 + c1 l + c0 (N is traceless)
    double fro = 0.0;
#pragma unroll
    for (int a = 0; a < 3; ++a)
#pragma unroll
        for (int b = 0; b < 3; ++b) fro += m[a][b] * m[a][b];
    const double c2 = -2.0 * fro;
    const double det = xx * (yy * zz - yz * zy) - xy * (yx * zz - yz * zx) + xz * (yx * zy - yy * zx);
    const double c1 = -8.0 * det;
    const double c0 = N[0][0] * cof<0, 0>(N) + N[0][1] * cof<0, 1>(N) + N[0][2] * cof<0, 2>(N) + N[0][3] * cof<0, 3>(N);
    double l = l0;                                        // upper bound of the largest eigenvalue
    for (int it = 0; it < 60; ++it) {
        const double l2 = l * l, b = (l2 + c2) * l, a = b + c1;
        const double den = 2.0 * l2 * l + b + a;
        if (den == 0.0) break;
        const double step = (a * l + c0) / den;
        l -= step;
        if (fabs(step) <= 1e-15 * fabs(l) || step == 0.0) break;
    }
    double A[4][4];
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) A[a][b] = N[a][b] - (a == b ? l : 0.0);
    const double d0 = fabs(cof<0, 0>(A)), d1 = fabs(cof<1, 1>(A)), d2 = fabs(cof<2, 2>(A)), d3 = fabs(cof<3, 3>(A));
    double v[4];
    const double dm = fmax(fmax(d0, d1), fmax(d2, d3));
    const double scale = fmax(fabs(l), 1e-300);
    if (!(dm > 0.0) || !isfinite(dm)) jacobi_top(N, v);
    else {
        if (dm == d0) adj_col<0>(A, v);
        else if (dm == d1) adj_col<1>(A, v);
        else if (dm == d2) adj_col<2>(A, v);
        else adj_col<3>(A, v);
        // The adjugate column has an error of about eps / gap^2 when the two largest eigenvalues are
        // close (measured: 8e-7 at a relative gap of 2e-5); inverse iteration brings it to eps / gap.
        inverse_step(A, v, 0x1p-60 * scale);
        inverse_step(A, v, 0x1p-60 * scale);
    }
    const double nq = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
    const double w = v[0] / nq, x = v[1] / nq, y = v[2] / nq, z = v[3] / nq;
    R[0] = w * w + x * x - y * y - z * z; R[1] = 2 * (x * y - w * z);         R[2] = 2 * (x * z + w * y);
    R[3] = 2 * (x * y + w * z);         R[4] = w * w - x * x + y * y - z * z; R[5] = 2 * (y * z - w * x);
    R[6] = 2 * (x * z - w * y);         R[7] = 2 * (y * z + w * x);         R[8] = w * w - x * x - y * y + z * z;
}

// S, T: four source (query) and target (map) points. Output R (row-major), t with T ~ R S + t,
// and the root mean square residual, as tuplehash.index.fit_rigid.
IM_D void fit4(const double (&S)[4][3], const double (&T)[4][3], double (&R)[9], double (&t)[3], double& rms)
{
    double sc[3], tc[3];
#pragma unroll
    for (int d = 0; d < 3; ++d) {
        sc[d] = (((S[0][d] + S[1][d]) + S[2][d]) + S[3][d]) / 4.0;
        tc[d] = (((T[0][d] + T[1][d]) + T[2][d]) + T[3][d]) / 4.0;
    }
    double s[4][3], u[4][3], m[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, g = 0.0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int d = 0; d < 3; ++d) {
            s[i][d] = S[i][d] - sc[d];
            u[i][d] = T[i][d] - tc[d];
            g += s[i][d] * s[i][d] + u[i][d] * u[i][d];
        }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int a = 0; a < 3; ++a)
#pragma unroll
            for (int b = 0; b < 3; ++b) m[a][b] += s[i][a] * u[i][b];
    horn_rotation(m, 0.5 * g, R);
#pragma unroll
    for (int d = 0; d < 3; ++d) t[d] = tc[d] - (R[3 * d] * sc[0] + R[3 * d + 1] * sc[1] + R[3 * d + 2] * sc[2]);
    double e2 = 0.0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int d = 0; d < 3; ++d) {
            const double e = R[3 * d] * s[i][0] + R[3 * d + 1] * s[i][1] + R[3 * d + 2] * s[i][2] - u[i][d];
            e2 += e * e;
        }
    rms = sqrt(e2 / 4.0);
}

// bin key of grid g of the quads (vote_bins3 of backend.cu, the grid bit 62 included)
IM_HD i64 q2_bin(const double (&R)[9], const double (&t)[3], int g, double cell, double yaw_step, int nyaw)
{
    const double yaw = atan2(R[3], R[0]);
    const double shift = g ? 0.5 : 0.0;
    const i64 kx = (i64)floor(t[0] / cell + shift) + (1LL << 22);
    const i64 ky = (i64)floor(t[1] / cell + shift) + (1LL << 22);
    i64 ka = (i64)floor(yaw / yaw_step + shift) % nyaw;
    if (ka < 0) ka += nyaw;
    return ((i64)g << 62) | (kx << 32) | (ky << 8) | ka;
}

// =============================================================================================
// upright-free vote bins of the quads (vote3d.cu, docs/scale_vote3d.md; moved here unchanged on 2026-11-20 for the CPU
// engine, docs/scale_cpu3d.md; v3_nbkey and v3_query_frame are the loop body of v3_nbsum and the body of v3_frame).
// vote3d.cu is compiled with --fmad=true (the flags of q2_* in kernels.py).
// Parameters of a query in `lay` (doubles, see gpu/vote3d_config.py layout_array):
//   0 ox, 1 oy, 2 oz          origin of the translation fields (map box minus a margin)
//   3 cell, 4 zcell           x, y bin size; z bin size (0: no z field)
//   5 bx, 6 by, 7 bz, 8 rb    field widths in bits (x, y, z, one rotation index)
//   9 n                       rotation cells per face axis (cube of the quaternion)
//   10 rot_step (rad)         rotation scale (suppression rule of the lattice; the lattice scale of the quaternion)
//   11 mode                   0 today's (x, y, yaw), 1 quaternion cube, 2 permutohedral lattice
//   12 yaw_step, 13 nyaw      mode 0
//   14 alpha, 15 qs, 25 d     mode 2: lattice scale, quaternion unit (chord of rot_step), lattice dimension
//   16..24 F                  frame of the bins (row-major): the rotation binned is R F (identity, or the frame of the
//                             first query tuple, which turns with the query: R F does not change when the query turns)
// =============================================================================================

#define V3_SENT 0x7fffffffffffffffLL
#define V3_PI 3.141592653589793

IM_HD void v3_rf(const double (&R)[9], const double* __restrict__ lay, double (&B)[9])
{
    const double* F = lay + 16;
#pragma unroll
    for (int a = 0; a < 3; ++a)
#pragma unroll
        for (int b = 0; b < 3; ++b) B[3 * a + b] = R[3 * a] * F[b] + R[3 * a + 1] * F[3 + b] + R[3 * a + 2] * F[6 + b];
}

// Unit quaternion (w, x, y, z) of a rotation matrix (row-major), Shepperd's method: the largest of 4 q_k^2 is computed
// first, so the largest component is positive (sign rule of the bins: q and -q are one rotation). Returns its index.
IM_D int v3_quat(const double (&R)[9], double (&q)[4])
{
    const double tr = R[0] + R[4] + R[8];
    const double d[4] = {1.0 + tr, 1.0 + 2.0 * R[0] - tr, 1.0 + 2.0 * R[4] - tr, 1.0 + 2.0 * R[8] - tr};
    int k = 0;
#pragma unroll
    for (int i = 1; i < 4; ++i) if (d[i] > d[k]) k = i;
    const double s = 2.0 * sqrt(fmax(d[k], 1e-300));            // 4 |q_k|
    if (k == 0) { q[0] = 0.25 * s; q[1] = (R[7] - R[5]) / s; q[2] = (R[2] - R[6]) / s; q[3] = (R[3] - R[1]) / s; }
    else if (k == 1) { q[0] = (R[7] - R[5]) / s; q[1] = 0.25 * s; q[2] = (R[1] + R[3]) / s; q[3] = (R[2] + R[6]) / s; }
    else if (k == 2) { q[0] = (R[2] - R[6]) / s; q[1] = (R[1] + R[3]) / s; q[2] = 0.25 * s; q[3] = (R[5] + R[7]) / s; }
    else { q[0] = (R[3] - R[1]) / s; q[1] = (R[2] + R[6]) / s; q[2] = (R[5] + R[7]) / s; q[3] = 0.25 * s; }
    const double nq = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] /= nq;
    return k;
}

// Face and three cell indices of a quaternion on the cube of the 4D space (face = index of the largest |component|,
// made positive; the three others divided by it; tangent warp s = 4/pi atan(u), so the cells have nearly equal
// volume on the rotation group); n cells per axis, shift 0 or 0.5 (then n + 1 cells, half cells at the face border).
IM_D i64 v3_rotbin(const double (&q)[4], int n, double shift, int rb)
{
    int k = 0;
#pragma unroll
    for (int i = 1; i < 4; ++i) if (fabs(q[i]) > fabs(q[k])) k = i;
    const double qk = q[k];
    i64 key = k;
    const int top = shift > 0 ? n : n - 1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i == k) continue;
        const double s = atan(q[i] / qk) * (4.0 / V3_PI);          // in [-1, 1]
        i64 c = (i64)floor((s + 1.0) * 0.5 * n + shift);
        c = c < 0 ? 0 : (c > top ? top : c);
        key = (key << rb) | c;
    }
    return key;
}

// quaternion of the centre of rotation cell (face, a, b, c) of the grid with this shift; s may lie outside [-1, 1]
// (neighbour cells beyond the face border: their centre is re-binned)
IM_D void v3_cellquat(int face, const double (&s)[3], double (&q)[4])
{
    int j = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i == face) { q[i] = 1.0; continue; }
        q[i] = tan(s[j++] * (V3_PI / 4.0));
    }
    const double nq = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] /= nq;
}

IM_HD i64 v3_field(double v, double origin, double cell, double shift, int bits)
{
    const i64 c = (i64)floor((v - origin) / cell + shift);
    return c & ((1LL << bits) - 1);                               // beyond the field: wraps (aliasing, see the doc)
}

// Bin key of grid g (shift 0 or 0.5 in every field). Mode 0: today's q2_bin (bit-identical keys); mode 1: x, y, [z],
// face, three rotation indices.
IM_D i64 v3_key(const double (&R)[9], const double (&t)[3], int g, const double* __restrict__ lay)
{
    const int mode = (int)lay[11];
    if (mode == 0) return q2_bin(R, t, g, lay[3], lay[12], (int)lay[13]);
    const double shift = g ? 0.5 : 0.0;
    const int bx = (int)lay[5], by = (int)lay[6], bz = (int)lay[7], rb = (int)lay[8], n = (int)lay[9];
    double B[9], q[4];
    v3_rf(R, lay, B);
    v3_quat(B, q);
    i64 key = v3_field(t[0], lay[0], lay[3], shift, bx);
    key = (key << by) | v3_field(t[1], lay[1], lay[3], shift, by);
    if (bz) key = (key << bz) | v3_field(t[2], lay[2], lay[4], shift, bz);
    key = (key << (2 + 3 * rb)) | v3_rotbin(q, n, shift, rb);
    return ((i64)g << 62) | key;
}

// fields of a mode-1 key: translation indices, face, rotation indices
IM_D void v3_decode(i64 key, const double* __restrict__ lay, i64 (&tr)[3], int& face, int (&r)[3])
{
    const int by = (int)lay[6], bz = (int)lay[7], rb = (int)lay[8];
    key &= ~(1LL << 62);
    const i64 m = (1LL << rb) - 1;
    r[2] = (int)(key & m); key >>= rb;
    r[1] = (int)(key & m); key >>= rb;
    r[0] = (int)(key & m); key >>= rb;
    face = (int)(key & 3); key >>= 2;
    tr[2] = bz ? (key & ((1LL << bz) - 1)) : 0; key >>= bz;
    tr[1] = key & ((1LL << by) - 1); key >>= by;
    tr[0] = key;
}

// Neighbour e (0 <= e < 3^d, d = 5, or 6 with z) of the mode-1 bin (tr, face, r) of grid 0 (v3_nbsum): x, y, [z] +-1
// cell (the fields wrap), rotation +-1 cell per cube coordinate; a neighbour cell beyond the face border is the cell
// of the next face that holds its centre.
IM_D i64 v3_nbkey(const i64 (&tr)[3], int face, const int (&r)[3], int e, const double* __restrict__ lay)
{
    const int bx = (int)lay[5], by = (int)lay[6], bz = (int)lay[7], rb = (int)lay[8], n = (int)lay[9];
    const int dims = bz ? 6 : 5;
    int o = e, off[6];
    for (int k = 0; k < dims; ++k) { off[k] = o % 3 - 1; o /= 3; }
    const int dz = bz ? off[2] : 0;
    const int* ro = off + (bz ? 3 : 2);
    i64 nx = (tr[0] + off[0]) & ((1LL << bx) - 1), ny = (tr[1] + off[1]) & ((1LL << by) - 1);
    i64 nz = bz ? ((tr[2] + dz) & ((1LL << bz) - 1)) : 0;
    int c3[3];
    bool inside = true;
    for (int k = 0; k < 3; ++k) { c3[k] = r[k] + ro[k]; inside = inside && c3[k] >= 0 && c3[k] < n; }
    i64 rot;
    if (inside) rot = ((((i64)face << rb | c3[0]) << rb | c3[1]) << rb) | c3[2];
    else {
        double s[3], q[4];
        for (int k = 0; k < 3; ++k) s[k] = ((double)c3[k] + 0.5) * (2.0 / n) - 1.0;
        v3_cellquat(face, s, q);
        rot = v3_rotbin(q, n, 0.0, rb);
    }
    i64 nk = nx;
    nk = (nk << by) | ny;
    if (bz) nk = (nk << bz) | nz;
    nk = (nk << (2 + 3 * rb)) | rot;
    return nk;
}

// membership of a key in a row of nbk (sorted unique keys, then the sentinel): binary search
IM_HD bool v3_inrow(const i64* __restrict__ row, int S, i64 key)
{
    int lo = 0, hi = S;
    while (lo < hi) { const int mid = (lo + hi) >> 1; if (row[mid] < key) lo = mid + 1; else hi = mid; }
    return lo < S && row[lo] == key;
}

// Frame of the bins for rot_frame = "query" (v3_frame): the frame of the first query tuple (largest span; objects in
// index order) u = b - a, v = the part of c - a (or d - a) normal to u, w = u x v, as the columns of F (row-major).
// Turns with the query. The identity when there is no tuple (ntup <= 0) or the tuple is degenerate.
IM_D void v3_query_frame(const double* __restrict__ xq, const int* __restrict__ pool, int ntup, double* __restrict__ F)
{
    for (int k = 0; k < 9; ++k) F[k] = (k % 4) == 0;
    if (ntup <= 0) return;
    const int a = pool[0], b = pool[1];
    double u[3], v[3], w[3];
    for (int d = 0; d < 3; ++d) u[d] = xq[3 * b + d] - xq[3 * a + d];
    const double lu = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    if (!(lu > 1e-9)) return;
    for (int d = 0; d < 3; ++d) u[d] /= lu;
    double lv = 0.0;
    for (int j = 2; j < 4 && !(lv > 1e-6 * lu); ++j) {
        const int c = pool[j];
        double e[3], al = 0.0;
        for (int d = 0; d < 3; ++d) { e[d] = xq[3 * c + d] - xq[3 * a + d]; al += e[d] * u[d]; }
        for (int d = 0; d < 3; ++d) v[d] = e[d] - al * u[d];
        lv = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    }
    if (!(lv > 1e-6 * lu)) return;
    for (int d = 0; d < 3; ++d) v[d] /= lv;
    w[0] = u[1] * v[2] - u[2] * v[1]; w[1] = u[2] * v[0] - u[0] * v[2]; w[2] = u[0] * v[1] - u[1] * v[0];
    for (int d = 0; d < 3; ++d) { F[3 * d] = u[d]; F[3 * d + 1] = v[d]; F[3 * d + 2] = w[d]; }
}

// =============================================================================================
// match count with the option `count_local` (docs/scale_limits.md; off by default)
// =============================================================================================

// The nearest map object of the query object a at the pose (R, t) with every number that depends on the place in
// float64: the moved query object p = R a + t, its cell in the grid of gpu/count_grid.local_grid (origin lo, cell c =
// 2 x radius r, cells in float64), and the differences of the map objects xm (float64, original ids oid) to p. On these
// differences, cast to float32, the float32 arithmetic of the reference count follows unchanged (sum order, radius
// test, 20-bit quantised distance, tie by the grid entry). So the count does not depend on where the map centre lies
// (the reference count rounds the positions relative to the map centre to float32: 16 mm apart at 250 km).
// Returns (quantised squared distance << CK_EBITS | entry) of the nearest map object within the radius, or the
// sentinel; bd: its float32 squared distance.
IM_HD i64 count_near_local(const double (&R)[9], double t0, double t1, double t2, double ax, double ay, double az,
                           const double* xm, const i64* oid, const i64* ostart, const i64* ocount, const i64* okeys,
                           int nkeys, int onx, int ony, double lox, double loy, double c, double r, float orad2,
                           float oinv_r2, float& bd)
{
    const double px = (R[0] * ax + R[1] * ay + R[2] * az) + t0;
    const double py = (R[3] * ax + R[4] * ay + R[5] * az) + t1;
    const double pz = (R[6] * ax + R[7] * ay + R[8] * az) + t2;
    const i64 bx = (i64)floor(((px - r) - lox) / c);
    const i64 by = (i64)floor(((py - r) - loy) / c);
    i64 best = 0x7fffffffffffffffLL;
    for (int k = 0; k < 4; ++k) {
        const i64 cx = bx + (k >> 1), cy = by + (k & 1);
        if (cx < 0 || cx >= onx || cy < 0 || cy >= ony) continue;
        const i64 cid = cx * ony + cy;
        i64 s0 = 0, n0 = 0;
        if (!okeys) { s0 = ostart[cid]; n0 = ocount[cid]; }
        else {                                     // occupied cells only: binary search of the sorted cell ids
            int a = 0, b = nkeys;
            while (a < b) { const int m = (a + b) >> 1; if (okeys[m] < cid) a = m + 1; else b = m; }
            if (a < nkeys && okeys[a] == cid) { s0 = ostart[a]; n0 = ocount[a]; }
        }
        for (i64 e = s0; e < s0 + n0; ++e) {
            const i64 id = oid[e];
            const float dx = __double2float_rn(xm[3 * id] - px), dy = __double2float_rn(xm[3 * id + 1] - py),
                        dz = __double2float_rn(xm[3 * id + 2] - pz);
            const float d2 = __fadd_rn(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dz, dz)), __fmul_rn(dy, dy));
            if (d2 <= orad2) {
                const i64 pk = ((i64)__fmul_rn(__fmul_rn(d2, oinv_r2), 1048575.f) << CK_EBITS) | e;
                if (pk < best) { best = pk; bd = d2; }
            }
        }
    }
    return best;
}

#endif  // ITEM_MATH_CUH
