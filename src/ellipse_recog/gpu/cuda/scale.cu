// Kernels of the scale work (docs/scale_plan.md, items S1 and S2) for the triples, loaded by ../kernels_scale.py.
// Compiled without fused multiply-add (explicit fma() calls stay), like the exact kernels of triples.cu, whose
// operation order they repeat. kernels_scale.py prepends PERM3 (the 6 orderings of 3 points, itertools order).

typedef long long i64;

#define S2_SENT 0x7fffffffffffffffLL
#define TRI_OX (1LL << 21)
#define TRI_OZ (1LL << 11)
#define LOW48 0x0000ffffffffffffLL

// tri_fit of triples.cu for one (slot, map tuple row): tq = (t, heading); returns the rms residual. Same
// arithmetic, same order.
__device__ __forceinline__ double fit4(int slot, i64 row, const int* __restrict__ pool, const double* __restrict__ xq,
                                       const Tup& tup, const double* __restrict__ xm, double (&tq)[4])
{
    const int t = slot / 6, o = slot % 6;
    double S[3][3], T[3][3];
    int mm[3];
    tri_objs(tup, row, mm);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int qv = pool[3 * t + PERM3[o][k]], mv = mm[k];
#pragma unroll
        for (int d = 0; d < 3; ++d) { S[k][d] = xq[3 * qv + d]; T[k][d] = xm[3 * (i64)mv + d]; }
    }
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

// candidate key (slot << 32 | layout row) -> tq, ok (0 = passes the residual gate, -1 = not)
extern "C" __global__ void tri_fit_c(const i64* __restrict__ cand, int n, const int* __restrict__ pool,
                                     const double* __restrict__ xq, TUP_ARGS,
                                     const double* __restrict__ xm, double fit_radius, double* __restrict__ tq,
                                     int* __restrict__ ok)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    TUP_MAKE(tup);
    const i64 key = cand[i];
    double v[4];
    const double rms = fit4((int)((key >> 32) & 0xffff), key & 0xffffffffLL, pool, xq, tup, xm, v);
    double* out = tq + 4 * (i64)i;
    out[0] = v[0]; out[1] = v[1]; out[2] = v[2]; out[3] = v[3];
    ok[i] = rms <= fit_radius ? 0 : -1;
}

// =============================================================================================
// item S2: compact candidates (8 bytes: slot << 32 | layout row, twin mask in bits 48-53) and a sparse vote table
// (sorted bin keys with run lengths); everything else is recomputed from the candidate keys.
// =============================================================================================

// bin key of grid g (tri_vote_bins of triples.cu, same arithmetic)
__device__ __forceinline__ i64 bin_key(const double (&p)[4], int g, double inv_cell, double inv_ang, int nang)
{
    const double shift = g ? 0.5 : 0.0;
    const i64 kx = (i64)floor(__dadd_rn(__dmul_rn(p[0], inv_cell), shift));
    const i64 ky = (i64)floor(__dadd_rn(__dmul_rn(p[1], inv_cell), shift));
    const i64 kz = (i64)floor(__dadd_rn(__dmul_rn(p[2], inv_cell), shift));
    i64 ka = (i64)floor(__dadd_rn(__dmul_rn(p[3], inv_ang), shift)) % nang;
    if (ka < 0) ka += nang;
    return ((i64)g << 62) | ((kx + TRI_OX) << 40) | ((ky + TRI_OX) << 18) | ((kz + TRI_OZ) << 6) | ka;
}

// Bin key of grid g of every candidate (sentinel: fails the residual gate, or an earlier ordering of the same query
// triple with the same map triple is in the same bin: the reference counts distinct (query triple, map triple)
// pairs per bin). g = 0 also writes ok and the number of fits; clear: remove the twin masks from the keys.
extern "C" __global__ void s2_bins(i64* __restrict__ cand, int n, const int* __restrict__ pool,
                                   const double* __restrict__ xq, TUP_ARGS,
                                   const double* __restrict__ xm, double fit_radius, double inv_cell, double inv_ang,
                                   int nang, int g, int clear, i64* __restrict__ keys, int* __restrict__ ok,
                                   unsigned long long* __restrict__ nfits)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    TUP_MAKE(tup);
    const i64 c = cand[i];
    const int slot = (int)((c >> 32) & 0xffff), mask = (int)((c >> 48) & 63);
    const i64 row = c & 0xffffffffLL;
    double tq[4];
    const bool good = fit4(slot, row, pool, xq, tup, xm, tq) <= fit_radius;
    if (g == 0) {
        ok[i] = good ? 0 : -1;
        if (good) atomicAdd(nfits, 1ULL);
    }
    i64 key = S2_SENT;
    if (good) {
        key = bin_key(tq, g, inv_cell, inv_ang, nang);
        for (int k = 0; k < 6 && mask; ++k) {
            if (!((mask >> k) & 1)) continue;
            double t2[4];
            if (fit4(slot - slot % 6 + k, row, pool, xq, tup, xm, t2) <= fit_radius
                && bin_key(t2, g, inv_cell, inv_ang, nang) == key) { key = S2_SENT; break; }
        }
    }
    keys[i] = key;
    if (clear) cand[i] = c & LOW48;
}

// run starts of the sorted keys (sentinels excluded); info[0] = number of keys before the first sentinel
extern "C" __global__ void s2_runs(const i64* __restrict__ s, int n, int* __restrict__ flags, i64* __restrict__ info)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const i64 k = s[i];
    flags[i] = k != S2_SENT && (i == 0 || k != s[i - 1]);
    if (k != S2_SENT && (i == n - 1 || s[i + 1] == S2_SENT)) info[0] = i + 1;
}

extern "C" __global__ void s2_info(const i64* __restrict__ cum, int n, i64* __restrict__ info)
{
    if (blockIdx.x || threadIdx.x) return;
    info[1] = n ? cum[n - 1] : 0;
}

// unique bins (sorted) and their first position
extern "C" __global__ void s2_scatter(const i64* __restrict__ s, int n, const int* __restrict__ flags,
                                      const i64* __restrict__ cum, i64* __restrict__ ub, i64* __restrict__ first)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !flags[i]) return;
    const i64 r = cum[i] - 1;
    ub[r] = s[i];
    first[r] = i;
}

// votes of every bin = its run length (distinct pairs: the duplicates are sentinels)
extern "C" __global__ void s2_votes(const i64* __restrict__ first, i64 u, i64 nvalid, i64* __restrict__ votes)
{
    const i64 r = blockIdx.x * (i64)blockDim.x + threadIdx.x;
    if (r >= u) return;
    votes[r] = (r + 1 < u ? first[r + 1] : nvalid) - first[r];
}

// vote_choose4 of triples.cu with the unique bins of the two grids in separate arrays; outputs the keys of the
// chosen bins (gkey, with the grid bit) instead of a table over the bins.
extern "C" __global__ void s2_choose(const i64* __restrict__ v0, const i64* __restrict__ i0, int n0,
                                     const i64* __restrict__ v1, const i64* __restrict__ i1, int n1,
                                     const i64* __restrict__ ub0, const i64* __restrict__ ub1, int groups, double cell,
                                     double ang, i64* __restrict__ gkey, i64* __restrict__ gvotes,
                                     int* __restrict__ ngroups)
{
    if (blockIdx.x || threadIdx.x) return;
    const double two_pi = 2 * 3.141592653589793;
    const double lim_c = cell - 1e-9, lim_a = ang - 1e-9;
    double kc[64][4];
    i64 kk[64], kv[64];
    int nk = 0, a = 0, b = 0;
    while ((a < n0 || b < n1) && nk < groups) {
        const bool from0 = b >= n1 || (a < n0 && v0[a] >= v1[b]);
        const i64 v = from0 ? v0[a] : v1[b];
        const i64 full = from0 ? ub0[i0[a]] : ub1[i1[b]];
        const double shift = from0 ? 0.0 : 0.5;
        if (from0) ++a; else ++b;
        const i64 key = full & ~(1LL << 62);
        const i64 kx = ((key >> 40) & ((1LL << 22) - 1)) - TRI_OX, ky = ((key >> 18) & ((1LL << 22) - 1)) - TRI_OX;
        const i64 kz = ((key >> 6) & ((1LL << 12) - 1)) - TRI_OZ, ka = key & 63;
        const double c0 = ((double)kx - shift + 0.5) * cell, c1 = ((double)ky - shift + 0.5) * cell,
                     c2 = ((double)kz - shift + 0.5) * cell, c3 = ((double)ka - shift + 0.5) * ang;
        bool keep = true;
        for (int j = 0; j < nk && keep; ++j) {
            double d3 = fabs(c3 - kc[j][3]);
            d3 = fmin(d3, two_pi - d3);
            if (fabs(c0 - kc[j][0]) < lim_c && fabs(c1 - kc[j][1]) < lim_c && fabs(c2 - kc[j][2]) < lim_c && d3 < lim_a)
                keep = false;
        }
        if (keep) { kc[nk][0] = c0; kc[nk][1] = c1; kc[nk][2] = c2; kc[nk][3] = c3; kk[nk] = full; kv[nk] = v; ++nk; }
    }
    for (int j = 0; j < nk; ++j) { gkey[j] = kk[j]; gvotes[j] = kv[j]; }
    *ngroups = nk;
}

#define HASH_EMPTY 0xffffffffffffffffULL
__device__ __forceinline__ unsigned int hash_slot(unsigned long long key, int tbits)
{
    return (unsigned int)((key * 0x9E3779B97F4A7C15ULL) >> (64 - tbits));
}

__device__ bool hash_insert(unsigned long long* __restrict__ keys, unsigned int* __restrict__ counts, int tbits,
                            unsigned long long key)
{
    const unsigned int mask = (1u << tbits) - 1;
    unsigned int s = hash_slot(key, tbits);
    while (true) {
        const unsigned long long prev = atomicCAS(keys + s, HASH_EMPTY, key);
        if (prev == HASH_EMPTY || prev == key) {
            if (counts) atomicAdd(counts + s, 1u);
            return prev == HASH_EMPTY;
        }
        s = (s + 1) & mask;
    }
}

// tri_members of triples.cu with the group of a candidate found by its recomputed bin keys (grid 1 first, as the
// reference); members = all candidates of the chosen bins that pass the gate.
extern "C" __global__ void s2_members(const i64* __restrict__ cand, const int* __restrict__ ok, int n,
                                      const int* __restrict__ pool, const double* __restrict__ xq,
                                      TUP_ARGS, const double* __restrict__ xm, double inv_cell,
                                      double inv_ang, int nang, const i64* __restrict__ gkey,
                                      const int* __restrict__ ngroups, unsigned long long* __restrict__ hkeys,
                                      unsigned int* __restrict__ hcount, int tbits, unsigned int* __restrict__ cnt,
                                      unsigned int capacity)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || ok[i] < 0) return;
    TUP_MAKE(tup);
    const i64 c = cand[i];
    const int slot = (int)((c >> 32) & 0xffff);
    const i64 row = c & 0xffffffffLL;
    double tq[4];
    fit4(slot, row, pool, xq, tup, xm, tq);
    const i64 b0 = bin_key(tq, 0, inv_cell, inv_ang, nang), b1 = bin_key(tq, 1, inv_cell, inv_ang, nang);
    const int G = *ngroups;
    int g0 = -1, g1 = -1;
    for (int j = 0; j < G; ++j) {
        if (gkey[j] == b1) g1 = j;
        if (gkey[j] == b0) g0 = j;
    }
    const i64 g = g1 >= 0 ? g1 : g0;
    if (g < 0) return;
    const unsigned int at = atomicAdd(cnt, 3u);
    if (at + 3 > capacity) return;
    const int t = slot / 6, o = slot % 6;
    int mm[3];
    tri_objs(tup, row, mm);
#pragma unroll
    for (int a = 0; a < 3; ++a) {
        const i64 q = pool[3 * t + PERM3[o][a]], m = mm[a];
        hash_insert(hkeys, hcount, tbits, (unsigned long long)((g << 56) | (q << 36) | m));
    }
}

// tri_regroup of triples.cu with the map triples read through the accessor (tup.cuh); same rule and outputs.
extern "C" __global__ void s2_regroup(const i64* __restrict__ cand, const int* __restrict__ ok, int n,
                                      const int* __restrict__ pool, const double* __restrict__ xq, TUP_ARGS,
                                      const double* __restrict__ xm, const double* __restrict__ gpose,
                                      const int* __restrict__ ngroups, double radius, i64 n_map_tuples,
                                      unsigned long long* __restrict__ hkeys, unsigned int* __restrict__ hcount,
                                      int tbits, unsigned long long* __restrict__ dkeys, int dbits,
                                      unsigned long long* __restrict__ gvotes, unsigned int* __restrict__ cnt,
                                      unsigned int capacity)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || ok[i] < 0) return;
    TUP_MAKE(tup);
    const i64 c = cand[i];
    const int slot = (int)(c >> 32), row = (int)(c & 0xffffffffLL), t = slot / 6, o = slot % 6;
    int qv[3], mv[3];
    tri_objs(tup, row, mv);
    double P[3][3], Q[3][3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        qv[k] = pool[3 * t + PERM3[o][k]];
#pragma unroll
        for (int d = 0; d < 3; ++d) { P[k][d] = xq[3 * qv[k] + d]; Q[k][d] = xm[3 * (i64)mv[k] + d]; }
    }
    int gsel = -1;
    {
        const int G = *ngroups;
        for (int g = 0; g < G && gsel < 0; ++g) {
            const double* p = gpose + 13 * (i64)g;
            if (p[0] < 3) continue;
            bool all = true;
            for (int k = 0; k < 3 && all; ++k) {
                double e2 = 0.0;
#pragma unroll
                for (int d = 0; d < 3; ++d) {
                    const double e = p[1 + 3 * d] * P[k][0] + p[2 + 3 * d] * P[k][1] + p[3 + 3 * d] * P[k][2] + p[10 + d]
                                   - Q[k][d];
                    e2 += e * e;
                }
                all = sqrt(e2) <= radius;
            }
            if (all) gsel = g;
        }
    }
    if (gsel < 0) return;
    const unsigned int at = atomicAdd(cnt, 1u);
    if (at >= capacity) return;
    const i64 g = gsel;
#pragma unroll
    for (int a = 0; a < 3; ++a)
        hash_insert(hkeys, hcount, tbits, (unsigned long long)((g << 56) | ((i64)qv[a] << 36) | (i64)mv[a]));
    if (hash_insert(dkeys, nullptr, dbits, (unsigned long long)((g << 40) | ((i64)t * n_map_tuples + row))))
        atomicAdd(gvotes + g, 1ULL);
}

// [number of query triples (at most cap), number of good probes]
extern "C" __global__ void s2_scal(const int* __restrict__ ntup, int cap, const unsigned char* __restrict__ good, int P,
                                   i64* __restrict__ out)
{
    __shared__ int part[32];
    int c = 0;
    for (int i = threadIdx.x; i < P; i += blockDim.x) c += good[i];
    for (int off = 16; off; off >>= 1) c += __shfl_xor_sync(0xffffffffu, c, off);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = c;
    __syncthreads();
    if (threadIdx.x == 0) {
        int s = 0;
        for (int w = 0; w < (int)(blockDim.x >> 5); ++w) s += part[w];
        out[0] = min(*ntup, cap);
        out[1] = s;
    }
}
