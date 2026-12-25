// Kernels of the scale work (docs/scale_plan.md, items S1 and S2) for the triples, loaded by ../kernels_scale.py.
// Compiled without fused multiply-add (explicit fma() calls stay), like the exact kernels of triples.cu, whose
// operation order they repeat. kernels_scale.py prepends PERM3 (the 6 orderings of 3 points, itertools order) and
// item_math.cuh (the fit and the bin key, shared with the CPU engine; TRI_OX, TRI_OZ).

typedef long long i64;

#define S2_SENT 0x7fffffffffffffffLL
#define LOW48 0x0000ffffffffffffLL

// tri_fit of triples.cu for one (slot, map tuple row): tq = (t, heading); returns the rms residual. Same
// arithmetic, same order (tri_fit_pts of item_math.cuh).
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
    return tri_fit_pts(S, T, tq);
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

// Direction test of one (slot, map tuple row) (option of 2026-11-23, off by default; used only by s2_dir): every
// object may carry one direction (radians modulo ``period``; NaN = none). The query direction turned by the heading
// of the triple fit must agree with the map direction within ``tol`` for each of the three pairs.
__device__ __forceinline__ bool dir_agree(int slot, i64 row, const int* __restrict__ pool,
                                          const double* __restrict__ xq, const Tup& tup,
                                          const double* __restrict__ xm, const float* __restrict__ qdir,
                                          const float* __restrict__ mdir, double period, double tol)
{
    double tq[4];
    fit4(slot, row, pool, xq, tup, xm, tq);
    const int t = slot / 6, o = slot % 6;
    int mm[3];
    tri_objs(tup, row, mm);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const float a = qdir[pool[3 * t + PERM3[o][k]]], b = mdir[mm[k]];
        if (isnan(a) || isnan(b)) continue;
        double d = fmod((double)a + tq[3] - (double)b, period);
        if (d < 0.0) d += period;
        if (d > 0.5 * period) d = period - d;
        if (d > tol) return false;
    }
    return true;
}

// keep[i] = 1 if candidate i passes the direction test; the twin bits (earlier orderings of the same query triple
// with the same map triple) of orderings that fail it are cleared, so the kept list is the one a lookup with the
// test would give.
extern "C" __global__ void s2_dir(i64* __restrict__ cand, int n, const int* __restrict__ pool,
                                  const double* __restrict__ xq, TUP_ARGS, const double* __restrict__ xm,
                                  const float* __restrict__ qdir, const float* __restrict__ mdir, double period,
                                  double tol, unsigned char* __restrict__ keep)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    TUP_MAKE(tup);
    const i64 c = cand[i];
    const int slot = (int)((c >> 32) & 0xffff);
    int mask = (int)((c >> 48) & 63);
    const i64 row = c & 0xffffffffLL;
    const bool ok = dir_agree(slot, row, pool, xq, tup, xm, qdir, mdir, period, tol);
    keep[i] = ok ? 1 : 0;
    if (ok && mask) {
        for (int k = 0; k < 6; ++k)
            if (((mask >> k) & 1) && !dir_agree(slot - slot % 6 + k, row, pool, xq, tup, xm, qdir, mdir, period, tol))
                mask &= ~(1 << k);
        cand[i] = (c & LOW48) | ((i64)mask << 48);
    }
}

// =============================================================================================
// item S2: compact candidates (8 bytes: slot << 32 | layout row, twin mask in bits 48-53) and a sparse vote table
// (sorted bin keys with run lengths); everything else is recomputed from the candidate keys.
// =============================================================================================

// bin_key (the bin key of grid g, tri_vote_bins of triples.cu) is in item_math.cuh.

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

// s2_bins for both grids from one fit per candidate (option fit_once of the triple back-end; docs/runtime_cuda.md
// section 10): keys0 and keys1 are those of s2_bins with g = 0 and g = 1 (a twin ordering is fitted once and tested
// against both keys), ok and the number of fits as g = 0, the twin masks cleared as g = 1 (clear).
extern "C" __global__ void s2_bins2(i64* __restrict__ cand, int n, const int* __restrict__ pool,
                                    const double* __restrict__ xq, TUP_ARGS,
                                    const double* __restrict__ xm, double fit_radius, double inv_cell, double inv_ang,
                                    int nang, i64* __restrict__ keys0, i64* __restrict__ keys1, int* __restrict__ ok,
                                    unsigned long long* __restrict__ nfits, i64* __restrict__ raw)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    TUP_MAKE(tup);
    const i64 c = cand[i];
    const int slot = (int)((c >> 32) & 0xffff), mask = (int)((c >> 48) & 63);
    const i64 row = c & 0xffffffffLL;
    double tq[4];
    const bool good = fit4(slot, row, pool, xq, tup, xm, tq) <= fit_radius;
    ok[i] = good ? 0 : -1;
    if (good) atomicAdd(nfits, 1ULL);
    i64 k0 = S2_SENT, k1 = S2_SENT;
    if (good) {
        k0 = bin_key(tq, 0, inv_cell, inv_ang, nang);
        k1 = bin_key(tq, 1, inv_cell, inv_ang, nang);
        if (raw) { raw[2 * (i64)i] = k0; raw[2 * (i64)i + 1] = k1; }   // the keys before the twin test (s2_members_r)
        bool d0 = false, d1 = false;                 // a twin in the same bin found (the key becomes the sentinel)
        for (int k = 0; k < 6 && mask && !(d0 && d1); ++k) {
            if (!((mask >> k) & 1)) continue;
            double t2[4];
            if (fit4(slot - slot % 6 + k, row, pool, xq, tup, xm, t2) <= fit_radius) {
                if (!d0 && bin_key(t2, 0, inv_cell, inv_ang, nang) == k0) d0 = true;
                if (!d1 && bin_key(t2, 1, inv_cell, inv_ang, nang) == k1) d1 = true;
            }
        }
        if (d0) k0 = S2_SENT;
        if (d1) k1 = S2_SENT;
    }
    keys0[i] = k0;
    keys1[i] = k1;
    cand[i] = c & LOW48;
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
// One warp (32 threads): the top bins of both grids and their keys are first read into shared memory by all lanes
// (the serial merge then reads no global memory), and the test of a bin against the kept ones runs on the lanes
// (any conflict drops the bin, as the serial loop's early exit). Same bins, same order, same numbers.
#define S2_CHOOSE_MAX 256
extern "C" __global__ void s2_choose(const i64* __restrict__ v0, const i64* __restrict__ i0, int n0,
                                     const i64* __restrict__ v1, const i64* __restrict__ i1, int n1,
                                     const i64* __restrict__ ub0, const i64* __restrict__ ub1, int groups, double cell,
                                     double ang, i64* __restrict__ gkey, i64* __restrict__ gvotes,
                                     int* __restrict__ ngroups)
{
    if (blockIdx.x) return;
    __shared__ i64 sv0[S2_CHOOSE_MAX], sf0[S2_CHOOSE_MAX], sv1[S2_CHOOSE_MAX], sf1[S2_CHOOSE_MAX];
    __shared__ double kc[64][4];
    __shared__ i64 kk[64], kv[64];
    const int lane = threadIdx.x;
    for (int j = lane; j < n0; j += 32) { sv0[j] = v0[j]; sf0[j] = ub0[i0[j]]; }
    for (int j = lane; j < n1; j += 32) { sv1[j] = v1[j]; sf1[j] = ub1[i1[j]]; }
    __syncwarp();
    const double two_pi = 2 * 3.141592653589793;
    const double lim_c = cell - 1e-9, lim_a = ang - 1e-9;
    int nk = 0, a = 0, b = 0;
    while ((a < n0 || b < n1) && nk < groups) {
        const bool from0 = b >= n1 || (a < n0 && sv0[a] >= sv1[b]);
        const i64 v = from0 ? sv0[a] : sv1[b];
        const i64 full = from0 ? sf0[a] : sf1[b];
        const double shift = from0 ? 0.0 : 0.5;
        if (from0) ++a; else ++b;
        const i64 key = full & ~(1LL << 62);
        const i64 kx = ((key >> 40) & ((1LL << 22) - 1)) - TRI_OX, ky = ((key >> 18) & ((1LL << 22) - 1)) - TRI_OX;
        const i64 kz = ((key >> 6) & ((1LL << 12) - 1)) - TRI_OZ, ka = key & 63;
        const double c0 = ((double)kx - shift + 0.5) * cell, c1 = ((double)ky - shift + 0.5) * cell,
                     c2 = ((double)kz - shift + 0.5) * cell, c3 = ((double)ka - shift + 0.5) * ang;
        bool hit = false;
        for (int j = lane; j < nk; j += 32) {
            double d3 = fabs(c3 - kc[j][3]);
            d3 = fmin(d3, two_pi - d3);
            if (fabs(c0 - kc[j][0]) < lim_c && fabs(c1 - kc[j][1]) < lim_c && fabs(c2 - kc[j][2]) < lim_c && d3 < lim_a)
                hit = true;
        }
        if (!__any_sync(0xffffffffu, hit)) {
            if (lane == 0) { kc[nk][0] = c0; kc[nk][1] = c1; kc[nk][2] = c2; kc[nk][3] = c3; kk[nk] = full; kv[nk] = v; }
            __syncwarp();
            ++nk;
        }
    }
    for (int j = lane; j < nk; j += 32) { gkey[j] = kk[j]; gvotes[j] = kv[j]; }
    if (lane == 0) *ngroups = nk;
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

// s2_members with the two bin keys of every candidate read from s2_bins2 (raw: the keys of its one fit before the
// twin test) instead of a second fit (docs/runtime_engine.md, change E4). Same keys, same members.
extern "C" __global__ void s2_members_r(const i64* __restrict__ cand, const int* __restrict__ ok, int n,
                                        const int* __restrict__ pool, TUP_ARGS, const i64* __restrict__ raw,
                                        const i64* __restrict__ gkey, const int* __restrict__ ngroups,
                                        unsigned long long* __restrict__ hkeys, unsigned int* __restrict__ hcount,
                                        int tbits, unsigned int* __restrict__ cnt, unsigned int capacity)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || ok[i] < 0) return;
    TUP_MAKE(tup);
    const i64 c = cand[i];
    const int slot = (int)((c >> 32) & 0xffff);
    const i64 row = c & 0xffffffffLL;
    const i64 b0 = raw[2 * (i64)i], b1 = raw[2 * (i64)i + 1];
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
    if (hash_insert(dkeys, nullptr, dbits, (unsigned long long)((g << RK_GSHIFT) | ((i64)t * n_map_tuples + row))))
        atomicAdd(gvotes + g, 1ULL);
}

// s2_regroup with a float32 test first (option regroup_f32 of the triple back-end; docs/runtime_cuda.md section 10): a
// point whose float32 distance exceeds radius + delta is out of reach for certain (delta bounds the float32 error of
// the distance from the magnitudes of the coordinates, set by the caller), so the float64 test runs only for the
// points that may be within reach. The first point out of reach decides, as in s2_regroup: the same group for every
// candidate, the same outputs. The group poses are read once per block into shared memory as float32.
extern "C" __global__ void s2_regroup_pf(const i64* __restrict__ cand, const int* __restrict__ ok, int n,
                                         const int* __restrict__ pool, const double* __restrict__ xq, TUP_ARGS,
                                         const double* __restrict__ xm, const double* __restrict__ gpose,
                                         const int* __restrict__ ngroups, double radius, i64 n_map_tuples,
                                         unsigned long long* __restrict__ hkeys, unsigned int* __restrict__ hcount,
                                         int tbits, unsigned long long* __restrict__ dkeys, int dbits,
                                         unsigned long long* __restrict__ gvotes, unsigned int* __restrict__ cnt,
                                         unsigned int capacity, float reach2)
{
    __shared__ float gf[64 * 13];
    const int G = *ngroups;
    for (int k = threadIdx.x; k < 13 * G; k += blockDim.x) gf[k] = (float)gpose[k];
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || ok[i] < 0) return;
    TUP_MAKE(tup);
    const i64 c = cand[i];
    const int slot = (int)(c >> 32), row = (int)(c & 0xffffffffLL), t = slot / 6, o = slot % 6;
    int qv[3], mv[3];
    tri_objs(tup, row, mv);
    double P[3][3], Q[3][3];
    float Pf[3][3], Qf[3][3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        qv[k] = pool[3 * t + PERM3[o][k]];
#pragma unroll
        for (int d = 0; d < 3; ++d) {
            P[k][d] = xq[3 * qv[k] + d]; Q[k][d] = xm[3 * (i64)mv[k] + d];
            Pf[k][d] = (float)P[k][d]; Qf[k][d] = (float)Q[k][d];
        }
    }
    int gsel = -1;
    for (int g = 0; g < G && gsel < 0; ++g) {
        const float* pf = gf + 13 * g;
        if (pf[0] < 3.f) continue;                   // the counts are small integers: exact in float32
        const double* p = gpose + 13 * (i64)g;
        bool all = true;
        for (int k = 0; k < 3 && all; ++k) {
            float f2 = 0.f;
#pragma unroll
            for (int d = 0; d < 3; ++d) {
                const float e = pf[1 + 3 * d] * Pf[k][0] + pf[2 + 3 * d] * Pf[k][1] + pf[3 + 3 * d] * Pf[k][2] + pf[10 + d]
                              - Qf[k][d];
                f2 += e * e;
            }
            if (f2 > reach2) { all = false; break; }  // out of reach for certain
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
    if (gsel < 0) return;
    const unsigned int at = atomicAdd(cnt, 1u);
    if (at >= capacity) return;
    const i64 g = gsel;
#pragma unroll
    for (int a = 0; a < 3; ++a)
        hash_insert(hkeys, hcount, tbits, (unsigned long long)((g << 56) | ((i64)qv[a] << 36) | (i64)mv[a]));
    if (hash_insert(dkeys, nullptr, dbits, (unsigned long long)((g << RK_GSHIFT) | ((i64)t * n_map_tuples + row))))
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
