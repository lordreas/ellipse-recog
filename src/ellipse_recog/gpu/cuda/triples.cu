// Kernels of the triples with a known vertical (``extra['tuple'] = 'triple_gravity'`` of the shared engine,
// core/triples.py), loaded by ../kernels_tri.py with NVRTC. This file is compiled after backend.cu (same
// module), so it uses the device functions there (dist3, near_ok, horn_rotation, block_select, ...).
//
// The reference is the PyTorch engine (core/engine.py). Its float64 operations are reproduced operation by
// operation where a decision depends on them: the kernels of the exact list are compiled without fused
// multiply-add, and torch's own orders are written out (measured on this machine, 2026-11-12):
// - a sum over 3 contiguous numbers is (a0 + a2) + a1, over 5 it is ((a0 + a4) + a2) + (a1 + a3), over 6 it
//   is ((a0 + a4) + a2) + ((a1 + a5) + a3); a mean over a strided dimension of 3 is ((a0 + a1) + a2) * (1/3);
//   a mean over 3 contiguous numbers is ((a0 + a2) + a1) * (1/3);
// - a division by a Python number is a multiplication by its reciprocal (float32 and float64);
// - the batched product R @ v (3 x 3 by 3) accumulates with fused multiply-add: fma(R01, v1, R00 * v0);
//   S @ R^T (3 x 3 by 3 x 3) does not: S00 R00 + S01 R01.
// kernels_tri.py prepends PERM3 (the 6 orderings of 3 points, itertools order) and COMBO2 (the 28 pairs of
// 8 neighbours, itertools order).

#define TRI_SENTINEL 0x7fffffffffffffffLL
#define TRI_OX (1LL << 21)          // vote key fields: x, y 22 bits, z 12 bits, heading 6 bits
#define TRI_OZ (1LL << 11)
#define HASH_EMPTY 0xffffffffffffffffULL

// Open addressing with linear probing on 2^tbits slots (keys < 2^63; empty = all ones). Callers bound the number
// of inserts by half the table size, so the table never fills up. hash_insert adds 1 to the key's counter when
// `counts` is given and returns whether the key was new.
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

// =============================================================================================
// stage 1: query triples (rule of methods/ours.wide_pool with 3 points and take <= 8, then
// _map_rule_pool: largest span first)
// =============================================================================================

// The nn (<= 8) nearest other objects of every object, ascending (squared distance, index). One warp per
// object (as knn5).
extern "C" __global__ void knn8(const double* __restrict__ x, int n, int nn, int* __restrict__ near)
{
    const int lane = threadIdx.x & 31;
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (i >= n) return;
    const double xi = x[3 * i], yi = x[3 * i + 1], zi = x[3 * i + 2];
    double bd[8];
    int bi[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) { bd[k] = d_inf(); bi[k] = 0x7fffffff; }
    for (int j = lane; j < n; j += 32) {
        if (j == i) continue;
        const double dx = x[3 * j] - xi, dy = x[3 * j + 1] - yi, dz = x[3 * j + 2] - zi;
        const double d = dx * dx + dy * dy + dz * dz;
        if (d < bd[7] || (d == bd[7] && j < bi[7])) {
            bd[7] = d; bi[7] = j;
#pragma unroll
            for (int k = 7; k > 0; --k)
                if (bd[k] < bd[k - 1] || (bd[k] == bd[k - 1] && bi[k] < bi[k - 1])) {
                    const double td = bd[k]; bd[k] = bd[k - 1]; bd[k - 1] = td;
                    const int ti = bi[k]; bi[k] = bi[k - 1]; bi[k - 1] = ti;
                }
        }
    }
    for (int k = 0; k < 8; ++k) {
        double d = bd[0];
        int j = bi[0];
#pragma unroll
        for (int off = 16; off; off >>= 1) {
            const double d2 = __shfl_xor_sync(FULL, d, off);
            const int j2 = __shfl_xor_sync(FULL, j, off);
            if (d2 < d || (d2 == d && j2 < j)) { d = d2; j = j2; }
        }
        if (lane == 0) near[8 * i + k] = k < nn && j != 0x7fffffff ? j : -1;
        if (bi[0] == j && j != 0x7fffffff) {
#pragma unroll
            for (int q = 0; q < 7; ++q) { bd[q] = bd[q + 1]; bi[q] = bi[q + 1]; }
            bd[7] = d_inf(); bi[7] = 0x7fffffff;
        }
    }
}

// Anchor g emits triple m if the other two objects are among its first `take` neighbours and within the
// neighbourhood radius (squared distance test of wide_pool).
__device__ bool emits3(const double* __restrict__ x, const int* __restrict__ near, int take, double rnb2, int g,
                       const int (&m)[3])
{
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int o = m[k];
        if (o == g) continue;
        bool found = false;
        for (int j = 0; j < take; ++j) found |= near[8 * g + j] == o;
        if (!found || !near_ok(x, o, g, rnb2, 1)) return false;
    }
    return true;
}

// One thread per (anchor, pair of its neighbours). A triple emitted by several anchors is kept only at its
// smallest emitting anchor (replaces np.unique). Appends the sorted triple as a key (16 bits per index) and
// its span.
extern "C" __global__ void pool_triples(const double* __restrict__ x, int n, int take, const int* __restrict__ near,
                                        double rnb2, double min_span, double max_span, i64* __restrict__ key,
                                        double* __restrict__ span, int* __restrict__ nvalid)
{
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= 28 * n) return;
    const int i = s / 28, c = s % 28;
    if (COMBO2[c][1] >= take) return;
    int m[3] = {i, near[8 * i + COMBO2[c][0]], near[8 * i + COMBO2[c][1]]};
    double sp = dist3(x, m[0], m[1]);
    sp = fmax(sp, dist3(x, m[0], m[2]));
    sp = fmax(sp, dist3(x, m[1], m[2]));
    if (!(sp >= min_span && sp <= max_span)) return;
    if (!near_ok(x, m[1], i, rnb2, 1) || !near_ok(x, m[2], i, rnb2, 1)) return;
    if (m[1] < i && emits3(x, near, take, rnb2, m[1], m)) return;
    if (m[2] < i && emits3(x, near, take, rnb2, m[2], m)) return;
    if (m[0] > m[1]) { const int t = m[0]; m[0] = m[1]; m[1] = t; }
    if (m[1] > m[2]) { const int t = m[1]; m[1] = m[2]; m[2] = t; }
    if (m[0] > m[1]) { const int t = m[0]; m[0] = m[1]; m[1] = t; }
    const int at = atomicAdd(nvalid, 1);
    key[at] = ((i64)m[0] << 32) | ((i64)m[1] << 16) | (i64)m[2];
    span[at] = sp;
}

// Rank in the order (span descending, sorted triple ascending) = np.unique then the stable argsort of -span,
// in tiles: block b compares its 256 triples (tile b % G) with the 256 triples of tile b / G and adds the
// number of triples that come before each of its own (rank zeroed before).
extern "C" __global__ void pool_rank3(const i64* __restrict__ key, const double* __restrict__ span,
                                      const int* __restrict__ nvalid, int G, int* __restrict__ rank)
{
    __shared__ i64 sk[256], ss[256];
    const int m = *nvalid;
    const int bx = blockIdx.x % G, by = blockIdx.x / G;
    if (bx * 256 >= m || by * 256 >= m) return;
    const int j = by * 256 + threadIdx.x;
    sk[threadIdx.x] = j < m ? key[j] : -1;
    ss[threadIdx.x] = j < m ? __double_as_longlong(span[j]) : 0;
    __syncthreads();
    const int s = bx * 256 + threadIdx.x;
    if (s >= m) return;
    const i64 k = key[s], sp = __double_as_longlong(span[s]);
    const int lim = min(256, m - by * 256);
    int r = 0;
    for (int u = 0; u < lim; ++u) r += ss[u] > sp || (ss[u] == sp && sk[u] < k);
    if (r) atomicAdd(rank + s, r);
}

// The first `cap` triples in rank order.
extern "C" __global__ void pool_write3(const i64* __restrict__ key, const int* __restrict__ nvalid,
                                       const int* __restrict__ rank, int cap, int* __restrict__ pool)
{
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= *nvalid || rank[s] >= cap) return;
    const i64 k = key[s];
    const int r = rank[s];
    pool[3 * r] = (int)(k >> 32);
    pool[3 * r + 1] = (int)((k >> 16) & 0xffff);
    pool[3 * r + 2] = (int)(k & 0xffff);
}

// =============================================================================================
// stage 2: the 6 orderings of every triple and their descriptors (core/triples.variants)
// h = [L, C along AB, C across AB, z_B - z_A, z_C - z_A], horizontal frame of AB
// =============================================================================================

// One thread per (triple, ordering): slot = 6 * triple + ordering (index into PERM3). The descriptor and the slack
// rule: tri_query_desc of item_math.cuh (shared with the CPU engine).
extern "C" __global__ void tri_descriptors(const double* __restrict__ x, const int* __restrict__ pool,
                                           const int* __restrict__ ntuples, int cap, double slack, double slack3,
                                           double* __restrict__ h, unsigned char* __restrict__ good)
{
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= 6 * cap) return;
    const int T = min(*ntuples, cap), t = s / 6, o = s % 6;
    good[s] = 0;
    if (t >= T) return;
    double p[3][3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = pool[3 * t + PERM3[o][k]];
#pragma unroll
        for (int d = 0; d < 3; ++d) p[k][d] = x[3 * i + d];
    }
    double v[5];
    const bool ok = tri_query_desc(p, slack, slack3, v);
    double* out = h + 5 * (i64)s;
#pragma unroll
    for (int d = 0; d < 5; ++d) out[d] = v[d];
    good[s] = ok;
}

// =============================================================================================
// stage 3: lookup in the grid of torch_ops.HashGrid (cells of twice the radius), its float32 test
// =============================================================================================

// `wpp` warps per good probe (1, 2, 4, 8, 16 or 32), each with 32 / wpp of its 32 cells (offset bits: dimension 0
// is the highest bit, the order of itertools.product). Cell, key and distance as torch evaluates them on float32
// tensors: base = floor(((q - r) - lo) * (1 / c)), d2 = ((s0 + s4) + s2) + (s1 + s3) with s = (h - q)^2,
// d2 <= r2. Output keys (slot << (ebits + 5) | cell << ebits | entry), entry = position in the grid's sorted
// arrays; sorted, they give the order of HashGrid.query (probe, cell, entry).
extern "C" __global__ void tri_lookup(const double* __restrict__ q, const unsigned char* __restrict__ qgood, int nq,
                                      const float* __restrict__ h32, int M, const i64* __restrict__ ukeys,
                                      const i64* __restrict__ cstart, const i64* __restrict__ ccount, int ncells,
                                      int top_step, const float* __restrict__ lo, float r, float cinv, int bits,
                                      float r2, int ebits, int wpp, i64* __restrict__ out,
                                      unsigned int* __restrict__ nout, unsigned int capacity)
{
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarp = (gridDim.x * blockDim.x) >> 5;
    const i64 side = 1LL << bits;
    const int cpw = 32 / wpp;                              // cells per warp
    for (int wq = warp; wq < nq * wpp; wq += nwarp) {
        const int pq = wq / wpp, c0 = (wq % wpp) * cpw;
        if (!qgood[pq]) continue;
        const int cell = c0 + lane % cpw;                  // lanes beyond cpw repeat the search (harmless)
        float qf[5];
        i64 key = 0;
        bool in = true;
#pragma unroll
        for (int d = 0; d < 5; ++d) {
            qf[d] = __double2float_rn(q[5 * (i64)pq + d]);
            const i64 base = (i64)floorf(__fmul_rn(__fsub_rn(__fsub_rn(qf[d], r), lo[d]), cinv));
            const i64 c = base + ((cell >> (4 - d)) & 1);
            in &= c >= 0 && c < side;
            key = (key << bits) | (c < 0 ? 0 : (c >= side ? side - 1 : c));
        }
        // searchsorted (left), clamped to the last cell
        int p = 0;
        for (int step = top_step; step > 0; step >>= 1)
            if (p + step <= ncells && ukeys[p + step - 1] < key) p += step;
        if (p > ncells - 1) p = ncells - 1;
        int st = 0, ct = 0;
        if (in && ukeys[p] == key) { st = (int)cstart[p]; ct = (int)ccount[p]; }
        for (int cc = 0; cc < cpw; ++cc) {
            const int s = __shfl_sync(FULL, st, cc);
            const int n = __shfl_sync(FULL, ct, cc);
            const int c = c0 + cc;
            for (int e0 = 0; e0 < n; e0 += 32) {
                const int e = e0 + lane;
                bool hit = false;
                int k = 0;
                if (e < n) {
                    k = s + e;
                    float sq[5];
#pragma unroll
                    for (int d = 0; d < 5; ++d) {
                        const float df = __fsub_rn(h32[(i64)d * M + k], qf[d]);
                        sq[d] = __fmul_rn(df, df);
                    }
                    const float d2 = __fadd_rn(__fadd_rn(__fadd_rn(sq[0], sq[4]), sq[2]), __fadd_rn(sq[1], sq[3]));
                    hit = d2 <= r2;
                }
                const unsigned msk = __ballot_sync(FULL, hit);
                if (msk) {
                    unsigned int at = 0;
                    if (lane == 0) at = atomicAdd(nout, (unsigned int)__popc(msk));
                    at = __shfl_sync(FULL, at, 0);
                    if (hit) {
                        at += __popc(msk & ((1u << lane) - 1));
                        if (at < capacity) out[at] = ((i64)pq << (ebits + 5)) | ((i64)c << ebits) | (i64)k;
                    }
                }
            }
        }
    }
}

// =============================================================================================
// stage 4: 4-DoF fit (heading about z, 3D translation) of every candidate (core/fits.tuple_fit with
// gravity=True), in torch's operation order; residual gate
// =============================================================================================

// keys: sorted lookup keys (first n); rows: map tuple row of every grid entry. Outputs per candidate: cand =
// slot << 32 | map tuple row, tq = (t, heading), ok = 0 (passes the gate) or -1.
extern "C" __global__ void tri_fit(const i64* __restrict__ keys, int n, int ebits, const int* __restrict__ rows,
                                   const int* __restrict__ pool, const double* __restrict__ xq,
                                   const int* __restrict__ mtup, const double* __restrict__ xm, double fit_radius,
                                   i64* __restrict__ cand, double* __restrict__ tq, int* __restrict__ ok)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const i64 key = keys[i];
    const int slot = (int)(key >> (ebits + 5));
    const int row = rows[key & ((1LL << ebits) - 1)];
    cand[i] = ((i64)slot << 32) | (i64)row;
    const int t = slot / 6, o = slot % 6;
    double S[3][3], T[3][3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int qv = pool[3 * t + PERM3[o][k]], mv = mtup[3 * (i64)row + k];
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
    const double rms = sqrt(((q[0] + q[2]) + q[1]) * third);
    double* out = tq + 4 * (i64)i;
    out[0] = tr[0]; out[1] = tr[1]; out[2] = tr[2];
    out[3] = atan2(s, c);
    ok[i] = rms <= fit_radius ? 0 : -1;
}

// =============================================================================================
// stage 5: votes in (x, y, z, heading) cells (core/votes.bin_votes, vote_dof 'gravity'), two grids
// =============================================================================================

// Bin keys of both grids in one array (grid 1 with bit 62), lexicographic in (x, y, z, heading) as the
// reference's unique keys; sentinel for candidates that failed the gate; the (query triple, map triple)
// pair; number of fits.
extern "C" __global__ void tri_vote_bins(const double* __restrict__ tq, const int* __restrict__ ok,
                                         const i64* __restrict__ cand, int n, i64 n_map_tuples, double inv_cell,
                                         double inv_ang, int nang, i64* __restrict__ bins, i64* __restrict__ pair,
                                         unsigned long long* __restrict__ nfits)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (ok[i] < 0) {
        bins[i] = bins[(i64)n + i] = TRI_SENTINEL;
        pair[i] = 0;
        return;
    }
    atomicAdd(nfits, 1ULL);
    const double* p = tq + 4 * (i64)i;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const double shift = g ? 0.5 : 0.0;
        const i64 kx = (i64)floor(__dadd_rn(__dmul_rn(p[0], inv_cell), shift));
        const i64 ky = (i64)floor(__dadd_rn(__dmul_rn(p[1], inv_cell), shift));
        const i64 kz = (i64)floor(__dadd_rn(__dmul_rn(p[2], inv_cell), shift));
        i64 ka = (i64)floor(__dadd_rn(__dmul_rn(p[3], inv_ang), shift)) % nang;
        if (ka < 0) ka += nang;
        bins[g * (i64)n + i] = ((i64)g << 62) | ((kx + TRI_OX) << 40) | ((ky + TRI_OX) << 18) | ((kz + TRI_OZ) << 6) | ka;
    }
    const i64 c = cand[i];
    pair[i] = ((c >> 32) / 6) * n_map_tuples + (c & 0xffffffffLL);
}

// select_bins after torch.topk (as vote_choose, 4 dimensions): stable merge of the two top lists, bin
// centres ((k - shift) + 0.5) * step, greedy selection (a bin within one step of a kept bin in every
// dimension is skipped; heading periodic). One thread.
extern "C" __global__ void vote_choose4(const i64* __restrict__ v0, const i64* __restrict__ i0, int n0,
                                        const i64* __restrict__ v1, const i64* __restrict__ i1, int n1,
                                        const i64* __restrict__ ub, i64 u0, int groups, double cell, double ang,
                                        i64* __restrict__ table, i64* __restrict__ gvotes, int* __restrict__ ngroups)
{
    if (blockIdx.x || threadIdx.x) return;
    const double two_pi = 2 * 3.141592653589793;
    const double lim_c = cell - 1e-9, lim_a = ang - 1e-9;
    double kc[64][4];
    i64 kb[64], kv[64];
    int nk = 0, a = 0, b = 0;
    while ((a < n0 || b < n1) && nk < groups) {
        const bool from0 = b >= n1 || (a < n0 && v0[a] >= v1[b]);
        const i64 v = from0 ? v0[a] : v1[b];
        const i64 bin = from0 ? i0[a] : i1[b] + u0;
        const double shift = from0 ? 0.0 : 0.5;
        if (from0) ++a; else ++b;
        const i64 key = ub[bin] & ~(1LL << 62);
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
        if (keep) { kc[nk][0] = c0; kc[nk][1] = c1; kc[nk][2] = c2; kc[nk][3] = c3; kb[nk] = bin; kv[nk] = v; ++nk; }
    }
    for (int j = 0; j < nk; ++j) { table[kb[j]] = j; gvotes[j] = kv[j]; }
    *ngroups = nk;
}

// Distinct-pair votes per bin (core/votes.bin_votes): k2 = (bin rank << sh) | pair of every candidate and grid
// (bin_scatter); a bin gets one vote per distinct pair. Replaces the sort of k2 and bin_votes.
extern "C" __global__ void vote_distinct(const i64* __restrict__ k2, int n2, int sh, unsigned long long* __restrict__ keys,
                                         int tbits, unsigned long long* __restrict__ votes)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n2 && hash_insert(keys, nullptr, tbits, (unsigned long long)k2[i])) atomicAdd(votes + (k2[i] >> sh), 1ULL);
}

// Group of every candidate after the votes (-1: none; grid 1 wins, as select_bins); the keys (group, query
// object, map object) of the three pairs of every member are counted in a hash table (the support of the pair,
// the run length of pool_runs). cnt counts the inserts; beyond `capacity` nothing is inserted (the caller
// repeats the query with a larger table).
extern "C" __global__ void tri_members(const i64* __restrict__ inv0, const i64* __restrict__ inv1,
                                       const i64* __restrict__ table, const i64* __restrict__ cand, int n,
                                       const int* __restrict__ pool, const int* __restrict__ mtup,
                                       unsigned long long* __restrict__ hkeys, unsigned int* __restrict__ hcount,
                                       int tbits, unsigned int* __restrict__ cnt, unsigned int capacity)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const i64 g1 = table[inv1[i]];
    const i64 g = g1 >= 0 ? g1 : table[inv0[i]];
    if (g < 0) return;
    const unsigned int at = atomicAdd(cnt, 3u);
    if (at + 3 > capacity) return;
    const i64 c = cand[i];
    const int slot = (int)(c >> 32), row = (int)(c & 0xffffffffLL), t = slot / 6, o = slot % 6;
#pragma unroll
    for (int a = 0; a < 3; ++a) {
        const i64 q = pool[3 * t + PERM3[o][a]], m = mtup[3 * (i64)row + a];
        hash_insert(hkeys, hcount, tbits, (unsigned long long)((g << 56) | (q << 36) | m));
    }
}

// Support of every pooled pair packed as pool_runs packs it (support << 40 | (2^40 - 1 - (q << PK_MBITS | m)): ties
// to the lower map id within a query object, to the lower query id within a map object); maxima per (group,
// query object) in a dense array and per (group, map object) in a hash table (keys g << 40 | m, values atomic maxima;
// q2_hmax of backend.cu; 2026-11-21, docs/scale_limits.md: was a dense (groups x map objects) array, 64 bytes per map
// object per query). The same maxima, so the same pairs.
extern "C" __global__ void hash_best(const unsigned long long* __restrict__ hkeys, const unsigned int* __restrict__ hcount,
                                     int tsize, int nq, int nm, unsigned long long* __restrict__ bestq,
                                     unsigned long long* __restrict__ mk, unsigned long long* __restrict__ mv, int mbits)
{
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= tsize) return;
    const unsigned long long k = hkeys[s];
    if (k == HASH_EMPTY) return;
    const i64 g = (i64)(k >> 56), q = (i64)((k >> 36) & 0xfffff), m = (i64)(k & 0xfffffffffULL);
    const unsigned long long pk = ((unsigned long long)hcount[s] << 40) | ((1ULL << 40) - 1 - (unsigned long long)((q << PK_MBITS) | m));
    atomicMax(bestq + g * nq + q, pk);
    q2_hmax(mk, mv, mbits, (unsigned long long)((g << 40) | m), pk);
}

// =============================================================================================
// stage 6: pooled fits, count and final fits of every group (the steps of group_solve in backend.cu), with
// (a) one block reduction round for all sums of a fit, each sum in the order of block_sum (so the same
// numbers as block_fit), and (b) the pooled pairs and the matches compacted in key order (deterministic;
// group_solve appends them in the order of shared-memory atomics).
// =============================================================================================

// K sums over the block, each as block_sum computes it (xor tree in the warp, then the warp partials in warp
// order), in one round: thread k adds the warp partials of sum k (float64 is slow on this GPU, so the partials
// are not added by every thread as in block_sum). red: 33 * K doubles.
template <int K>
__device__ __forceinline__ void block_sums(double (&v)[K], double* red)
{
#pragma unroll
    for (int k = 0; k < K; ++k)
#pragma unroll
        for (int off = 16; off; off >>= 1) v[k] += __shfl_xor_sync(FULL, v[k], off);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0)
#pragma unroll
        for (int k = 0; k < K; ++k) red[32 * k + w] = v[k];
    __syncthreads();
    if (threadIdx.x < K) {
        double s = 0.0;
        for (int j = 0; j < nw; ++j) s += red[32 * threadIdx.x + j];
        red[32 * K + threadIdx.x] = s;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < K; ++k) v[k] = red[32 * K + k];
}

// option extra.fit = 'gravity' (ablation, docs/proof/ablations_final.md; 0 = the design): the pooled and final fits
// turn about z only (heading and 3-D translation) instead of the 6-DoF rotation. Set by TripleBackend.
__device__ int g_fit_gravity = 0;

// block_fit with the sums of block_sums (same results, 2 reduction rounds instead of 17).
__device__ void block_fit2(int np, const int* __restrict__ qi, const int* __restrict__ mi,
                           const unsigned char* __restrict__ use, const double* __restrict__ xq,
                           const double* __restrict__ xm, double* red, double* shared12,
                           double (&R)[9], double (&t)[3], int& cnt)
{
    double v1[7] = {0, 0, 0, 0, 0, 0, 0};
    for (int i = threadIdx.x; i < np; i += blockDim.x)
        if (use[i]) {
            v1[0] += 1.0;
#pragma unroll
            for (int a = 0; a < 3; ++a) { v1[1 + a] += xq[3 * qi[i] + a]; v1[4 + a] += xm[3 * (i64)mi[i] + a]; }
        }
    block_sums<7>(v1, red);
    const double W = v1[0];
    double cs[3], ct[3];
#pragma unroll
    for (int a = 0; a < 3; ++a) {
        cs[a] = v1[1 + a] / fmax(W, 1e-30);
        ct[a] = v1[4 + a] / fmax(W, 1e-30);
    }
    double mm[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, g2 = 0.0;
    for (int i = threadIdx.x; i < np; i += blockDim.x)
        if (use[i]) {
            double u[3], v[3];
#pragma unroll
            for (int a = 0; a < 3; ++a) {
                u[a] = xq[3 * qi[i] + a] - cs[a]; v[a] = xm[3 * (i64)mi[i] + a] - ct[a];
                g2 += u[a] * u[a] + v[a] * v[a];
            }
#pragma unroll
            for (int a = 0; a < 3; ++a)
#pragma unroll
                for (int b = 0; b < 3; ++b) mm[a][b] += u[a] * v[b];
        }
    double v2[10];
#pragma unroll
    for (int k = 0; k < 9; ++k) v2[k] = mm[k / 3][k % 3];
    v2[9] = g2;
    block_sums<10>(v2, red);
#pragma unroll
    for (int k = 0; k < 9; ++k) mm[k / 3][k % 3] = v2[k];
    g2 = v2[9];
    cnt = (int)(W + 0.5);
    if (threadIdx.x == 0) {
        double Rl[9];
        if (cnt >= 3 && g_fit_gravity) {                // option extra.fit = 'gravity' (ablation): heading only
            const double th = atan2(mm[0][1] - mm[1][0], mm[0][0] + mm[1][1]);
            const double c = cos(th), s = sin(th);
            Rl[0] = c; Rl[1] = -s; Rl[2] = 0; Rl[3] = s; Rl[4] = c; Rl[5] = 0; Rl[6] = 0; Rl[7] = 0; Rl[8] = 1;
        }
        else if (cnt >= 3) horn_rotation(mm, 0.5 * g2, Rl);
        else for (int k = 0; k < 9; ++k) Rl[k] = (k % 4) == 0;
        for (int k = 0; k < 9; ++k) shared12[k] = Rl[k];
        for (int a = 0; a < 3; ++a)
            shared12[9 + a] = ct[a] - (Rl[3 * a] * cs[0] + Rl[3 * a + 1] * cs[1] + Rl[3 * a + 2] * cs[2]);
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 9; ++k) R[k] = shared12[k];
#pragma unroll
    for (int a = 0; a < 3; ++a) t[a] = shared12[9 + a];
    __syncthreads();
}

// block_select (use[i] = |R src_i + t - dst_i| <= radius) that also tells whether any flag changed; a fit on
// an unchanged selection would repeat the previous fit exactly (same pairs in the same order), so it is skipped.
__device__ bool block_select2(int np, const int* __restrict__ qi, const int* __restrict__ mi,
                              const double* __restrict__ xq, const double* __restrict__ xm,
                              const double (&R)[9], const double (&t)[3], double radius, unsigned char* use)
{
    bool changed = false;
    for (int i = threadIdx.x; i < np; i += blockDim.x) {
        double e2 = 0.0;
#pragma unroll
        for (int a = 0; a < 3; ++a) {
            const double e = R[3 * a] * xq[3 * qi[i]] + R[3 * a + 1] * xq[3 * qi[i] + 1] + R[3 * a + 2] * xq[3 * qi[i] + 2]
                           + t[a] - xm[3 * (i64)mi[i] + a];
            e2 += e * e;
        }
        const unsigned char u = sqrt(e2) <= radius;
        changed |= u != use[i];
        use[i] = u;
    }
    return __syncthreads_or(changed) != 0;
}

// Pooled pairs, kept by mutual best support (the rule of vote_ops.pool_pairs): one pass over the hash table for all
// groups (was: every group's block scanned the whole table). pm[g * nq + q] = the map object of the kept pair of query
// object q in group g, -1 if none (filled with -1 by the caller). At most one key passes per (g, q): the packed support
// holds q and m, so it equals bestq[g, q] for one key only, and keys are unique in the table.
extern "C" __global__ void pool_pick(const unsigned long long* __restrict__ hkeys, const unsigned int* __restrict__ hcount,
                                     int tsize, int nq, const unsigned long long* __restrict__ bestq,
                                     const unsigned long long* __restrict__ mk, const unsigned long long* __restrict__ mv,
                                     int mbits, int* __restrict__ pm)
{
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= tsize) return;
    const unsigned long long k = hkeys[s];
    if (k == HASH_EMPTY) return;
    const i64 g = (i64)(k >> 56), q = (i64)((k >> 36) & 0xfffff), m = (i64)(k & 0xfffffffffULL);
    const unsigned long long pk = ((unsigned long long)hcount[s] << 40) | ((1ULL << 40) - 1 - (unsigned long long)((q << PK_MBITS) | m));
    if (pk == bestq[g * nq + q] && pk == q2_hget(mk, mv, mbits, (unsigned long long)((g << 40) | m)))
        pm[g * nq + q] = (int)m;
}

// The kept pairs of one group (row pmg of pool_pick) in query-object order (= the order of the sorted keys (group,
// query object, map object): one kept pair per query object). Returns the number of pairs (all threads).
__device__ int pooled_pairs(const int* __restrict__ pmg, int nq, int* qi, int* mi, int* wcount)
{
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    int base = 0;
    for (int r0 = 0; r0 < nq; r0 += blockDim.x) {
        const int q = r0 + threadIdx.x;
        const int m = q < nq ? pmg[q] : -1;
        const bool keep = m >= 0;
        const unsigned b = __ballot_sync(FULL, keep);
        if (lane == 0) wcount[w] = __popc(b);
        __syncthreads();
        int off = base, tot = 0;
        for (int j = 0; j < nw; ++j) { off += j < w ? wcount[j] : 0; tot += wcount[j]; }
        if (keep) { const int at = off + __popc(b & ((1u << lane) - 1)); qi[at] = q; mi[at] = m; }
        base += tot;
        __syncthreads();
    }
    return base;
}

// Pooled fit of every group (the first part of group_solve). out: per group [npair, R(9), t(3)].
extern "C" __global__ void group_pool(const int* __restrict__ pm, const int* __restrict__ ngroups, const double* __restrict__ xq, int nq,
                                      const double* __restrict__ xm, int nm, const double* __restrict__ radii,
                                      int nradii, double* __restrict__ out, char* __restrict__ gscr, i64 gstride)
{
    extern __shared__ char smem[];
    __shared__ double red[330];
    __shared__ double sh12[12];
    __shared__ int wcount[32];
    const int g = blockIdx.x;
    if (g >= *ngroups) return;
    int* qi = (int*)(gscr ? gscr + (i64)g * gstride : smem);   // a query too large for shared memory: global scratch
    int* mi = qi + nq;
    unsigned char* use = (unsigned char*)(mi + nq);
    const int np = pooled_pairs(pm + (i64)g * nq, nq, qi, mi, wcount);
    double R[9], t[3];
    int cnt;
    for (int i = threadIdx.x; i < np; i += blockDim.x) use[i] = 1;
    __syncthreads();
    block_fit2(np, qi, mi, use, xq, xm, red, sh12, R, t, cnt);
    for (int k = 0; k < nradii; ++k)
        if (block_select2(np, qi, mi, xq, xm, R, t, radii[k], use))
            block_fit2(np, qi, mi, use, xq, xm, red, sh12, R, t, cnt);
    if (threadIdx.x == 0) {
        double* o = out + 13 * (i64)g;
        o[0] = cnt;
        for (int k = 0; k < 9; ++k) o[1 + k] = R[k];
        for (int k = 0; k < 3; ++k) o[10 + k] = t[k];
    }
}

// Unique matches in O(n) (was: every query object compared with all others, O(n^2) per block): the smallest packed
// key pk2 (distance code << 20 | query index; unique per query object) per map object in a hash table of the block
// (global scratch: keys -1 = empty, values all ones; 2^tb slots, at least twice the query objects). A query object wins
// when its key is the smallest of its map object: the same winners as the pairwise test.
__device__ __forceinline__ unsigned int uq_slot(int m, int tb)
{
    return (unsigned int)(((unsigned long long)(unsigned int)m * 0x9E3779B97F4A7C15ULL) >> (64 - tb));
}

__device__ void uq_insert(int* __restrict__ tk, unsigned long long* __restrict__ tv, int tb, int m, unsigned long long v)
{
    const unsigned int mask = (1u << tb) - 1;
    unsigned int s = uq_slot(m, tb);
    while (true) {
        const int prev = atomicCAS(tk + s, -1, m);
        if (prev == -1 || prev == m) { atomicMin(tv + s, v); return; }
        s = (s + 1) & mask;
    }
}

__device__ unsigned long long uq_get(const int* __restrict__ tk, const unsigned long long* __restrict__ tv, int tb, int m)
{
    const unsigned int mask = (1u << tb) - 1;
    unsigned int s = uq_slot(m, tb);
    while (true) {
        const int k = tk[s];
        if (k == m) return tv[s];
        if (k == -1) return 0xffffffffffffffffULL;
        s = (s + 1) & mask;
    }
}

// win flags of the block: mq (map object or -1) and pk2 of every query object in shared memory, table of this block
__device__ void uq_fill(int nq, const int* mq, const long long* pk2, int* __restrict__ tk, unsigned long long* __restrict__ tv,
                        int tb)
{
    for (int i = threadIdx.x; i < nq; i += blockDim.x)
        if (mq[i] >= 0) uq_insert(tk, tv, tb, mq[i], (unsigned long long)pk2[i]);
    __syncthreads();
}

// group_solve of backend.cu (same outputs and rules) with block_fit2 and the compactions in key / query order.
extern "C" __global__ void group_solve3(const int* __restrict__ pm, const int* __restrict__ ngroups, const double* __restrict__ xq, int nq,
                                        const double* __restrict__ xm, int nm,
                                        const float* __restrict__ ox, const i64* __restrict__ oid,
                                        const i64* __restrict__ ostart, const i64* __restrict__ ocount,
                                        const i64* __restrict__ okeys, int nkeys,
                                        int onx, int ony, float olox, float oloy, float oc_inv, float orad,
                                        float orad2, float oinv_r2, double ocx, double ocy, double ocz,
                                        int olocal, double llox, double lloy, double lc, double lr, const double* __restrict__ lxm,
                                        const double* __restrict__ radii, int nradii, double final_radius,
                                        double* __restrict__ out, int* __restrict__ matches,
                                        int* __restrict__ utk, unsigned long long* __restrict__ utv, int utb,
                                        char* __restrict__ gscr, i64 gstride)
{
    extern __shared__ char smem[];
    __shared__ double red[330];
    __shared__ double sh12[12];
    __shared__ int wcount[32];
    const int g = blockIdx.x;
    if (g >= *ngroups) return;
    int* qi = (int*)(gscr ? gscr + (i64)g * gstride : smem);   // a query too large for shared memory: global scratch
    int* mi = qi + nq;
    int* mq = mi + nq;
    long long* pk2 = (long long*)(mq + nq + ((3 * nq) & 1));
    unsigned char* use = (unsigned char*)(pk2 + nq);
    const int np = pooled_pairs(pm + (i64)g * nq, nq, qi, mi, wcount);
    double R[9], t[3];
    int cnt;
    for (int i = threadIdx.x; i < np; i += blockDim.x) use[i] = 1;
    __syncthreads();
    block_fit2(np, qi, mi, use, xq, xm, red, sh12, R, t, cnt);
    for (int k = 0; k < nradii; ++k)
        if (block_select2(np, qi, mi, xq, xm, R, t, radii[k], use))
            block_fit2(np, qi, mi, use, xq, xm, red, sh12, R, t, cnt);
    const int npair = cnt;
    double* o = out + 27 * (i64)g;
    if (threadIdx.x == 0) {
        o[0] = npair;
        for (int k = 0; k < 9; ++k) o[3 + k] = R[k];
        for (int k = 0; k < 3; ++k) o[12 + k] = t[k];
    }
    // ---- matches at the pooled pose (float32 as vote_ops.match_objects; code of group_solve)
    const double tx = t[0] - ocx, ty = t[1] - ocy, tz = t[2] - ocz;
    for (int i = threadIdx.x; i < nq; i += blockDim.x) {
        const double ax = xq[3 * i], ay = xq[3 * i + 1], az = xq[3 * i + 2];
        long long best = 0x7fffffffffffffffLL;
        float bd = 0.f;
        if (olocal)                                // option count_local (docs/scale_limits.md)
            best = count_near_local(R, t[0], t[1], t[2], ax, ay, az, lxm, oid, ostart, ocount, okeys, nkeys,
                                    onx, ony, llox, lloy, lc, lr, orad2, oinv_r2, bd);
        else {
            const float px = (float)((R[0] * ax + R[1] * ay + R[2] * az) + tx);
            const float py = (float)((R[3] * ax + R[4] * ay + R[5] * az) + ty);
            const float pz = (float)((R[6] * ax + R[7] * ay + R[8] * az) + tz);
            const long long bx = (long long)floorf(__fmul_rn(__fsub_rn(__fsub_rn(px, orad), olox), oc_inv));
            const long long by = (long long)floorf(__fmul_rn(__fsub_rn(__fsub_rn(py, orad), oloy), oc_inv));
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const long long cx = bx + (c >> 1), cy = by + (c & 1);
                if (cx < 0 || cx >= onx || cy < 0 || cy >= ony) continue;
                const i64 cid = cx * ony + cy;
                i64 s0, n0;
                ocell(okeys, nkeys, ostart, ocount, cid, s0, n0);
                for (i64 e = s0; e < s0 + n0; ++e) {
                    const float dx = __fsub_rn(ox[3 * e], px), dy = __fsub_rn(ox[3 * e + 1], py), dz = __fsub_rn(ox[3 * e + 2], pz);
                    const float d2 = __fadd_rn(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dz, dz)), __fmul_rn(dy, dy));
                    if (d2 <= orad2) {
                        const long long pk = ((long long)__fmul_rn(__fmul_rn(d2, oinv_r2), 1048575.f) << CK_EBITS) | e;
                        if (pk < best) { best = pk; bd = d2; }
                    }
                }
            }
        }
        if (best != 0x7fffffffffffffffLL) {
            long long qz = (long long)__fmul_rn(__fmul_rn(bd, oinv_r2), 1048575.f);
            if (qz > 1048575) qz = 1048575;
            mq[i] = (int)oid[best & CK_EMASK];
            pk2[i] = (qz << 20) | i;
        } else mq[i] = -1;
    }
    __syncthreads();
    // closest query object per map object, kept in query order (every thread counts them: nmatch)
    int* tk = utk + ((i64)g << utb);
    unsigned long long* tv = utv + ((i64)g << utb);
    uq_fill(nq, mq, pk2, tk, tv, utb);
    int nmatch = 0;
    {
        const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
        int base = 0;
        for (int r0 = 0; r0 < nq; r0 += blockDim.x) {
            const int i = r0 + threadIdx.x;
            bool win = false;
            int m = -1;
            if (i < nq) {
                m = mq[i];
                if (m >= 0) win = uq_get(tk, tv, utb, m) == (unsigned long long)pk2[i];
            }
            const unsigned b = __ballot_sync(FULL, win);
            if (lane == 0) wcount[w] = __popc(b);
            __syncthreads();
            int off = base, tot = 0;
            for (int j = 0; j < nw; ++j) { off += j < w ? wcount[j] : 0; tot += wcount[j]; }
            if (win) { const int at = off + __popc(b & ((1u << lane) - 1)); qi[at] = i; mi[at] = m; }
            base += tot;
            __syncthreads();
        }
        nmatch = base;
    }
    for (int i = threadIdx.x; i < nmatch; i += blockDim.x) {
        matches[2 * ((i64)g * nq + i)] = qi[i];
        matches[2 * ((i64)g * nq + i) + 1] = mi[i];
        use[i] = 1;
    }
    __syncthreads();
    // ---- output pose: fit on the matches, one pass within final_radius (used with >= 6 pairs)
    double Rf[9], tf[3];
    int nf;
    block_fit2(nmatch, qi, mi, use, xq, xm, red, sh12, Rf, tf, nf);
    if (final_radius > 0) {
        double R2[9], t2[3];
        int n2;
        if (block_select2(nmatch, qi, mi, xq, xm, Rf, tf, final_radius, use))
            block_fit2(nmatch, qi, mi, use, xq, xm, red, sh12, R2, t2, n2);
        else {                                          // all matches within final_radius: the same fit
#pragma unroll
            for (int k = 0; k < 9; ++k) R2[k] = Rf[k];
#pragma unroll
            for (int k = 0; k < 3; ++k) t2[k] = tf[k];
            n2 = nf;
        }
        if (n2 >= 6) {
#pragma unroll
            for (int k = 0; k < 9; ++k) Rf[k] = R2[k];
#pragma unroll
            for (int k = 0; k < 3; ++k) tf[k] = t2[k];
        }
    }
    if (threadIdx.x == 0) {
        o[1] = npair >= 3 ? nmatch : 0;
        o[2] = nmatch;
        for (int k = 0; k < 9; ++k) o[15 + k] = Rf[k];
        for (int k = 0; k < 3; ++k) o[24 + k] = tf[k];
    }
}

// =============================================================================================
// stage 7: membership by residual (core/votes.regroup): a candidate that passed the gate joins the first
// group (best first) with a pose (>= 3 pooled pairs) that maps all 3 of its query objects within `radius`
// of its 3 map objects. The members' pooled pairs are counted in a hash table (as tri_members), the distinct
// (group, pair) keys in a hash set give the group votes (cnt counts the members; beyond `capacity` members
// nothing is inserted).
// =============================================================================================
extern "C" __global__ void tri_regroup(const i64* __restrict__ cand, const int* __restrict__ ok, int n,
                                       const int* __restrict__ pool, const double* __restrict__ xq,
                                       const int* __restrict__ mtup, const double* __restrict__ xm,
                                       const double* __restrict__ gpose, const int* __restrict__ ngroups,
                                       double radius, i64 n_map_tuples, unsigned long long* __restrict__ hkeys,
                                       unsigned int* __restrict__ hcount, int tbits, unsigned long long* __restrict__ dkeys,
                                       int dbits, unsigned long long* __restrict__ gvotes, unsigned int* __restrict__ cnt,
                                       unsigned int capacity)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || ok[i] < 0) return;
    const i64 c = cand[i];
    const int slot = (int)(c >> 32), row = (int)(c & 0xffffffffLL), t = slot / 6, o = slot % 6;
    int qv[3], mv[3];
    double P[3][3], Q[3][3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        qv[k] = pool[3 * t + PERM3[o][k]];
        mv[k] = mtup[3 * (i64)row + k];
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
            for (int k = 0; k < 3 && all; ++k) {          // the first point out of reach decides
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
    // votes of the group: distinct (query triple, map triple) pairs of its members (core/votes.distinct_count)
    if (hash_insert(dkeys, nullptr, dbits, (unsigned long long)((g << RK_GSHIFT) | ((i64)t * n_map_tuples + row))))
        atomicAdd(gvotes + g, 1ULL);
}

// =============================================================================================
// local term of the decision without a line (core/decision.py, log10_local; engine.extra nfa_local): the count of
// group_solve3 (unique matches within the count radius, float32 as vote_ops.match_objects) of the query at the
// pose (R, t + shift_s) for every horizontal shift in map x, y. One block per shift; out[s] = number of matches.
// =============================================================================================
extern "C" __global__ void shift_counts(const double* __restrict__ Rt, const double* __restrict__ shifts, int nshift,
                                        const double* __restrict__ xq, int nq,
                                        const float* __restrict__ ox, const i64* __restrict__ oid,
                                        const i64* __restrict__ ostart, const i64* __restrict__ ocount,
                                        const i64* __restrict__ okeys, int nkeys,
                                        int onx, int ony, float olox, float oloy, float oc_inv, float orad,
                                        float orad2, float oinv_r2, double ocx, double ocy, double ocz,
                                        int olocal, double llox, double lloy, double lc, double lr, const double* __restrict__ lxm,
                                        int* __restrict__ out,
                                        int* __restrict__ utk, unsigned long long* __restrict__ utv, int utb,
                                        char* __restrict__ gscr, i64 gstride)
{
    extern __shared__ char smem[];
    __shared__ int wcount[32];
    const int sidx = blockIdx.x;
    if (sidx >= nshift) return;
    int* mq = (int*)(gscr ? gscr + (i64)sidx * gstride : smem);   // a query too large for shared memory: global scratch
    long long* pk2 = (long long*)(mq + nq + (nq & 1));
    double R[9];
#pragma unroll
    for (int k = 0; k < 9; ++k) R[k] = Rt[k];
    const double t0 = Rt[9] + shifts[2 * sidx], t1 = Rt[10] + shifts[2 * sidx + 1], t2 = Rt[11];
    const double tx = t0 - ocx, ty = t1 - ocy, tz = t2 - ocz;
    for (int i = threadIdx.x; i < nq; i += blockDim.x) {
        const double ax = xq[3 * i], ay = xq[3 * i + 1], az = xq[3 * i + 2];
        long long best = 0x7fffffffffffffffLL;
        float bd = 0.f;
        if (olocal)                                // option count_local (docs/scale_limits.md)
            best = count_near_local(R, t0, t1, t2, ax, ay, az, lxm, oid, ostart, ocount, okeys, nkeys,
                                    onx, ony, llox, lloy, lc, lr, orad2, oinv_r2, bd);
        else {
            const float px = (float)((R[0] * ax + R[1] * ay + R[2] * az) + tx);
            const float py = (float)((R[3] * ax + R[4] * ay + R[5] * az) + ty);
            const float pz = (float)((R[6] * ax + R[7] * ay + R[8] * az) + tz);
            const long long bx = (long long)floorf(__fmul_rn(__fsub_rn(__fsub_rn(px, orad), olox), oc_inv));
            const long long by = (long long)floorf(__fmul_rn(__fsub_rn(__fsub_rn(py, orad), oloy), oc_inv));
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const long long cx = bx + (c >> 1), cy = by + (c & 1);
                if (cx < 0 || cx >= onx || cy < 0 || cy >= ony) continue;
                const i64 cid = cx * ony + cy;
                i64 s0, n0;
                ocell(okeys, nkeys, ostart, ocount, cid, s0, n0);
                for (i64 e = s0; e < s0 + n0; ++e) {
                    const float dx = __fsub_rn(ox[3 * e], px), dy = __fsub_rn(ox[3 * e + 1], py), dz = __fsub_rn(ox[3 * e + 2], pz);
                    const float d2 = __fadd_rn(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dz, dz)), __fmul_rn(dy, dy));
                    if (d2 <= orad2) {
                        const long long pk = ((long long)__fmul_rn(__fmul_rn(d2, oinv_r2), 1048575.f) << CK_EBITS) | e;
                        if (pk < best) { best = pk; bd = d2; }
                    }
                }
            }
        }
        if (best != 0x7fffffffffffffffLL) {
            long long qz = (long long)__fmul_rn(__fmul_rn(bd, oinv_r2), 1048575.f);
            if (qz > 1048575) qz = 1048575;
            mq[i] = (int)oid[best & CK_EMASK];
            pk2[i] = (qz << 20) | i;
        } else mq[i] = -1;
    }
    __syncthreads();
    int* tk = utk + ((i64)sidx << utb);
    unsigned long long* tv = utv + ((i64)sidx << utb);
    uq_fill(nq, mq, pk2, tk, tv, utb);
    int base = 0;
    {
        const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
        for (int r0 = 0; r0 < nq; r0 += blockDim.x) {
            const int i = r0 + threadIdx.x;
            bool win = false;
            if (i < nq) {
                const int m = mq[i];
                if (m >= 0) win = uq_get(tk, tv, utb, m) == (unsigned long long)pk2[i];
            }
            const unsigned b = __ballot_sync(FULL, win);
            if (lane == 0) wcount[w] = __popc(b);
            __syncthreads();
            for (int j = 0; j < nw; ++j) base += wcount[j];
            __syncthreads();
        }
    }
    if (threadIdx.x == 0) out[sidx] = base;
}
