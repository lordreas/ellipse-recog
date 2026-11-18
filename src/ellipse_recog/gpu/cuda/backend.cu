// Custom CUDA kernels of the batch back-end of the tuple hash (loaded by ../kernels.py with NVRTC).
//
// The source is compiled twice. Tuple selection and descriptors are compiled with --fmad=false, so
// every expression is rounded as numpy rounds it (same operation order, no fused multiply-add) and
// ties in the tuple order and the slack tests come out as in the processor code. Lookup, fits,
// counts and votes are compiled with contraction; they decide against a radius, and the decision
// is exact because every value close to the radius is recomputed in float64.
//
// kernels.py prepends the tables PERM (the 24 orderings of four points, itertools order) and
// COMBO (the 10 3-subsets of five neighbours).

typedef long long i64;
#define FULL 0xffffffffu

__device__ __forceinline__ double d_inf() { return __longlong_as_double(0x7ff0000000000000LL); }
__device__ __forceinline__ float f_inf() { return __int_as_float(0x7f800000); }

__device__ __forceinline__ double dist3(const double* __restrict__ x, int a, int b)
{
    // numpy: np.linalg.norm(x[a] - x[b]) = sqrt((dx*dx + dy*dy) + dz*dz)
    const double dx = x[3 * a] - x[3 * b], dy = x[3 * a + 1] - x[3 * b + 1], dz = x[3 * a + 2] - x[3 * b + 2];
    return sqrt(dx * dx + dy * dy + dz * dz);
}

// =============================================================================================
// stage 1: query tuple selection (rule of tuple_pool(query=False) + _map_rule_pool)
// =============================================================================================

// The nn (<= 5) nearest other objects of every object, ascending (distance, index). One warp per
// object: every lane keeps the five nearest of its share, then five warp-wide minimum rounds.
extern "C" __global__ void knn5(const double* __restrict__ x, int n, int nn, int* __restrict__ near)
{
    const int lane = threadIdx.x & 31;
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (i >= n) return;
    const double xi = x[3 * i], yi = x[3 * i + 1], zi = x[3 * i + 2];
    double bd[5];
    int bi[5];
#pragma unroll
    for (int k = 0; k < 5; ++k) { bd[k] = d_inf(); bi[k] = 0x7fffffff; }
    for (int j = lane; j < n; j += 32) {
        if (j == i) continue;
        const double dx = x[3 * j] - xi, dy = x[3 * j + 1] - yi, dz = x[3 * j + 2] - zi;
        const double d = dx * dx + dy * dy + dz * dz;
        if (d < bd[4] || (d == bd[4] && j < bi[4])) {
            bd[4] = d; bi[4] = j;
#pragma unroll
            for (int k = 4; k > 0; --k)
                if (bd[k] < bd[k - 1] || (bd[k] == bd[k - 1] && bi[k] < bi[k - 1])) {
                    const double td = bd[k]; bd[k] = bd[k - 1]; bd[k - 1] = td;
                    const int ti = bi[k]; bi[k] = bi[k - 1]; bi[k - 1] = ti;
                }
        }
    }
    for (int k = 0; k < 5; ++k) {
        double d = bd[0];
        int j = bi[0];
#pragma unroll
        for (int off = 16; off; off >>= 1) {
            const double d2 = __shfl_xor_sync(FULL, d, off);
            const int j2 = __shfl_xor_sync(FULL, j, off);
            if (d2 < d || (d2 == d && j2 < j)) { d = d2; j = j2; }
        }
        if (lane == 0) near[5 * i + k] = k < nn && j != 0x7fffffff ? j : -1;
        if (bi[0] == j && j != 0x7fffffff) {          // the lane that owns the winner drops it
#pragma unroll
            for (int q = 0; q < 4; ++q) { bd[q] = bd[q + 1]; bi[q] = bi[q + 1]; }
            bd[4] = d_inf(); bi[4] = 0x7fffffff;
        }
    }
}

// Neighbourhood test of object o around anchor a: tuple_pool compares the distance with the radius,
// wide_pool the squared distance (x[o] - x[a], numpy's order) with the squared radius.
__device__ __forceinline__ bool near_ok(const double* __restrict__ x, int o, int a, double rnb, int squared)
{
    if (!squared) return dist3(x, o, a) <= rnb;
    const double dx = x[3 * o] - x[3 * a], dy = x[3 * o + 1] - x[3 * a + 1], dz = x[3 * o + 2] - x[3 * a + 2];
    return dx * dx + dy * dy + dz * dz <= rnb;
}

// Anchor g emits tuple m if the other three objects are among its first `take` neighbours and
// within the neighbourhood radius (the span test does not depend on the anchor).
__device__ bool emits(const double* __restrict__ x, const int* __restrict__ near, int take, double rnb, int squared,
                      int g, const int (&m)[4])
{
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int o = m[k];
        if (o == g) continue;
        bool found = false;
        for (int j = 0; j < take; ++j) found |= near[5 * g + j] == o;
        if (!found || !near_ok(x, o, g, rnb, squared)) return false;
    }
    return true;
}

// One thread per (anchor, 3-subset of its neighbours) (tuple_pool(query=False), or wide_pool with
// take <= 5 when `squared`). A tuple emitted by several anchors is kept
// only at its smallest emitting anchor, which replaces np.unique. Appends the sorted tuple as a
// 64-bit key (16 bits per index) and its span; the order of the list does not matter.
extern "C" __global__ void pool_tuples(const double* __restrict__ x, int n, int take, const int* __restrict__ near,
                                       double rnb, int squared, double min_span, double max_span,
                                       i64* __restrict__ key, double* __restrict__ span, int* __restrict__ nvalid)
{
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= 10 * n) return;
    const int i = s / 10, c = s % 10;
    if (COMBO[c][2] >= take) return;
    int m[4] = {i, near[5 * i + COMBO[c][0]], near[5 * i + COMBO[c][1]], near[5 * i + COMBO[c][2]]};
    double sp = dist3(x, m[0], m[1]);
    sp = fmax(sp, dist3(x, m[0], m[2]));
    sp = fmax(sp, dist3(x, m[0], m[3]));
    sp = fmax(sp, dist3(x, m[1], m[2]));
    sp = fmax(sp, dist3(x, m[1], m[3]));
    sp = fmax(sp, dist3(x, m[2], m[3]));
    if (!(sp >= min_span && sp <= max_span)) return;
#pragma unroll
    for (int k = 1; k < 4; ++k)
        if (!near_ok(x, m[k], i, rnb, squared)) return;
#pragma unroll
    for (int k = 1; k < 4; ++k)
        if (m[k] < i && emits(x, near, take, rnb, squared, m[k], m)) return;
    // sort the four indices
#pragma unroll
    for (int a = 0; a < 3; ++a)
#pragma unroll
        for (int b = 0; b < 3 - a; ++b)
            if (m[b] > m[b + 1]) { const int t = m[b]; m[b] = m[b + 1]; m[b + 1] = t; }
    const int at = atomicAdd(nvalid, 1);
    key[at] = ((i64)m[0] << 48) | ((i64)m[1] << 32) | ((i64)m[2] << 16) | (i64)m[3];
    span[at] = sp;
}

// Rank of every kept tuple in the order (span descending, sorted tuple ascending), which is
// np.unique followed by the stable argsort of -span; the first `cap` are written in that order.
// Spans are positive, so their bit patterns order as 64-bit integers (float64 compares are slow here).
extern "C" __global__ void pool_rank(const i64* __restrict__ key, const double* __restrict__ span,
                                     const int* __restrict__ nvalid, int cap, int* __restrict__ pool)
{
    extern __shared__ i64 tile[];
    i64* sk = tile;
    i64* ss = tile + blockDim.x;
    const int m = *nvalid;
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIdx.x * blockDim.x >= m) return;            // whole block beyond the list
    const i64 k = s < m ? key[s] : -1;
    const i64 sp = s < m ? __double_as_longlong(span[s]) : 0;
    int rank = 0;
    for (int base = 0; base < m; base += blockDim.x) {
        const int j = base + threadIdx.x;
        sk[threadIdx.x] = j < m ? key[j] : -1;
        ss[threadIdx.x] = j < m ? __double_as_longlong(span[j]) : 0;
        __syncthreads();
        const int lim = min((int)blockDim.x, m - base);
        if (s < m)
            for (int u = 0; u < lim; ++u) rank += ss[u] > sp || (ss[u] == sp && sk[u] < k);
        __syncthreads();
    }
    if (s < m && rank < cap) {
        pool[4 * rank] = (int)(k >> 48);
        pool[4 * rank + 1] = (int)((k >> 32) & 0xffff);
        pool[4 * rank + 2] = (int)((k >> 16) & 0xffff);
        pool[4 * rank + 3] = (int)(k & 0xffff);
    }
}

// =============================================================================================
// stage 2: the 24 orderings of every tuple and their descriptors (Descriptor.variants, frame 3D 4)
// =============================================================================================

__device__ __forceinline__ double dot3(const double (&a)[3], const double (&b)[3])
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// One thread per (tuple, ordering): slot = 24 * tuple + ordering. good[slot] = 1 if the ordering
// passes the rule of Descriptor.variants and encode_ordered marks it valid.
extern "C" __global__ void descriptors(const double* __restrict__ x, const int* __restrict__ pool,
                                       const int* __restrict__ ntuples, int cap, double noise,
                                       double* __restrict__ h, unsigned char* __restrict__ good)
{
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= 24 * cap) return;
    const int T = min(*ntuples, cap), t = s / 24, o = s % 24;
    good[s] = 0;
    if (t >= T) return;
    double p[4][3];
    bool finite = true;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = pool[4 * t + PERM[o][k]];
#pragma unroll
        for (int d = 0; d < 3; ++d) { p[k][d] = x[3 * i + d]; finite &= isfinite(p[k][d]); }
    }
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
    double* out = h + 6 * (i64)s;
    out[0] = length;
    out[1] = along[0];
    out[2] = dot3(rel[0], v);
    out[3] = along[1];
    out[4] = dot3(rel[1], v);
    out[5] = dot3(rel[1], w);
    good[s] = ok && valid;
}

// =============================================================================================
// stage 3: descriptor lookup in a hash grid (cells of twice the radius, 64 cells per probe)
// =============================================================================================

// One warp per probe. Lanes look up two cells each (lower bound in the sorted cell keys), then the
// warp walks the 64 cells with the lanes over the entries. Distances in float32 with a margin;
// entries inside the margin band are decided in float64, so the result equals the float64 test.
// Output: (probe << 32 | map tuple row), in no particular order (the caller sorts); with `with_cell`
// (probe << (rowbits + 6) | cell offset (0..63) << rowbits | row).
extern "C" __global__ void grid_lookup(const double* __restrict__ q, const unsigned char* __restrict__ qgood, int nq,
                                       const float* __restrict__ h32, const double* __restrict__ h64,
                                       const int* __restrict__ rows, const i64* __restrict__ ukeys,
                                       const int* __restrict__ cstart, const int* __restrict__ ccount, int ncells,
                                       int top_step, int M, const double* __restrict__ lo, double cell, double r,
                                       int bits, double r2, float r2lo, float r2hi, int with_cell, int rowbits,
                                       i64* __restrict__ out, unsigned int* __restrict__ nout, unsigned int capacity)
{
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarp = (gridDim.x * blockDim.x) >> 5;
    const i64 side = 1LL << bits;
    for (int pq = warp; pq < nq; pq += nwarp) {
        if (qgood != nullptr && !qgood[pq]) continue;
        double qd[6];
        float qf[6];
        i64 base[6];
#pragma unroll
        for (int d = 0; d < 6; ++d) {
            qd[d] = q[6 * (i64)pq + d];
            qf[d] = (float)qd[d];
            base[d] = (i64)floor((qd[d] - r - lo[d]) / cell);
        }
        i64 key0 = 0, key1 = 0;
        bool in0 = true, in1 = true;
#pragma unroll
        for (int d = 0; d < 6; ++d) {
            const i64 i0 = base[d] + ((lane >> (5 - d)) & 1);
            const i64 i1 = base[d] + (((lane + 32) >> (5 - d)) & 1);
            in0 &= i0 >= 0 && i0 < side;
            in1 &= i1 >= 0 && i1 < side;
            key0 = (key0 << bits) | (i0 & (side - 1));
            key1 = (key1 << bits) | (i1 & (side - 1));
        }
        // lower bound of both keys, interleaved
        int p0 = 0, p1 = 0;
        for (int step = top_step; step > 0; step >>= 1) {
            if (p0 + step <= ncells && ukeys[p0 + step - 1] < key0) p0 += step;
            if (p1 + step <= ncells && ukeys[p1 + step - 1] < key1) p1 += step;
        }
        int st0 = 0, ct0 = 0, st1 = 0, ct1 = 0;
        if (in0 && p0 < ncells && ukeys[p0] == key0) { st0 = cstart[p0]; ct0 = ccount[p0]; }
        if (in1 && p1 < ncells && ukeys[p1] == key1) { st1 = cstart[p1]; ct1 = ccount[p1]; }
        for (int c = 0; c < 64; ++c) {
            const int s = __shfl_sync(FULL, c < 32 ? st0 : st1, c & 31);
            const int n = __shfl_sync(FULL, c < 32 ? ct0 : ct1, c & 31);
            for (int e0 = 0; e0 < n; e0 += 32) {
                const int e = e0 + lane;
                bool hit = false;
                int row = 0;
                if (e < n) {
                    const int k = s + e;
                    float d2 = 0.f;
#pragma unroll
                    for (int d = 0; d < 6; ++d) {
                        const float df = h32[(i64)d * M + k] - qf[d];
                        d2 += df * df;
                    }
                    if (d2 <= r2hi) {
                        if (d2 <= r2lo) hit = true;
                        else {
                            double dd = 0.0;
#pragma unroll
                            for (int d = 0; d < 6; ++d) {
                                const double df = h64[6 * (i64)k + d] - qd[d];
                                dd += df * df;
                            }
                            hit = dd <= r2;
                        }
                    }
                    if (hit) row = rows[k];
                }
                const unsigned msk = __ballot_sync(FULL, hit);
                if (msk) {
                    unsigned int at = 0;
                    if (lane == 0) at = atomicAdd(nout, (unsigned int)__popc(msk));
                    at = __shfl_sync(FULL, at, 0);
                    if (hit) {
                        at += __popc(msk & ((1u << lane) - 1));
                        // with_cell: (probe, cell offset, row) is the order of torch_ops.HashGrid.query
                        if (at < capacity)
                            out[at] = with_cell ? ((i64)pq << (rowbits + 6)) | ((i64)c << rowbits) | (i64)row
                                                : ((i64)pq << 32) | (i64)row;
                    }
                }
            }
        }
    }
}

// =============================================================================================
// stage 4: rigid fit from four point pairs (Horn's quaternion matrix, largest eigenvalue by
// Newton's method on its characteristic polynomial (QCP), eigenvector from the adjugate;
// cyclic Jacobi when the largest eigenvalue is not separated)
// =============================================================================================

template <int I, int J> __device__ __forceinline__ double cof(const double (&A)[4][4])
{
    constexpr int r0 = I == 0 ? 1 : 0, r1 = I <= 1 ? 2 : 1, r2 = I <= 2 ? 3 : 2;
    constexpr int c0 = J == 0 ? 1 : 0, c1 = J <= 1 ? 2 : 1, c2 = J <= 2 ? 3 : 2;
    const double m = A[r0][c0] * (A[r1][c1] * A[r2][c2] - A[r1][c2] * A[r2][c1])
                   - A[r0][c1] * (A[r1][c0] * A[r2][c2] - A[r1][c2] * A[r2][c0])
                   + A[r0][c2] * (A[r1][c0] * A[r2][c1] - A[r1][c1] * A[r2][c0]);
    return ((I + J) & 1) ? -m : m;
}

template <int J> __device__ __forceinline__ void adj_col(const double (&A)[4][4], double (&v)[4])
{
    v[0] = cof<0, J>(A); v[1] = cof<1, J>(A); v[2] = cof<2, J>(A); v[3] = cof<3, J>(A);
}

template <int P, int Q> __device__ __forceinline__ void jrot(double (&A)[4][4], double (&V)[4][4])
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

__device__ void jacobi_top(const double (&N)[4][4], double (&v)[4])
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
__device__ void inverse_step(const double (&A)[4][4], double (&v)[4], double tiny)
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
__device__ void horn_rotation(const double (&m)[3][3], double l0, double (&R)[9])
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
__device__ void fit4(const double (&S)[4][3], const double (&T)[4][3], double (&R)[9], double (&t)[3], double& rms)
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

// Pair key (slot << 32 | map tuple row) -> ordered query tuple, map tuple and their points.
__device__ __forceinline__ void load_pair(i64 key, const int* __restrict__ pool, const double* __restrict__ xq,
                                          const int* __restrict__ mtup, const double* __restrict__ xm,
                                          int (&qv)[4], int (&mv)[4], double (&S)[4][3], double (&T)[4][3])
{
    const int slot = (int)(key >> 32), row = (int)(key & 0xffffffffLL);
    const int t = slot / 24, o = slot % 24;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        qv[k] = pool[4 * t + PERM[o][k]];
        mv[k] = mtup[4 * (i64)row + k];
#pragma unroll
        for (int d = 0; d < 3; ++d) { S[k][d] = xq[3 * qv[k] + d]; T[k][d] = xm[3 * (i64)mv[k] + d]; }
    }
}

// Fit of every pair; Rt[12 * i] = (R row-major, t); pass[i] = rms <= fit_radius.
extern "C" __global__ void fit_pairs(const i64* __restrict__ pairs, int npairs, const int* __restrict__ pool,
                                     const double* __restrict__ xq, const int* __restrict__ mtup,
                                     const double* __restrict__ xm, double fit_radius,
                                     double* __restrict__ Rt, double* __restrict__ rms_out, int* __restrict__ count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npairs) return;
    int qv[4], mv[4];
    double S[4][3], T[4][3], R[9], t[3], rms;
    load_pair(pairs[i], pool, xq, mtup, xm, qv, mv, S, T);
    fit4(S, T, R, t, rms);
#pragma unroll
    for (int k = 0; k < 9; ++k) Rt[12 * (i64)i + k] = R[k];
#pragma unroll
    for (int k = 0; k < 3; ++k) Rt[12 * (i64)i + 9 + k] = t[k];
    rms_out[i] = rms;
    count[i] = rms <= fit_radius ? 0 : -1;
}

// =============================================================================================
// stage 5: match count of a pose against the map objects (rule of ExtraVerifier: nearest map
// object of every query object within the radius, tuple objects excluded, every map object once)
// =============================================================================================

struct ObjGrid {
    const float4* g32;      // objects sorted by cell, xyz - center, float32
    const double* g64;      // same order, absolute float64
    const int* gid;         // original object id
    const int2* cell;       // (start, count) per cell, row-major (ix * ny + iy)
    int nx, ny;
    float lox, loy, size;   // grid origin (relative to center) and cell size
    float radius, delta;    // match radius, float32 error band
    double radius2, cx, cy, cz;
};

// kernel arguments of an ObjGrid (CuPy passes scalars and pointers, not structs)
#define OBJGRID_ARGS const float4* __restrict__ g32, const double* __restrict__ g64, const int* __restrict__ gid, \
    const int2* __restrict__ gcell, int gnx, int gny, float glox, float gloy, float gsize, float grad, float gdelta, \
    double grad2, double gcx, double gcy, double gcz
#define OBJGRID_MAKE const ObjGrid G{g32, g64, gid, gcell, gnx, gny, glox, gloy, gsize, grad, gdelta, grad2, gcx, gcy, gcz}

// Warp-cooperative count for one pose. ids: per-warp scratch of n ints.
__device__ int warp_count(const double (&Rt)[12], const int (&qv)[4], const int (&mv)[4],
                          const float* __restrict__ xq32, const double* __restrict__ xq64, int n,
                          const ObjGrid& G, int* __restrict__ ids, int lane)
{
    float R[9];
#pragma unroll
    for (int k = 0; k < 9; ++k) R[k] = (float)Rt[k];
    const float tx = (float)(Rt[9] - G.cx), ty = (float)(Rt[10] - G.cy), tz = (float)(Rt[11] - G.cz);
    const float reach = G.radius + G.delta, hi2 = reach * reach;
    const float lo2 = (G.radius - G.delta) * (G.radius - G.delta);
    int nm = 0;
    for (int b = 0; b < n; b += 32) {
        const int i = b + lane;
        int match = -1;
        if (i < n && i != qv[0] && i != qv[1] && i != qv[2] && i != qv[3]) {
            const float qx = xq32[3 * i], qy = xq32[3 * i + 1], qz = xq32[3 * i + 2];
            const float px = R[0] * qx + R[1] * qy + R[2] * qz + tx;
            const float py = R[3] * qx + R[4] * qy + R[5] * qz + ty;
            const float pz = R[6] * qx + R[7] * qy + R[8] * qz + tz;
            const float fx0 = floorf((px - reach - G.lox) / G.size), fx1 = floorf((px + reach - G.lox) / G.size);
            const float fy0 = floorf((py - reach - G.loy) / G.size), fy1 = floorf((py + reach - G.loy) / G.size);
            const int ix0 = (int)fmaxf(fx0, 0.f), ix1 = (int)fminf(fx1, (float)(G.nx - 1));
            const int iy0 = (int)fmaxf(fy0, 0.f), iy1 = (int)fminf(fy1, (float)(G.ny - 1));
            float best = f_inf(), second = f_inf();
            int be = -1, nin = 0;
            for (int ix = ix0; ix <= ix1; ++ix)
                for (int iy = iy0; iy <= iy1; ++iy) {
                    const int2 se = G.cell[ix * G.ny + iy];
                    for (int e = se.x; e < se.x + se.y; ++e) {
                        const float4 mo = G.g32[e];
                        const float dx = px - mo.x, dy = py - mo.y, dz = pz - mo.z;
                        const float d2 = dx * dx + dy * dy + dz * dz;
                        if (d2 <= hi2) {
                            ++nin;
                            if (d2 < best) { second = best; best = d2; be = e; }
                            else if (d2 < second) second = d2;
                        }
                    }
                }
            if (nin) {
                if (best <= lo2 && (nin == 1 || sqrtf(second) - sqrtf(best) > 2.f * G.delta)) match = be;
                else {
                    // undecided in float32: float64 in absolute map coordinates, as the verifier
                    const double ax = xq64[3 * i], ay = xq64[3 * i + 1], az = xq64[3 * i + 2];
                    const double qx64 = Rt[0] * ax + Rt[1] * ay + Rt[2] * az + Rt[9];
                    const double qy64 = Rt[3] * ax + Rt[4] * ay + Rt[5] * az + Rt[10];
                    const double qz64 = Rt[6] * ax + Rt[7] * ay + Rt[8] * az + Rt[11];
                    double bd = d_inf();
                    int bm = -1;
                    for (int ix = ix0; ix <= ix1; ++ix)
                        for (int iy = iy0; iy <= iy1; ++iy) {
                            const int2 se = G.cell[ix * G.ny + iy];
                            for (int e = se.x; e < se.x + se.y; ++e) {
                                const double dx = qx64 - G.g64[3 * e], dy = qy64 - G.g64[3 * e + 1],
                                             dz = qz64 - G.g64[3 * e + 2];
                                const double d2 = dx * dx + dy * dy + dz * dz;
                                if (d2 < bd) { bd = d2; bm = e; }
                            }
                        }
                    match = bm >= 0 && bd <= G.radius2 ? bm : -1;
                }
            }
            if (match >= 0) {
                const int id = G.gid[match];
                match = (id == mv[0] || id == mv[1] || id == mv[2] || id == mv[3]) ? -1 : id;
            }
        }
        const unsigned msk = __ballot_sync(FULL, match >= 0);
        if (match >= 0) ids[nm + __popc(msk & ((1u << lane) - 1))] = match;
        nm += __popc(msk);
    }
    __syncwarp();
    int c = 0;
    for (int j = lane; j < nm; j += 32) {
        const int v = ids[j];
        bool first = true;
        for (int k = 0; k < j; ++k)
            if (ids[k] == v) { first = false; break; }
        c += first;
    }
#pragma unroll
    for (int off = 16; off; off >>= 1) c += __shfl_xor_sync(FULL, c, off);
    __syncwarp();
    return c;
}

__device__ __forceinline__ void pair_vertices(i64 key, const int* __restrict__ pool, const int* __restrict__ mtup,
                                              int (&qv)[4], int (&mv)[4])
{
    const int slot = (int)(key >> 32), row = (int)(key & 0xffffffffLL);
    const int t = slot / 24, o = slot % 24;
#pragma unroll
    for (int k = 0; k < 4; ++k) { qv[k] = pool[4 * t + PERM[o][k]]; mv[k] = mtup[4 * (i64)row + k]; }
}

// Count of every pair whose fit passed (count[i] == 0 on entry); one warp per pair.
extern "C" __global__ void count_pairs(const i64* __restrict__ pairs, int npairs, const int* __restrict__ pool,
                                       const int* __restrict__ mtup, const double* __restrict__ Rt_all,
                                       const float* __restrict__ xq32, const double* __restrict__ xq64, int n,
                                       OBJGRID_ARGS, int* __restrict__ count)
{
    extern __shared__ int scratch[];
    OBJGRID_MAKE;
    const int lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (i >= npairs || count[i] < 0) return;
    int qv[4], mv[4];
    pair_vertices(pairs[i], pool, mtup, qv, mv);
    double Rt[12];
#pragma unroll
    for (int k = 0; k < 12; ++k) Rt[k] = Rt_all[12 * (i64)i + k];
    const int c = warp_count(Rt, qv, mv, xq32, xq64, n, G, scratch + wib * n, lane);
    if (lane == 0) count[i] = c;
}

// Fused stages 4 and 5: each lane fits one pair of the warp's 32, then the warp counts the pairs
// that pass the residual gate one after another.
extern "C" __global__ void fit_count(const i64* __restrict__ pairs, int npairs, const int* __restrict__ pool,
                                     const double* __restrict__ xq64, const float* __restrict__ xq32, int n,
                                     const int* __restrict__ mtup, const double* __restrict__ xm, double fit_radius,
                                     OBJGRID_ARGS, double* __restrict__ Rt_out, double* __restrict__ rms_out,
                                     int* __restrict__ count)
{
    extern __shared__ int scratch[];
    OBJGRID_MAKE;
    const int lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    int qv[4] = {0, 0, 0, 0}, mv[4] = {0, 0, 0, 0};
    double Rt[12];
    bool pass = false;
    if (i < npairs) {
        double S[4][3], T[4][3], R[9], t[3], rms;
        load_pair(pairs[i], pool, xq64, mtup, xm, qv, mv, S, T);
        fit4(S, T, R, t, rms);
#pragma unroll
        for (int k = 0; k < 9; ++k) Rt[k] = R[k];
#pragma unroll
        for (int k = 0; k < 3; ++k) Rt[9 + k] = t[k];
        pass = rms <= fit_radius;
        rms_out[i] = rms;
        if (pass) {
#pragma unroll
            for (int k = 0; k < 12; ++k) Rt_out[12 * (i64)i + k] = Rt[k];
        } else count[i] = -1;
    }
    unsigned todo = __ballot_sync(FULL, pass);
    while (todo) {
        const int j = __ffs(todo) - 1;
        todo &= todo - 1;
        double Rj[12];
        int qj[4], mj[4];
#pragma unroll
        for (int k = 0; k < 12; ++k) Rj[k] = __shfl_sync(FULL, Rt[k], j);
#pragma unroll
        for (int k = 0; k < 4; ++k) { qj[k] = __shfl_sync(FULL, qv[k], j); mj[k] = __shfl_sync(FULL, mv[k], j); }
        const int c = warp_count(Rj, qj, mj, xq32, xq64, n, G, scratch + wib * n, lane);
        if (lane == j) count[i] = c;
    }
}

// =============================================================================================
// stage 6: pose votes, bins of (x, y, yaw); key = -1 for pairs without a pose
// =============================================================================================

extern "C" __global__ void vote_keys(const double* __restrict__ Rt, const int* __restrict__ count, int npairs,
                                     double cell, double yaw_step, double shift, int nyaw, i64* __restrict__ key)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npairs) return;
    if (count[i] < 0) { key[i] = -1; return; }
    const double* p = Rt + 12 * (i64)i;
    const double yaw = atan2(p[3], p[0]);
    const i64 kx = (i64)floor(p[9] / cell + shift) + (1LL << 22);
    const i64 ky = (i64)floor(p[10] / cell + shift) + (1LL << 22);
    i64 ka = (i64)floor(yaw / yaw_step + shift) % nyaw;
    if (ka < 0) ka += nyaw;
    key[i] = (kx << 32) | (ky << 8) | ka;
}

// =============================================================================================
// vote-first decision (rules of methods/ours_vote.py and gpu/vote_ops.py)
// =============================================================================================

// Bin keys of both grids (shift 0 and 0.5) and the (query tuple, map tuple) pair of every kept
// candidate. Bin key: (kx, ky, ka) lexicographic, the order of vote_ops.distinct_votes.
extern "C" __global__ void vote_bins(const double* __restrict__ Rt, const i64* __restrict__ keys,
                                     const i64* __restrict__ kept, int n, i64 n_map_tuples, double cell,
                                     double yaw_step, int nyaw, i64* __restrict__ bin0, i64* __restrict__ bin1,
                                     i64* __restrict__ pair)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const i64 c = kept[i];
    const double* p = Rt + 12 * c;
    const double yaw = atan2(p[3], p[0]);
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const double shift = g ? 0.5 : 0.0;
        const i64 kx = (i64)floor(p[9] / cell + shift) + (1LL << 22);
        const i64 ky = (i64)floor(p[10] / cell + shift) + (1LL << 22);
        i64 ka = (i64)floor(yaw / yaw_step + shift) % nyaw;
        if (ka < 0) ka += nyaw;
        (g ? bin1 : bin0)[i] = (kx << 32) | (ky << 8) | ka;
    }
    const i64 k = keys[c];
    pair[i] = ((k >> 32) / 24) * n_map_tuples + (k & 0xffffffffLL);
}

// Greedy selection of select_groups on the candidate bins (votes descending, stable): a bin whose
// centre lies within one bin of a kept bin in x, y and yaw is skipped. One thread. Writes the kept
// positions, the group of each kept bin into the bin tables of its grid, and the number of groups.
extern "C" __global__ void vote_select(const double* __restrict__ center, const i64* __restrict__ grid_id,
                                       const i64* __restrict__ bin_id, int ncand, int groups, double cell,
                                       double yaw_step, i64* __restrict__ table0, i64* __restrict__ table1,
                                       int* __restrict__ keep, int* __restrict__ ngroups)
{
    if (blockIdx.x || threadIdx.x) return;
    const double two_pi = 2 * 3.141592653589793;
    int nk = 0;
    for (int i = 0; i < ncand && nk < groups; ++i) {
        bool ok = true;
        for (int j = 0; j < nk && ok; ++j) {
            const int k = keep[j];
            const double d0 = fabs(center[3 * i] - center[3 * k]), d1 = fabs(center[3 * i + 1] - center[3 * k + 1]);
            double d2 = fabs(center[3 * i + 2] - center[3 * k + 2]);
            d2 = fmin(d2, two_pi - d2);
            if (d0 < cell - 1e-9 && d1 < cell - 1e-9 && d2 < yaw_step - 1e-9) ok = false;
        }
        if (ok) keep[nk++] = i;
    }
    for (int j = 0; j < nk; ++j) (grid_id[keep[j]] ? table1 : table0)[bin_id[keep[j]]] = j;
    *ngroups = nk;
}

// Group of every kept candidate (-1: none) and its four (group, query object, map object) keys for
// the pooled pairs; keys of candidates outside the groups are the largest value (sorted last).
extern "C" __global__ void vote_members(const i64* __restrict__ inv0, const i64* __restrict__ inv1,
                                        const i64* __restrict__ table0, const i64* __restrict__ table1,
                                        const i64* __restrict__ keys, const i64* __restrict__ kept, int n,
                                        const int* __restrict__ pool, const int* __restrict__ mtup,
                                        i64* __restrict__ gid, i64* __restrict__ pkey)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const i64 g1 = table1[inv1[i]];
    const i64 g = g1 >= 0 ? g1 : table0[inv0[i]];
    gid[i] = g;
    const i64 k = keys[kept[i]];
    const int slot = (int)(k >> 32), row = (int)(k & 0xffffffffLL), t = slot / 24, o = slot % 24;
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        const i64 q = pool[4 * t + PERM[o][a]], m = mtup[4 * (i64)row + a];
        pkey[4 * (i64)i + a] = g < 0 ? 0x7fffffffffffffffLL : (g << 56) | (q << 36) | m;
    }
}

// Pooled pairs, run starts of the sorted keys: support = run length; packed = support << 40 |
// (2^40 - 1 - (q << 23 | m)), so ties go to the lower map id within a query object and to the lower
// query id within a map object (vote_ops.pool_pairs); atomic maxima per (group, query object) and
// per (group, map object).
extern "C" __global__ void pool_runs(const i64* __restrict__ skey, int n, int nq, int nm,
                                     i64* __restrict__ packed, unsigned long long* __restrict__ bestq,
                                     unsigned long long* __restrict__ bestm)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const i64 k = skey[i];
    packed[i] = -1;
    if (k == 0x7fffffffffffffffLL || (i > 0 && skey[i - 1] == k)) return;
    int e = i + 1;
    while (e < n && skey[e] == k) ++e;
    const i64 g = k >> 56, q = (k >> 36) & 0xfffff, m = k & 0xfffffffffLL;
    const i64 pk = ((i64)(e - i) << 40) | ((1LL << 40) - 1 - ((q << 23) | m));   // q < 2^17, m < 2^23
    packed[i] = pk;
    atomicMax(bestq + g * nq + q, (unsigned long long)pk);
    atomicMax(bestm + g * nm + m, (unsigned long long)pk);
}

#define GT 256

__device__ double block_sum(double v, double* red)
{
#pragma unroll
    for (int off = 16; off; off >>= 1) v += __shfl_xor_sync(FULL, v, off);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    double s = 0.0;
    for (int k = 0; k < (int)(blockDim.x >> 5); ++k) s += red[k];
    return s;
}

// Rigid fit dst ~ R src + t over the pairs with use[i] (fit_segments with unit weights): identity
// rotation below three pairs. Every thread returns the same R, t, count.
__device__ void block_fit(int np, const int* __restrict__ qi, const int* __restrict__ mi,
                          const unsigned char* __restrict__ use, const double* __restrict__ xq,
                          const double* __restrict__ xm, double* red, double* shared12,
                          double (&R)[9], double (&t)[3], int& cnt)
{
    double w = 0, s[3] = {0, 0, 0}, d[3] = {0, 0, 0};
    for (int i = threadIdx.x; i < np; i += blockDim.x)
        if (use[i]) {
            w += 1.0;
#pragma unroll
            for (int a = 0; a < 3; ++a) { s[a] += xq[3 * qi[i] + a]; d[a] += xm[3 * (i64)mi[i] + a]; }
        }
    const double W = block_sum(w, red);
    double cs[3], ct[3];
#pragma unroll
    for (int a = 0; a < 3; ++a) {
        cs[a] = block_sum(s[a], red) / fmax(W, 1e-30);
        ct[a] = block_sum(d[a], red) / fmax(W, 1e-30);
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
#pragma unroll
    for (int a = 0; a < 3; ++a)
#pragma unroll
        for (int b = 0; b < 3; ++b) mm[a][b] = block_sum(mm[a][b], red);
    g2 = block_sum(g2, red);
    cnt = (int)(W + 0.5);
    if (threadIdx.x == 0) {
        double Rl[9];
        if (cnt >= 3) horn_rotation(mm, 0.5 * g2, Rl);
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

// use[i] = |R src_i + t - dst_i| <= radius
__device__ void block_select(int np, const int* __restrict__ qi, const int* __restrict__ mi,
                             const double* __restrict__ xq, const double* __restrict__ xm,
                             const double (&R)[9], const double (&t)[3], double radius, unsigned char* use)
{
    for (int i = threadIdx.x; i < np; i += blockDim.x) {
        double e2 = 0.0;
#pragma unroll
        for (int a = 0; a < 3; ++a) {
            const double e = R[3 * a] * xq[3 * qi[i]] + R[3 * a + 1] * xq[3 * qi[i] + 1] + R[3 * a + 2] * xq[3 * qi[i] + 2]
                           + t[a] - xm[3 * (i64)mi[i] + a];
            e2 += e * e;
        }
        use[i] = sqrt(e2) <= radius;
    }
    __syncthreads();
}

// One block per group: pooled pairs (kept by mutual best support) -> least-squares fit -> fixed passes
// -> match count against the map objects (rules of vote_ops.match_objects, float32 as there) -> fit on
// the matches and one pass within final_radius.
// Object grid: the arrays of torch_ops.ObjectGrid (float32 positions relative to the centre, sorted by
// cell, cell start and count, origin, size).
// out: per group [npair, count, nmatch, R_pool(9), t_pool(3), R(9), t(3)] as doubles (27 values);
// matches: per group up to nq (query, map) pairs.
// Cell range of an object grid (count stage): dense (okeys == nullptr: ostart / ocount indexed by the cell id) or
// sparse (okeys: sorted ids of the occupied cells, binary search; ostart / ocount per occupied cell). The same cell
// ids and entry order in both, so the same matches.
__device__ __forceinline__ void ocell(const i64* __restrict__ okeys, int nkeys, const i64* __restrict__ ostart,
                                      const i64* __restrict__ ocount, i64 cid, i64& s0, i64& n0)
{
    if (!okeys) { s0 = ostart[cid]; n0 = ocount[cid]; return; }
    int a = 0, b = nkeys;
    while (a < b) { const int m = (a + b) >> 1; if (okeys[m] < cid) a = m + 1; else b = m; }
    if (a < nkeys && okeys[a] == cid) { s0 = ostart[a]; n0 = ocount[a]; } else { s0 = 0; n0 = 0; }
}

extern "C" __global__ void group_solve(const i64* __restrict__ skey, const i64* __restrict__ packed,
                                       const unsigned long long* __restrict__ bestq,
                                       const unsigned long long* __restrict__ bestm, int nsorted,
                                       const int* __restrict__ ngroups, const double* __restrict__ xq, int nq,
                                       const double* __restrict__ xm, int nm,
                                       const float* __restrict__ ox, const i64* __restrict__ oid,
                                       const i64* __restrict__ ostart, const i64* __restrict__ ocount,
                                       const i64* __restrict__ okeys, int nkeys,
                                       int onx, int ony, float olox, float oloy, float oc_inv, float orad,
                                       float orad2, float oinv_r2, double ocx, double ocy, double ocz,
                                       const double* __restrict__ radii, int nradii, double final_radius,
                                       double* __restrict__ out, int* __restrict__ matches)
{
    extern __shared__ char smem[];
    __shared__ double red[32];
    __shared__ double sh12[12];
    __shared__ int np_sh, nmatch_sh;
    const int g = blockIdx.x;
    if (g >= *ngroups) return;
    int* qi = (int*)smem;                         // pooled pairs (<= nq: one per query object)
    int* mi = qi + nq;
    int* mq = mi + nq;                            // map id matched by each query object
    long long* pk2 = (long long*)(mq + nq + ((3 * nq) & 1));
    unsigned char* use = (unsigned char*)(pk2 + nq);
    // range of the group in the sorted keys (the key of a non-member has group field 127)
    int lo = 0, hi = nsorted;
    while (lo < hi) { const int mid = (lo + hi) >> 1; if ((skey[mid] >> 56) < g) lo = mid + 1; else hi = mid; }
    const int a0 = lo;
    hi = nsorted;
    while (lo < hi) { const int mid = (lo + hi) >> 1; if ((skey[mid] >> 56) <= g) lo = mid + 1; else hi = mid; }
    const int a1 = lo;
    if (threadIdx.x == 0) { np_sh = 0; nmatch_sh = 0; }
    __syncthreads();
    // kept pairs: run starts whose packed value is the best of its query object and of its map object
    for (int i = a0 + threadIdx.x; i < a1; i += blockDim.x) {
        const i64 pk = packed[i];
        if (pk < 0) continue;
        const i64 k = skey[i];
        const int q = (int)((k >> 36) & 0xfffff), m = (int)(k & 0xfffffffffLL);
        if ((unsigned long long)pk == bestq[(i64)g * nq + q] && (unsigned long long)pk == bestm[(i64)g * nm + m]) {
            const int at = atomicAdd(&np_sh, 1);
            qi[at] = q; mi[at] = m;
        }
    }
    __syncthreads();
    const int np = np_sh;
    double R[9], t[3];
    int cnt;
    for (int i = threadIdx.x; i < np; i += blockDim.x) use[i] = 1;
    __syncthreads();
    block_fit(np, qi, mi, use, xq, xm, red, sh12, R, t, cnt);
    for (int k = 0; k < nradii; ++k) {
        block_select(np, qi, mi, xq, xm, R, t, radii[k], use);
        block_fit(np, qi, mi, use, xq, xm, red, sh12, R, t, cnt);
    }
    const int npair = cnt;
    double* o = out + 27 * (i64)g;
    if (threadIdx.x == 0) {
        o[0] = npair;
        for (int k = 0; k < 9; ++k) o[3 + k] = R[k];
        for (int k = 0; k < 3; ++k) o[12 + k] = t[k];
    }
    // ---- matches at the pooled pose (float32 as vote_ops.match_objects)
    const double tx = t[0] - ocx, ty = t[1] - ocy, tz = t[2] - ocz;
    for (int i = threadIdx.x; i < nq; i += blockDim.x) {
        const double ax = xq[3 * i], ay = xq[3 * i + 1], az = xq[3 * i + 2];
        const float px = (float)((R[0] * ax + R[1] * ay + R[2] * az) + tx);
        const float py = (float)((R[3] * ax + R[4] * ay + R[5] * az) + ty);
        const float pz = (float)((R[6] * ax + R[7] * ay + R[8] * az) + tz);
        const long long bx = (long long)floorf(__fmul_rn(__fsub_rn(__fsub_rn(px, orad), olox), oc_inv));
        const long long by = (long long)floorf(__fmul_rn(__fsub_rn(__fsub_rn(py, orad), oloy), oc_inv));
        long long best = 0x7fffffffffffffffLL;
        float bd = 0.f;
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
                    // (quantised distance, entry) as the reference's 20-bit packing, with 23 bits for the entry
                    const long long pk = ((long long)__fmul_rn(__fmul_rn(d2, oinv_r2), 1048575.f) << 23) | e;
                    if (pk < best) { best = pk; bd = d2; }
                }
            }
        }
        if (best != 0x7fffffffffffffffLL) {
            long long qz = (long long)__fmul_rn(__fmul_rn(bd, oinv_r2), 1048575.f);
            if (qz > 1048575) qz = 1048575;
            mq[i] = (int)oid[best & ((1LL << 23) - 1)];
            pk2[i] = (qz << 20) | i;
        } else mq[i] = -1;
    }
    __syncthreads();
    // closest query object per map object
    for (int i = threadIdx.x; i < nq; i += blockDim.x) {
        const int m = mq[i];
        if (m < 0) continue;
        bool win = true;
        for (int j = 0; j < nq && win; ++j)
            if (j != i && mq[j] == m && pk2[j] < pk2[i]) win = false;
        if (win) {
            const int at = atomicAdd(&nmatch_sh, 1);
            qi[at] = i; mi[at] = m;                      // the pooled pairs are no longer needed
        }
    }
    __syncthreads();
    const int nmatch = nmatch_sh;
    for (int i = threadIdx.x; i < nmatch; i += blockDim.x) {
        matches[2 * ((i64)g * nq + i)] = qi[i];
        matches[2 * ((i64)g * nq + i) + 1] = mi[i];
        use[i] = 1;
    }
    __syncthreads();
    // ---- output pose: fit on the matches, one pass within final_radius (used with >= 6 pairs)
    double Rf[9], tf[3];
    int nf;
    block_fit(nmatch, qi, mi, use, xq, xm, red, sh12, Rf, tf, nf);
    if (final_radius > 0) {
        double R2[9], t2[3];
        int n2;
        block_select(nmatch, qi, mi, xq, xm, Rf, tf, final_radius, use);
        block_fit(nmatch, qi, mi, use, xq, xm, red, sh12, R2, t2, n2);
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

// ---- fused vote stage: both grids in one array (grid 1 keys carry bit 62), one sort per step -------
extern "C" __global__ void vote_bins2(const double* __restrict__ Rt, const i64* __restrict__ keys,
                                      const i64* __restrict__ kept, int n, i64 n_map_tuples, double cell,
                                      double yaw_step, int nyaw, i64* __restrict__ bins, i64* __restrict__ pair)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const i64 c = kept[i];
    const double* p = Rt + 12 * c;
    const double yaw = atan2(p[3], p[0]);
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const double shift = g ? 0.5 : 0.0;
        const i64 kx = (i64)floor(p[9] / cell + shift) + (1LL << 22);
        const i64 ky = (i64)floor(p[10] / cell + shift) + (1LL << 22);
        i64 ka = (i64)floor(yaw / yaw_step + shift) % nyaw;
        if (ka < 0) ka += nyaw;
        bins[g * (i64)n + i] = ((i64)g << 62) | (kx << 32) | (ky << 8) | ka;
    }
    const i64 k = keys[c];
    pair[i] = ((k >> 32) / 24) * n_map_tuples + (k & 0xffffffffLL);
}

extern "C" __global__ void run_starts(const i64* __restrict__ s, int n, i64* __restrict__ first)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) first[i] = i == 0 || s[i] != s[i - 1];
}

// rank[i] = bin of sorted entry i (both grids); inverse bin per (grid, candidate), bin keys, and the
// (bin, pair) keys whose distinct values are the votes; nb = [bins of grid 0, bins of both grids].
extern "C" __global__ void bin_scatter(const i64* __restrict__ sb, const i64* __restrict__ order,
                                       const i64* __restrict__ rank, int n2, int n, const i64* __restrict__ pair,
                                       int sh, i64* __restrict__ inv, i64* __restrict__ ub, i64* __restrict__ k2,
                                       i64* __restrict__ nb)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n2) return;
    const i64 r = rank[i], j = order[i];
    inv[j] = r;
    ub[r] = sb[i];
    k2[j] = (r << sh) | pair[j < n ? j : j - n];
    if ((sb[i] >> 62) == 0 && (i + 1 == n2 || (sb[i + 1] >> 62) != 0)) nb[0] = r + 1;
    // the last bin before the sentinel keys (candidates that failed the residual gate) ends grid 1
    if (sb[i] != 0x7fffffffffffffffLL && (i + 1 == n2 || sb[i + 1] == 0x7fffffffffffffffLL)) nb[1] = r + 1;
}

extern "C" __global__ void bin_votes(const i64* __restrict__ s2, int n2, int sh, unsigned long long* __restrict__ votes)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n2 && (i == 0 || s2[i] != s2[i - 1])) atomicAdd(votes + (s2[i] >> sh), 1ULL);
}

// select_groups after torch.topk: stable merge of the two top lists (grid 0 first on equal votes, as the
// reference's concatenation and stable sort), bin centres, greedy selection; writes the group of each
// kept bin into `table` (global bin index), the group votes and the number of groups. One thread.
extern "C" __global__ void vote_choose(const i64* __restrict__ v0, const i64* __restrict__ i0, int n0,
                                       const i64* __restrict__ v1, const i64* __restrict__ i1, int n1,
                                       const i64* __restrict__ ub, i64 u0, int groups, double cell,
                                       double yaw_step, i64* __restrict__ table, i64* __restrict__ gvotes,
                                       int* __restrict__ ngroups)
{
    if (blockIdx.x || threadIdx.x) return;
    const double two_pi = 2 * 3.141592653589793;
    double kc[64][3];
    i64 kb[64], kv[64];
    int nk = 0, a = 0, b = 0;
    while ((a < n0 || b < n1) && nk < groups) {
        const bool from0 = b >= n1 || (a < n0 && v0[a] >= v1[b]);
        const i64 v = from0 ? v0[a] : v1[b];
        const i64 bin = from0 ? i0[a] : i1[b] + u0;
        const double shift = from0 ? 0.0 : 0.5;
        if (from0) ++a; else ++b;
        const i64 key = ub[bin] & ~(1LL << 62);
        const i64 kx = (key >> 32) - (1LL << 22), ky = ((key >> 8) & 0xffffff) - (1LL << 22), ka = key & 0xff;
        const double c0 = ((double)kx - shift + 0.5) * cell, c1 = ((double)ky - shift + 0.5) * cell,
                     c2 = ((double)ka - shift + 0.5) * yaw_step;
        bool ok = true;
        for (int j = 0; j < nk && ok; ++j) {
            const double d0 = fabs(c0 - kc[j][0]), d1 = fabs(c1 - kc[j][1]);
            double d2 = fabs(c2 - kc[j][2]);
            d2 = fmin(d2, two_pi - d2);
            if (d0 < cell - 1e-9 && d1 < cell - 1e-9 && d2 < yaw_step - 1e-9) ok = false;
        }
        if (ok) { kc[nk][0] = c0; kc[nk][1] = c1; kc[nk][2] = c2; kb[nk] = bin; kv[nk] = v; ++nk; }
    }
    for (int j = 0; j < nk; ++j) { table[kb[j]] = j; gvotes[j] = kv[j]; }
    *ngroups = nk;
}

// vote_bins2 over all candidates (no compaction): a candidate that failed the residual gate gets the
// sentinel key in both grids (sorted last, never a group); nfits counts the others.
extern "C" __global__ void vote_bins3(const double* __restrict__ Rt, const i64* __restrict__ keys,
                                      const int* __restrict__ count, int n, i64 n_map_tuples, double cell,
                                      double yaw_step, int nyaw, i64* __restrict__ bins, i64* __restrict__ pair,
                                      unsigned long long* __restrict__ nfits)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (count[i] < 0) {
        bins[i] = bins[(i64)n + i] = 0x7fffffffffffffffLL;
        pair[i] = 0;
        return;
    }
    atomicAdd(nfits, 1ULL);
    const double* p = Rt + 12 * (i64)i;
    const double yaw = atan2(p[3], p[0]);
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const double shift = g ? 0.5 : 0.0;
        const i64 kx = (i64)floor(p[9] / cell + shift) + (1LL << 22);
        const i64 ky = (i64)floor(p[10] / cell + shift) + (1LL << 22);
        i64 ka = (i64)floor(yaw / yaw_step + shift) % nyaw;
        if (ka < 0) ka += nyaw;
        bins[g * (i64)n + i] = ((i64)g << 62) | (kx << 32) | (ky << 8) | ka;
    }
    const i64 k = keys[i];
    pair[i] = ((k >> 32) / 24) * n_map_tuples + (k & 0xffffffffLL);
}

// Order key of torch_ops.HashGrid.query (probe, cell offset in the grid of cells 2 x radius, map row) for
// pairs found by any other lookup, so that the candidate cap keeps the same candidates. Same float64
// formulas as HashGridK: base = floor((q - r - lo) / cell), map cell = floor((h - lo) / cell).
extern "C" __global__ void cap_order_keys(const i64* __restrict__ keys, int n, const double* __restrict__ q,
                                          const double* __restrict__ hm, const double* __restrict__ lo,
                                          double cell, double r, int rowbits, i64* __restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const i64 k = keys[i], slot = k >> 32, row = k & 0xffffffffLL;
    int c = 0;
#pragma unroll
    for (int d = 0; d < 6; ++d) {
        const i64 base = (i64)floor((q[6 * slot + d] - r - lo[d]) / cell);
        const i64 idx = (i64)floor((hm[6 * row + d] - lo[d]) / cell);
        const i64 bit = idx - base;
        c = (c << 1) | (bit > 0 ? 1 : 0);
    }
    out[i] = (slot << (rowbits + 6)) | ((i64)c << rowbits) | row;
}

// =============================================================================================
// compact quads (docs/scale_quads.md, item S2 for the quads): a candidate is 8 bytes (slot << 32 | layout row) and an
// int32 twin mask from the lookup (bit k: the earlier ordering k of the same query tuple also hits the map quad);
// fits, bin keys and members are recomputed from the candidate keys with the code of fit_pairs and vote_bins3.
// =============================================================================================

#define Q2_SENT 0x7fffffffffffffffLL

// map quads of the compact kernels: plain (mtup, four int32 per row) or packed in 8 bytes (pk; the decoding of
// quad_objs in tup.cuh, see lookup_inplace.py InplaceGrid.pack)
#define Q2_TUP const int* __restrict__ mtup, const unsigned long long* __restrict__ pk, const int* __restrict__ n2o, \
               const i64* __restrict__ exrow, const int* __restrict__ ext, int nexc
#define Q2_PASS mtup, pk, n2o, exrow, ext, nexc
__device__ __forceinline__ void q2_objs(Q2_TUP, i64 row, int (&m)[4])
{
    if (mtup) {
        m[0] = mtup[4 * row]; m[1] = mtup[4 * row + 1]; m[2] = mtup[4 * row + 2]; m[3] = mtup[4 * row + 3];
        return;
    }
    const unsigned long long w = pk[row];
    const int a = (int)(w & 0x1ffffffULL);
    const int o1 = ((int)((w >> 25) & 0x1fffULL) ^ 0x1000) - 0x1000;
    if (o1 == -4096) {
        int lo = 0, hi = nexc;
        while (lo < hi) { const int mid = (lo + hi) >> 1; if (exrow[mid] < row) lo = mid + 1; else hi = mid; }
        m[0] = ext[4 * lo]; m[1] = ext[4 * lo + 1]; m[2] = ext[4 * lo + 2]; m[3] = ext[4 * lo + 3];
        return;
    }
    const int o2 = ((int)((w >> 38) & 0x1fffULL) ^ 0x1000) - 0x1000;
    const int o3 = ((int)((w >> 51) & 0x1fffULL) ^ 0x1000) - 0x1000;
    m[0] = n2o[a]; m[1] = n2o[a + o1]; m[2] = n2o[a + o2]; m[3] = n2o[a + o3];
}

// fit_pairs for one candidate key: R, t and the residual gate (the points of load_pair, then fit4)
__device__ __forceinline__ bool q2_fit(i64 key, const int* __restrict__ pool, const double* __restrict__ xq, Q2_TUP,
                                       const double* __restrict__ xm, double fit_radius, double (&R)[9], double (&t)[3])
{
    int qv[4], mv[4];
    double S[4][3], T[4][3], rms;
    if (mtup) {
        load_pair(key, pool, xq, mtup, xm, qv, mv, S, T);
    } else {
        const int slot = (int)(key >> 32), row = (int)(key & 0xffffffffLL);
        const int tt = slot / 24, o = slot % 24;
        q2_objs(Q2_PASS, row, mv);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            qv[k] = pool[4 * tt + PERM[o][k]];
#pragma unroll
            for (int d = 0; d < 3; ++d) { S[k][d] = xq[3 * qv[k] + d]; T[k][d] = xm[3 * (i64)mv[k] + d]; }
        }
    }
    fit4(S, T, R, t, rms);
    return rms <= fit_radius;
}

// bin key of grid g (vote_bins3, the grid bit 62 included)
__device__ __forceinline__ i64 q2_bin(const double (&R)[9], const double (&t)[3], int g, double cell, double yaw_step,
                                      int nyaw)
{
    const double yaw = atan2(R[3], R[0]);
    const double shift = g ? 0.5 : 0.0;
    const i64 kx = (i64)floor(t[0] / cell + shift) + (1LL << 22);
    const i64 ky = (i64)floor(t[1] / cell + shift) + (1LL << 22);
    i64 ka = (i64)floor(yaw / yaw_step + shift) % nyaw;
    if (ka < 0) ka += nyaw;
    return ((i64)g << 62) | (kx << 32) | (ky << 8) | ka;
}

// Bin key of grid g of every candidate: the sentinel when it fails the residual gate, or when an earlier ordering of
// the same query tuple with the same map quad (twin mask) passes the gate and falls into the same bin (the reference
// counts distinct (query tuple, map quad) pairs per bin). g = 0 also counts the fits.
extern "C" __global__ void q2_bins(const i64* __restrict__ cand, const int* __restrict__ twin, int n,
                                   const int* __restrict__ pool, const double* __restrict__ xq, Q2_TUP,
                                   const double* __restrict__ xm, double fit_radius,
                                   double cell, double yaw_step, int nyaw, int g, i64* __restrict__ keys,
                                   unsigned long long* __restrict__ nfits)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const i64 c = cand[i];
    double R[9], t[3];
    i64 key = Q2_SENT;
    if (q2_fit(c, pool, xq, Q2_PASS, xm, fit_radius, R, t)) {
        if (g == 0) atomicAdd(nfits, 1ULL);
        key = q2_bin(R, t, g, cell, yaw_step, nyaw);
        int mask = twin ? twin[i] : 0;
        const int o = (int)((c >> 32) % 24);
        while (mask) {
            const int k = __ffs(mask) - 1;
            mask &= mask - 1;
            double R2[9], t2[3];
            if (q2_fit(c - ((i64)(o - k) << 32), pool, xq, Q2_PASS, xm, fit_radius, R2, t2)
                && q2_bin(R2, t2, g, cell, yaw_step, nyaw) == key) { key = Q2_SENT; break; }
        }
    }
    keys[i] = key;
}

// vote_choose with the unique bins of the two grids in separate arrays (ub1 = ub[u0:] of the reference); outputs the
// keys of the chosen bins (with the grid bit), their votes and the number of groups. One thread.
extern "C" __global__ void q2_choose(const i64* __restrict__ v0, const i64* __restrict__ i0, int n0,
                                     const i64* __restrict__ v1, const i64* __restrict__ i1, int n1,
                                     const i64* __restrict__ ub0, const i64* __restrict__ ub1, int groups, double cell,
                                     double yaw_step, i64* __restrict__ gkey, i64* __restrict__ gvotes,
                                     int* __restrict__ ngroups)
{
    if (blockIdx.x || threadIdx.x) return;
    const double two_pi = 2 * 3.141592653589793;
    double kc[64][3];
    i64 kb[64], kv[64];
    int nk = 0, a = 0, b = 0;
    while ((a < n0 || b < n1) && nk < groups) {
        const bool from0 = b >= n1 || (a < n0 && v0[a] >= v1[b]);
        const i64 v = from0 ? v0[a] : v1[b];
        const i64 full = from0 ? ub0[i0[a]] : ub1[i1[b]];
        const double shift = from0 ? 0.0 : 0.5;
        if (from0) ++a; else ++b;
        const i64 key = full & ~(1LL << 62);
        const i64 kx = (key >> 32) - (1LL << 22), ky = ((key >> 8) & 0xffffff) - (1LL << 22), ka = key & 0xff;
        const double c0 = ((double)kx - shift + 0.5) * cell, c1 = ((double)ky - shift + 0.5) * cell,
                     c2 = ((double)ka - shift + 0.5) * yaw_step;
        bool ok = true;
        for (int j = 0; j < nk && ok; ++j) {
            const double d0 = fabs(c0 - kc[j][0]), d1 = fabs(c1 - kc[j][1]);
            double d2 = fabs(c2 - kc[j][2]);
            d2 = fmin(d2, two_pi - d2);
            if (d0 < cell - 1e-9 && d1 < cell - 1e-9 && d2 < yaw_step - 1e-9) ok = false;
        }
        if (ok) { kc[nk][0] = c0; kc[nk][1] = c1; kc[nk][2] = c2; kb[nk] = full; kv[nk] = v; ++nk; }
    }
    for (int j = 0; j < nk; ++j) { gkey[j] = kb[j]; gvotes[j] = kv[j]; }
    *ngroups = nk;
}

// vote_members for the members only: every candidate that passes the gate and whose bin of grid 1 (else of grid 0) is a
// chosen one writes its four (group, query object, map object) keys; cnt counts the keys wanted (beyond capacity too).
extern "C" __global__ void q2_members(const i64* __restrict__ cand, int n, const int* __restrict__ pool,
                                      const double* __restrict__ xq, Q2_TUP,
                                      const double* __restrict__ xm, double fit_radius, double cell, double yaw_step,
                                      int nyaw, const i64* __restrict__ gkey, const int* __restrict__ ngroups,
                                      i64* __restrict__ mkey, unsigned int* __restrict__ cnt, unsigned int capacity)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const i64 c = cand[i];
    double R[9], t[3];
    if (!q2_fit(c, pool, xq, Q2_PASS, xm, fit_radius, R, t)) return;
    const i64 b0 = q2_bin(R, t, 0, cell, yaw_step, nyaw), b1 = q2_bin(R, t, 1, cell, yaw_step, nyaw);
    const int G = *ngroups;
    int g0 = -1, g1 = -1;
    for (int j = 0; j < G; ++j) {
        if (gkey[j] == b1) g1 = j;
        if (gkey[j] == b0) g0 = j;
    }
    const i64 g = g1 >= 0 ? g1 : g0;
    if (g < 0) return;
    const unsigned int at = atomicAdd(cnt, 4u);
    if (at + 4 > capacity) return;
    const int slot = (int)(c >> 32), row = (int)(c & 0xffffffffLL), tt = slot / 24, o = slot % 24;
    int mv[4];
    q2_objs(Q2_PASS, row, mv);
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        const i64 q = pool[4 * tt + PERM[o][a]], m = mv[a];
        mkey[at + a] = (g << 56) | (q << 36) | m;
    }
}

// best packed value per (group, map object) in a hash table (open addressing; keys g << 40 | m, values atomic maxima),
// in place of the dense (groups x map objects) array of pool_runs: the working memory does not grow with the map.
#define Q2_EMPTY 0xffffffffffffffffULL
__device__ __forceinline__ unsigned int q2_slot(unsigned long long key, int tbits)
{
    return (unsigned int)((key * 0x9E3779B97F4A7C15ULL) >> (64 - tbits));
}

__device__ void q2_hmax(unsigned long long* __restrict__ hk, unsigned long long* __restrict__ hv, int tbits,
                        unsigned long long key, unsigned long long v)
{
    const unsigned int mask = (1u << tbits) - 1;
    unsigned int s = q2_slot(key, tbits);
    while (true) {
        const unsigned long long prev = atomicCAS(hk + s, Q2_EMPTY, key);
        if (prev == Q2_EMPTY || prev == key) { atomicMax(hv + s, v); return; }
        s = (s + 1) & mask;
    }
}

__device__ __forceinline__ unsigned long long q2_hget(const unsigned long long* __restrict__ hk,
                                                      const unsigned long long* __restrict__ hv, int tbits,
                                                      unsigned long long key)
{
    const unsigned int mask = (1u << tbits) - 1;
    unsigned int s = q2_slot(key, tbits);
    while (true) {
        const unsigned long long k = hk[s];
        if (k == key) return hv[s];
        if (k == Q2_EMPTY) return 0;
        s = (s + 1) & mask;
    }
}

// pool_runs with the per-map-object maxima in the hash table
extern "C" __global__ void q2_pool_runs(const i64* __restrict__ skey, int n, int nq, i64* __restrict__ packed,
                                        unsigned long long* __restrict__ bestq, unsigned long long* __restrict__ hk,
                                        unsigned long long* __restrict__ hv, int tbits)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const i64 k = skey[i];
    packed[i] = -1;
    if (k == Q2_SENT || (i > 0 && skey[i - 1] == k)) return;
    int e = i + 1;
    while (e < n && skey[e] == k) ++e;
    const i64 g = k >> 56, q = (k >> 36) & 0xfffff, m = k & 0xfffffffffLL;
    const i64 pk = ((i64)(e - i) << 40) | ((1LL << 40) - 1 - ((q << 23) | m));   // q < 2^17, m < 2^23
    packed[i] = pk;
    atomicMax(bestq + g * nq + q, (unsigned long long)pk);
    q2_hmax(hk, hv, tbits, (unsigned long long)((g << 40) | m), (unsigned long long)pk);
}

// group_solve with the per-map-object maxima read from the hash table (q2_pool_runs); otherwise the same code
extern "C" __global__ void q2_group_solve(const i64* __restrict__ skey, const i64* __restrict__ packed,
                                          const unsigned long long* __restrict__ bestq,
                                          const unsigned long long* __restrict__ hk,
                                          const unsigned long long* __restrict__ hv, int tbits, int nsorted,
                                          const int* __restrict__ ngroups, const double* __restrict__ xq, int nq,
                                          const double* __restrict__ xm, int nm,
                                          const float* __restrict__ ox, const i64* __restrict__ oid,
                                          const i64* __restrict__ ostart, const i64* __restrict__ ocount,
                                          const i64* __restrict__ okeys, int nkeys,
                                          int onx, int ony, float olox, float oloy, float oc_inv, float orad,
                                          float orad2, float oinv_r2, double ocx, double ocy, double ocz,
                                          const double* __restrict__ radii, int nradii, double final_radius,
                                          double* __restrict__ out, int* __restrict__ matches)
{
    extern __shared__ char smem[];
    __shared__ double red[32];
    __shared__ double sh12[12];
    __shared__ int np_sh, nmatch_sh;
    const int g = blockIdx.x;
    if (g >= *ngroups) return;
    int* qi = (int*)smem;                         // pooled pairs (<= nq: one per query object)
    int* mi = qi + nq;
    int* mq = mi + nq;                            // map id matched by each query object
    long long* pk2 = (long long*)(mq + nq + ((3 * nq) & 1));
    unsigned char* use = (unsigned char*)(pk2 + nq);
    // range of the group in the sorted keys (the key of a non-member has group field 127)
    int lo = 0, hi = nsorted;
    while (lo < hi) { const int mid = (lo + hi) >> 1; if ((skey[mid] >> 56) < g) lo = mid + 1; else hi = mid; }
    const int a0 = lo;
    hi = nsorted;
    while (lo < hi) { const int mid = (lo + hi) >> 1; if ((skey[mid] >> 56) <= g) lo = mid + 1; else hi = mid; }
    const int a1 = lo;
    if (threadIdx.x == 0) { np_sh = 0; nmatch_sh = 0; }
    __syncthreads();
    // kept pairs: run starts whose packed value is the best of its query object and of its map object
    for (int i = a0 + threadIdx.x; i < a1; i += blockDim.x) {
        const i64 pk = packed[i];
        if (pk < 0) continue;
        const i64 k = skey[i];
        const int q = (int)((k >> 36) & 0xfffff), m = (int)(k & 0xfffffffffLL);
        if ((unsigned long long)pk == bestq[(i64)g * nq + q]
            && (unsigned long long)pk == q2_hget(hk, hv, tbits, (unsigned long long)(((i64)g << 40) | m))) {
            const int at = atomicAdd(&np_sh, 1);
            qi[at] = q; mi[at] = m;
        }
    }
    __syncthreads();
    const int np = np_sh;
    double R[9], t[3];
    int cnt;
    for (int i = threadIdx.x; i < np; i += blockDim.x) use[i] = 1;
    __syncthreads();
    block_fit(np, qi, mi, use, xq, xm, red, sh12, R, t, cnt);
    for (int k = 0; k < nradii; ++k) {
        block_select(np, qi, mi, xq, xm, R, t, radii[k], use);
        block_fit(np, qi, mi, use, xq, xm, red, sh12, R, t, cnt);
    }
    const int npair = cnt;
    double* o = out + 27 * (i64)g;
    if (threadIdx.x == 0) {
        o[0] = npair;
        for (int k = 0; k < 9; ++k) o[3 + k] = R[k];
        for (int k = 0; k < 3; ++k) o[12 + k] = t[k];
    }
    // ---- matches at the pooled pose (float32 as vote_ops.match_objects)
    const double tx = t[0] - ocx, ty = t[1] - ocy, tz = t[2] - ocz;
    for (int i = threadIdx.x; i < nq; i += blockDim.x) {
        const double ax = xq[3 * i], ay = xq[3 * i + 1], az = xq[3 * i + 2];
        const float px = (float)((R[0] * ax + R[1] * ay + R[2] * az) + tx);
        const float py = (float)((R[3] * ax + R[4] * ay + R[5] * az) + ty);
        const float pz = (float)((R[6] * ax + R[7] * ay + R[8] * az) + tz);
        const long long bx = (long long)floorf(__fmul_rn(__fsub_rn(__fsub_rn(px, orad), olox), oc_inv));
        const long long by = (long long)floorf(__fmul_rn(__fsub_rn(__fsub_rn(py, orad), oloy), oc_inv));
        long long best = 0x7fffffffffffffffLL;
        float bd = 0.f;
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
                    // (quantised distance, entry) as the reference's 20-bit packing, with 23 bits for the entry
                    const long long pk = ((long long)__fmul_rn(__fmul_rn(d2, oinv_r2), 1048575.f) << 23) | e;
                    if (pk < best) { best = pk; bd = d2; }
                }
            }
        }
        if (best != 0x7fffffffffffffffLL) {
            long long qz = (long long)__fmul_rn(__fmul_rn(bd, oinv_r2), 1048575.f);
            if (qz > 1048575) qz = 1048575;
            mq[i] = (int)oid[best & ((1LL << 23) - 1)];
            pk2[i] = (qz << 20) | i;
        } else mq[i] = -1;
    }
    __syncthreads();
    // closest query object per map object
    for (int i = threadIdx.x; i < nq; i += blockDim.x) {
        const int m = mq[i];
        if (m < 0) continue;
        bool win = true;
        for (int j = 0; j < nq && win; ++j)
            if (j != i && mq[j] == m && pk2[j] < pk2[i]) win = false;
        if (win) {
            const int at = atomicAdd(&nmatch_sh, 1);
            qi[at] = i; mi[at] = m;                      // the pooled pairs are no longer needed
        }
    }
    __syncthreads();
    const int nmatch = nmatch_sh;
    for (int i = threadIdx.x; i < nmatch; i += blockDim.x) {
        matches[2 * ((i64)g * nq + i)] = qi[i];
        matches[2 * ((i64)g * nq + i) + 1] = mi[i];
        use[i] = 1;
    }
    __syncthreads();
    // ---- output pose: fit on the matches, one pass within final_radius (used with >= 6 pairs)
    double Rf[9], tf[3];
    int nf;
    block_fit(nmatch, qi, mi, use, xq, xm, red, sh12, Rf, tf, nf);
    if (final_radius > 0) {
        double R2[9], t2[3];
        int n2;
        block_select(nmatch, qi, mi, xq, xm, Rf, tf, final_radius, use);
        block_fit(nmatch, qi, mi, use, xq, xm, red, sh12, R2, t2, n2);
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

// debug/test: R, t (Rt, 12 per candidate) and the gate of every candidate key by the code of the compact kernels
extern "C" __global__ void q2_fit_rt(const i64* __restrict__ cand, int n, const int* __restrict__ pool,
                                     const double* __restrict__ xq, Q2_TUP,
                                     const double* __restrict__ xm, double fit_radius, double* __restrict__ Rt,
                                     int* __restrict__ ok)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double R[9], t[3];
    ok[i] = q2_fit(cand[i], pool, xq, Q2_PASS, xm, fit_radius, R, t) ? 0 : -1;
    for (int k = 0; k < 9; ++k) Rt[12 * (i64)i + k] = R[k];
    for (int k = 0; k < 3; ++k) Rt[12 * (i64)i + 9 + k] = t[k];
}
