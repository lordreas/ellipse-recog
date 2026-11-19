// =============================================================================================
// Upright-free vote bins for the compact quads (docs/scale_vote3d.md). This file is compiled AFTER backend.cu in one
// module (gpu/vote3d.py), so a candidate's fit is the code of q2_fit (the code of fit_pairs, same flags) and today's bin
// is q2_bin. Nothing here is used unless a method sets the `vote3d` table.
//
// Parameters of a query in `lay` (doubles, see vote3d.py Layout):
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
#define PLD 8                      // lattice dimension + 1, at most (d <= 7)

__device__ __forceinline__ void v3_rf(const double (&R)[9], const double* __restrict__ lay, double (&B)[9])
{
    const double* F = lay + 16;
#pragma unroll
    for (int a = 0; a < 3; ++a)
#pragma unroll
        for (int b = 0; b < 3; ++b) B[3 * a + b] = R[3 * a] * F[b] + R[3 * a + 1] * F[3 + b] + R[3 * a + 2] * F[6 + b];
}

// Unit quaternion (w, x, y, z) of a rotation matrix (row-major), Shepperd's method: the largest of 4 q_k^2 is computed
// first, so the largest component is positive (sign rule of the bins: q and -q are one rotation). Returns its index.
__device__ int v3_quat(const double (&R)[9], double (&q)[4])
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
__device__ i64 v3_rotbin(const double (&q)[4], int n, double shift, int rb)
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
__device__ void v3_cellquat(int face, const double (&s)[3], double (&q)[4])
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

__device__ __forceinline__ i64 v3_field(double v, double origin, double cell, double shift, int bits)
{
    const i64 c = (i64)floor((v - origin) / cell + shift);
    return c & ((1LL << bits) - 1);                               // beyond the field: wraps (aliasing, see the doc)
}

// Bin key of grid g (shift 0 or 0.5 in every field). Mode 0: today's q2_bin (bit-identical keys); mode 1: x, y, [z],
// face, three rotation indices.
__device__ i64 v3_key(const double (&R)[9], const double (&t)[3], int g, const double* __restrict__ lay)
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
__device__ void v3_decode(i64 key, const double* __restrict__ lay, i64 (&tr)[3], int& face, int (&r)[3])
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

// Bin key of grid g of every candidate (q2_bins with the bins of `lay`): the sentinel when it fails the residual gate,
// or when an earlier ordering of the same query tuple with the same map quad (twin) passes the gate and has the same key.
extern "C" __global__ void v3_bins(const i64* __restrict__ cand, const int* __restrict__ twin, int n,
                                   const int* __restrict__ pool, const double* __restrict__ xq, Q2_TUP,
                                   const double* __restrict__ xm, double fit_radius, const double* __restrict__ lay,
                                   int g, i64* __restrict__ keys, unsigned long long* __restrict__ nfits)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const i64 c = cand[i];
    double R[9], t[3];
    i64 key = V3_SENT;
    if (q2_fit(c, pool, xq, Q2_PASS, xm, fit_radius, R, t)) {
        if (g == 0) atomicAdd(nfits, 1ULL);
        key = v3_key(R, t, g, lay);
        int mask = twin ? twin[i] : 0;
        const int o = (int)((c >> 32) % 24);
        while (mask) {
            const int k = __ffs(mask) - 1;
            mask &= mask - 1;
            double R2[9], t2[3];
            if (q2_fit(c - ((i64)(o - k) << 32), pool, xq, Q2_PASS, xm, fit_radius, R2, t2)
                && v3_key(R2, t2, g, lay) == key) { key = V3_SENT; break; }
        }
    }
    keys[i] = key;
}

// Frame of the bins for rot_frame = "query": the frame of the first query tuple (largest span; objects in index order)
// u = b - a, v = the part of c - a (or d - a) normal to u, w = u x v, as the columns of F. Turns with the query.
extern "C" __global__ void v3_frame(const double* __restrict__ xq, const int* __restrict__ pool,
                                    const int* __restrict__ ntup, double* __restrict__ lay)
{
    if (blockIdx.x || threadIdx.x) return;
    double* F = lay + 16;
    for (int k = 0; k < 9; ++k) F[k] = (k % 4) == 0;
    if (*ntup <= 0) return;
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

// Two bins are one place (greedy group choice): mode 0 the rule of q2_choose; mode 1 the same rule per field (centres
// less than one bin apart in x, y, [z], and the same face with rotation centres less than one cell apart in each of
// the three cube coordinates: overlapping cells of the two shifted grids, or the same cell).
__device__ void v3_centre(i64 key, int grid, const double* __restrict__ lay, double (&c)[6], int& face)
{
    const double shift = grid ? 0.5 : 0.0;
    i64 tr[3];
    int r[3];
    v3_decode(key, lay, tr, face, r);
    c[0] = ((double)tr[0] - shift + 0.5) * lay[3];
    c[1] = ((double)tr[1] - shift + 0.5) * lay[3];
    c[2] = lay[7] > 0 ? ((double)tr[2] - shift + 0.5) * lay[4] : 0.0;
    const int n = (int)lay[9];
    for (int k = 0; k < 3; ++k) c[3 + k] = ((double)r[k] - shift + 0.5) * (2.0 / n) - 1.0;   // cube coordinate s
}

extern "C" __global__ void v3_choose2(const i64* __restrict__ v0, const i64* __restrict__ i0, int n0,
                                      const i64* __restrict__ v1, const i64* __restrict__ i1, int n1,
                                      const i64* __restrict__ ub0, const i64* __restrict__ ub1, int groups,
                                      const double* __restrict__ lay, i64* __restrict__ gkey, i64* __restrict__ gvotes,
                                      int* __restrict__ ngroups)
{
    if (blockIdx.x || threadIdx.x) return;
    const int mode = (int)lay[11];
    const double two_pi = 2 * 3.141592653589793;
    const double cell = lay[3], yaw_step = lay[12], zc = lay[4], sc = 2.0 / lay[9];
    double kc[64][6];
    int kf[64];
    i64 kb[64], kv[64];
    int nk = 0, a = 0, b = 0;
    while ((a < n0 || b < n1) && nk < groups) {
        const bool from0 = b >= n1 || (a < n0 && v0[a] >= v1[b]);
        const i64 v = from0 ? v0[a] : v1[b];
        const i64 full = from0 ? ub0[i0[a]] : ub1[i1[b]];
        const double shift = from0 ? 0.0 : 0.5;
        if (from0) ++a; else ++b;
        double c[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        int f = 0;
        if (mode == 0) {                              // q2_choose, operation by operation
            const i64 key = full & ~(1LL << 62);
            const i64 kx = (key >> 32) - (1LL << 22), ky = ((key >> 8) & 0xffffff) - (1LL << 22), ka = key & 0xff;
            c[0] = ((double)kx - shift + 0.5) * cell; c[1] = ((double)ky - shift + 0.5) * cell;
            c[2] = ((double)ka - shift + 0.5) * yaw_step;
        } else {
            v3_centre(full, from0 ? 0 : 1, lay, c, f);
        }
        bool ok = true;
        for (int j = 0; j < nk && ok; ++j) {
            const double d0 = fabs(c[0] - kc[j][0]), d1 = fabs(c[1] - kc[j][1]);
            if (mode == 0) {
                double d2 = fabs(c[2] - kc[j][2]);
                d2 = fmin(d2, two_pi - d2);
                if (d0 < cell - 1e-9 && d1 < cell - 1e-9 && d2 < yaw_step - 1e-9) ok = false;
            } else {
                bool same = d0 < cell - 1e-9 && d1 < cell - 1e-9 && f == kf[j];
                if (zc > 0) same = same && fabs(c[2] - kc[j][2]) < zc - 1e-9;
                for (int k = 3; k < 6; ++k) same = same && fabs(c[k] - kc[j][k]) < sc - 1e-9;
                if (same) ok = false;
            }
        }
        if (ok) {
            for (int k = 0; k < 6; ++k) kc[nk][k] = c[k];
            kf[nk] = f; kb[nk] = full; kv[nk] = v; ++nk;
        }
    }
    for (int j = 0; j < nk; ++j) { gkey[j] = kb[j]; gvotes[j] = kv[j]; }
    *ngroups = nk;
}

// Neighbour sums (mode 1, one grid): one block per top bin. The 3^d neighbour bins (x, y, [z] +-1 cell; rotation +-1
// cell per cube coordinate; a neighbour cell beyond the face border is the cell of the next face that holds its centre)
// are sorted and made unique in shared memory, their votes are read by binary search in the unique bins `ub` (sorted)
// and summed. Output: per top bin a row of S keys (S = 256 for 3^5, 1024 for 3^6 neighbours): the sorted unique
// neighbour keys, then the sentinel; their number and the summed votes.
extern "C" __global__ void v3_nbsum(const i64* __restrict__ tidx, int ntop, const i64* __restrict__ ub,
                                    const i64* __restrict__ votes, int u, const double* __restrict__ lay, int S,
                                    i64* __restrict__ nbk, int* __restrict__ nbn, i64* __restrict__ nbv)
{
    __shared__ i64 sk[1024];
    __shared__ int pos[1024];
    __shared__ unsigned long long ssum;
    const int j = blockIdx.x;
    if (j >= ntop) return;
    const int bx = (int)lay[5], by = (int)lay[6], bz = (int)lay[7], rb = (int)lay[8], n = (int)lay[9];
    const int dims = bz ? 6 : 5;
    int NB = 1;
    for (int k = 0; k < dims; ++k) NB *= 3;
    const i64 key = ub[tidx[j]];
    i64 tr[3];
    int face, r[3];
    v3_decode(key, lay, tr, face, r);
    for (int e = threadIdx.x; e < S; e += blockDim.x) {
        i64 nk = V3_SENT;
        if (e < NB) {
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
            nk = nx;
            nk = (nk << by) | ny;
            if (bz) nk = (nk << bz) | nz;
            nk = (nk << (2 + 3 * rb)) | rot;
        }
        sk[e] = nk;
    }
    if (threadIdx.x == 0) ssum = 0;
    __syncthreads();
    for (int size = 2; size <= S; size <<= 1)                 // bitonic sort of the S keys
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int e = threadIdx.x; e < S; e += blockDim.x) {
                const int p = e ^ stride;
                if (p > e) {
                    const bool up = (e & size) == 0;
                    const i64 x = sk[e], y = sk[p];
                    if ((x > y) == up) { sk[e] = y; sk[p] = x; }
                }
            }
            __syncthreads();
        }
    for (int e = threadIdx.x; e < S; e += blockDim.x) {
        const i64 k = sk[e];
        const bool first = k != V3_SENT && (e == 0 || sk[e - 1] != k);
        pos[e] = first;
        if (first) {
            int lo = 0, hi = u;
            while (lo < hi) { const int mid = (lo + hi) >> 1; if (ub[mid] < k) lo = mid + 1; else hi = mid; }
            if (lo < u && ub[lo] == k) atomicAdd(&ssum, (unsigned long long)votes[lo]);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {                                   // compaction: unique keys first
        int c = 0;
        for (int e = 0; e < S; ++e) { const int v = pos[e]; pos[e] = c; c += v; }
        nbn[j] = c;
        nbv[j] = (i64)ssum;
    }
    __syncthreads();
    i64* row = nbk + (i64)j * S;
    for (int e = threadIdx.x; e < S; e += blockDim.x) row[e] = V3_SENT;
    __syncthreads();
    for (int e = threadIdx.x; e < S; e += blockDim.x) {
        const i64 k = sk[e];
        if (k != V3_SENT && (e == 0 || sk[e - 1] != k)) row[pos[e]] = k;
    }
}

// membership of a key in a row of nbk (sorted unique keys, then the sentinel): binary search
__device__ __forceinline__ bool v3_inrow(const i64* __restrict__ row, int S, i64 key)
{
    int lo = 0, hi = S;
    while (lo < hi) { const int mid = (lo + hi) >> 1; if (row[mid] < key) lo = mid + 1; else hi = mid; }
    return lo < S && row[lo] == key;
}

// Greedy choice on the neighbour sums (one thread): the top bins in `order` (their sums descending, ties in the raw
// order; torch.sort, stable), a bin is skipped when it lies in the neighbourhood of a chosen one. Writes the row of each
// group (gidx), the group votes (the sum) and the number of groups.
extern "C" __global__ void v3_nbchoose(const i64* __restrict__ ub, const i64* __restrict__ tidx,
                                       const i64* __restrict__ nbv, const i64* __restrict__ order, int ntop,
                                       const i64* __restrict__ nbk, int S, int groups, i64* __restrict__ gidx,
                                       i64* __restrict__ gvotes, int* __restrict__ ngroups)
{
    if (blockIdx.x || threadIdx.x) return;
    int nk = 0;
    for (int i = 0; i < ntop && nk < groups; ++i) {
        const i64 jj = order[i];
        const i64 key = ub[tidx[jj]];
        bool ok = true;
        for (int g = 0; g < nk && ok; ++g) if (v3_inrow(nbk + gidx[g] * S, S, key)) ok = false;
        if (ok) { gidx[nk] = jj; gvotes[nk] = nbv[jj]; ++nk; }
    }
    *ngroups = nk;
}

// =============================================================================================
// permutohedral lattice (Adams, Baek, Davis 2010): a candidate's position p (d numbers in bin units: x, y, [z], the
// quaternion / qs) is elevated onto the hyperplane of R^(d+1) (orthonormal basis times alpha), the enclosing simplex is
// found (closest remainder-0 point, ranks of the differences) and the vote goes to its d+1 vertices with barycentric
// weights. A vertex is a hash of its first d integer coordinates (64 bits, top two bits clear).
// =============================================================================================
__device__ __forceinline__ unsigned long long pl_mix(unsigned long long z)
{
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// vertices (hash) and weights of the simplex that holds p; coordinates of vertex r in crd[r] when crd != nullptr
__device__ void pl_simplex(const double (&p)[PLD], int d, double alpha, i64 (&hk)[PLD], double (&w)[PLD],
                           long long (*crd)[PLD])
{
    const int D1 = d + 1;
    double x[PLD];
    for (int j = 0; j < D1; ++j) x[j] = 0.0;
    for (int i = 0; i < d; ++i) {                     // orthonormal basis of the hyperplane sum = 0
        const double c = alpha * p[i] / sqrt((double)(i + 1) * (double)(i + 2));
        for (int j = 0; j <= i; ++j) x[j] += c;
        x[i + 1] -= (double)(i + 1) * c;
    }
    long long gr[PLD];
    int rank[PLD];
    long long sum = 0;
    for (int j = 0; j < D1; ++j) {
        const double v = x[j] / D1;
        const double up = ceil(v) * D1, dn = floor(v) * D1;
        gr[j] = (long long)((up - x[j] < x[j] - dn) ? up : dn);
        sum += gr[j];
        rank[j] = 0;
    }
    const int s = (int)(sum / D1);
    for (int i = 0; i < d; ++i)
        for (int j = i + 1; j < D1; ++j) {
            if (x[i] - gr[i] < x[j] - gr[j]) rank[i]++; else rank[j]++;
        }
    if (s > 0) {
        for (int j = 0; j < D1; ++j) {
            if (rank[j] >= D1 - s) { gr[j] -= D1; rank[j] += s - D1; } else rank[j] += s;
        }
    } else if (s < 0) {
        for (int j = 0; j < D1; ++j) {
            if (rank[j] < -s) { gr[j] += D1; rank[j] += D1 + s; } else rank[j] += s;
        }
    }
    double b[PLD + 1];
    for (int j = 0; j <= D1; ++j) b[j] = 0.0;
    for (int j = 0; j < D1; ++j) {
        const double v = (x[j] - (double)gr[j]) / D1;
        b[d - rank[j]] += v;
        b[D1 - rank[j]] -= v;
    }
    b[0] += 1.0 + b[D1];
    for (int r = 0; r < D1; ++r) {
        unsigned long long h = 0x243F6A8885A308D3ULL;
        for (int j = 0; j < D1; ++j) {
            const long long c = gr[j] + ((rank[j] <= d - r) ? r : r - D1);
            if (crd) crd[r][j] = c;
            if (j < d) h = pl_mix(h ^ (unsigned long long)c);
        }
        hk[r] = (i64)(h >> 2);
        w[r] = b[r];
    }
}

// position of a candidate in bin units (mode 2): x, y, [z] relative to the origin, quaternion of R F times sign / qs
__device__ int pl_pos(const double (&R)[9], const double (&t)[3], const double* __restrict__ lay, int sign,
                      double (&p)[PLD])
{
    double B[9], q[4];
    v3_rf(R, lay, B);
    v3_quat(B, q);
    int d = 0;
    p[d++] = (t[0] - lay[0]) / lay[3];
    p[d++] = (t[1] - lay[1]) / lay[3];
    if (lay[4] > 0) p[d++] = (t[2] - lay[2]) / lay[4];
    for (int k = 0; k < 4; ++k) p[d++] = sign * q[k] / lay[15];
    for (int k = d; k < PLD; ++k) p[k] = 0.0;
    return d;
}

// all 2 (d + 1) vertices of a candidate (both lifts q and -q: the double cover of the rotations, so no sign rule cuts
// a cluster) and their weights
__device__ int pl_verts(const double (&R)[9], const double (&t)[3], const double* __restrict__ lay, i64 (&hk)[2 * PLD],
                        double (&w)[2 * PLD])
{
    int d = 0;
    for (int sgn = 0; sgn < 2; ++sgn) {
        double p[PLD];
        i64 h[PLD];
        double ww[PLD];
        d = pl_pos(R, t, lay, sgn ? -1 : 1, p);
        pl_simplex(p, d, lay[14], h, ww, nullptr);
        for (int r = 0; r <= d; ++r) { hk[sgn * (d + 1) + r] = h[r]; w[sgn * (d + 1) + r] = ww[r]; }
    }
    return 2 * (d + 1);
}

// Splat of every candidate: E = 2 (d + 1) entries (vertex hash, integer weight = round(w 2^20)); the sentinel for a
// candidate that fails the gate and for a vertex that an earlier twin (same query tuple and map quad) passing the
// gate also touches (one vote per distinct pair and vertex, as the bins).
extern "C" __global__ void pl_splat(const i64* __restrict__ cand, const int* __restrict__ twin, int n,
                                    const int* __restrict__ pool, const double* __restrict__ xq, Q2_TUP,
                                    const double* __restrict__ xm, double fit_radius, const double* __restrict__ lay,
                                    int E, i64* __restrict__ keys, i64* __restrict__ wts,
                                    unsigned long long* __restrict__ nfits)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const i64 c = cand[i];
    double R[9], t[3];
    i64 hk[2 * PLD];
    double w[2 * PLD];
    bool ok = q2_fit(c, pool, xq, Q2_PASS, xm, fit_radius, R, t);
    if (ok) {
        atomicAdd(nfits, 1ULL);
        pl_verts(R, t, lay, hk, w);
        int mask = twin ? twin[i] : 0;
        const int o = (int)((c >> 32) % 24);
        while (mask) {
            const int k = __ffs(mask) - 1;
            mask &= mask - 1;
            double R2[9], t2[3];
            if (!q2_fit(c - ((i64)(o - k) << 32), pool, xq, Q2_PASS, xm, fit_radius, R2, t2)) continue;
            i64 h2[2 * PLD];
            double w2[2 * PLD];
            pl_verts(R2, t2, lay, h2, w2);
            for (int a = 0; a < E; ++a)
                for (int b = 0; b < E; ++b) if (hk[a] == h2[b]) { w[a] = 0.0; break; }
        }
    }
    for (int a = 0; a < E; ++a) {
        const i64 wi = ok ? (i64)llround(w[a] * 1048576.0) : 0;
        keys[(i64)i * E + a] = wi > 0 ? hk[a] : V3_SENT;
        wts[(i64)i * E + a] = wi > 0 ? wi : 0;
    }
}

// run starts of the sorted vertex keys (sentinel excluded)
extern "C" __global__ void pl_flags(const i64* __restrict__ s, int n, int* __restrict__ flags)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) flags[i] = s[i] != V3_SENT && (i == 0 || s[i] != s[i - 1]);
}

// unique vertex keys and their summed integer weights (deterministic: integer atomics)
extern "C" __global__ void pl_sum(const i64* __restrict__ s, const i64* __restrict__ order, const i64* __restrict__ wts,
                                  const int* __restrict__ flags, const i64* __restrict__ cum, int n,
                                  i64* __restrict__ ub, unsigned long long* __restrict__ votes)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || s[i] == V3_SENT) return;
    const i64 r = cum[i] - 1;
    if (flags[i]) ub[r] = s[i];
    atomicAdd(votes + r, (unsigned long long)wts[order[i]]);
}

// input-space position (bin units) of the top vertices: every candidate that touches one writes its decoded position
// (all writers write the same value). tsort: the top keys sorted, tpos: their rank in the top list.
extern "C" __global__ void pl_locate(const i64* __restrict__ cand, int n, const int* __restrict__ pool,
                                     const double* __restrict__ xq, Q2_TUP, const double* __restrict__ xm,
                                     double fit_radius, const double* __restrict__ lay, const i64* __restrict__ tsort,
                                     const i64* __restrict__ tpos, int ntop, double* __restrict__ vpos)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double R[9], t[3];
    if (!q2_fit(cand[i], pool, xq, Q2_PASS, xm, fit_radius, R, t)) return;
    const double alpha = lay[14];
    for (int sgn = 0; sgn < 2; ++sgn) {
        double p[PLD], w[PLD];
        i64 h[PLD];
        long long crd[PLD][PLD];
        const int d = pl_pos(R, t, lay, sgn ? -1 : 1, p);
        pl_simplex(p, d, alpha, h, w, crd);
        for (int r = 0; r <= d; ++r) {
            int lo = 0, hi = ntop;
            while (lo < hi) { const int mid = (lo + hi) >> 1; if (tsort[mid] < h[r]) lo = mid + 1; else hi = mid; }
            if (lo >= ntop || tsort[lo] != h[r]) continue;
            const i64 j = tpos[lo];
            for (int k = 0; k < d; ++k) {             // p_k = (1 / alpha) e_k . vertex
                double s = 0.0;
                for (int m = 0; m <= k; ++m) s += (double)crd[r][m];
                s -= (double)(k + 1) * (double)crd[r][k + 1];
                vpos[j * PLD + k] = s / (sqrt((double)(k + 1) * (double)(k + 2)) * alpha);
            }
        }
    }
}

// greedy choice on the top vertices (votes descending, as torch.topk): a vertex is skipped when it lies within one bin
// of a chosen vertex in x, y, [z] and within rot_step in rotation (angle of the normalised quaternion parts, q and -q
// one rotation). One thread.
extern "C" __global__ void pl_choose(const i64* __restrict__ tv, const i64* __restrict__ tidx, int ntop,
                                     const i64* __restrict__ ub, const double* __restrict__ vpos, int groups,
                                     const double* __restrict__ lay, i64* __restrict__ gkey, i64* __restrict__ gvotes,
                                     int* __restrict__ ngroups)
{
    if (blockIdx.x || threadIdx.x) return;
    const int nt = lay[4] > 0 ? 3 : 2;
    const double cmin = cos(0.5 * lay[10]);           // |q1 . q2| > cos(angle / 2)
    int chosen[64];
    int nk = 0;
    for (int i = 0; i < ntop && nk < groups; ++i) {
        const double* p = vpos + (i64)i * PLD;
        if (!(p[0] == p[0])) continue;                // position not found (cannot happen; guard)
        double qa[4], na = 0.0;
        for (int k = 0; k < 4; ++k) { qa[k] = p[nt + k]; na += qa[k] * qa[k]; }
        na = sqrt(fmax(na, 1e-300));
        bool ok = true;
        for (int g = 0; g < nk && ok; ++g) {
            const double* o = vpos + (i64)chosen[g] * PLD;
            bool same = true;
            for (int k = 0; k < nt; ++k) same = same && fabs(p[k] - o[k]) < 1.0 - 1e-9;
            double dot = 0.0, nb = 0.0;
            for (int k = 0; k < 4; ++k) { dot += qa[k] * o[nt + k]; nb += o[nt + k] * o[nt + k]; }
            same = same && fabs(dot) / (na * sqrt(fmax(nb, 1e-300))) > cmin;
            if (same) ok = false;
        }
        if (ok) chosen[nk++] = i;
    }
    for (int g = 0; g < nk; ++g) { gkey[g] = ub[tidx[chosen[g]]]; gvotes[g] = tv[chosen[g]]; }
    *ngroups = nk;
}

// =============================================================================================
// members of the chosen groups (q2_members with the bins of `lay`): sel 0 two grids (grid 1 first, as q2_members),
// sel 1 neighbour rows (first group whose neighbourhood holds the grid-0 bin), sel 2 lattice vertices (first group whose
// vertex the candidate touches). Rotation gate (Rp != nullptr): a member is kept only if trace(Rp[g]^T R) >= cgate,
// i.e. its rotation lies within the gate angle of the group's pooled rotation. gid (diagnosis, optional): the group of
// every candidate (-1 none, -2 removed by the gate, -3 fails the residual gate).
// =============================================================================================
extern "C" __global__ void v3_members(const i64* __restrict__ cand, int n, const int* __restrict__ pool,
                                      const double* __restrict__ xq, Q2_TUP, const double* __restrict__ xm,
                                      double fit_radius, const double* __restrict__ lay, int sel,
                                      const i64* __restrict__ gkey, const int* __restrict__ ngroups,
                                      const i64* __restrict__ nbk, const i64* __restrict__ gidx,
                                      const double* __restrict__ Rp, double cgate, i64* __restrict__ mkey,
                                      unsigned int* __restrict__ cnt, unsigned int capacity, int* __restrict__ gid)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const i64 c = cand[i];
    double R[9], t[3];
    if (!q2_fit(c, pool, xq, Q2_PASS, xm, fit_radius, R, t)) { if (gid) gid[i] = -3; return; }
    const int G = *ngroups;
    int g = -1;
    if (sel == 0) {
        const i64 b0 = v3_key(R, t, 0, lay), b1 = v3_key(R, t, 1, lay);
        int g0 = -1, g1 = -1;
        for (int j = 0; j < G; ++j) {
            if (gkey[j] == b1) g1 = j;
            if (gkey[j] == b0) g0 = j;
        }
        g = g1 >= 0 ? g1 : g0;
    } else if (sel == 1) {
        const i64 b0 = v3_key(R, t, 0, lay);
        const int S = lay[7] > 0 ? 1024 : 256;
        for (int j = 0; j < G && g < 0; ++j) if (v3_inrow(nbk + gidx[j] * S, S, b0)) g = j;
    } else {
        i64 hk[2 * PLD];
        double w[2 * PLD];
        const int E = pl_verts(R, t, lay, hk, w);
        for (int j = 0; j < G && g < 0; ++j)
            for (int a = 0; a < E; ++a) if (hk[a] == gkey[j]) { g = j; break; }
    }
    if (g < 0) { if (gid) gid[i] = -1; return; }
    if (Rp) {
        double tr = 0.0;
        for (int k = 0; k < 9; ++k) tr += Rp[9 * g + k] * R[k];
        if (tr < cgate) { if (gid) gid[i] = -2; return; }
    }
    if (gid) gid[i] = g;
    const unsigned int at = atomicAdd(cnt, 4u);
    if (at + 4 > capacity) return;
    const int slot = (int)(c >> 32), row = (int)(c & 0xffffffffLL), tt = slot / 24, o = slot % 24;
    int mv[4];
    q2_objs(Q2_PASS, row, mv);
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        const i64 q = pool[4 * tt + PERM[o][a]], m = mv[a];
        mkey[at + a] = ((i64)g << 56) | (q << 36) | m;
    }
}

// diagnosis: R, t and the gate of every candidate (q2_fit_rt), its four query objects and four map objects
extern "C" __global__ void v3_diag(const i64* __restrict__ cand, int n, const int* __restrict__ pool,
                                   const double* __restrict__ xq, Q2_TUP, const double* __restrict__ xm,
                                   double fit_radius, double* __restrict__ Rt, int* __restrict__ ok,
                                   int* __restrict__ qv, int* __restrict__ mv)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const i64 c = cand[i];
    double R[9], t[3];
    ok[i] = q2_fit(c, pool, xq, Q2_PASS, xm, fit_radius, R, t) ? 1 : 0;
    for (int k = 0; k < 9; ++k) Rt[12 * (i64)i + k] = R[k];
    for (int k = 0; k < 3; ++k) Rt[12 * (i64)i + 9 + k] = t[k];
    const int slot = (int)(c >> 32), row = (int)(c & 0xffffffffLL), tt = slot / 24, o = slot % 24;
    int m[4];
    q2_objs(Q2_PASS, row, m);
    for (int a = 0; a < 4; ++a) { qv[4 * (i64)i + a] = pool[4 * tt + PERM[o][a]]; mv[4 * (i64)i + a] = m[a]; }
}

// shift_counts of triples.cu (one block per shift) with shifts in 3D (S, 3): the count of the query at (R, t + shift),
// for the 6-DoF form of the local term of the decision (variant `decision6`)
extern "C" __global__ void v3_shift_counts(const double* __restrict__ Rt, const double* __restrict__ shifts, int nshift,
                                           const double* __restrict__ xq, int nq,
                                           const float* __restrict__ ox, const i64* __restrict__ oid,
                                           const i64* __restrict__ ostart, const i64* __restrict__ ocount,
                                           const i64* __restrict__ okeys, int nkeys,
                                           int onx, int ony, float olox, float oloy, float oc_inv, float orad,
                                           float orad2, float oinv_r2, double ocx, double ocy, double ocz,
                                           int* __restrict__ out)
{
    extern __shared__ char smem[];
    __shared__ int wcount[32];
    const int sidx = blockIdx.x;
    if (sidx >= nshift) return;
    int* mq = (int*)smem;
    long long* pk2 = (long long*)(mq + nq + (nq & 1));
    double R[9];
#pragma unroll
    for (int k = 0; k < 9; ++k) R[k] = Rt[k];
    const double t0 = Rt[9] + shifts[3 * sidx], t1 = Rt[10] + shifts[3 * sidx + 1], t2 = Rt[11] + shifts[3 * sidx + 2];
    const double tx = t0 - ocx, ty = t1 - ocy, tz = t2 - ocz;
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
    int base = 0;
    {
        const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
        for (int r0 = 0; r0 < nq; r0 += blockDim.x) {
            const int i = r0 + threadIdx.x;
            bool win = false;
            if (i < nq) {
                const int m = mq[i];
                if (m >= 0) {
                    win = true;
                    for (int j = 0; j < nq && win; ++j)
                        if (j != i && mq[j] == m && pk2[j] < pk2[i]) win = false;
                }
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
