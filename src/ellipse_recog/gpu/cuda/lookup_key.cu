// Lookup with an attribute key (option of 2026-11-24, off by default; gpu/attr_key.py, docs/sat_key.md). Loaded by
// ../attr_key.py after item_math.cuh, tup.cuh and lookup_inplace.cu (it reuses hit, load_probe, put and ip_cut).
//
// Every map tuple carries K attribute numbers as 8-bit codes (4 per 32-bit word, (ceil(K / 4), M) words; code 255 = no
// value); every
// probe carries, per number, the range of codes it accepts (lo, hi; circular when lo > hi; or all). A map tuple is a
// candidate iff it passes the radius test of lookup_inplace.cu AND every code lies in the probe's range. The code
// loads and the descriptor loads of an entry do not depend on each other (no short circuit), so a step of 32 entries
// waits for one round of loads.
//
// Two layouts:
// - SUB = 0 (ak_count / ak_write <D, FMT, 0>): the reference grid of lookup_inplace.cu (cells of 2 x radius, one warp
//   per (probe, cell offset), entries in layout order). The pairs come in the reference order restricted to the pairs
//   that pass the key, so a cap keeps the first cap such pairs.
// - keyed sub-cells (SUB = 1): the sub-cells of lookup_inplace.cu (1 x radius), and inside each sub-cell the entries
//   sorted by a coarse cell of key number 0 (NKC cells over its 255 codes, cell NKC = no value). A probe reads, per
//   sub-cell within the radius, only the coarse cells of its range of number 0 (at most two runs: the range and the
//   no-value cell; with wrap [0, hi] and [lo, NKC]). The entries it skips cannot pass the key, so the pairs are the
//   same as with SUB = 0; their order is (bucket, sub-cell, coarse cell, entry).
//
// Twin masks (nper > 0) count an earlier ordering only if it passes the key too (an ordering that fails the key is not
// a candidate).

#define AK_MAX 12           // numbers per tuple (template parameter KN of the kernels, 1 to AK_MAX)
#define AK_ALL 0x10000

// per-probe code ranges of the K numbers: r = lo | hi << 8, or AK_ALL (no test of this number). The codes are loaded
// first (independent loads), then compared.
template <int KN>
__device__ __forceinline__ bool ak_pass(const unsigned char* __restrict__ codes, i64 M, i64 e, const int (&rng)[KN])
{
    constexpr int NW = (KN + 3) / 4;               // codes packed 4 per 32-bit word: (NW, M) words, byte k % 4 of word k / 4
    unsigned w[NW];
#pragma unroll
    for (int j = 0; j < NW; ++j) w[j] = __ldg((const unsigned*)codes + (i64)j * M + e);
    bool ok = true;
#pragma unroll
    for (int k = 0; k < KN; ++k) {
        const int c = (int)((w[k >> 2] >> (8 * (k & 3))) & 255u);
        const int lo = rng[k] & 255, hi = (rng[k] >> 8) & 255;
        const bool in = (rng[k] & AK_ALL) || c == 255 || (lo <= hi ? (c >= lo && c <= hi) : (c >= lo || c <= hi));
        ok &= in;
    }
    return ok;
}

template <int KN>
__device__ __forceinline__ void ak_load(const int* __restrict__ qr, int p, int (&rng)[KN])
{
#pragma unroll
    for (int k = 0; k < KN; ++k) rng[k] = qr[(i64)KN * p + k];
}

// twin mask (twin_bits of lookup_inplace.cu) with the key: an earlier ordering counts if it is a good probe, passes the
// key and hits the map tuple
template <int D, int FMT, int KN>
__device__ __forceinline__ i64 ak_twin_bits(int nper, int p, i64 e, const double* __restrict__ q, int W,
                                            const unsigned char* __restrict__ qgood, const float* __restrict__ proj,
                                            const void* __restrict__ store, i64 M, const float* __restrict__ dpar,
                                            float r2, const double* __restrict__ xm, const Tup& tup,
                                            const unsigned char* __restrict__ codes, int K, const int* __restrict__ qr)
{
    if (nper <= 0) return 0;
    const int o = p % nper, p0 = p - o;
    i64 mask = 0;
    const float corner[D] = {};
    for (int k = 0; k < o; ++k) {
        if (!qgood[p0 + k]) continue;
        int rng[KN];
        ak_load<KN>(qr, p0 + k, rng);
        if (!ak_pass<KN>(codes, M, e, rng)) continue;
        float q2[D];
        load_probe<D>(q, W, proj, p0 + k, q2);
        if (hit<D, FMT>(store, M, e, q2, dpar, corner, 0.f, r2, xm, tup, proj)) mask |= 1LL << k;
    }
    return mask;
}

// the entries [st, st + n) of one run: key test and radius test, count (and write) the hits
template <int D, int FMT, int KN, int WRITE>
__device__ __forceinline__ void ak_run(int st, int n, int p, const float (&qf)[D], const int (&rng)[KN],
                                       const double* __restrict__ q, int W, const unsigned char* __restrict__ qgood,
                                       const float* __restrict__ proj, const void* __restrict__ store, i64 M,
                                       const float* __restrict__ dpar, float r2, const double* __restrict__ xm,
                                       const Tup& tup, const unsigned char* __restrict__ codes, int K,
                                       const int* __restrict__ qr, int& n_hit, i64 base_out, i64* __restrict__ out,
                                       int nper)
{
    const int lane = threadIdx.x & 31;
    const unsigned lt = (1u << lane) - 1;
    const float corner[D] = {};
    for (int e0 = 0; e0 < n; e0 += 32) {
        const int e = e0 + lane;
        bool h = false;
        if (e < n) {
            const bool kp = ak_pass<KN>(codes, M, (i64)st + e, rng);
            const bool hh = hit<D, FMT>(store, M, (i64)st + e, qf, dpar, corner, 0.f, r2, xm, tup, proj);
            h = kp & hh;
        }
        const unsigned msk = __ballot_sync(FULL, h);
        if (WRITE && h) {
            const i64 at = base_out + n_hit + __popc(msk & lt);
            put(out, nullptr, at, ((i64)p << 32) | (i64)(st + e),
                ak_twin_bits<D, FMT, KN>(nper, p, (i64)st + e, q, W, qgood, proj, store, M, dpar, r2, xm, tup, codes, K,
                                     qr));
        }
        n_hit += __popc(msk);
    }
}

// ---- SUB = 0: ip_pass of lookup_inplace.cu with the key test --------------------------------------------------------
template <int D, int FMT, int KN, int WRITE>
__device__ void ak_pass_all(const double* __restrict__ q, int W, const unsigned char* __restrict__ qgood, int P,
                            const float* __restrict__ proj, const void* __restrict__ store, i64 M,
                            const float* __restrict__ dpar, const i64* __restrict__ ukeys,
                            const int* __restrict__ cstart, Geo g, const double* __restrict__ xm, const Tup tup,
                            const unsigned char* __restrict__ codes, int K, const int* __restrict__ qr,
                            int* __restrict__ counts, const i64* __restrict__ cum, i64 limit, i64* __restrict__ out,
                            int nper)
{
    constexpr int NO = 1 << D;
    const int lane = threadIdx.x & 31;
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
            load_probe<D>(q, W, proj, p, qf);
            i64 key = 0, cidx[D];
            bool in = true;
            double box2 = 0.0;
            bucket_cell<D>(qf, o, g, side, cidx, key, in, box2);
            int pos = -1;
            if (in && box2 <= g.reach2) find_cell(ukeys, g, key, pos);
            if (pos >= 0) {
                int rng[KN];
                ak_load<KN>(qr, p, rng);
                const int st = cstart[pos], n = cstart[pos + 1] - st;
                ak_run<D, FMT, KN, WRITE>(st, n, p, qf, rng, q, W, qgood, proj, store, M, dpar, g.r2, xm, tup, codes, K, qr,
                                      n_hit, base_out, out, nper);
            }
        }
        if (!WRITE && lane == 0) counts[item] = n_hit;
    }
}

// ---- keyed sub-cells --------------------------------------------------------------------------------------------
// coarse cell of a code of number 0 (NKC cells over the 255 codes; NKC = no value)
__device__ __forceinline__ int ak_coarse(int c, int nkc) { return c == 255 ? nkc : (c * nkc) / 255; }

template <int D, int FMT, int KN, int WRITE>
__device__ void ak_pass_sub(const double* __restrict__ q, int W, const unsigned char* __restrict__ qgood, int P,
                            const float* __restrict__ proj, const void* __restrict__ store, i64 M,
                            const float* __restrict__ dpar, const i64* __restrict__ ukeys,
                            const int* __restrict__ sub2, int nkc, Geo g, const double* __restrict__ xm,
                            const Tup tup, const unsigned char* __restrict__ codes, int K, const int* __restrict__ qr,
                            int* __restrict__ counts, const i64* __restrict__ cum, i64 limit, i64* __restrict__ out,
                            int nper)
{
    constexpr int NO = 1 << D, NS = 1 << D;
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarp = (gridDim.x * blockDim.x) >> 5;
    const i64 side = 1LL << g.bits;
    const int nk1 = nkc + 1;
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
            i64 key = 0, cidx[D];
            bool in = true;
            double box2 = 0.0;
            bucket_cell<D>(qf, o, g, side, cidx, key, in, box2);
            int pos = -1;
            if (in && box2 <= g.reach2) find_cell(ukeys, g, key, pos);
            if (pos >= 0) {
                int rng[KN];
                ak_load<KN>(qr, p, rng);
                // the two runs of coarse cells of number 0: [a0, b0] and [a1, b1] (b < a: empty)
                int a0, b0, a1, b1;
                if (rng[0] & AK_ALL) { a0 = 0; b0 = nkc; a1 = 1; b1 = 0; }
                else {
                    const int flo = rng[0] & 255, fhi = (rng[0] >> 8) & 255;
                    const int lo = ak_coarse(flo, nkc), hi = ak_coarse(fhi, nkc);
                    if (flo <= fhi) {
                        if (hi == nkc - 1) { a0 = lo; b0 = nkc; a1 = 1; b1 = 0; }
                        else { a0 = lo; b0 = hi; a1 = nkc; b1 = nkc; }
                    } else { a0 = 0; b0 = hi; a1 = lo; b1 = nkc; }
                }
                for (int s0 = 0; s0 < NS; s0 += 32) {
                    const int s = s0 + lane;
                    int st0 = 0, n0 = 0, st1 = 0, n1 = 0;
                    if (s < NS) {
                        double b2 = 0.0;
#pragma unroll
                        for (int d = 0; d < D; ++d) {
                            const int sd = (s >> (D - 1 - d)) & 1;
                            const double c0 = (double)g.lo[d] + (double)(2 * cidx[d] + sd) * g.half, c1 = c0 + g.half;
                            const double qd = (double)qf[d];
                            const double t = fmax(fmax(c0 - qd, qd - c1), 0.0);
                            b2 += t * t;
                        }
                        if (b2 <= g.reach2) {
                            const i64 k = ((i64)pos * NS + s) * nk1;
                            if (a0 <= b0) { st0 = sub2[k + a0]; n0 = sub2[k + b0 + 1] - st0; }
                            if (a1 <= b1) { st1 = sub2[k + a1]; n1 = sub2[k + b1 + 1] - st1; }
                        }
                    }
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const int sst = rr ? st1 : st0, sn = rr ? n1 : n0;
                        unsigned todo = __ballot_sync(FULL, sn > 0);
                        while (todo) {
                            const int src = __ffs(todo) - 1;
                            todo &= todo - 1;
                            const int st = __shfl_sync(FULL, sst, src), n = __shfl_sync(FULL, sn, src);
                            ak_run<D, FMT, KN, WRITE>(st, n, p, qf, rng, q, W, qgood, proj, store, M, dpar, g.r2, xm, tup,
                                                  codes, K, qr, n_hit, base_out, out, nper);
                        }
                    }
                }
            }
        }
        if (!WRITE && lane == 0) counts[item] = n_hit;
    }
}

#define AK_COMMON const double* __restrict__ q, int W, const unsigned char* __restrict__ qgood, int P, \
                  const float* __restrict__ proj, const void* __restrict__ store, i64 M, \
                  const float* __restrict__ dpar, const i64* __restrict__ ukeys, const int* __restrict__ cstart, \
                  const int* __restrict__ sub2, int nkc, const float* __restrict__ lo, float r, float cinv, float r2, \
                  double cell, double half, double reach2, int bits, int ncells, int top_step, \
                  const double* __restrict__ xm, TUP_ARGS, const unsigned char* __restrict__ codes, int K, \
                  const int* __restrict__ qr

template <int D, int FMT, int SUB, int KN>
__global__ void ak_count(AK_COMMON, int* __restrict__ counts)
{
    const Geo g{lo, r, cinv, r2, cell, half, reach2, bits, ncells, top_step};
    TUP_MAKE(tup);
    if constexpr (SUB)
        ak_pass_sub<D, FMT, KN, 0>(q, W, qgood, P, proj, store, M, dpar, ukeys, sub2, nkc, g, xm, tup, codes, K, qr, counts,
                               nullptr, 0, nullptr, 0);
    else
        ak_pass_all<D, FMT, KN, 0>(q, W, qgood, P, proj, store, M, dpar, ukeys, cstart, g, xm, tup, codes, K, qr, counts,
                               nullptr, 0, nullptr, 0);
}

template <int D, int FMT, int SUB, int KN>
__global__ void ak_write(AK_COMMON, int* __restrict__ counts, const i64* __restrict__ cum, i64 limit,
                         i64* __restrict__ out, int nper)
{
    const Geo g{lo, r, cinv, r2, cell, half, reach2, bits, ncells, top_step};
    TUP_MAKE(tup);
    if constexpr (SUB)
        ak_pass_sub<D, FMT, KN, 1>(q, W, qgood, P, proj, store, M, dpar, ukeys, sub2, nkc, g, xm, tup, codes, K, qr, counts,
                               cum, limit, out, nper);
    else
        ak_pass_all<D, FMT, KN, 1>(q, W, qgood, P, proj, store, M, dpar, ukeys, cstart, g, xm, tup, codes, K, qr, counts,
                               cum, limit, out, nper);
}
