// Lookup with an attribute key (option of 2026-11-24, off by default; gpu/attr_key.py, docs/sat_key.md). Loaded by
// ../attr_key.py after item_math.cuh, tup.cuh and lookup_inplace.cu (it reuses hit, load_probe, put and ip_cut).
//
// The reference grid and buckets of lookup_inplace.cu (SUB = 0: cells of 2 x radius, one warp per (probe, cell
// offset), entries in layout order), with one more test per map tuple BEFORE the radius test: every map tuple carries
// K attribute numbers as 8-bit codes (structure of arrays (K, M), code 255 = no value); every probe carries, per
// number, the range of codes it accepts (lo, hi; circular when lo > hi; or all). A map tuple is a candidate iff it
// passes the radius test AND every code lies in the probe's range. The codes are read before the map objects, so a
// tuple that fails the key costs K coalesced byte loads instead of the three object loads of the radius test.
//
// The pairs are written in the reference order (probe, cell offset, entry) restricted to the pairs that pass the key,
// so a cap keeps the first cap such pairs. Twin masks (nper > 0) count an earlier ordering only if it passes the key
// too (an ordering that fails the key is not a candidate).

#define AK_MAX 12

// per-probe code ranges of the K numbers: r = lo | hi << 8 | all << 16 (all: no test of this number)
__device__ __forceinline__ bool ak_pass(const unsigned char* __restrict__ codes, i64 M, i64 e, int K,
                                        const int (&rng)[AK_MAX])
{
#pragma unroll
    for (int k = 0; k < AK_MAX; ++k) {
        if (k >= K) break;
        const int r = rng[k];
        if (r & 0x10000) continue;
        const int c = codes[(i64)k * M + e];
        if (c == 255) continue;
        const int lo = r & 255, hi = (r >> 8) & 255;
        const bool in = lo <= hi ? (c >= lo && c <= hi) : (c >= lo || c <= hi);
        if (!in) return false;
    }
    return true;
}

__device__ __forceinline__ void ak_load(const int* __restrict__ qr, int K, int p, int (&rng)[AK_MAX])
{
#pragma unroll
    for (int k = 0; k < AK_MAX; ++k) rng[k] = k < K ? qr[(i64)K * p + k] : 0x10000;
}

// twin mask (twin_bits of lookup_inplace.cu) with the key: an earlier ordering counts if it is a good probe, passes the
// key and hits the map tuple
template <int D, int FMT>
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
        int rng[AK_MAX];
        ak_load(qr, K, p0 + k, rng);
        if (!ak_pass(codes, M, e, K, rng)) continue;
        float q2[D];
        load_probe<D>(q, W, proj, p0 + k, q2);
        if (hit<D, FMT>(store, M, e, q2, dpar, corner, 0.f, r2, xm, tup, proj)) mask |= 1LL << k;
    }
    return mask;
}

// ip_pass of lookup_inplace.cu, SUB = 0, with the key test before the radius test
template <int D, int FMT, int WRITE>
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
    const unsigned lt = (1u << lane) - 1;
    const float corner[D] = {};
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
                int rng[AK_MAX];
                ak_load(qr, K, p, rng);
                const int st = cstart[pos], n = cstart[pos + 1] - st;
                for (int e0 = 0; e0 < n; e0 += 32) {
                    const int e = e0 + lane;
                    const bool h = e < n && ak_pass(codes, M, (i64)st + e, K, rng)
                                   && hit<D, FMT>(store, M, (i64)st + e, qf, dpar, corner, 0.f, g.r2, xm, tup, proj);
                    const unsigned msk = __ballot_sync(FULL, h);
                    if (WRITE && h) {
                        const i64 at = base_out + n_hit + __popc(msk & lt);
                        put(out, nullptr, at, ((i64)p << 32) | (i64)(st + e),
                            ak_twin_bits<D, FMT>(nper, p, (i64)st + e, q, W, qgood, proj, store, M, dpar, g.r2, xm,
                                                 tup, codes, K, qr));
                    }
                    n_hit += __popc(msk);
                }
            }
        }
        if (!WRITE && lane == 0) counts[item] = n_hit;
    }
}

template <int D, int FMT>
__global__ void ak_count(const double* __restrict__ q, int W, const unsigned char* __restrict__ qgood, int P,
                         const float* __restrict__ proj, const void* __restrict__ store, i64 M,
                         const float* __restrict__ dpar, const i64* __restrict__ ukeys, const int* __restrict__ cstart,
                         const float* __restrict__ lo, float r, float cinv, float r2, double cell, double half,
                         double reach2, int bits, int ncells, int top_step, const double* __restrict__ xm,
                         const int* __restrict__ mtup, const int2* __restrict__ pk, const int* __restrict__ n2o,
                         const i64* __restrict__ exrow, const int* __restrict__ ext, int nexc,
                         const unsigned char* __restrict__ codes, int K, const int* __restrict__ qr,
                         int* __restrict__ counts)
{
    const Geo g{lo, r, cinv, r2, cell, half, reach2, bits, ncells, top_step};
    const Tup tup{mtup, pk, n2o, exrow, ext, nexc};
    ak_pass_all<D, FMT, 0>(q, W, qgood, P, proj, store, M, dpar, ukeys, cstart, g, xm, tup, codes, K, qr, counts,
                           nullptr, 0, nullptr, 0);
}

template <int D, int FMT>
__global__ void ak_write(const double* __restrict__ q, int W, const unsigned char* __restrict__ qgood, int P,
                         const float* __restrict__ proj, const void* __restrict__ store, i64 M,
                         const float* __restrict__ dpar, const i64* __restrict__ ukeys, const int* __restrict__ cstart,
                         const float* __restrict__ lo, float r, float cinv, float r2, double cell, double half,
                         double reach2, int bits, int ncells, int top_step, const double* __restrict__ xm,
                         const int* __restrict__ mtup, const int2* __restrict__ pk, const int* __restrict__ n2o,
                         const i64* __restrict__ exrow, const int* __restrict__ ext, int nexc,
                         const unsigned char* __restrict__ codes, int K, const int* __restrict__ qr,
                         int* __restrict__ counts, const i64* __restrict__ cum, i64 limit, i64* __restrict__ out,
                         int nper)
{
    const Geo g{lo, r, cinv, r2, cell, half, reach2, bits, ncells, top_step};
    const Tup tup{mtup, pk, n2o, exrow, ext, nexc};
    ak_pass_all<D, FMT, 1>(q, W, qgood, P, proj, store, M, dpar, ukeys, cstart, g, xm, tup, codes, K, qr, counts, cum,
                           limit, out, nper);
}
