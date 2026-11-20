// CPU engine of the query path of the combined variants (docs/scale_cpu.md): ours_cpu_tri_comb (triples with a
// known vertical, stop list, compact pipeline, regroup) and ours_cpu_quad_comb (quads). One query in, the groups of
// the vote decision out (the result of gpu/backend_tri.py TripleBackend.run_compact and gpu/backend.py
// Backend.run_vote_compact); the decision itself (core/decision.decide_nfa) stays in Python.
//
// Every stage repeats the kernels of gpu/cuda/ (same operation order, same reductions, same tie rules). The per-item
// maths (query descriptors, descriptor of a map tuple, radius test, cells of the lookup, candidate fits, bin keys,
// Horn's rotation) is gpu/cuda/item_math.cuh, the file the kernels compile. What differs from the GPU by design and
// keeps the answers: the lookup visits the buckets of a chunk of probes in the reference order and keeps per-chunk
// output buffers (one pass) or counts first (two passes); the vote table is a hash group-by of the bin keys instead
// of a sort (the vote of every bin is the same, and torch.topk's selection and tie order are repeated, see topk32);
// pooled pairs and matches are always in query order; nothing has a capacity, so no query is repeated.
//
// Build: src/ellipse_recog/cpu/build.py (g++ -O3 -fopenmp -ffp-contract=off, one shared library); loaded with ctypes
// (src/ellipse_recog/cpu/engine.py).

#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "item_math.cuh"

#ifdef USE_ISPC
#include "lookup_ispc.h"
#endif

typedef unsigned long long u64;
static const i64 SENT = 0x7fffffffffffffffLL;

// ---- tables of the kernels (itertools order: permutations and combinations are lexicographic) ----------------------
static int PERM3[6][3], PERM4[24][4], COMBO2[28][2], COMBO3[10][3];
static int LANES8[256 * 8];   // ISPC compaction with AVX2: per mask of 8 lanes, the set lanes first
namespace {
struct TableInit {
    TableInit()
    {
        int p3[3] = {0, 1, 2}, k = 0;
        do { for (int j = 0; j < 3; ++j) PERM3[k][j] = p3[j]; ++k; } while (std::next_permutation(p3, p3 + 3));
        int p4[4] = {0, 1, 2, 3};
        k = 0;
        do { for (int j = 0; j < 4; ++j) PERM4[k][j] = p4[j]; ++k; } while (std::next_permutation(p4, p4 + 4));
        k = 0;
        for (int a = 0; a < 8; ++a)
            for (int b = a + 1; b < 8; ++b) { COMBO2[k][0] = a; COMBO2[k][1] = b; ++k; }
        k = 0;
        for (int a = 0; a < 5; ++a)
            for (int b = a + 1; b < 5; ++b)
                for (int c = b + 1; c < 5; ++c) { COMBO3[k][0] = a; COMBO3[k][1] = b; COMBO3[k][2] = c; ++k; }
        for (int m = 0; m < 256; ++m) {
            int q = 0;
            for (int l = 0; l < 8; ++l)
                if ((m >> l) & 1) LANES8[8 * m + q++] = l;
            while (q < 8) LANES8[8 * m + q++] = 0;
        }
    }
} table_init;
}

extern "C" {
// Map arrays (numpy, owned by Python). Tuples in the layout order of the lookup (a candidate's row indexes them).
struct CMap {
    const double* xm;          // (nm, 3) map objects
    i64 nm;
    const int* mtup;           // (ntup, width) map tuples, layout order
    i64 ntup;
    int width, D;
    const float* store;        // (D, ntup) float32 descriptors (option), or null: recomputed from the objects
    const i64* ukeys;          // reference cells (HashGrid, cells of 2 x radius): sorted keys
    const int* cstart;         // (ncells + 1) entry starts
    int ncells, top_step, bits, pad0;
    const float* lo;           // (D,) grid origin
    float r, cinv, r2, pad1;
    double cell, half, reach2;
    // object grid of the count (torch_ops.ObjectGrid or core.lookup.SparseObjectGrid)
    const float* ox;           // (nm, 3) float32, relative to the centre, sorted by cell
    const i64* oid;            // original object id of every entry
    const i64* ostart;         // dense: per cell id; sparse: per occupied cell
    const i64* ocount;
    const i64* okeys;          // sparse: sorted occupied cell ids, else null
    int nkeys, onx, ony, pad2;
    float olox, oloy, oc_inv, orad, orad2, oinv_r2;
    double ocx, ocy, ocz;
    // 8-byte map quads (option; then mtup is null): InplaceGrid.pack4 of lookup_inplace.py, quad_objs of tup.cuh
    const u64* pk;             // per layout row: anchor (25 bits) in the object order, three signed 13-bit offsets
    const int* n2o;            // object order -> original object index
    const i64* exrow;          // side table: rows (sorted) whose offsets do not fit, and their four objects
    const int* ext;
    i64 nexc;
    // option count_local (docs/scale_limits.md): the grid of gpu/count_grid.local_grid (ox unused; positions from xm)
    int olocal, pad3;
    double llox, lloy, lc, lr;
};

struct CParams {
    int kind;                  // 3 = triples (gravity), 4 = quads
    int query_cap, take;       // query tuples; take: triples 2..8 neighbours, quads 0 = tuple_pool's map rule (5)
    int nang;                  // heading / yaw bins
    int groups, nradii, min_landmarks;
    int lookup_mode;           // 0: one pass with per-chunk buffers, 1: count, then write
    int use_store;             // 1: stored float32 descriptors (map.store)
    int simd;                  // 0: scalar lookup, 1: ISPC lookup (if built)
    int chunk;                 // good probes per work item of the lookup
    int prefetch;              // scalar lookup without stored descriptors: prefetch the objects this many entries ahead
    int par_min;               // members and regroup run in parallel from this many candidates on
    int pad1;
    i64 max_candidates;        // <= 0: no cap
    double rnb, min_span, max_span, slack;   // triples: rnb = squared radius; quads: radius; slack: order_slack / noise
    double fit_radius, cell, inv_cell, ang_step, inv_ang;
    double regroup, final_radius;
    double radii[8];
    // upright-free vote bins (vote3d table, docs/scale_cpu3d.md): v3 = 1: one grid of x, y, [z] and the rotation on the
    // quaternion cube, neighbour sums of the v3_ntop largest bins; v3_query = 1: the rotation binned in the frame of
    // the first query tuple (written into a copy of lay per query); lay: the 32 layout numbers of vote3d_config.py
    int v3, v3_query, v3_ntop, v3_pad;
    double lay[32];
};

struct COut {
    i64 tuples, probes, candidates, kept, fits, groups, members, bins, tested;
    double t_pool, t_lookup, t_fit, t_vote, t_members, t_pooled, t_regroup, t_group, t_total;
    double work_bytes;         // largest sum of the engine's buffers in the query
    i64 gvotes[64];
    double gout[64 * 27];      // per group: npair, count, nmatch, R_pool, t_pool, R, t
    double t_vgroup, t_vtop, t_vnb;   // vote3d: parts of t_vote (votes per bin, the largest bins, neighbour sums + choice)
};
}

// map quad of layout row `row`: the plain form (mtup) or the 8-byte form (quad_objs of tup.cuh: anchor in the object
// order, three signed 13-bit offsets; first offset -4096: the four indices are in the side table)
static inline void quad_row(const CMap& M, i64 row, int (&m)[4])
{
    if (M.mtup) {
        const int* t = M.mtup + 4 * row;
        m[0] = t[0]; m[1] = t[1]; m[2] = t[2]; m[3] = t[3];
        return;
    }
    const u64 w = M.pk[row];
    const int a = (int)(w & 0x1ffffffULL);
    const int o1 = ((int)((w >> 25) & 0x1fffULL) ^ 0x1000) - 0x1000;
    if (o1 == -4096) {
        i64 lo = 0, hi = M.nexc;
        while (lo < hi) { const i64 mid = (lo + hi) >> 1; if (M.exrow[mid] < row) lo = mid + 1; else hi = mid; }
        m[0] = M.ext[4 * lo]; m[1] = M.ext[4 * lo + 1]; m[2] = M.ext[4 * lo + 2]; m[3] = M.ext[4 * lo + 3];
        return;
    }
    const int o2 = ((int)((w >> 38) & 0x1fffULL) ^ 0x1000) - 0x1000;
    const int o3 = ((int)((w >> 51) & 0x1fffULL) ^ 0x1000) - 0x1000;
    m[0] = M.n2o[a]; m[1] = M.n2o[a + o1]; m[2] = M.n2o[a + o2]; m[3] = M.n2o[a + o3];
}

static inline double now() { return omp_get_wtime(); }

// ---- buffers kept between queries (no page faults, no zero fill per query) -------------------------------------------
template <typename T>
struct Buf {
    T* p = nullptr;
    size_t cap = 0;
    T* ensure(size_t n)
    {
        if (n > cap) {
            free(p);
            const size_t c = std::max(n, cap + cap / 2);
            p = (T*)aligned_alloc(64, ((c * sizeof(T) + 63) / 64) * 64);
            cap = c;
        }
        return p;
    }
    ~Buf() { free(p); }
};

struct Mem {                   // bytes of the engine's buffers in use (working memory of the query)
    double live = 0, peak = 0;
    void add(double b) { live += b; peak = std::max(peak, live); }
    void sub(double b) { live -= b; }
};

struct VoteTab {               // vote3d: open-addressing table (bin key -> votes) of one partition of the group-by
    std::vector<std::pair<i64, i64>> kv;     // (key, votes) per slot; empty slot: key SENT
    u64 mask = 0;
    int tb = 0;
};

struct Work {
    std::vector<VoteTab> vt;
    std::vector<std::vector<i64>> ck;          // per-chunk candidate keys (lookup)
    std::vector<std::vector<unsigned>> ct;     // per-chunk twin masks
    std::vector<i64> cn, ctest, coff;
    std::vector<int> gp;                        // good probes
    std::vector<float> qf;                      // probes in float32
    Buf<i64> cand;
    Buf<unsigned> twin;
    Buf<i64> raw, vk, tmp;
    std::vector<i64> hist;
    std::vector<std::vector<std::pair<i64, i64>>> parts;   // group-by: (bin key, votes) per partition
    std::vector<std::vector<i64>> tl;          // thread-local key lists
    std::vector<std::vector<i64>> tl2;
};

extern "C" void* cpu_ctx_new() { return new Work(); }
extern "C" void cpu_ctx_free(void* w) { delete (Work*)w; }
extern "C" void cpu_set_threads(int t) { omp_set_num_threads(t); }
extern "C" int cpu_max_threads() { return omp_get_max_threads(); }
extern "C" int cpu_has_ispc()
{
#ifdef USE_ISPC
    return 1;
#else
    return 0;
#endif
}

// =====================================================================================================================
// query tuples (knn5 / knn8, pool_tuples / pool_triples, pool_rank / pool_rank3 of the kernels; --fmad=false there)
// =====================================================================================================================

static inline double dist3(const double* x, int a, int b)
{
    const double dx = x[3 * a] - x[3 * b], dy = x[3 * a + 1] - x[3 * b + 1], dz = x[3 * a + 2] - x[3 * b + 2];
    return sqrt(dx * dx + dy * dy + dz * dz);
}

static inline bool near_ok(const double* x, int o, int a, double rnb, bool squared)
{
    if (!squared) return dist3(x, o, a) <= rnb;
    const double dx = x[3 * o] - x[3 * a], dy = x[3 * o + 1] - x[3 * a + 1], dz = x[3 * o + 2] - x[3 * a + 2];
    return dx * dx + dy * dy + dz * dz <= rnb;
}

// the nn nearest other objects of every object, ascending (squared distance, index); K slots per object
static void knn(const double* x, int n, int nn, int K, std::vector<int>& near)
{
    near.assign((size_t)K * n, -1);
#pragma omp parallel for schedule(static) if (n > 64)
    for (int i = 0; i < n; ++i) {
        thread_local std::vector<std::pair<double, int>> d;
        d.resize(n);
        const double xi = x[3 * i], yi = x[3 * i + 1], zi = x[3 * i + 2];
        int m = 0;
        for (int j = 0; j < n; ++j) {
            if (j == i) continue;
            const double dx = x[3 * j] - xi, dy = x[3 * j + 1] - yi, dz = x[3 * j + 2] - zi;
            d[m++] = {dx * dx + dy * dy + dz * dz, j};
        }
        const int k = std::min(K, m);
        std::partial_sort(d.begin(), d.begin() + k, d.begin() + m);
        for (int q = 0; q < K && q < nn; ++q) near[(size_t)K * i + q] = d[q].second;
    }
}

// anchor g emits tuple m (width w) if the other objects are among its first `take` neighbours and within the radius
static bool emits(const double* x, const std::vector<int>& near, int K, int take, double rnb, bool squared, int g,
                  const int* m, int w)
{
    for (int k = 0; k < w; ++k) {
        const int o = m[k];
        if (o == g) continue;
        bool found = false;
        for (int j = 0; j < take; ++j) found |= near[(size_t)K * g + j] == o;
        if (!found || !near_ok(x, o, g, rnb, squared)) return false;
    }
    return true;
}

// Query tuples of the map rule, largest span first (ties: smaller sorted tuple), at most cap; returns the number of
// tuples before the cap (nvalid of the kernels). Triples: wide_pool with `take` neighbours, squared radius test;
// quads: tuple_pool's map rule (3 of the 5 nearest), distance test.
static int query_pool(const double* x, int n, const CParams& P, std::vector<int>& pool)
{
    const bool tri = P.kind == 3;
    const int w = tri ? 3 : 4, K = tri ? 8 : 5;
    const int take = tri ? P.take : 5;
    const int nn = std::min(n - 1, take);
    pool.assign((size_t)w * P.query_cap, 0);
    if (nn < (tri ? 2 : 3)) return 0;
    std::vector<int> near;
    knn(x, n, nn, K, near);
    std::vector<std::pair<double, i64>> items;
    std::vector<std::vector<std::pair<double, i64>>> loc(omp_get_max_threads());
#pragma omp parallel if (n > 64)
    {
    auto& it = loc[omp_get_thread_num()];
    it.clear();
    if (tri) {
#pragma omp for schedule(dynamic, 8)
        for (int i = 0; i < n; ++i)
            for (int c = 0; c < 28; ++c) {
                if (COMBO2[c][1] >= nn) continue;
                int m[3] = {i, near[8 * i + COMBO2[c][0]], near[8 * i + COMBO2[c][1]]};
                double sp = dist3(x, m[0], m[1]);
                sp = fmax(sp, dist3(x, m[0], m[2]));
                sp = fmax(sp, dist3(x, m[1], m[2]));
                if (!(sp >= P.min_span && sp <= P.max_span)) continue;
                if (!near_ok(x, m[1], i, P.rnb, true) || !near_ok(x, m[2], i, P.rnb, true)) continue;
                if (m[1] < i && emits(x, near, 8, nn, P.rnb, true, m[1], m, 3)) continue;
                if (m[2] < i && emits(x, near, 8, nn, P.rnb, true, m[2], m, 3)) continue;
                if (m[0] > m[1]) std::swap(m[0], m[1]);
                if (m[1] > m[2]) std::swap(m[1], m[2]);
                if (m[0] > m[1]) std::swap(m[0], m[1]);
                it.push_back({sp, ((i64)m[0] << 32) | ((i64)m[1] << 16) | (i64)m[2]});
            }
    } else {
#pragma omp for schedule(dynamic, 8)
        for (int i = 0; i < n; ++i)
            for (int c = 0; c < 10; ++c) {
                if (COMBO3[c][2] >= nn) continue;
                int m[4] = {i, near[5 * i + COMBO3[c][0]], near[5 * i + COMBO3[c][1]], near[5 * i + COMBO3[c][2]]};
                double sp = dist3(x, m[0], m[1]);
                sp = fmax(sp, dist3(x, m[0], m[2]));
                sp = fmax(sp, dist3(x, m[0], m[3]));
                sp = fmax(sp, dist3(x, m[1], m[2]));
                sp = fmax(sp, dist3(x, m[1], m[3]));
                sp = fmax(sp, dist3(x, m[2], m[3]));
                if (!(sp >= P.min_span && sp <= P.max_span)) continue;
                bool ok = true;
                for (int k = 1; k < 4; ++k) ok = ok && near_ok(x, m[k], i, P.rnb, false);
                if (!ok) continue;
                bool other = false;
                for (int k = 1; k < 4 && !other; ++k) other = m[k] < i && emits(x, near, 5, nn, P.rnb, false, m[k], m, 4);
                if (other) continue;
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3 - a; ++b)
                        if (m[b] > m[b + 1]) std::swap(m[b], m[b + 1]);
                it.push_back({sp, ((i64)m[0] << 48) | ((i64)m[1] << 32) | ((i64)m[2] << 16) | (i64)m[3]});
            }
    }
    }
    for (auto& it : loc) items.insert(items.end(), it.begin(), it.end());
    std::sort(items.begin(), items.end(), [](const std::pair<double, i64>& a, const std::pair<double, i64>& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    const int T = std::min((int)items.size(), P.query_cap);
    for (int r = 0; r < T; ++r) {
        const i64 k = items[r].second;
        if (tri) {
            pool[3 * r] = (int)(k >> 32); pool[3 * r + 1] = (int)((k >> 16) & 0xffff); pool[3 * r + 2] = (int)(k & 0xffff);
        } else {
            pool[4 * r] = (int)(k >> 48); pool[4 * r + 1] = (int)((k >> 32) & 0xffff);
            pool[4 * r + 2] = (int)((k >> 16) & 0xffff); pool[4 * r + 3] = (int)(k & 0xffff);
        }
    }
    return (int)items.size();
}

// descriptors of every ordering of the first T tuples (tri_descriptors / descriptors): h (P, D), good (P,)
static void query_descriptors(const double* x, const std::vector<int>& pool, int T, const CParams& P,
                              std::vector<double>& h, std::vector<unsigned char>& good)
{
    const bool tri = P.kind == 3;
    const int nper = tri ? 6 : 24, D = tri ? 5 : 6;
    const int np = nper * P.query_cap;
    h.assign((size_t)np * D, 0.0);
    good.assign(np, 0);
#pragma omp parallel for schedule(static) if (T > 16)
    for (int s = 0; s < nper * T; ++s) {
        const int t = s / nper, o = s % nper;
        if (tri) {
            double p[3][3], v[5];
            for (int k = 0; k < 3; ++k) {
                const int i = pool[3 * t + PERM3[o][k]];
                for (int d = 0; d < 3; ++d) p[k][d] = x[3 * i + d];
            }
            good[s] = tri_query_desc(p, P.slack, 3 * P.slack, v);
            for (int d = 0; d < 5; ++d) h[5 * (size_t)s + d] = v[d];
        } else {
            double p[4][3], v[6];
            bool finite = true;
            for (int k = 0; k < 4; ++k) {
                const int i = pool[4 * t + PERM4[o][k]];
                for (int d = 0; d < 3; ++d) { p[k][d] = x[3 * i + d]; finite &= std::isfinite(p[k][d]); }
            }
            good[s] = quad_query_desc(p, finite, P.slack, v);
            for (int d = 0; d < 6; ++d) h[6 * (size_t)s + d] = v[d];
        }
    }
}

// =====================================================================================================================
// lookup that tests in place (lookup_inplace.cu ip_pass / ip_pass_q, cells of 2 x radius)
// =====================================================================================================================

// float32 radius test of map tuple e (layout row) against the probe qf
template <int D>
static inline bool hit_test(const CMap& M, i64 e, const float* qf, bool store)
{
    if (store) {
        float s[D];
        for (int d = 0; d < D; ++d) {
            const float df = M.store[(i64)d * M.ntup + e] - qf[d];
            s[d] = df * df;
            if (s[d] > M.r2) return false;
        }
        return dsum<D>(s) <= M.r2;
    }
    if constexpr (D == 6) {
        int m4[4];
        quad_row(M, e, m4);
        const float(&q)[6] = *reinterpret_cast<const float(*)[6]>(qf);
        return quad_pre(M.xm, m4, q, M.r2) && quad_hit(M.xm, m4, q, M.r2);
    } else {
        const int* t = M.mtup + 3 * e;
        const int mm[3] = {t[0], t[1], t[2]};
        const float(&q)[5] = *reinterpret_cast<const float(*)[5]>(qf);
        return tri_hit_early(M.xm, mm, q, M.r2);
    }
}

// Every map tuple of the occupied reference cells of probe p within the radius, in the reference order (cell offset,
// entry); emit(e, twin mask). Twin mask (item S2): bit k set when the earlier ordering k of the same query tuple is a
// good probe and also hits e. Returns the number of map tuples tested.
template <int D, bool WRITE, typename F>
static inline i64 probe_pairs(const CMap& M, const Geo& g, i64 side, const float* qf_all, const unsigned char* good, int p,
                              int nper, bool store, bool simd, int pf, F&& emit)
{
    float qf[D];
    for (int d = 0; d < D; ++d) qf[d] = qf_all[(size_t)D * p + d];
    i64 tested = 0;
    for (int o = 0; o < (1 << D); ++o) {
        i64 key = 0, cidx[D];
        bool in = true;
        double box2 = 0.0;
        bucket_cell<D>(qf, o, g, side, cidx, key, in, box2);
        int pos = -1;
        if (in && box2 <= g.reach2) find_cell(M.ukeys, g, key, pos);
        if (pos < 0) continue;
        const int st = M.cstart[pos], n = M.cstart[pos + 1] - st;
        tested += n;
        auto on_hit = [&](i64 e) {
            unsigned mask = 0;
            if (WRITE && nper > 0) {
                const int oo = p % nper, p0 = p - oo;
                for (int k = 0; k < oo; ++k)
                    if (good[p0 + k] && hit_test<D>(M, e, qf_all + (size_t)D * (p0 + k), store)) mask |= 1u << k;
            }
            emit(e, mask);
        };
#ifdef USE_ISPC
        if (simd) {
            int hits[256 + 16];           // headroom for the full-vector store of the AVX2 compaction
            for (int e0 = 0; e0 < n; e0 += 256) {
                const int m = std::min(256, n - e0);
                int nh;
                const i64 e = (i64)st + e0;
                if (D == 5)
                    nh = store ? ispc::tri_hits_store(M.store, M.ntup, e, m, qf, M.r2, hits, LANES8)
                               : ispc::tri_hits(M.xm, M.mtup + 3 * e, m, qf, M.r2, hits, LANES8, pf);
                else if (store)
                    nh = ispc::quad_hits_store(M.store, M.ntup, e, m, qf, M.r2, hits, LANES8);
                else if (M.mtup)
                    nh = ispc::quad_hits(M.xm, M.mtup + 4 * e, m, qf, M.r2, hits, LANES8, pf);
                else {                    // 8-byte quads: the objects of the block decoded first
                    int q4[4 * 256];
                    for (int j = 0; j < m; ++j) quad_row(M, e + j, *reinterpret_cast<int(*)[4]>(q4 + 4 * j));
                    nh = ispc::quad_hits(M.xm, q4, m, qf, M.r2, hits, LANES8, pf);
                }
                for (int j = 0; j < nh; ++j) on_hit((i64)st + e0 + hits[j]);
            }
            continue;
        }
#else
        (void)simd;
#endif
        if (pf > 0 && !store && M.mtup) {     // software prefetch of the map objects (no effect on the result)
            constexpr int W = D == 5 ? 3 : 4;
            for (int e = st; e < st + n; ++e) {
                if (e + pf < st + n) {
                    const int* t = M.mtup + (i64)W * (e + pf);
                    for (int k = 0; k < W; ++k) __builtin_prefetch(M.xm + 3 * (i64)t[k]);
                }
                if (hit_test<D>(M, e, qf, store)) on_hit(e);
            }
            continue;
        }
        for (int e = st; e < st + n; ++e)
            if (hit_test<D>(M, e, qf, store)) on_hit(e);
    }
    return tested;
}

// All pairs within the radius of the good probes (keys p << 32 | layout row) and their twin masks; with a cap the first
// `cap` in the reference order (probe, cell offset, entry). Returns the number of all pairs.
template <int D>
static i64 lookup(const CMap& M, const CParams& P, const std::vector<double>& h, const std::vector<unsigned char>& good,
                  int nper, Work& W, Mem& mem, i64& kept, i64& tested_all)
{
    const int np = (int)good.size();
    W.gp.clear();
    for (int p = 0; p < np; ++p)
        if (good[p]) W.gp.push_back(p);
    W.qf.resize((size_t)np * D);
    for (size_t i = 0; i < (size_t)np * D; ++i) W.qf[i] = (float)h[i];
    const int ngp = (int)W.gp.size();
    const int CH = P.chunk > 0 ? P.chunk : 4;
    const int nch = (ngp + CH - 1) / CH;
    if ((int)W.ck.size() < nch) { W.ck.resize(nch); W.ct.resize(nch); }
    W.cn.assign(nch, 0);
    W.ctest.assign(nch, 0);
    W.coff.assign(nch + 1, 0);
    const Geo g{M.lo, M.r, M.cinv, M.r2, M.cell, M.half, M.reach2, M.bits, M.ncells, M.top_step};
    const i64 side = 1LL << M.bits;
    const bool store = M.store != nullptr && P.use_store;
    const bool simd = P.simd != 0;
    const i64 cap = P.max_candidates > 0 ? P.max_candidates : (i64)1 << 62;
    i64 n_all = 0;
    if (P.lookup_mode == 0) {                 // one pass: every chunk keeps its pairs, the first `cap` are copied out
#pragma omp parallel for schedule(dynamic, 1)
        for (int c = 0; c < nch; ++c) {
            auto& K = W.ck[c];
            auto& T = W.ct[c];
            K.clear();
            T.clear();
            i64 tested = 0;
            for (int j = c * CH; j < std::min((c + 1) * CH, ngp); ++j) {
                const int p = W.gp[j];
                tested += probe_pairs<D, true>(M, g, side, W.qf.data(), good.data(), p, nper, store, simd, P.prefetch,
                                               [&](i64 e, unsigned mask) { K.push_back(((i64)p << 32) | e); T.push_back(mask); });
            }
            W.cn[c] = (i64)K.size();
            W.ctest[c] = tested;
        }
        for (int c = 0; c < nch; ++c) W.coff[c + 1] = W.coff[c] + W.cn[c];
        n_all = W.coff[nch];
        kept = std::min(n_all, cap);
        double chunk_bytes = 0;
        for (int c = 0; c < nch; ++c) chunk_bytes += (double)W.cn[c] * 12.0;
        mem.add(chunk_bytes);
        i64* cand = W.cand.ensure(std::max<i64>(kept, 1));
        unsigned* tw = W.twin.ensure(std::max<i64>(kept, 1));
        mem.add((double)kept * 12.0);
#pragma omp parallel for schedule(dynamic, 4)
        for (int c = 0; c < nch; ++c) {
            const i64 off = W.coff[c];
            if (off >= kept) continue;
            const i64 m = std::min(W.cn[c], kept - off);
            std::memcpy(cand + off, W.ck[c].data(), m * sizeof(i64));
            std::memcpy(tw + off, W.ct[c].data(), m * sizeof(unsigned));
        }
        mem.sub(chunk_bytes);
    } else {                                  // count, then write the chunks that start below the cap
#pragma omp parallel for schedule(dynamic, 1)
        for (int c = 0; c < nch; ++c) {
            i64 cnt = 0, tested = 0;
            for (int j = c * CH; j < std::min((c + 1) * CH, ngp); ++j)
                tested += probe_pairs<D, false>(M, g, side, W.qf.data(), good.data(), W.gp[j], nper, store, simd, P.prefetch,
                                                [&](i64, unsigned) { ++cnt; });
            W.cn[c] = cnt;
            W.ctest[c] = tested;
        }
        for (int c = 0; c < nch; ++c) W.coff[c + 1] = W.coff[c] + W.cn[c];
        n_all = W.coff[nch];
        kept = std::min(n_all, cap);
        i64* cand = W.cand.ensure(std::max<i64>(kept, 1));
        unsigned* tw = W.twin.ensure(std::max<i64>(kept, 1));
        mem.add((double)kept * 12.0);
#pragma omp parallel for schedule(dynamic, 1)
        for (int c = 0; c < nch; ++c) {
            i64 at = W.coff[c];
            if (at >= kept) continue;
            for (int j = c * CH; j < std::min((c + 1) * CH, ngp) && at < kept; ++j) {
                const int p = W.gp[j];
                probe_pairs<D, true>(M, g, side, W.qf.data(), good.data(), p, nper, store, simd, P.prefetch, [&](i64 e, unsigned mask) {
                    if (at < kept) { cand[at] = ((i64)p << 32) | e; tw[at] = mask; ++at; }
                });
            }
        }
    }
    tested_all = 0;
    for (int c = 0; c < nch; ++c) tested_all += W.ctest[c];
    return n_all;
}

// =====================================================================================================================
// candidate fits and bin keys
// =====================================================================================================================

// triples: fit4 of scale.cu for (slot, layout row); returns the rms residual
static inline double tri_fit_cand(int slot, i64 row, const std::vector<int>& pool, const double* xq, const CMap& M,
                                  double (&tq)[4])
{
    const int t = slot / 6, o = slot % 6;
    double S[3][3], T[3][3];
    const int* mm = M.mtup + 3 * row;
    for (int k = 0; k < 3; ++k) {
        const int qv = pool[3 * t + PERM3[o][k]];
        const i64 mv = mm[k];
        for (int d = 0; d < 3; ++d) { S[k][d] = xq[3 * qv + d]; T[k][d] = M.xm[3 * mv + d]; }
    }
    return tri_fit_pts(S, T, tq);
}

// quads: q2_fit of backend.cu (load_pair, fit4): R, t and the residual gate
static inline bool quad_fit_cand(i64 key, const std::vector<int>& pool, const double* xq, const CMap& M, double fit_radius,
                                 double (&R)[9], double (&t)[3])
{
    const int slot = (int)(key >> 32);
    const i64 row = key & 0xffffffffLL;
    const int tt = slot / 24, o = slot % 24;
    double S[4][3], T[4][3], rms;
    int mm[4];
    quad_row(M, row, mm);
    for (int k = 0; k < 4; ++k) {
        const int qv = pool[4 * tt + PERM4[o][k]];
        const i64 mv = mm[k];
        for (int d = 0; d < 3; ++d) { S[k][d] = xq[3 * qv + d]; T[k][d] = M.xm[3 * mv + d]; }
    }
    fit4(S, T, R, t, rms);
    return rms <= fit_radius;
}

// Fit and bin keys of every candidate: raw (2 per candidate, grid 0 and 1; SENT when the fit fails the gate) and the
// vote keys vk (n of grid 0, then n of grid 1; SENT also when an earlier ordering of the same query tuple with the
// same map tuple passes the gate and falls into the same bin: votes count distinct (query tuple, map tuple) pairs).
static i64 fit_bins(const CMap& M, const CParams& P, const std::vector<int>& pool, const double* xq, i64 n, Work& W,
                    Mem& mem)
{
    const i64* cand = W.cand.p;
    const unsigned* tw = W.twin.p;
    i64* raw = W.raw.ensure(2 * std::max<i64>(n, 1));
    i64* vk = W.vk.ensure(2 * std::max<i64>(n, 1));
    mem.add((double)n * 32.0);
    i64 nfits = 0;
    const bool tri = P.kind == 3;
#pragma omp parallel for schedule(static) reduction(+ : nfits) if (n > 2048)
    for (i64 i = 0; i < n; ++i) {
        const i64 key = cand[i];
        const unsigned mask = tw[i];
        i64 b0, b1;
        if (tri) {
            const int slot = (int)(key >> 32);
            const i64 row = key & 0xffffffffLL;
            double tq[4];
            if (!(tri_fit_cand(slot, row, pool, xq, M, tq) <= P.fit_radius)) {
                raw[2 * i] = raw[2 * i + 1] = vk[i] = vk[n + i] = SENT;
                continue;
            }
            b0 = bin_key(tq, 0, P.inv_cell, P.inv_ang, P.nang);
            b1 = bin_key(tq, 1, P.inv_cell, P.inv_ang, P.nang);
            i64 v0 = b0, v1 = b1;
            for (int k = 0; k < 6 && mask; ++k) {
                if (!((mask >> k) & 1)) continue;
                double t2[4];
                if (tri_fit_cand(slot - slot % 6 + k, row, pool, xq, M, t2) <= P.fit_radius) {
                    if (v0 != SENT && bin_key(t2, 0, P.inv_cell, P.inv_ang, P.nang) == b0) v0 = SENT;
                    if (v1 != SENT && bin_key(t2, 1, P.inv_cell, P.inv_ang, P.nang) == b1) v1 = SENT;
                }
            }
            vk[i] = v0;
            vk[n + i] = v1;
        } else {
            double R[9], t[3];
            if (!quad_fit_cand(key, pool, xq, M, P.fit_radius, R, t)) {
                raw[2 * i] = raw[2 * i + 1] = vk[i] = vk[n + i] = SENT;
                continue;
            }
            b0 = q2_bin(R, t, 0, P.cell, P.ang_step, P.nang);
            b1 = q2_bin(R, t, 1, P.cell, P.ang_step, P.nang);
            i64 v0 = b0, v1 = b1;
            const int o = (int)((key >> 32) % 24);
            for (int k = 0; k < 24 && mask; ++k) {
                if (!((mask >> k) & 1)) continue;
                double R2[9], t2[3];
                if (quad_fit_cand(key - ((i64)(o - k) << 32), pool, xq, M, P.fit_radius, R2, t2)) {
                    if (v0 != SENT && q2_bin(R2, t2, 0, P.cell, P.ang_step, P.nang) == b0) v0 = SENT;
                    if (v1 != SENT && q2_bin(R2, t2, 1, P.cell, P.ang_step, P.nang) == b1) v1 = SENT;
                }
            }
            vk[i] = v0;
            vk[n + i] = v1;
        }
        raw[2 * i] = b0;
        raw[2 * i + 1] = b1;
        ++nfits;
    }
    return nfits;
}

// =====================================================================================================================
// votes: the occupied bins of both grids and their votes (hash group-by), and torch.topk of the vote tensor of each
// grid (the tensor of the sorted unique bins and their run lengths, which the kernels give torch.topk)
// =====================================================================================================================

static inline unsigned part_of(i64 k, int pbits)
{
    return pbits ? (unsigned)(((u64)k * 0x9E3779B97F4A7C15ULL) >> (64 - pbits)) : 0u;
}

// (bin key, votes) of every occupied bin of the keys vk (n2, SENT skipped), in partitions; returns the number of bins
// per grid (u0, u1)
static int group_by(const i64* vk, i64 n2, Work& W, Mem& mem, i64& u0, i64& u1)
{
    int pbits = 0;
    while (pbits < 10 && (n2 >> pbits) > 32768) ++pbits;
    const int NP = 1 << pbits;
    const int T = omp_get_max_threads();
    W.hist.assign((size_t)T * NP + 1, 0);
    i64* tmp = W.tmp.ensure(std::max<i64>(n2, 1));
    mem.add((double)n2 * 8.0);
    std::vector<i64> pstart(NP + 1, 0);
#pragma omp parallel num_threads(T) if (n2 > 65536)
    {
        const int t = omp_get_thread_num(), nt = omp_get_num_threads();
        const i64 lo = n2 * t / nt, hi = n2 * (t + 1) / nt;
        i64* hh = &W.hist[(size_t)t * NP];
        for (i64 i = lo; i < hi; ++i)
            if (vk[i] != SENT) ++hh[part_of(vk[i], pbits)];
#pragma omp barrier
#pragma omp single
        {
            i64 run = 0;
            for (int p = 0; p < NP; ++p) {
                pstart[p] = run;
                for (int q = 0; q < nt; ++q) {
                    const i64 c = W.hist[(size_t)q * NP + p];
                    W.hist[(size_t)q * NP + p] = run;
                    run += c;
                }
            }
            pstart[NP] = run;
        }
        for (i64 i = lo; i < hi; ++i)
            if (vk[i] != SENT) tmp[hh[part_of(vk[i], pbits)]++] = vk[i];
    }
    if ((int)W.parts.size() < NP) W.parts.resize(NP);
    i64 a0 = 0, a1 = 0;
    double tab_bytes = 0;
#pragma omp parallel reduction(+ : a0, a1, tab_bytes) if (NP > 1)
    {
    std::vector<i64> keys, cnt;
#pragma omp for schedule(dynamic, 1)
    for (int p = 0; p < NP; ++p) {
        auto& out = W.parts[p];
        out.clear();
        const i64 s = pstart[p], e = pstart[p + 1], m = e - s;
        if (!m) continue;
        int tb = 4;
        while (((i64)1 << tb) < 2 * m) ++tb;
        const u64 mask = ((u64)1 << tb) - 1;
        keys.assign((size_t)1 << tb, SENT);
        cnt.assign((size_t)1 << tb, 0);
        for (i64 i = s; i < e; ++i) {
            const i64 k = tmp[i];
            u64 h = ((u64)k * 0xC2B2AE3D27D4EB4FULL) >> (64 - tb);
            while (keys[h] != SENT && keys[h] != k) h = (h + 1) & mask;
            keys[h] = k;
            ++cnt[h];
        }
        for (size_t j = 0; j < keys.size(); ++j)
            if (keys[j] != SENT) {
                out.push_back({keys[j], cnt[j]});
                if ((keys[j] >> 62) & 1) ++a1; else ++a0;
            }
    }
    tab_bytes += (double)(keys.capacity() + cnt.capacity()) * 8;
    }
    double out_bytes = 0;
    for (int p = 0; p < NP; ++p) out_bytes += (double)W.parts[p].size() * 16;
    mem.add(tab_bytes + out_bytes);           // the hash tables of the threads and the (bin, votes) lists
    mem.sub(tab_bytes);
    mem.sub((double)n2 * 8.0);
    u0 = a0;
    u1 = a1;
    return NP;
}

// torch.topk(votes, k) on CUDA for k <= 32, measured on this machine (2026-11-19, torch 2.15, 507 of 507 random tensors
// of 1 to 10^6 entries): the k-th largest value v*, then the entries above v* and the first entries equal to v* in index
// order (k in all), then PyTorch's bitonic sort of 32 slots (bitonicSortKVInPlace with GTOp: descending; equal keys
// swap in the final merge; empty slots last). In: the gathered (value, index) list in index order. In place.
static void bitonic32(i64 (&K)[32], i64 (&V)[32], int m)
{
    bool ok[32];
    for (int j = 0; j < 32; ++j) { ok[j] = j < m; if (j >= m) { K[j] = 0; V[j] = 0; } }
    auto sw = [&](int a, int b, bool dir) {
        const bool s = (K[a] > K[b] && ok[a]) || !ok[b];
        if (s == dir) { std::swap(K[a], K[b]); std::swap(V[a], V[b]); std::swap(ok[a], ok[b]); }
    };
    for (int size = 2; size < 32; size *= 2)
        for (int stride = size / 2; stride > 0; stride /= 2)
            for (int t = 0; t < 16; ++t) {
                const bool flag = (t & (size / 2)) != 0;
                const int pos = 2 * t - (t & (stride - 1));
                sw(pos, pos + stride, flag);
            }
    for (int stride = 16; stride > 0; stride /= 2)
        for (int t = 0; t < 16; ++t) {
            const int pos = 2 * t - (t & (stride - 1));
            sw(pos, pos + stride, false);
        }
}

// top list of grid g: up to 32 (votes, bin key) in the order of torch.topk on the vote tensor (index order of a bin =
// order of its key)
static int top_list(Work& W, int NPused, int g, i64 u, i64 (&tv)[32], i64 (&tk)[32], int kmax = 32)
{
    const int k = (int)std::min<i64>(std::min(kmax, 32), u);
    if (k <= 0) return 0;
    // k-th largest vote
    std::vector<i64> best;
    {
        const int T = omp_get_max_threads();
        std::vector<std::vector<i64>> loc(T);
#pragma omp parallel if (NPused > 1)
        {
            auto& h = loc[omp_get_thread_num()];
#pragma omp for schedule(dynamic, 4)
            for (int p = 0; p < NPused; ++p)
                for (const auto& kv : W.parts[p]) {
                    if (((kv.first >> 62) & 1) != g) continue;
                    if ((int)h.size() < k) { h.push_back(kv.second); std::push_heap(h.begin(), h.end(), std::greater<i64>()); }
                    else if (kv.second > h.front()) {
                        std::pop_heap(h.begin(), h.end(), std::greater<i64>());
                        h.back() = kv.second;
                        std::push_heap(h.begin(), h.end(), std::greater<i64>());
                    }
                }
        }
        for (auto& h : loc) best.insert(best.end(), h.begin(), h.end());
    }
    std::sort(best.begin(), best.end(), std::greater<i64>());
    const i64 kth = best[k - 1];
    // entries above kth (fewer than k) and the k smallest keys equal to kth
    std::vector<std::pair<i64, i64>> greater, equal;
    {
        const int T = omp_get_max_threads();
        std::vector<std::vector<std::pair<i64, i64>>> lg(T), le(T);
#pragma omp parallel if (NPused > 1)
        {
            auto& G = lg[omp_get_thread_num()];
            auto& E = le[omp_get_thread_num()];        // max-heap by key, at most k
#pragma omp for schedule(dynamic, 4)
            for (int p = 0; p < NPused; ++p)
                for (const auto& kv : W.parts[p]) {
                    if (((kv.first >> 62) & 1) != g) continue;
                    if (kv.second > kth) G.push_back(kv);
                    else if (kv.second == kth) {
                        if ((int)E.size() < k) { E.push_back(kv); std::push_heap(E.begin(), E.end()); }
                        else if (kv.first < E.front().first) {
                            std::pop_heap(E.begin(), E.end());
                            E.back() = kv;
                            std::push_heap(E.begin(), E.end());
                        }
                    }
                }
        }
        for (auto& v : lg) greater.insert(greater.end(), v.begin(), v.end());
        for (auto& v : le) equal.insert(equal.end(), v.begin(), v.end());
    }
    std::sort(greater.begin(), greater.end());
    std::sort(equal.begin(), equal.end());
    i64 K[32], V[32];
    int m = 0;
    for (const auto& kv : greater) { K[m] = kv.second; V[m] = kv.first; ++m; }
    for (size_t j = 0; j < equal.size() && m < k; ++j) { K[m] = equal[j].second; V[m] = equal[j].first; ++m; }
    bitonic32(K, V, m);
    for (int j = 0; j < k; ++j) { tv[j] = K[j]; tk[j] = V[j]; }
    return k;
}

// greedy choice of the groups after torch.topk (s2_choose of scale.cu for the triples, 4 dimensions; q2_choose of
// backend.cu for the quads, 3 dimensions): stable merge of the two top lists (grid 0 first on equal votes), bin
// centres, a bin within one step of a kept bin in every dimension is skipped (heading periodic)
static int choose(const CParams& P, const i64* v0, const i64* k0, int n0, const i64* v1, const i64* k1, int n1,
                  i64* gkey, i64* gvotes)
{
    const double two_pi = 2 * 3.141592653589793;
    const int groups = P.groups;
    double kc[64][4];
    int nk = 0, a = 0, b = 0;
    if (P.kind == 3) {
        const double cell = P.cell, ang = P.ang_step;
        const double lim_c = cell - 1e-9, lim_a = ang - 1e-9;
        while ((a < n0 || b < n1) && nk < groups) {
            const bool from0 = b >= n1 || (a < n0 && v0[a] >= v1[b]);
            const i64 v = from0 ? v0[a] : v1[b];
            const i64 full = from0 ? k0[a] : k1[b];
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
            if (keep) { kc[nk][0] = c0; kc[nk][1] = c1; kc[nk][2] = c2; kc[nk][3] = c3; gkey[nk] = full; gvotes[nk] = v; ++nk; }
        }
    } else {
        const double cell = P.cell, yaw_step = P.ang_step;
        while ((a < n0 || b < n1) && nk < groups) {
            const bool from0 = b >= n1 || (a < n0 && v0[a] >= v1[b]);
            const i64 v = from0 ? v0[a] : v1[b];
            const i64 full = from0 ? k0[a] : k1[b];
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
            if (ok) { kc[nk][0] = c0; kc[nk][1] = c1; kc[nk][2] = c2; gkey[nk] = full; gvotes[nk] = v; ++nk; }
        }
    }
    return nk;
}

// =====================================================================================================================
// pooled pairs, pooled fits, count, final fits (group_pool / group_solve3 of triples.cu, q2_pool_runs / q2_group_solve
// of backend.cu). The sums of a fit follow the reduction of the kernels' blocks of 256 threads (block_sums / block_sum):
// thread i % 256 adds the pairs i, i + 256, ... in order, a warp adds its 32 partial sums in the xor tree of
// __shfl_xor_sync (16, 8, 4, 2, 1), and the 8 warp sums are added in warp order starting from 0.
// =====================================================================================================================

static const int BT = 256;

template <int K>
static void block_total(double (*v)[K], double (&out)[K])
{
    for (int k = 0; k < K; ++k) {
        double s = 0.0;
        for (int w = 0; w < BT / 32; ++w) {
            double L[32];
            for (int l = 0; l < 32; ++l) L[l] = v[32 * w + l][k];
            for (int off = 16; off; off >>= 1)
                for (int l = 0; l < off; ++l) L[l] = L[l] + L[l + off];
            s += L[0];
        }
        out[k] = s;
    }
}

// block_fit2 / block_fit: rigid fit dst ~ R src + t over the pairs with use[i]; identity below three pairs
static void bfit(int np, const int* qi, const int* mi, const unsigned char* use, const double* xq, const double* xm,
                 double (&R)[9], double (&t)[3], int& cnt)
{
    static thread_local double v1[BT][7], v2[BT][10];
    std::memset(v1, 0, sizeof(v1));
    for (int i = 0; i < np; ++i)
        if (use[i]) {
            double* v = v1[i % BT];
            v[0] += 1.0;
            for (int a = 0; a < 3; ++a) { v[1 + a] += xq[3 * qi[i] + a]; v[4 + a] += xm[3 * (i64)mi[i] + a]; }
        }
    double s1[7];
    block_total<7>(v1, s1);
    const double W = s1[0];
    double cs[3], ct[3];
    for (int a = 0; a < 3; ++a) {
        cs[a] = s1[1 + a] / fmax(W, 1e-30);
        ct[a] = s1[4 + a] / fmax(W, 1e-30);
    }
    std::memset(v2, 0, sizeof(v2));
    for (int i = 0; i < np; ++i)
        if (use[i]) {
            double* v = v2[i % BT];
            double u[3], w[3];
            for (int a = 0; a < 3; ++a) {
                u[a] = xq[3 * qi[i] + a] - cs[a];
                w[a] = xm[3 * (i64)mi[i] + a] - ct[a];
                v[9] += u[a] * u[a] + w[a] * w[a];
            }
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) v[3 * a + b] += u[a] * w[b];
        }
    double s2[10];
    block_total<10>(v2, s2);
    double mm[3][3];
    for (int k = 0; k < 9; ++k) mm[k / 3][k % 3] = s2[k];
    const double g2 = s2[9];
    cnt = (int)(W + 0.5);
    double Rl[9];
    if (cnt >= 3) horn_rotation(mm, 0.5 * g2, Rl);
    else for (int k = 0; k < 9; ++k) Rl[k] = (k % 4) == 0;
    for (int k = 0; k < 9; ++k) R[k] = Rl[k];
    for (int a = 0; a < 3; ++a) t[a] = ct[a] - (Rl[3 * a] * cs[0] + Rl[3 * a + 1] * cs[1] + Rl[3 * a + 2] * cs[2]);
}

// block_select2: use[i] = |R src_i + t - dst_i| <= radius; whether a flag changed (a fit on an unchanged selection
// repeats the previous fit exactly, so the kernels of the quads, which always refit, give the same numbers)
static bool bselect(int np, const int* qi, const int* mi, const double* xq, const double* xm, const double (&R)[9],
                    const double (&t)[3], double radius, unsigned char* use)
{
    bool changed = false;
    for (int i = 0; i < np; ++i) {
        double e2 = 0.0;
        for (int a = 0; a < 3; ++a) {
            const double e = R[3 * a] * xq[3 * qi[i]] + R[3 * a + 1] * xq[3 * qi[i] + 1] + R[3 * a + 2] * xq[3 * qi[i] + 2]
                           + t[a] - xm[3 * (i64)mi[i] + a];
            e2 += e * e;
        }
        const unsigned char u = sqrt(e2) <= radius;
        changed |= u != use[i];
        use[i] = u;
    }
    return changed;
}

// pooled fit of one group: all pairs, then one pass per radius (refit when the selection changed)
static void pooled_fit(const std::vector<std::pair<int, int>>& pairs, const CParams& P, const double* xq, const double* xm,
                       double (&R)[9], double (&t)[3], int& cnt)
{
    const int np = (int)pairs.size();
    std::vector<int> qi(np), mi(np);
    std::vector<unsigned char> use(np, 1);
    for (int i = 0; i < np; ++i) { qi[i] = pairs[i].first; mi[i] = pairs[i].second; }
    bfit(np, qi.data(), mi.data(), use.data(), xq, xm, R, t, cnt);
    for (int k = 0; k < P.nradii; ++k)
        if (bselect(np, qi.data(), mi.data(), xq, xm, R, t, P.radii[k], use.data()))
            bfit(np, qi.data(), mi.data(), use.data(), xq, xm, R, t, cnt);
}

// cell range of the object grid (ocell of backend.cu): dense or occupied cells only (binary search)
static inline void ocell(const CMap& M, i64 cid, i64& s0, i64& n0)
{
    if (!M.okeys) { s0 = M.ostart[cid]; n0 = M.ocount[cid]; return; }
    int a = 0, b = M.nkeys;
    while (a < b) { const int m = (a + b) >> 1; if (M.okeys[m] < cid) a = m + 1; else b = m; }
    if (a < M.nkeys && M.okeys[a] == cid) { s0 = M.ostart[a]; n0 = M.ocount[a]; } else { s0 = 0; n0 = 0; }
}

// Unique matches of the query objects at the pose (R, t) (float32 as vote_ops.match_objects; the code of group_solve3
// and shift_counts): the nearest map object of every query object within the count radius, every map object keeps its
// closest query object. qi, mi: the matches in query order; returns their number.
static int match_count(const CMap& M, const double (&R)[9], double t0, double t1, double t2, const double* xq, int nq,
                       std::vector<int>& qi, std::vector<int>& mi)
{
    std::vector<int> mq(nq);
    std::vector<i64> pk2(nq);
    const double tx = t0 - M.ocx, ty = t1 - M.ocy, tz = t2 - M.ocz;
    for (int i = 0; i < nq; ++i) {
        const double ax = xq[3 * i], ay = xq[3 * i + 1], az = xq[3 * i + 2];
        i64 best = 0x7fffffffffffffffLL;
        float bd = 0.f;
        if (M.olocal)                              // option count_local (docs/scale_limits.md)
            best = count_near_local(R, t0, t1, t2, ax, ay, az, M.xm, M.oid, M.ostart, M.ocount, M.okeys, M.nkeys,
                                    M.onx, M.ony, M.llox, M.lloy, M.lc, M.lr, M.orad2, M.oinv_r2, bd);
        else {
            const float px = (float)((R[0] * ax + R[1] * ay + R[2] * az) + tx);
            const float py = (float)((R[3] * ax + R[4] * ay + R[5] * az) + ty);
            const float pz = (float)((R[6] * ax + R[7] * ay + R[8] * az) + tz);
            const i64 bx = (i64)floorf(((px - M.orad) - M.olox) * M.oc_inv);
            const i64 by = (i64)floorf(((py - M.orad) - M.oloy) * M.oc_inv);
            for (int c = 0; c < 4; ++c) {
                const i64 cx = bx + (c >> 1), cy = by + (c & 1);
                if (cx < 0 || cx >= M.onx || cy < 0 || cy >= M.ony) continue;
                i64 s0, n0;
                ocell(M, cx * M.ony + cy, s0, n0);
                for (i64 e = s0; e < s0 + n0; ++e) {
                    const float dx = M.ox[3 * e] - px, dy = M.ox[3 * e + 1] - py, dz = M.ox[3 * e + 2] - pz;
                    const float d2 = (dx * dx + dz * dz) + dy * dy;
                    if (d2 <= M.orad2) {
                        const i64 pk = ((i64)((d2 * M.oinv_r2) * 1048575.f) << CK_EBITS) | e;
                        if (pk < best) { best = pk; bd = d2; }
                    }
                }
            }
        }
        if (best != 0x7fffffffffffffffLL) {
            i64 qz = (i64)((bd * M.oinv_r2) * 1048575.f);
            if (qz > 1048575) qz = 1048575;
            mq[i] = (int)M.oid[best & CK_EMASK];
            pk2[i] = (qz << 20) | i;
        } else mq[i] = -1;
    }
    qi.clear();
    mi.clear();
    for (int i = 0; i < nq; ++i) {
        const int m = mq[i];
        if (m < 0) continue;
        bool win = true;
        for (int j = 0; j < nq && win; ++j)
            if (j != i && mq[j] == m && pk2[j] < pk2[i]) win = false;
        if (win) { qi.push_back(i); mi.push_back(m); }
    }
    return (int)qi.size();
}

// group_solve3 / q2_group_solve for one group: pooled fit, count at the pooled pose, fit on the matches with one pass
// within final_radius (used with >= 6 pairs). o: 27 numbers; matches: (query, map) pairs in query order.
static void group_solve(const std::vector<std::pair<int, int>>& pairs, const CParams& P, const CMap& M, const double* xq,
                        int nq, double* o, int* matches)
{
    double R[9], t[3];
    int cnt;
    pooled_fit(pairs, P, xq, M.xm, R, t, cnt);
    const int npair = cnt;
    o[0] = npair;
    for (int k = 0; k < 9; ++k) o[3 + k] = R[k];
    for (int k = 0; k < 3; ++k) o[12 + k] = t[k];
    std::vector<int> qi, mi;
    const int nmatch = match_count(M, R, t[0], t[1], t[2], xq, nq, qi, mi);
    for (int i = 0; i < nmatch; ++i) { matches[2 * i] = qi[i]; matches[2 * i + 1] = mi[i]; }
    std::vector<unsigned char> use(nmatch, 1);
    double Rf[9], tf[3];
    int nf;
    bfit(nmatch, qi.data(), mi.data(), use.data(), xq, M.xm, Rf, tf, nf);
    if (P.final_radius > 0) {
        double R2[9], t2[3];
        int n2;
        if (bselect(nmatch, qi.data(), mi.data(), xq, M.xm, Rf, tf, P.final_radius, use.data()))
            bfit(nmatch, qi.data(), mi.data(), use.data(), xq, M.xm, R2, t2, n2);
        else {
            for (int k = 0; k < 9; ++k) R2[k] = Rf[k];
            for (int k = 0; k < 3; ++k) t2[k] = tf[k];
            n2 = nf;
        }
        if (n2 >= 6) {
            for (int k = 0; k < 9; ++k) Rf[k] = R2[k];
            for (int k = 0; k < 3; ++k) tf[k] = t2[k];
        }
    }
    o[1] = npair >= 3 ? nmatch : 0;
    o[2] = nmatch;
    for (int k = 0; k < 9; ++k) o[15 + k] = Rf[k];
    for (int k = 0; k < 3; ++k) o[24 + k] = tf[k];
}

// Pooled pairs of every group from the (group << 56 | query object << 36 | map object) keys and their support
// (hash_best + pooled_pairs of triples.cu; q2_pool_runs + q2_group_solve of backend.cu): packed support =
// support << 40 | (2^40 - 1 - (q << PK_MBITS | m)); a pair is kept when its value is the best of its query object and of its
// map object in the group. In query-object order. kc: sorted by key.
static void pooled_pairs(const std::vector<std::pair<i64, u64>>& kc, int G,
                         std::vector<std::vector<std::pair<int, int>>>& pairs)
{
    pairs.assign(G, {});
    std::unordered_map<i64, u64> bm;
    bm.reserve(kc.size() * 2 + 1);
    std::vector<u64> pk(kc.size());
    for (size_t j = 0; j < kc.size(); ++j) {
        const i64 k = kc[j].first;
        const i64 g = k >> 56, q = (k >> 36) & 0xfffff, m = k & 0xfffffffffLL;
        pk[j] = (kc[j].second << 40) | ((1ULL << 40) - 1 - (u64)((q << PK_MBITS) | m));
        u64& b = bm[(g << 36) | m];
        b = std::max(b, pk[j]);
    }
    size_t a = 0;
    while (a < kc.size()) {
        const i64 gq = kc[a].first >> 36;
        size_t e = a;
        u64 bq = 0;
        while (e < kc.size() && (kc[e].first >> 36) == gq) { bq = std::max(bq, pk[e]); ++e; }
        for (size_t j = a; j < e; ++j) {
            const i64 k = kc[j].first;
            const i64 g = k >> 56, m = k & 0xfffffffffLL;
            if (pk[j] == bq && pk[j] == bm[(g << 36) | m] && g < G)
                pairs[g].push_back({(int)((k >> 36) & 0xfffff), (int)m});
        }
        a = e;
    }
}

// sorted keys -> (key, run length)
static void runs(std::vector<i64>& keys, std::vector<std::pair<i64, u64>>& kc)
{
    std::sort(keys.begin(), keys.end());
    kc.clear();
    for (size_t a = 0; a < keys.size();) {
        size_t e = a + 1;
        while (e < keys.size() && keys[e] == keys[a]) ++e;
        kc.push_back({keys[a], (u64)(e - a)});
        a = e;
    }
}

static void concat(std::vector<std::vector<i64>>& parts, std::vector<i64>& out)
{
    size_t n = 0;
    for (auto& p : parts) n += p.size();
    out.clear();
    out.reserve(n);
    for (auto& p : parts) out.insert(out.end(), p.begin(), p.end());
}

// =====================================================================================================================
// upright-free vote bins of the quads (vote3d.cu with bins = "quat", border = "nbsum"; docs/scale_vote3d.md and
// docs/scale_cpu3d.md): one grid of x, y, [z] and the rotation on the cube of the quaternion, the neighbour sums of the
// ntop largest bins, the greedy choice on the sums, the members = the candidates in the neighbourhood of a chosen bin.
// The per-item maths (bin keys, neighbour keys, frame of the query) is the code of item_math.cuh that the kernels
// compile. What differs by design and keeps the result: the votes per bin come from the hash group-by (as for today's
// bins), the votes of a neighbour from a hash table instead of a binary search in the sorted bins, and the group of a
// member from one sorted table of the chosen neighbourhoods instead of one binary search per group.
// =====================================================================================================================

// fit and bin key of every candidate (v3_bins, grid 0): raw[i] the key (SENT when the fit fails the residual gate),
// vk[i] the vote key (SENT also when an earlier ordering of the same query tuple with the same map quad passes the
// gate and has the same key: votes count distinct (query tuple, map quad) pairs)
static i64 v3_fit_bins(const CMap& M, const CParams& P, const std::vector<int>& pool, const double* xq, i64 n,
                       const double* lay, Work& W, Mem& mem)
{
    const i64* cand = W.cand.p;
    const unsigned* tw = W.twin.p;
    i64* raw = W.raw.ensure(std::max<i64>(n, 1));
    i64* vk = W.vk.ensure(std::max<i64>(n, 1));
    mem.add((double)n * 16.0);
    i64 nfits = 0;
#pragma omp parallel for schedule(static) reduction(+ : nfits) if (n > 2048)
    for (i64 i = 0; i < n; ++i) {
        const i64 key = cand[i];
        double R[9], t[3];
        if (!quad_fit_cand(key, pool, xq, M, P.fit_radius, R, t)) {
            raw[i] = vk[i] = SENT;
            continue;
        }
        const i64 b = v3_key(R, t, 0, lay);
        i64 v = b;
        const unsigned mask = tw[i];
        const int o = (int)((key >> 32) % 24);
        for (int k = 0; k < 24 && (mask >> k); ++k) {
            if (!((mask >> k) & 1)) continue;
            double R2[9], t2[3];
            if (quad_fit_cand(key - ((i64)(o - k) << 32), pool, xq, M, P.fit_radius, R2, t2)
                && v3_key(R2, t2, 0, lay) == b) { v = SENT; break; }
        }
        raw[i] = b;
        vk[i] = v;
        ++nfits;
    }
    return nfits;
}

// open-addressing table (bin key -> votes) of every partition of group_by, for the votes of the neighbour bins
static void v3_tables(Work& W, int NP, Mem& mem)
{
    if ((int)W.vt.size() < NP) W.vt.resize(NP);
    double bytes = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : bytes) if (NP > 1)
    for (int p = 0; p < NP; ++p) {
        VoteTab& T = W.vt[p];
        const auto& L = W.parts[p];
        int tb = 4;
        while (((size_t)1 << tb) < 2 * L.size()) ++tb;
        T.tb = tb;
        T.mask = ((u64)1 << tb) - 1;
        T.kv.assign((size_t)1 << tb, std::make_pair(SENT, (i64)0));
        for (const auto& kv : L) {
            u64 h = ((u64)kv.first * 0xC2B2AE3D27D4EB4FULL) >> (64 - tb);
            while (T.kv[h].first != SENT) h = (h + 1) & T.mask;
            T.kv[h] = kv;
        }
        bytes += (double)T.kv.size() * 16;
    }
    mem.add(bytes);
}

// sum of the votes of the bins `keys` (c keys): the table slots of all keys are computed and prefetched first, then
// probed (integer sum, order-free)
static inline i64 v3_sum_votes(const Work& W, int pbits, const i64* keys, int c)
{
    const int B = 64;
    const std::pair<i64, i64>* base[B];
    u64 slot[B], mask[B];
    i64 s = 0;
    for (int e0 = 0; e0 < c; e0 += B) {
        const int m = std::min(B, c - e0);
        for (int j = 0; j < m; ++j) {
            const VoteTab& T = W.vt[part_of(keys[e0 + j], pbits)];
            base[j] = T.kv.data();
            mask[j] = T.mask;
            slot[j] = ((u64)keys[e0 + j] * 0xC2B2AE3D27D4EB4FULL) >> (64 - T.tb);
            __builtin_prefetch(base[j] + slot[j]);
        }
        for (int j = 0; j < m; ++j) {
            const i64 key = keys[e0 + j];
            u64 h = slot[j];
            for (;;) {
                const i64 k = base[j][h].first;
                if (k == key) { s += base[j][h].second; break; }
                if (k == SENT) break;
                h = (h + 1) & mask[j];
            }
        }
    }
    return s;
}

// Rotation part of the neighbours of every rotation cell (4 faces x n^3): the sorted unique rotation fields (face and
// three indices, 2 + 3 rb bits) of v3_nbkey for the 27 rotation offsets, computed once per (n, rb) with v3_nbkey itself
// (translation offset 0). The rotation part of a neighbour key depends on the rotation cell and offset only, and the
// translation part on the translation fields and offset only (v3_nbkey: key = translation << (2 + 3 rb) | rotation).
struct RotNb {
    int n = 0, rb = 0;
    std::vector<int> rot;              // 27 per cell, the first cnt[cell] used, ascending
    std::vector<unsigned char> cnt;
};

static const RotNb& v3_rot_table(const double* lay)
{
    static std::mutex mu;
    static std::vector<std::unique_ptr<RotNb>> cache;
    const int n = (int)lay[9], rb = (int)lay[8];
    std::lock_guard<std::mutex> lock(mu);
    for (const auto& t : cache)
        if (t->n == n && t->rb == rb) return *t;
    auto t = std::make_unique<RotNb>();
    t->n = n;
    t->rb = rb;
    const i64 cells = 4LL * n * n * n;
    t->rot.assign(27 * cells, 0);
    t->cnt.assign(cells, 0);
    double l2[32];
    for (int k = 0; k < 32; ++k) l2[k] = lay[k];
    l2[7] = 0;                                         // no z field: e = x + 3 y + 9 (ra + 3 rb + 9 rc) digits
    const i64 tr0[3] = {0, 0, 0};
    for (i64 cell = 0; cell < cells; ++cell) {
        const int face = (int)(cell / ((i64)n * n * n));
        const int r[3] = {(int)(cell / (n * n) % n), (int)(cell / n % n), (int)(cell % n)};
        i64 k[27];
        for (int j = 0; j < 27; ++j) k[j] = v3_nbkey(tr0, face, r, 4 + 9 * j, l2);   // x, y digits 1: offset 0
        std::sort(k, k + 27);
        const int c = (int)(std::unique(k, k + 27) - k);
        t->cnt[cell] = (unsigned char)c;
        for (int j = 0; j < c; ++j) t->rot[27 * cell + j] = (int)k[j];
    }
    cache.push_back(std::move(t));
    return *cache.back();
}

// The sorted unique neighbour keys of a bin of grid 0 (the row of v3_nbsum: the keys of v3_nbkey for e < NB, sorted,
// duplicates removed); returns their number. When no translation field wraps (every field in [1, 2^bits - 2]), the row
// is the translation offsets in ascending lexicographic order (x, y, [z]; the fields are packed from x down, so these
// translation parts ascend and differ) times the sorted unique rotation part of the cell (v3_rot_table): ascending and
// unique without a sort, without tan and atan per query. Otherwise the keys of v3_nbkey, sorted. Same row either way
// (unit test test_neighbour_rows_match_kernel: every rotation cell, also at the ends of the translation fields, against
// the kernel).
static int v3_row(i64 key, const double* lay, int NB, i64* row, const RotNb* tab)
{
    i64 tr[3];
    int face, r[3];
    v3_decode(key, lay, tr, face, r);
    const int bx = (int)lay[5], by = (int)lay[6], bz = (int)lay[7], rb = (int)lay[8], n = (int)lay[9];
    bool inside = tr[0] >= 1 && tr[0] <= (1LL << bx) - 2 && tr[1] >= 1 && tr[1] <= (1LL << by) - 2;
    if (bz) inside = inside && tr[2] >= 1 && tr[2] <= (1LL << bz) - 2;
    if (inside && tab) {
        const i64 cell = (((i64)face * n + r[0]) * n + r[1]) * n + r[2];
        const int* rk = &tab->rot[27 * cell];
        const int c = tab->cnt[cell];
        const int zlo = bz ? -1 : 0, zhi = bz ? 1 : 0, sh = 2 + 3 * rb;
        int m = 0;
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dz = zlo; dz <= zhi; ++dz) {
                    i64 t = ((tr[0] + dx) << by) | (tr[1] + dy);
                    if (bz) t = (t << bz) | (tr[2] + dz);
                    t <<= sh;
                    for (int j = 0; j < c; ++j) row[m++] = t | rk[j];
                }
        return m;
    }
    for (int e = 0; e < NB; ++e) row[e] = v3_nbkey(tr, face, r, e, lay);
    std::sort(row, row + NB);
    return (int)(std::unique(row, row + NB) - row);
}

// The k largest bins (votes, key) in the order of torch.topk on CUDA. k <= 32: top_list (bitonic rule). k > 32
// (measured 2026-11-20, torch 2.15: 7,380 int64 tensors of 1 to 3 million entries with many ties, k 33 to 1,024; the
// path of a stable sort): votes descending, ties in index order, and the index of a bin is the rank of its key.
static void v3_top(Work& W, int NP, i64 u, int k, std::vector<std::pair<i64, i64>>& top)
{
    top.clear();
    if (k <= 0) return;
    if (k <= 32) {
        i64 tv[32], tk[32];
        const int m = top_list(W, NP, 0, u, tv, tk, k);
        for (int j = 0; j < m && j < k; ++j) top.push_back({tv[j], tk[j]});
        return;
    }
    const int T = omp_get_max_threads();
    // k-th largest vote
    std::vector<std::vector<i64>> loc(T);
#pragma omp parallel if (NP > 1)
    {
        auto& h = loc[omp_get_thread_num()];
        h.clear();
#pragma omp for schedule(dynamic, 4)
        for (int p = 0; p < NP; ++p)
            for (const auto& kv : W.parts[p]) {
                if ((int)h.size() < k) { h.push_back(kv.second); std::push_heap(h.begin(), h.end(), std::greater<i64>()); }
                else if (kv.second > h.front()) {
                    std::pop_heap(h.begin(), h.end(), std::greater<i64>());
                    h.back() = kv.second;
                    std::push_heap(h.begin(), h.end(), std::greater<i64>());
                }
            }
    }
    std::vector<i64> best;
    for (auto& h : loc) best.insert(best.end(), h.begin(), h.end());
    std::sort(best.begin(), best.end(), std::greater<i64>());
    const i64 kth = best[std::min<size_t>(k, best.size()) - 1];
    // bins above kth (fewer than k) and the k smallest keys among the bins equal to kth
    std::vector<std::vector<std::pair<i64, i64>>> lg(T), le(T);
#pragma omp parallel if (NP > 1)
    {
        auto& G = lg[omp_get_thread_num()];
        auto& E = le[omp_get_thread_num()];            // max-heap by key, at most k
#pragma omp for schedule(dynamic, 4)
        for (int p = 0; p < NP; ++p)
            for (const auto& kv : W.parts[p]) {
                if (kv.second > kth) G.push_back({kv.second, kv.first});
                else if (kv.second == kth) {
                    if ((int)E.size() < k) { E.push_back(kv); std::push_heap(E.begin(), E.end()); }
                    else if (kv.first < E.front().first) {
                        std::pop_heap(E.begin(), E.end());
                        E.back() = kv;
                        std::push_heap(E.begin(), E.end());
                    }
                }
            }
    }
    for (auto& v : lg) top.insert(top.end(), v.begin(), v.end());
    std::sort(top.begin(), top.end(), [](const std::pair<i64, i64>& a, const std::pair<i64, i64>& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    std::vector<std::pair<i64, i64>> eq;
    for (auto& v : le) eq.insert(eq.end(), v.begin(), v.end());
    std::sort(eq.begin(), eq.end());
    for (size_t j = 0; j < eq.size() && (int)top.size() < k; ++j) top.push_back({eq[j].second, eq[j].first});
}

// Neighbour sums of the top bins (v3_nbsum): per top bin the sorted unique keys of its 3^d neighbour bins (row of NB
// slots, the first rown[j] used) and the sum of their votes (integer, order-free)
static void v3_nbsum(const Work& W, int pbits, const std::vector<std::pair<i64, i64>>& top, const double* lay, int NB,
                     std::vector<i64>& rows, std::vector<int>& rown, std::vector<i64>& nbv)
{
    const int ntop = (int)top.size();
    rows.resize((size_t)ntop * NB);
    rown.resize(ntop);
    nbv.resize(ntop);
    const RotNb* tab = &v3_rot_table(lay);
#pragma omp parallel for schedule(dynamic, 8) if (ntop > 16)
    for (int j = 0; j < ntop; ++j) {
        i64* row = &rows[(size_t)j * NB];
        const int c = v3_row(top[j].second, lay, NB, row, tab);
        rown[j] = c;
        nbv[j] = v3_sum_votes(W, pbits, row, c);
    }
}

// greedy choice on the sums (v3_nbchoose): the top bins by their sums descending (ties in top order: torch.sort,
// stable); a bin in the neighbourhood of a chosen one is skipped. Returns the number of groups; gj: the top row of
// every group, gvotes: its sum.
static int v3_choose(const std::vector<std::pair<i64, i64>>& top, const std::vector<i64>& rows,
                     const std::vector<int>& rown, const std::vector<i64>& nbv, int NB, int groups, int* gj, i64* gvotes)
{
    const int ntop = (int)top.size();
    std::vector<int> order(ntop);
    for (int j = 0; j < ntop; ++j) order[j] = j;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return nbv[a] > nbv[b]; });
    int nk = 0;
    for (int i = 0; i < ntop && nk < groups; ++i) {
        const int jj = order[i];
        const i64 key = top[jj].second;
        bool ok = true;
        for (int g = 0; g < nk && ok; ++g)
            if (v3_inrow(&rows[(size_t)gj[g] * NB], rown[gj[g]], key)) ok = false;
        if (ok) { gj[nk] = jj; gvotes[nk] = nbv[jj]; ++nk; }
    }
    return nk;
}

// =====================================================================================================================
// one query
// =====================================================================================================================

extern "C" int cpu_run(const CMap* Mp, const CParams* Pp, const double* x, int n, COut* out, int* matches, void* ctx)
{
    const CMap& M = *Mp;
    const CParams& P = *Pp;
    Work& W = *(Work*)ctx;
    Mem mem;
    std::memset(out, 0, sizeof(COut));
    const double t0 = now();
    const bool tri = P.kind == 3;
    const int G = P.groups;
    if (G < 1 || G > 64) return -1;
    if (tri && n < std::max(P.min_landmarks, 4)) { out->t_total = now() - t0; return 0; }
    // query tuples and descriptors
    std::vector<int> pool;
    const int nvalid = query_pool(x, n, P, pool);
    const int T = std::min(nvalid, P.query_cap);
    std::vector<double> h;
    std::vector<unsigned char> good;
    query_descriptors(x, pool, T, P, h, good);
    out->tuples = T;
    i64 probes = 0;
    for (unsigned char c : good) probes += c;
    out->probes = probes;
    mem.add((double)h.size() * 8 + good.size() + pool.size() * 4);
    double t1 = now();
    out->t_pool = t1 - t0;
    // lookup
    i64 kept = 0, tested = 0;
    const int nper = tri ? 6 : 24;
    const i64 n_all = tri ? lookup<5>(M, P, h, good, nper, W, mem, kept, tested)
                          : lookup<6>(M, P, h, good, nper, W, mem, kept, tested);
    out->candidates = n_all;
    out->kept = kept;
    out->tested = tested;
    double t2 = now();
    out->t_lookup = t2 - t1;
    if (!kept) { out->t_total = now() - t0; out->work_bytes = mem.peak; return 0; }
    const int TH = omp_get_max_threads();
    if ((int)W.tl.size() < TH) { W.tl.resize(TH); W.tl2.resize(TH); }
    const i64* cand = W.cand.p;
    i64 m1 = 0, gvotes[64];
    int ng = 0;
    double t4;
    // member key of candidate i in group g: (group << 56 | query object << 36 | map object) of its pairs
    auto member_keys = [&](std::vector<i64>& L, i64 i, i64 g) {
        const int slot = (int)(cand[i] >> 32);
        const i64 row = cand[i] & 0xffffffffLL;
        if (tri) {
            const int t = slot / 6, o = slot % 6;
            for (int a = 0; a < 3; ++a) {
                const i64 q = pool[3 * t + PERM3[o][a]], m = M.mtup[3 * row + a];
                L.push_back((g << 56) | (q << 36) | m);
            }
        } else {
            const int t = slot / 24, o = slot % 24;
            int mv[4];
            quad_row(M, row, mv);
            for (int a = 0; a < 4; ++a) {
                const i64 q = pool[4 * t + PERM4[o][a]], m = mv[a];
                L.push_back((g << 56) | (q << 36) | m);
            }
        }
    };
    if (!tri && P.v3) {
        // ---- upright-free bins: frame, fits and keys, votes per bin, the largest bins, neighbour sums, choice
        double lay[32];
        for (int k = 0; k < 32; ++k) lay[k] = P.lay[k];
        if (P.v3_query) v3_query_frame(x, pool.data(), nvalid, lay + 16);
        const i64 nfits = v3_fit_bins(M, P, pool, x, kept, lay, W, mem);
        double t3 = now();
        out->t_fit = t3 - t2;
        i64 u0 = 0, u1 = 0;
        const int NPused = group_by(W.vk.p, kept, W, mem, u0, u1);
        out->bins = u0;
        if (!u0) { out->t_total = now() - t0; out->work_bytes = mem.peak; return 0; }
        out->fits = nfits;
        int pbits = 0;
        while ((1 << pbits) < NPused) ++pbits;
        v3_tables(W, NPused, mem);
        double t3a = now();
        out->t_vgroup = t3a - t3;
        const int ntop = (int)std::min<i64>(P.v3_ntop > 0 ? P.v3_ntop : 1024, u0);
        std::vector<std::pair<i64, i64>> top;
        v3_top(W, NPused, u0, ntop, top);
        double t3b = now();
        out->t_vtop = t3b - t3a;
        const int NB = lay[7] > 0 ? 729 : 243;
        std::vector<i64> rows, nbv;
        std::vector<int> rown;
        v3_nbsum(W, pbits, top, lay, NB, rows, rown, nbv);
        mem.add((double)rows.size() * 8 + (double)top.size() * 28);
        int gj[64];
        ng = v3_choose(top, rows, rown, nbv, NB, G, gj, gvotes);
        t4 = now();
        out->t_vnb = t4 - t3b;
        out->t_vote = t4 - t3;
        // members: the first group whose neighbourhood holds the candidate's bin (one sorted table of the
        // neighbourhoods of the chosen bins, the smallest group per key)
        std::vector<std::pair<i64, int>> tab;
        for (int g = 0; g < ng; ++g)
            for (int e = 0; e < rown[gj[g]]; ++e) tab.push_back({rows[(size_t)gj[g] * NB + e], g});
        std::sort(tab.begin(), tab.end());
        tab.erase(std::unique(tab.begin(), tab.end(), [](const std::pair<i64, int>& a, const std::pair<i64, int>& b) {
            return a.first == b.first; }), tab.end());
        const i64* raw = W.raw.p;
        for (auto& v : W.tl) v.clear();
        for (auto& v : W.tl2) v.clear();
#pragma omp parallel reduction(+ : m1) if (kept > P.par_min)
        {
            auto& L = W.tl[omp_get_thread_num()];
            L.clear();
#pragma omp for schedule(static)
            for (i64 i = 0; i < kept; ++i) {
                const i64 b0 = raw[i];
                if (b0 == SENT) continue;
                const auto it = std::lower_bound(tab.begin(), tab.end(), std::make_pair(b0, -1));
                if (it == tab.end() || it->first != b0) continue;
                ++m1;
                member_keys(L, i, it->second);
            }
        }
    } else {
        // fits and bin keys, votes
        const i64 nfits = fit_bins(M, P, pool, x, kept, W, mem);
        double t3 = now();
        out->t_fit = t3 - t2;
        i64 u0 = 0, u1 = 0;
        const int NPused = group_by(W.vk.p, 2 * kept, W, mem, u0, u1);
        out->bins = u0 + u1;
        if (!u0) { out->t_total = now() - t0; out->work_bytes = mem.peak; return 0; }
        out->fits = nfits;
        i64 tv0[32], tk0[32], tv1[32], tk1[32];
        const int n0 = top_list(W, NPused, 0, u0, tv0, tk0);
        const int n1 = top_list(W, NPused, 1, u1, tv1, tk1);
        i64 gkey[64];
        ng = choose(P, tv0, tk0, n0, tv1, tk1, n1, gkey, gvotes);
        t4 = now();
        out->t_vote = t4 - t3;
        // members of the chosen bins: grid 1 first (the reference); their pooled-pair keys with support
        // every per-thread list is emptied here: a stage that runs on fewer threads (small queries) must not see the
        // keys that another thread left from an earlier query
        for (auto& v : W.tl) v.clear();
        for (auto& v : W.tl2) v.clear();
        const i64* raw = W.raw.p;
#pragma omp parallel reduction(+ : m1) if (kept > P.par_min)
        {
            auto& L = W.tl[omp_get_thread_num()];
            L.clear();
#pragma omp for schedule(static)
            for (i64 i = 0; i < kept; ++i) {
                if (raw[2 * i] == SENT) continue;
                const i64 b0 = raw[2 * i], b1 = raw[2 * i + 1];
                int g0 = -1, g1 = -1;
                for (int j = 0; j < ng; ++j) {
                    if (gkey[j] == b1) g1 = j;
                    if (gkey[j] == b0) g0 = j;
                }
                const i64 g = g1 >= 0 ? g1 : g0;
                if (g < 0) continue;
                ++m1;
                member_keys(L, i, g);
            }
        }
    }
    std::vector<i64> mk;
    concat(W.tl, mk);
    std::vector<std::pair<i64, u64>> kc;
    runs(mk, kc);
    mem.add((double)mk.capacity() * 8 + kc.capacity() * 16);
    std::vector<std::vector<std::pair<int, int>>> pairs;
    pooled_pairs(kc, G, pairs);
    double t5 = now();
    out->t_members = t5 - t4;
    i64 m2 = 0;
    i64 gv[64];
    for (int j = 0; j < ng; ++j) gv[j] = gvotes[j];
    if (tri && P.regroup > 0) {
        // pooled fit of every group (group_pool), then membership by residual (s2_regroup)
        std::vector<double> gpose(13 * (size_t)G, 0.0);
#pragma omp parallel for schedule(dynamic, 1)
        for (int g = 0; g < ng; ++g) {
            double R[9], t[3];
            int cnt;
            pooled_fit(pairs[g], P, x, M.xm, R, t, cnt);
            double* o = &gpose[13 * (size_t)g];
            o[0] = cnt;
            for (int k = 0; k < 9; ++k) o[1 + k] = R[k];
            for (int k = 0; k < 3; ++k) o[10 + k] = t[k];
        }
        double t5b = now();
        out->t_pooled = t5b - t5;
        const double radius = P.regroup;
        const i64 NT = M.ntup;
        const i64* raw = W.raw.p;
        for (auto& v : W.tl) v.clear();
        for (auto& v : W.tl2) v.clear();
#pragma omp parallel reduction(+ : m2) if (kept > P.par_min)
        {
            auto& L = W.tl[omp_get_thread_num()];
            auto& L2 = W.tl2[omp_get_thread_num()];
            L.clear();
            L2.clear();
#pragma omp for schedule(static)
            for (i64 i = 0; i < kept; ++i) {
                if (raw[2 * i] == SENT) continue;
                const i64 c = cand[i];
                const int slot = (int)(c >> 32), row = (int)(c & 0xffffffffLL), t = slot / 6, o = slot % 6;
                int qv[3], mv[3];
                double Pq[3][3], Q[3][3];
                for (int k = 0; k < 3; ++k) {
                    qv[k] = pool[3 * t + PERM3[o][k]];
                    mv[k] = M.mtup[3 * (i64)row + k];
                    for (int d = 0; d < 3; ++d) { Pq[k][d] = x[3 * qv[k] + d]; Q[k][d] = M.xm[3 * (i64)mv[k] + d]; }
                }
                int gsel = -1;
                for (int g = 0; g < ng && gsel < 0; ++g) {
                    const double* p = &gpose[13 * (size_t)g];
                    if (p[0] < 3) continue;
                    bool all = true;
                    for (int k = 0; k < 3 && all; ++k) {
                        double e2 = 0.0;
                        for (int d = 0; d < 3; ++d) {
                            const double e = p[1 + 3 * d] * Pq[k][0] + p[2 + 3 * d] * Pq[k][1] + p[3 + 3 * d] * Pq[k][2]
                                           + p[10 + d] - Q[k][d];
                            e2 += e * e;
                        }
                        all = sqrt(e2) <= radius;
                    }
                    if (all) gsel = g;
                }
                if (gsel < 0) continue;
                ++m2;
                const i64 g = gsel;
                for (int a = 0; a < 3; ++a) L.push_back((g << 56) | ((i64)qv[a] << 36) | (i64)mv[a]);
                L2.push_back((g << RK_GSHIFT) | ((i64)t * NT + row));
            }
        }
        concat(W.tl, mk);
        runs(mk, kc);
        std::vector<i64> pk;
        concat(W.tl2, pk);
        std::sort(pk.begin(), pk.end());
        pk.erase(std::unique(pk.begin(), pk.end()), pk.end());
        for (int j = 0; j < G; ++j) gv[j] = 0;
        for (i64 v : pk) ++gv[v >> RK_GSHIFT];
        mem.add((double)(mk.capacity() + pk.capacity()) * 8);
        pooled_pairs(kc, G, pairs);
        out->t_regroup = now() - t5b;
    }
    double t6 = now();
    // pooled fits, count, final fits of every group
    for (int j = 0; j < 64; ++j) out->gvotes[j] = 0;
    std::memset(matches, 0, sizeof(int) * 2 * (size_t)G * n);
#pragma omp parallel for schedule(dynamic, 1)
    for (int g = 0; g < ng; ++g) group_solve(pairs[g], P, M, x, n, &out->gout[27 * g], matches + 2 * (size_t)g * n);
    for (int j = 0; j < ng; ++j) out->gvotes[j] = gv[j];
    out->groups = ng;
    out->members = std::max(m1, m2);
    const double t7 = now();
    out->t_group = t7 - t6;
    out->t_total = t7 - t0;
    out->work_bytes = mem.peak;
    return 0;
}

// counts of the query at the pose (R, t + shift) for every horizontal shift (shift_counts of triples.cu)
extern "C" void cpu_shift_counts(const CMap* Mp, const double* Rt, const double* shifts, int nshift, const double* x,
                                 int n, int* out)
{
    const CMap& M = *Mp;
    double R[9];
    for (int k = 0; k < 9; ++k) R[k] = Rt[k];
#pragma omp parallel for schedule(dynamic, 1)
    for (int s = 0; s < nshift; ++s) {
        std::vector<int> qi, mi;
        out[s] = match_count(M, R, Rt[9] + shifts[2 * s], Rt[10] + shifts[2 * s + 1], Rt[11], x, n, qi, mi);
    }
}

// ---- checks ---------------------------------------------------------------------------------------------------------

// query tuples and descriptors: pool (cap, width), h (nper cap, D), good; returns the number of tuples before the cap
extern "C" int cpu_debug_tuples(const CParams* Pp, const double* x, int n, int* pool_out, double* h_out,
                                unsigned char* good_out)
{
    const CParams& P = *Pp;
    std::vector<int> pool;
    const int nvalid = query_pool(x, n, P, pool);
    std::vector<double> h;
    std::vector<unsigned char> good;
    query_descriptors(x, pool, std::min(nvalid, P.query_cap), P, h, good);
    std::memcpy(pool_out, pool.data(), pool.size() * sizeof(int));
    std::memcpy(h_out, h.data(), h.size() * sizeof(double));
    std::memcpy(good_out, good.data(), good.size());
    return nvalid;
}

// candidates of one query (keys, twin masks; at most `capacity` copied); returns the number of all pairs
extern "C" i64 cpu_debug_lookup(const CMap* Mp, const CParams* Pp, const double* x, int n, i64* keys, unsigned* twin,
                                i64 capacity, i64* kept_out, i64* tested_out, void* ctx)
{
    const CMap& M = *Mp;
    const CParams& P = *Pp;
    Work& W = *(Work*)ctx;
    Mem mem;
    std::vector<int> pool;
    const int nvalid = query_pool(x, n, P, pool);
    std::vector<double> h;
    std::vector<unsigned char> good;
    query_descriptors(x, pool, std::min(nvalid, P.query_cap), P, h, good);
    i64 kept = 0, tested = 0;
    const i64 n_all = P.kind == 3 ? lookup<5>(M, P, h, good, 6, W, mem, kept, tested)
                                  : lookup<6>(M, P, h, good, 24, W, mem, kept, tested);
    const i64 m = std::min(kept, capacity);
    std::memcpy(keys, W.cand.p, m * sizeof(i64));
    std::memcpy(twin, W.twin.p, m * sizeof(unsigned));
    *kept_out = kept;
    *tested_out = tested;
    return n_all;
}

// triples: tq (4 per candidate) and the gate of candidate keys (the numbers of tri_fit_c)
extern "C" void cpu_debug_tri_fit(const CMap* Mp, const CParams* Pp, const double* x, int n, const i64* cand, i64 nc,
                                  double* tq_out, int* ok_out)
{
    std::vector<int> pool;
    query_pool(x, n, *Pp, pool);
    for (i64 i = 0; i < nc; ++i) {
        double tq[4];
        const double rms = tri_fit_cand((int)((cand[i] >> 32) & 0xffff), cand[i] & 0xffffffffLL, pool, x, *Mp, tq);
        for (int k = 0; k < 4; ++k) tq_out[4 * i + k] = tq[k];
        ok_out[i] = rms <= Pp->fit_radius ? 0 : -1;
    }
}

// quads: R, t (12 per candidate) and the gate (the numbers of q2_fit_rt)
extern "C" void cpu_debug_quad_fit(const CMap* Mp, const CParams* Pp, const double* x, int n, const i64* cand, i64 nc,
                                   double* rt_out, int* ok_out)
{
    std::vector<int> pool;
    query_pool(x, n, *Pp, pool);
    for (i64 i = 0; i < nc; ++i) {
        double R[9], t[3];
        ok_out[i] = quad_fit_cand(cand[i], pool, x, *Mp, Pp->fit_radius, R, t) ? 0 : -1;
        for (int k = 0; k < 9; ++k) rt_out[12 * i + k] = R[k];
        for (int k = 0; k < 3; ++k) rt_out[12 * i + 9 + k] = t[k];
    }
}

// the four objects of map quads (layout rows) as the engine reads them (plain or 8-byte form)
extern "C" void cpu_debug_quad_rows(const CMap* Mp, const i64* rows, i64 n, int* out)
{
    for (i64 i = 0; i < n; ++i) {
        int m[4];
        quad_row(*Mp, rows[i], m);
        for (int a = 0; a < 4; ++a) out[4 * i + a] = m[a];
    }
}

// vote3d: the top k bins of a vote vector whose index is the bin key, through v3_top (partitions as the group-by of a
// large query: 8 by the hash of the key); values and keys in the order of torch.topk
extern "C" int cpu_topk_v3(const i64* v, i64 u, int k, i64* tv, i64* ti, void* ctx)
{
    Work& W = *(Work*)ctx;
    const int pbits = 3, NP = 1 << pbits;
    if ((int)W.parts.size() < NP) W.parts.resize(NP);
    for (int p = 0; p < NP; ++p) W.parts[p].clear();
    for (i64 i = 0; i < u; ++i) W.parts[part_of(i, pbits)].push_back({i, v[i]});
    k = (int)std::min<i64>(k, u);
    std::vector<std::pair<i64, i64>> top;
    v3_top(W, NP, u, k, top);
    for (size_t j = 0; j < top.size(); ++j) { tv[j] = top[j].first; ti[j] = top[j].second; }
    return (int)top.size();
}

// vote3d: frame of the query, fit keys and vote keys (twin rule) of candidate keys with their twin masks (v3_bins)
extern "C" void cpu_debug_v3_keys(const CMap* Mp, const CParams* Pp, const double* x, int n, const i64* cand,
                                  const unsigned* twin, i64 nc, i64* raw_out, i64* vk_out, double* F_out)
{
    const CParams& P = *Pp;
    std::vector<int> pool;
    const int nvalid = query_pool(x, n, P, pool);
    double lay[32];
    for (int k = 0; k < 32; ++k) lay[k] = P.lay[k];
    if (P.v3_query) v3_query_frame(x, pool.data(), nvalid, lay + 16);
    for (int k = 0; k < 9; ++k) F_out[k] = lay[16 + k];
    Work W;
    Mem mem;
    std::memcpy(W.cand.ensure(std::max<i64>(nc, 1)), cand, nc * sizeof(i64));
    std::memcpy(W.twin.ensure(std::max<i64>(nc, 1)), twin, nc * sizeof(unsigned));
    v3_fit_bins(*Mp, P, pool, x, nc, lay, W, mem);
    std::memcpy(raw_out, W.raw.p, nc * sizeof(i64));
    std::memcpy(vk_out, W.vk.p, nc * sizeof(i64));
}

// vote3d: the sorted unique neighbour keys of bins (rows of NB = 3^d slots, the first rown[j] used)
extern "C" void cpu_debug_v3_rows(const CParams* Pp, const i64* keys, i64 n, i64* rows, int* rown, int table)
{
    const double* lay = Pp->lay;
    const int NB = lay[7] > 0 ? 729 : 243;
    const RotNb* tab = table ? &v3_rot_table(lay) : nullptr;
#pragma omp parallel for schedule(static)
    for (i64 j = 0; j < n; ++j) rown[j] = v3_row(keys[j], lay, NB, rows + j * NB, tab);
}

// torch.topk emulation on a plain vote vector (index = position): values and indices of the top k <= 32
extern "C" int cpu_topk32(const i64* v, i64 u, int k, i64* tv, i64* ti)
{
    k = (int)std::min<i64>(k, std::min<i64>(u, 32));
    if (k <= 0) return 0;
    std::vector<i64> tmp(v, v + u);
    std::nth_element(tmp.begin(), tmp.begin() + (k - 1), tmp.end(), std::greater<i64>());
    const i64 kth = tmp[k - 1];
    i64 K[32], V[32];
    int m = 0;
    for (i64 i = 0; i < u; ++i)
        if (v[i] > kth) { K[m] = v[i]; V[m] = i; ++m; }
    for (i64 i = 0; i < u && m < k; ++i)
        if (v[i] == kth) { K[m] = v[i]; V[m] = i; ++m; }
    bitonic32(K, V, m);
    for (int j = 0; j < k; ++j) { tv[j] = K[j]; ti[j] = V[j]; }
    return k;
}
