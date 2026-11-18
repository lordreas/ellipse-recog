// Map triples of the scale kernels (prepended to lookup_inplace.cu and scale.cu). Two forms, same values:
// - plain: three int32 object indices per layout row (mtup[3 row + k]);
// - packed (8 bytes per triple, scale work beyond S7): the anchor in a renumbering of the map objects along the
//   drive (int32) and the two other members as signed 16-bit offsets from it; n2o maps the renumbering back to
//   the original object indices, so every kernel sees the original indices (same answers). A triple whose
//   offsets do not fit has the first offset -32768 and its three indices in a side table (rows sorted).
typedef long long i64;

struct Tup {
    const int* mtup;            // plain form, or nullptr
    const int2* pk;             // packed form
    const int* n2o;
    const i64* exrow;
    const int* ext;
    int nexc;
};

__device__ __forceinline__ void tri_objs(const Tup& t, i64 row, int (&m)[3])
{
    if (t.mtup) {
        m[0] = t.mtup[3 * row]; m[1] = t.mtup[3 * row + 1]; m[2] = t.mtup[3 * row + 2];
        return;
    }
    const int2 v = t.pk[row];
    const int o1 = (int)(short)(v.y & 0xffff), o2 = (int)(short)((unsigned)v.y >> 16);
    if (o1 == -32768) {
        int a = 0, b = t.nexc;
        while (a < b) { const int mid = (a + b) >> 1; if (t.exrow[mid] < row) a = mid + 1; else b = mid; }
        m[0] = t.ext[3 * a]; m[1] = t.ext[3 * a + 1]; m[2] = t.ext[3 * a + 2];
        return;
    }
    m[0] = t.n2o[v.x]; m[1] = t.n2o[v.x + o1]; m[2] = t.n2o[v.x + o2];
}

// Map quads (lookup_inplace.py, InplaceGrid.pack for quads): plain, four int32 per row (mtup), or packed in 8 bytes
// (pk read as one unsigned 64-bit word): bits 0-24 the anchor in the renumbering, then three signed 13-bit offsets of
// the other members (bits 25-37, 38-50, 51-63); a quad whose offsets do not fit has the first offset -4096 and its
// four indices in the side table (4 per row, rows sorted).
__device__ __forceinline__ void quad_objs(const Tup& t, i64 row, int (&m)[4])
{
    if (t.mtup) {
        m[0] = t.mtup[4 * row]; m[1] = t.mtup[4 * row + 1]; m[2] = t.mtup[4 * row + 2]; m[3] = t.mtup[4 * row + 3];
        return;
    }
    const unsigned long long w = ((const unsigned long long*)t.pk)[row];
    const int a = (int)(w & 0x1ffffffULL);
    const int o1 = ((int)((w >> 25) & 0x1fffULL) ^ 0x1000) - 0x1000;
    if (o1 == -4096) {
        int lo = 0, hi = t.nexc;
        while (lo < hi) { const int mid = (lo + hi) >> 1; if (t.exrow[mid] < row) lo = mid + 1; else hi = mid; }
        m[0] = t.ext[4 * lo]; m[1] = t.ext[4 * lo + 1]; m[2] = t.ext[4 * lo + 2]; m[3] = t.ext[4 * lo + 3];
        return;
    }
    const int o2 = ((int)((w >> 38) & 0x1fffULL) ^ 0x1000) - 0x1000;
    const int o3 = ((int)((w >> 51) & 0x1fffULL) ^ 0x1000) - 0x1000;
    m[0] = t.n2o[a]; m[1] = t.n2o[a + o1]; m[2] = t.n2o[a + o2]; m[3] = t.n2o[a + o3];
}

// kernel arguments of a Tup and its construction inside a kernel
#define TUP_ARGS const int* __restrict__ mtup, const int2* __restrict__ pk, const int* __restrict__ n2o, \
                 const i64* __restrict__ exrow, const int* __restrict__ ext, int nexc
#define TUP_MAKE(t) const Tup t{mtup, pk, n2o, exrow, ext, nexc}
