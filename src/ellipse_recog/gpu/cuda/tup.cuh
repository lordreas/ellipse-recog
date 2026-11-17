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

// kernel arguments of a Tup and its construction inside a kernel
#define TUP_ARGS const int* __restrict__ mtup, const int2* __restrict__ pk, const int* __restrict__ n2o, \
                 const i64* __restrict__ exrow, const int* __restrict__ ext, int nexc
#define TUP_MAKE(t) const Tup t{mtup, pk, n2o, exrow, ext, nexc}
