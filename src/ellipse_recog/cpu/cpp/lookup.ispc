// Lookup loop of the CPU engine in ISPC (docs/scale_cpu.md, step B): the radius test of the map tuples of one range of
// a reference cell against one probe, one map tuple per program instance, and the compaction of the hits
// (compact: compress-store with AVX-512, a table of the lane masks and a permutation with AVX2).
//
// The arithmetic is that of gpu/cuda/item_math.cuh, operation by operation: tri_hit_early and the stored-descriptor test
// (triples), quad_pre and quad_hit (quads), dsum. Compiled with --opt=disable-fma, IEEE division and square root (no
// fast-math), so every number is rounded as there. Where the scalar code returns early, the lanes are masked instead;
// the early returns are exact (the squared terms are not negative and rounding is monotone, so a term above r2 makes the
// sum exceed r2), and the float32 pre-test of the quads only rejects quads whose float64 test would reject them too, so
// the hits are the same.
//
// Indices: the caller passes the map tuples and descriptors from the first entry of the range (uniform 64-bit pointer
// arithmetic), so the varying offsets stay below 3 x 256 (tuples) and the object offsets below 3 x the number of map
// objects; 32-bit addressing holds for maps up to 700 million objects.

// Compaction of the hit lanes into hits[nh...]; returns the new count. AVX2 (8 lanes): a table of the 256 lane masks
// (perm, 8 lane numbers per mask, hit lanes first, built by the caller), one permutation (vpermd) and one store of all
// 8 lanes (hits needs 8 entries of headroom). Other targets: packed_store_active (vpcompressd with AVX-512).
static inline uniform int compact(uniform int hits[], uniform int nh, bool hit, int j, uniform const int perm[])
{
#if defined(ISPC_TARGET_AVX2) && TARGET_WIDTH == 8
    const uniform int m = packmask(hit);
    if (m) {
        hits[nh + programIndex] = shuffle(j, perm[m * 8 + programIndex]);
        return nh + popcnt(m);
    }
    return nh;
#else
    if (hit) nh += packed_store_active(&hits[nh], j);
    return nh;
#endif
}

static inline float dsum5(float s0, float s1, float s2, float s3, float s4)
{
    return ((s0 + s4) + s2) + (s1 + s3);
}

static inline float dsum6(float s0, float s1, float s2, float s3, float s4, float s5)
{
    return ((s0 + s4) + s2) + ((s1 + s5) + s3);
}

static inline double edot(double a0, double a1, double a2, double b0, double b1, double b2)
{
    return (a0 * b0 + a2 * b2) + a1 * b1;
}

// triples, no stored descriptor: tri_hit_early (the descriptor of the map triple recomputed from its objects)
static inline bool tri_test(uniform const double xm[], int a, int b, int c, uniform const float qf[5], uniform float r2)
{
    const double ax = xm[3 * a], ay = xm[3 * a + 1], az = xm[3 * a + 2];
    const double d0 = xm[3 * b] - ax, d1 = xm[3 * b + 1] - ay;
    const double L = sqrt(d0 * d0 + d1 * d1);
    float df = (float)L - qf[0];
    const float s0 = df * df;
    df = (float)(xm[3 * b + 2] - az) - qf[3];
    const float s3 = df * df;
    bool hit = false;
    if (s0 <= r2 && s3 <= r2) {
        const double Lc = max(L, 1e-30d);
        const double ux = d0 / Lc, uy = d1 / Lc;
        const double rx = xm[3 * c] - ax, ry = xm[3 * c + 1] - ay;
        df = (float)(rx * ux + ry * uy) - qf[1];
        const float s1 = df * df;
        df = (float)((-rx) * uy + ry * ux) - qf[2];
        const float s2 = df * df;
        df = (float)(xm[3 * c + 2] - az) - qf[4];
        const float s4 = df * df;
        hit = dsum5(s0, s1, s2, s3, s4) <= r2;
    }
    return hit;
}

// the map triples of the range are contiguous (3 int32 each): full blocks of lanes load them with aos_to_soa3, the
// last partial block gathers. pf > 0: prefetch the objects of the block pf entries (rounded up to whole blocks) ahead
// (a memory hint only).
export uniform int tri_hits(uniform const double xm[], uniform const int mtup[], uniform int n,
                            uniform const float qf[5], uniform float r2, uniform int hits[],
                            uniform const int perm[], uniform int pf)
{
    uniform int nh = 0;
    uniform int j0 = 0;
    const uniform int pfb = pf > 0 ? ((pf + programCount - 1) / programCount) * programCount : 0;
    for (; j0 + programCount <= n; j0 += programCount) {
        if (pfb && j0 + pfb + programCount <= n) {
            int pa, pb, pc;
            aos_to_soa3((uniform int* uniform)&mtup[3 * (j0 + pfb)], &pa, &pb, &pc);
            prefetch_l1(&xm[3 * pa]);
            prefetch_l1(&xm[3 * pb]);
            prefetch_l1(&xm[3 * pc]);
        }
        int a, b, c;
        aos_to_soa3((uniform int* uniform)&mtup[3 * j0], &a, &b, &c);
        const int j = j0 + programIndex;
        nh = compact(hits, nh, tri_test(xm, a, b, c, qf, r2), j, perm);
    }
    const int j = j0 + programIndex;
    if (j < n) {
        const int a = mtup[3 * j], b = mtup[3 * j + 1], c = mtup[3 * j + 2];
        nh = compact(hits, nh, tri_test(xm, a, b, c, qf, r2), j, perm);
    }
    return nh;
}

// triples and quads with stored float32 descriptors (D, ncol), the columns of the range from `st`
export uniform int tri_hits_store(uniform const float store[], uniform int64 ncol, uniform int64 st, uniform int n,
                                  uniform const float qf[5], uniform float r2, uniform int hits[],
                            uniform const int perm[])
{
    uniform const float* uniform h0 = store + st;
    uniform const float* uniform h1 = store + ncol + st;
    uniform const float* uniform h2 = store + 2 * ncol + st;
    uniform const float* uniform h3 = store + 3 * ncol + st;
    uniform const float* uniform h4 = store + 4 * ncol + st;
    uniform int nh = 0;
    foreach (j = 0 ... n) {
        float df = h0[j] - qf[0];
        const float s0 = df * df;
        df = h1[j] - qf[1];
        const float s1 = df * df;
        df = h2[j] - qf[2];
        const float s2 = df * df;
        df = h3[j] - qf[3];
        const float s3 = df * df;
        df = h4[j] - qf[4];
        const float s4 = df * df;
        nh = compact(hits, nh, dsum5(s0, s1, s2, s3, s4) <= r2, j, perm);
    }
    return nh;
}

export uniform int quad_hits_store(uniform const float store[], uniform int64 ncol, uniform int64 st, uniform int n,
                                   uniform const float qf[6], uniform float r2, uniform int hits[],
                            uniform const int perm[])
{
    uniform const float* uniform h0 = store + st;
    uniform const float* uniform h1 = store + ncol + st;
    uniform const float* uniform h2 = store + 2 * ncol + st;
    uniform const float* uniform h3 = store + 3 * ncol + st;
    uniform const float* uniform h4 = store + 4 * ncol + st;
    uniform const float* uniform h5 = store + 5 * ncol + st;
    uniform int nh = 0;
    foreach (j = 0 ... n) {
        float df = h0[j] - qf[0];
        const float s0 = df * df;
        df = h1[j] - qf[1];
        const float s1 = df * df;
        df = h2[j] - qf[2];
        const float s2 = df * df;
        df = h3[j] - qf[3];
        const float s3 = df * df;
        df = h4[j] - qf[4];
        const float s4 = df * df;
        df = h5[j] - qf[5];
        const float s5 = df * df;
        nh = compact(hits, nh, dsum6(s0, s1, s2, s3, s4, s5) <= r2, j, perm);
    }
    return nh;
}

// quads, no stored descriptor: quad_pre (float32 pre-test with error margins), then quad_hit (float64, exact)
static inline bool quad_test(uniform const double xm[], int ia, int ib, int ic, int id, uniform const float qf[6],
                             uniform float r2, uniform float U, uniform float RR)
{
    const double a0 = xm[3 * ia], a1 = xm[3 * ia + 1], a2 = xm[3 * ia + 2];
    // ---- quad_pre: keep = not rejected; a degenerate quad is kept at the point where the scalar code returns true
    bool keep = true, open = true;
    float acc = 0.f, dd;
    const float d0 = (float)(xm[3 * ib] - a0), d1 = (float)(xm[3 * ib + 1] - a1), d2 = (float)(xm[3 * ib + 2] - a2);
    const float L = sqrt((d0 * d0 + d1 * d1) + d2 * d2);
    float M = L;
    dd = abs(L - qf[0]) - 16.f * U * M;
    if (dd > 0.f) acc += dd * dd;
    if (acc > RR) { keep = false; open = false; }
    if (open && !(L > 1e-3f)) open = false;
    float hv = 0.f, ux = 0.f, uy = 0.f, uz = 0.f, n0 = 0.f, n1 = 0.f, n2 = 0.f, f0 = 0.f, f1 = 0.f, f2 = 0.f;
    if (open) {
        ux = d0 / L; uy = d1 / L; uz = d2 / L;
        const float c0 = (float)(xm[3 * ic] - a0), c1 = (float)(xm[3 * ic + 1] - a1), c2 = (float)(xm[3 * ic + 2] - a2);
        M = max(M, sqrt((c0 * c0 + c1 * c1) + c2 * c2));
        const float al0 = (c0 * ux + c1 * uy) + c2 * uz;
        dd = abs(al0 - qf[1]) - 64.f * U * M;
        if (dd > 0.f) acc += dd * dd;
        if (acc > RR) { keep = false; open = false; }
        n0 = c0 - al0 * ux; n1 = c1 - al0 * uy; n2 = c2 - al0 * uz;
        hv = sqrt((n0 * n0 + n1 * n1) + n2 * n2);
    }
    if (open) {
        dd = abs(hv - qf[2]) - 256.f * U * M;
        if (dd > 0.f) acc += dd * dd;
        if (acc > RR) { keep = false; open = false; }
    }
    if (open) {
        f0 = (float)(xm[3 * id] - a0); f1 = (float)(xm[3 * id + 1] - a1); f2 = (float)(xm[3 * id + 2] - a2);
        M = max(M, sqrt((f0 * f0 + f1 * f1) + f2 * f2));
        const float al1 = (f0 * ux + f1 * uy) + f2 * uz;
        dd = abs(al1 - qf[3]) - 64.f * U * M;
        if (dd > 0.f) acc += dd * dd;
        if (acc > RR) { keep = false; open = false; }
    }
    if (open && (!(hv > 0.01f) || !(hv > 4096.f * U * M))) open = false;
    if (open) {
        n0 = n0 / hv; n1 = n1 / hv; n2 = n2 / hv;
        const float m45 = U * (512.f * M * M / hv + 128.f * M);
        const float v4 = (f0 * n0 + f1 * n1) + f2 * n2;
        dd = abs(v4 - qf[4]) - m45;
        if (dd > 0.f) acc += dd * dd;
        if (acc > RR) { keep = false; open = false; }
        if (open) {
            const float w0 = uy * n2 - uz * n1, w1 = uz * n0 - ux * n2, w2 = ux * n1 - uy * n0;
            const float v5 = (f0 * w0 + f1 * w1) + f2 * w2;
            dd = abs(v5 - qf[5]) - m45;
            if (dd > 0.f) acc += dd * dd;
            if (acc > RR) keep = false;
        }
    }
    // ---- quad_hit on the kept quads (float64 numbers, float32 test)
    bool hit = false;
    if (keep) {
        double u0 = xm[3 * ib] - a0, u1 = xm[3 * ib + 1] - a1, u2 = xm[3 * ib + 2] - a2;
        const double length = sqrt((u0 * u0 + u1 * u1) + u2 * u2);
        float df = (float)length - qf[0];
        const float s0 = df * df;
        const double nu = max(length, 1e-30d);
        u0 = u0 / nu; u1 = u1 / nu; u2 = u2 / nu;
        const double r00 = xm[3 * ic] - a0, r01 = xm[3 * ic + 1] - a1, r02 = xm[3 * ic + 2] - a2;
        const double al = edot(r00, r01, r02, u0, u1, u2);
        df = (float)al - qf[1];
        const float s1 = df * df;
        double m0 = r00 - al * u0, m1 = r01 - al * u1, m2 = r02 - al * u2;
        const double h = sqrt((m0 * m0 + m1 * m1) + m2 * m2);
        const double nv = max(h, 1e-30d);
        m0 = m0 / nv; m1 = m1 / nv; m2 = m2 / nv;
        df = (float)edot(r00, r01, r02, m0, m1, m2) - qf[2];
        const float s2 = df * df;
        const double r10 = xm[3 * id] - a0, r11 = xm[3 * id + 1] - a1, r12 = xm[3 * id + 2] - a2;
        df = (float)edot(r10, r11, r12, u0, u1, u2) - qf[3];
        const float s3 = df * df;
        df = (float)edot(r10, r11, r12, m0, m1, m2) - qf[4];
        const float s4 = df * df;
        const double w0 = u1 * m2 - u2 * m1, w1 = u2 * m0 - u0 * m2, w2 = u0 * m1 - u1 * m0;
        df = (float)edot(r10, r11, r12, w0, w1, w2) - qf[5];
        const float s5 = df * df;
        hit = dsum6(s0, s1, s2, s3, s4, s5) <= r2;
    }
    return hit;
}

// the map quads of the range are contiguous (4 int32 each): full blocks with aos_to_soa4, the last block gathers
export uniform int quad_hits(uniform const double xm[], uniform const int mtup[], uniform int n,
                             uniform const float qf[6], uniform float r2, uniform int hits[],
                            uniform const int perm[], uniform int pf)
{
    const uniform float U = 5.9604645e-08f;                          // 2^-24
    const uniform float R = sqrt(r2) + 1e-4f;
    const uniform float RR = (R * R) * 1.00002f;
    uniform int nh = 0;
    uniform int j0 = 0;
    const uniform int pfb = pf > 0 ? ((pf + programCount - 1) / programCount) * programCount : 0;
    for (; j0 + programCount <= n; j0 += programCount) {
        if (pfb && j0 + pfb + programCount <= n) {
            int pa, pb, pc, pd;
            aos_to_soa4((uniform int* uniform)&mtup[4 * (j0 + pfb)], &pa, &pb, &pc, &pd);
            prefetch_l1(&xm[3 * pa]);
            prefetch_l1(&xm[3 * pb]);
            prefetch_l1(&xm[3 * pc]);
            prefetch_l1(&xm[3 * pd]);
        }
        int ia, ib, ic, id;
        aos_to_soa4((uniform int* uniform)&mtup[4 * j0], &ia, &ib, &ic, &id);
        const int j = j0 + programIndex;
        nh = compact(hits, nh, quad_test(xm, ia, ib, ic, id, qf, r2, U, RR), j, perm);
    }
    const int j = j0 + programIndex;
    if (j < n) {
        const int ia = mtup[4 * j], ib = mtup[4 * j + 1], ic = mtup[4 * j + 2], id = mtup[4 * j + 3];
        nh = compact(hits, nh, quad_test(xm, ia, ib, ic, id, qf, r2, U, RR), j, perm);
    }
    return nh;
}
