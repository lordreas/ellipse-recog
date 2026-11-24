// Code ranges of the probes for the attribute key (gpu/attr_key.py, AttrKey.probe_ranges; option of 2026-11-24, off by
// default). The same arithmetic as AttrKey.ranges_torch in float64: one thread per probe (slot = 6 * triple +
// ordering, PERM3 prepended by the caller). Per number k: ik[3 k] kind (0 'ab': attribute - angle(AB); 1 'diff':
// attribute - attribute of A; 2 'raw'), ik[3 k + 1] member, ik[3 k + 2] column | bound << 16; dk[4 k] period (0 =
// linear), lo, step, tolerance. Output lo | hi << 8, or 0x10000 (no test).

typedef long long i64;
#define AR_LEVELS 255
#define AR_EPS 1e-6
#define AR_ALL 0x10000

__device__ __forceinline__ double ar_rem(double v, double p)          // torch.remainder (sign of the divisor)
{
    double r = fmod(v, p);
    if (r < 0) r += p;
    return r;
}

extern "C" __global__ void ak_ranges(const double* __restrict__ x, const int* __restrict__ pool, int cap, int N,
                                     const float* __restrict__ attrs, int J, int K, const int* __restrict__ ik,
                                     const double* __restrict__ dk, double radius, int* __restrict__ out)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= 6 * cap) return;
    const int t = p / 6, o = p % 6;
    int idx[3];
    for (int k = 0; k < 3; ++k) {
        int v = pool[3 * t + PERM3[o][k]];
        idx[k] = v < 0 ? 0 : (v > N - 1 ? N - 1 : v);
    }
    const double ax = x[3 * idx[0]], ay = x[3 * idx[0] + 1];
    const double ang = atan2(x[3 * idx[1] + 1] - ay, x[3 * idx[1]] - ax);
    double cx = 0.0, cy = 0.0;
    for (int k = 0; k < 3; ++k) { cx += x[3 * idx[k]]; cy += x[3 * idx[k] + 1]; }
    cx /= 3.0; cy /= 3.0;
    double S = 0.0;
    for (int k = 0; k < 3; ++k) {
        const double dx = x[3 * idx[k]] - cx, dy = x[3 * idx[k] + 1] - cy;
        S += dx * dx + dy * dy;
    }
    const double rho = (radius + 1e-3) / fmax(sqrt(S), 1e-30);
    for (int k = 0; k < K; ++k) {
        const int kind = ik[3 * k], m = ik[3 * k + 1], col = ik[3 * k + 2] & 0xffff, bound = ik[3 * k + 2] >> 16;
        const double period = dk[4 * k], lo = dk[4 * k + 1], step = dk[4 * k + 2];
        const double a = (double)attrs[(i64)idx[m] * J + col];
        double v = kind == 0 ? a - ang : (kind == 1 ? a - (double)attrs[(i64)idx[0] * J + col] : a);
        if (period > 0) v = ar_rem(v, period);
        double tol = dk[4 * k + 3];
        if (bound) {
            tol = tol + asin(fmin(rho, 1.0)) + 1e-6;
            if (rho >= 1.0 && period > 0) tol = period;
        }
        int r = AR_ALL;
        if (!isnan(v) && !isnan(tol)) {
            if (period > 0) {
                const double fa = floor((v - tol) / step - AR_EPS), fb = floor((v + tol) / step + AR_EPS);
                if (!(fb - fa + 1 >= AR_LEVELS || tol >= period / 2)) {
                    const int l = (int)ar_rem(fa, (double)AR_LEVELS), h = (int)ar_rem(fb, (double)AR_LEVELS);
                    r = l | (h << 8);
                }
            } else {
                const double fa = fmin(fmax(floor((v - tol - lo) / step - AR_EPS), 0.0), (double)(AR_LEVELS - 1));
                const double fb = fmin(fmax(floor((v + tol - lo) / step + AR_EPS), 0.0), (double)(AR_LEVELS - 1));
                r = (int)fa | ((int)fb << 8);
            }
        }
        out[(i64)K * p + k] = r;
    }
}
