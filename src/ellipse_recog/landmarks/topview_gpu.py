"""Corner step of the top-view detector on the GPU (option ``gpu_corners`` of ``topview_corners`` and
``frontend_cuda``; off by default; docs/jetson_bevplace.md).

The steps of ``TopviewCorners.run`` on one band image that is already on the device: Gaussian blur (kernel of
``cv2.getGaussianKernel``, size as OpenCV chooses it for float images, border reflect-101), Harris response (Sobel 3 x 3,
``block`` x ``block`` sum, OpenCV's scale, border reflect-101), divided by the ideal corner, peaks (not below the 3 x 3
maximum, not below ``min_response``, 3-pixel border off), ground height of the peak, range crop. Float32 throughout as
OpenCV, but another summation order: the responses are not bit-equal to OpenCV (which uses IPP), so this is a
detector variant. The few candidate peaks go to the host for the radius suppression (``radius_nms``).
"""
from __future__ import annotations

import functools

import numpy as np

_SRC = r'''
__device__ __forceinline__ int refl(int i, int n) {          // BORDER_REFLECT_101
    if (n == 1) return 0;
    while (i < 0 || i >= n) { if (i < 0) i = -i; if (i >= n) i = 2 * n - 2 - i; }
    return i;
}
extern "C" __global__ void tvg_row(const unsigned char* __restrict__ src, int H, int W, int ss,
                                   const float* __restrict__ k, int r, float* __restrict__ dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (x >= W || y >= H) return;
    float s = 0.f;
    for (int t = -r; t <= r; ++t) s += k[t + r] * (float)src[(long long)y * ss + refl(x + t, W)];
    dst[y * W + x] = s;
}
extern "C" __global__ void tvg_col(const float* __restrict__ src, int H, int W, const float* __restrict__ k, int r,
                                   float* __restrict__ dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (x >= W || y >= H) return;
    float s = 0.f;
    for (int t = -r; t <= r; ++t) s += k[t + r] * src[refl(y + t, H) * W + x];
    dst[y * W + x] = s;
}
extern "C" __global__ void tvg_harris(const float* __restrict__ a, int H, int W, int blk, float scale, float kk,
                                      float inv_ref, float* __restrict__ R) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (x >= W || y >= H) return;
    const int r0 = blk / 2;
    float sxx = 0.f, sxy = 0.f, syy = 0.f;
    for (int dy = -r0; dy < blk - r0; ++dy) {
        const int yy = refl(y + dy, H), ym = refl(yy - 1, H), yp = refl(yy + 1, H);
        for (int dx = -r0; dx < blk - r0; ++dx) {
            const int xx = refl(x + dx, W), xm = refl(xx - 1, W), xp = refl(xx + 1, W);
            const float gx = ((a[ym * W + xp] - a[ym * W + xm]) + 2.f * (a[yy * W + xp] - a[yy * W + xm])
                              + (a[yp * W + xp] - a[yp * W + xm])) * scale;
            const float gy = ((a[yp * W + xm] - a[ym * W + xm]) + 2.f * (a[yp * W + xx] - a[ym * W + xx])
                              + (a[yp * W + xp] - a[ym * W + xp])) * scale;
            sxx += gx * gx; sxy += gx * gy; syy += gy * gy;
        }
    }
    const float t = sxx + syy;
    R[y * W + x] = (sxx * syy - sxy * sxy - kk * t * t) * inv_ref;
}
extern "C" __global__ void tvg_sobel(const float* __restrict__ a, int H, int W, float scale, float* __restrict__ c) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (x >= W || y >= H) return;
    const int ym = refl(y - 1, H), yp = refl(y + 1, H), xm = refl(x - 1, W), xp = refl(x + 1, W);
    const float gx = ((a[ym * W + xp] - a[ym * W + xm]) + 2.f * (a[y * W + xp] - a[y * W + xm])
                      + (a[yp * W + xp] - a[yp * W + xm])) * scale;
    const float gy = ((a[yp * W + xm] - a[ym * W + xm]) + 2.f * (a[yp * W + x] - a[ym * W + x])
                      + (a[yp * W + xp] - a[ym * W + xp])) * scale;
    const long long HW = (long long)H * W, i = (long long)y * W + x;
    c[i] = gx * gx; c[HW + i] = gx * gy; c[2 * HW + i] = gy * gy;
}
extern "C" __global__ void tvg_boxrow(const float* __restrict__ c, int H, int W, int blk, float* __restrict__ d) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (x >= W || y >= H) return;
    const int r0 = blk / 2;
    const long long HW = (long long)H * W;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f;
    for (int t = -r0; t < blk - r0; ++t) {
        const long long j = (long long)y * W + refl(x + t, W);
        s0 += c[j]; s1 += c[HW + j]; s2 += c[2 * HW + j];
    }
    const long long i = (long long)y * W + x;
    d[i] = s0; d[HW + i] = s1; d[2 * HW + i] = s2;
}
extern "C" __global__ void tvg_boxcol_r(const float* __restrict__ d, int H, int W, int blk, float kk, float inv_ref,
                                        float* __restrict__ R) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (x >= W || y >= H) return;
    const int r0 = blk / 2;
    const long long HW = (long long)H * W;
    float sxx = 0.f, sxy = 0.f, syy = 0.f;
    for (int t = -r0; t < blk - r0; ++t) {
        const long long j = (long long)refl(y + t, H) * W + x;
        sxx += d[j]; sxy += d[HW + j]; syy += d[2 * HW + j];
    }
    const float tr = sxx + syy;
    R[(long long)y * W + x] = (sxx * syy - sxy * sxy - kk * tr * tr) * inv_ref;
}
// peaks with their ground height and range crop, appended (unordered; the caller sorts by pixel index)
extern "C" __global__ void tvg_emit(const float* __restrict__ R, int H, int W, float thr, const double* __restrict__ g,
                                    int ga, int gb, int gs, double gox, double goy, double cell, double ox, double oy,
                                    double px, double maxr, int cap, int* __restrict__ cnt, int* __restrict__ idx,
                                    float* __restrict__ sc, double* __restrict__ gz) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (x >= W || y >= H || y < 3 || y >= H - 3 || x < 3 || x >= W - 3) return;
    const float v = R[y * W + x];
    if (!(v >= thr)) return;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) if (R[(y + dy) * W + x + dx] > v) return;
    const double X = ox + ((double)y + 0.5) * px, Y = oy + ((double)x + 0.5) * px;
    const long long a = (long long)floor((X - gox) / cell), b = (long long)floor((Y - goy) / cell);
    if (a < 0 || b < 0 || a >= ga || b >= gb) return;
    const double h = g[a * gs + b];
    if (isnan(h)) return;
    if (maxr > 0 && hypot(X, Y) > maxr) return;
    const int k = atomicAdd(cnt, 1);
    if (k < cap) { idx[k] = y * W + x; sc[k] = v; gz[k] = h; }
}
extern "C" __global__ void tvg_peak(const float* __restrict__ R, int H, int W, float thr, unsigned char* __restrict__ pk) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (x >= W || y >= H) return;
    unsigned char ok = 0;
    if (y >= 3 && y < H - 3 && x >= 3 && x < W - 3) {
        const float v = R[y * W + x];
        float m = v;
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) m = fmaxf(m, R[(y + dy) * W + x + dx]);
        ok = (v >= m) && (v >= thr);
    }
    pk[y * W + x] = ok;
}
'''


@functools.lru_cache(maxsize=1)
def _kernels():
    import cupy as cp
    mod = cp.RawModule(code=_SRC)
    return {n: mod.get_function(n) for n in ('tvg_row', 'tvg_col', 'tvg_harris', 'tvg_peak', 'tvg_sobel', 'tvg_boxrow', 'tvg_boxcol_r', 'tvg_emit')}


@functools.lru_cache(maxsize=8)
def _gauss(sigma: float):
    import cupy as cp
    import cv2
    ks = int(round(sigma * 4 * 2 + 1)) | 1                       # OpenCV's size for float images
    k = cv2.getGaussianKernel(ks, sigma, cv2.CV_32F).ravel()
    return cp.asarray(k), ks // 2


CAP = 1 << 16


def corners(img, ss: int, H: int, W: int, bands, counts, g, gs: int, go, o, P: dict, ref: float, boff: int | None = None,
            nms=None):
    """Corners of the two band images (uint8 on the device, band b at ``img[b * ss * ss:]``, rows of stride ``ss``):
    (xyz (M, 3), score (M,), band (M,)) on the host. ``g``: ground grid on the device (float64, NaN where unknown,
    row stride ``gs``, shape A x B), ``go`` its origin, ``o`` the image origin. One download for both bands."""
    import cupy as cp
    from .topview_corners import radius_nms
    K = _kernels()
    px, cell = P['pixel'], P['ground_cell']
    grid, blk = ((W + 127) // 128, H), (128,)
    i32, f32, f64 = np.int32, np.float32, np.float64
    k, r = _gauss(P['blur'] / px) if P['blur'] > 0 else (None, 0)
    a = cp.empty((H, W), cp.float32)
    tmp = cp.empty((H, W), cp.float32)
    c = cp.empty((3, H, W), cp.float32)
    d = cp.empty((3, H, W), cp.float32)
    R = cp.empty((H, W), cp.float32)
    cnt = cp.zeros(2, cp.int32)
    idx = cp.empty((2, CAP), cp.int32)
    sc = cp.empty((2, CAP), cp.float32)
    gz = cp.empty((2, CAP), cp.float64)
    scale = 1.0 / ((1 << (3 - 1)) * int(P['block']))             # cornerEigenValsVecs, aperture 3, float image
    A, Bd = g.shape if g.ndim == 2 else (0, 0)
    run = [b for b in range(len(bands)) if counts[b] >= 3]
    for b in run:
        im = img[b * (ss * ss if boff is None else boff):]
        if k is not None:
            K['tvg_row'](grid, blk, (im, i32(H), i32(W), i32(ss), k, i32(r), tmp))
            K['tvg_col'](grid, blk, (tmp, i32(H), i32(W), k, i32(r), a))
        else:
            a[...] = im[:H * ss].reshape(H, ss)[:, :W].astype(cp.float32)
        K['tvg_sobel'](grid, blk, (a, i32(H), i32(W), f32(scale), c))
        K['tvg_boxrow'](grid, blk, (c, i32(H), i32(W), i32(P['block']), d))
        K['tvg_boxcol_r'](grid, blk, (d, i32(H), i32(W), i32(P['block']), f32(P['k']), f32(1.0 / ref), R))
        K['tvg_emit'](grid, blk, (R, i32(H), i32(W), f32(P['min_response']), g, i32(A), i32(Bd), i32(gs),
                                  f64(go[0]), f64(go[1]), f64(cell), f64(o[0]), f64(o[1]), f64(px),
                                  f64(P['max_range'] or 0.0), i32(CAP), cnt[b:], idx[b], sc[b], gz[b]))
    n = cnt.get()
    if (n > CAP).any():
        raise RuntimeError('topview_gpu: more peaks than room')
    m = int(n.max()) if len(run) else 0
    I, Sc, Gz = (idx[:, :m].get(), sc[:, :m].get(), gz[:, :m].get()) if m else (None, None, None)
    xs, ss_, ks = [], [], []
    for b in run:
        if not n[b]:
            continue
        o_ = np.argsort(I[b, :n[b]], kind='stable')                  # row-major order, as np.nonzero
        ii = I[b, :n[b]][o_]
        xy = o + (np.c_[ii // W, ii % W] + 0.5) * px
        s_, z_ = Sc[b, :n[b]][o_], Gz[b, :n[b]][o_]
        keep = radius_nms(xy, s_, P['nms'])
        lo, hi = bands[b]
        xs.append(np.c_[xy[keep], z_[keep] + (lo + hi) / 2])
        ss_.append(s_[keep].astype(np.float64))
        ks.append(np.full(len(keep), b, np.int64))
    if not xs:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0, np.int64)
    return np.concatenate(xs), np.concatenate(ss_), np.concatenate(ks)
