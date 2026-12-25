"""Corner step of the top-view detector on the GPU, bit-identical to the OpenCV calls of ``TopviewCorners.run``
(docs/runtime_frontend.md, 2026-12-25).

``TopviewCorners.run`` computes, per band image (uint8 occupancy, 0 / 1, as float32): ``cv2.GaussianBlur(img, (0, 0),
blur / pixel)``, ``cv2.cornerHarris(img, 5, 3, k)`` and divides by the ideal corner. These kernels repeat the float
operations of the code paths that OpenCV 5.0 (opencv-python 5.0.0.93, AVX2 dispatch) takes on this workstation, in the
same order and with the same rounding (``__f*_rn`` / ``__d*_rn`` intrinsics, fused multiply-add only where OpenCV's
vector code uses it), found by testing against OpenCV on 1,200 band images of KITTI, NCLT and MulRan:

1. blur, row pass (binary input, so every product is exact): ``s = 0; s += k[t] * x[j + t - r]`` for t = 0 .. 2r;
   column pass, symmetric form: ``a = c * k[r]``, then ``a = fma(up_t + down_t, k[r + t], a)`` in the 8-lane vector part
   of the row, ``a = a + (up_t + down_t) * k[r + t]`` in its last ``W % 8`` pixels;
2. Sobel with aperture 3 and scale 1 / (4 * block): dx = row difference, then ``fma(R[i-1] + R[i+1], s, R[i] * 2s)``;
   dy = row ``fma(B, 2s, (B[j-1] + B[j+1]) * s)`` (last column of an odd width: ``fma(B[j-1] + B[j+1], s, B * 2s)``),
   then the column difference; products dx dx, dx dy, dy dy;
3. box sum 5 x 5 (not normalised), sums in float64: row ``(((x0 + x1) + x2) + x3) + x4``; column: OpenCV's running sum
   from the top (``S`` = rows -2 .. 1; per row ``s = S + row[y + 2]``, output float32(s), ``S = s - row[y - 2]``);
4. Harris on the image as one row of H W pixels (OpenCV treats a continuous image so): ``ac - bb - k (t t)`` (float32,
   t = a + c) in the 8-lane part, ``ac - bb - (k t) t`` in a 4-lane block of the rest, and in float64
   ``(ac - bb) - (k t) t`` for the last ``m % 4`` pixels (m = H W % 8; all m when m < 4); then the float32 division by
   the ideal corner (NumPy's ``R / ref``);
5. peaks: pixels with ``R >= min_response`` not below any of their 8 neighbours, 3-pixel border off; their flat index
   and value go to the host, which does the rest with the unchanged NumPy code (positions, ground, range crop, radius
   suppression).

Subnormal numbers are kept (inline PTX float operations without flush to zero; CuPy compiles with -ftz=true), as on
the processor. Borders: reflect-101 (OpenCV's default) in every filter. Valid for ``block = 5`` and aperture 3 (the values of the
final design); ``supported`` says when the kernels apply; otherwise the caller runs OpenCV. A different OpenCV build
(another version or another processor dispatch) may take other code paths: the test
``tests/test_frontend_cuda.py::test_exact_corner_kernels_as_opencv`` compares the kernels with the installed OpenCV,
and ``matches_opencv`` checks it once per process on synthetic images before the front-end uses the kernels (a
mismatch: the OpenCV corner step on the host, with a warning).
"""
from __future__ import annotations

import functools

import numpy as np

_SRC = r'''
// Float operations as inline PTX without the .ftz modifier: subnormal inputs and results are kept as IEEE requires
// (CuPy compiles every kernel with -ftz=true, which would flush them to zero; OpenCV on the processor keeps them).
__device__ __forceinline__ float fadd_(float a, float b) { float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float fsub_(float a, float b) { float r; asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float fmul_(float a, float b) { float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float ffma_(float a, float b, float c) { float r; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
__device__ __forceinline__ float fdiv_(float a, float b) { float r; asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float d2f_(double a) { float r; asm("cvt.rn.f32.f64 %0, %1;" : "=f"(r) : "d"(a)); return r; }
__device__ __forceinline__ double f2d_(float a) { double r; asm("cvt.f64.f32 %0, %1;" : "=d"(r) : "f"(a)); return r; }
__device__ __forceinline__ int rf(int i, int n) {          // BORDER_REFLECT_101
    if (n == 1) return 0;
    while (i < 0 || i >= n) { if (i < 0) i = -i; if (i >= n) i = 2 * n - 2 - i; }
    return i;
}
// 1a. blur, row pass on the uint8 band image (stride ss)
extern "C" __global__ void tx_blur_row(const unsigned char* __restrict__ src, int H, int W, int ss,
                                       const float* __restrict__ k, int r, float* __restrict__ dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (x >= W || y >= H) return;
    float s = 0.f;
    for (int t = 0; t <= 2 * r; ++t)
        s = fadd_(s, fmul_(k[t], (float)src[(long long)y * ss + rf(x + t - r, W)]));
    dst[y * W + x] = s;
}
// 1b. blur, column pass (symmetric form; fused multiply-add in the 8-lane part of the row)
extern "C" __global__ void tx_blur_col(const float* __restrict__ src, int H, int W, const float* __restrict__ k, int r,
                                       float* __restrict__ dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (x >= W || y >= H) return;
    const bool vec = x < W - W % 8;
    float a = fmul_(src[y * W + x], k[r]);
    for (int t = 1; t <= r; ++t) {
        const float pair = fadd_(src[rf(y + t, H) * W + x], src[rf(y - t, H) * W + x]);
        a = vec ? ffma_(pair, k[r + t], a) : fadd_(a, fmul_(pair, k[r + t]));
    }
    dst[y * W + x] = a;
}
// 2. Sobel (aperture 3, scale s) and the products dx dx, dx dy, dy dy (three planes)
__device__ __forceinline__ float rdy(const float* __restrict__ B, int row, int x, int W, float c0, float c1) {
    const float b = B[row * W + x];
    const float pair = fadd_(B[row * W + rf(x - 1, W)], B[row * W + rf(x + 1, W)]);
    if ((W & 1) && x == W - 1) return ffma_(pair, c1, fmul_(b, c0));
    return ffma_(b, c0, fmul_(pair, c1));
}
__device__ __forceinline__ float rdx(const float* __restrict__ B, int row, int x, int W) {
    return fsub_(B[row * W + rf(x + 1, W)], B[row * W + rf(x - 1, W)]);
}
extern "C" __global__ void tx_sobel(const float* __restrict__ B, int H, int W, float c0, float c1,
                                    float* __restrict__ cov) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (x >= W || y >= H) return;
    const int ym = rf(y - 1, H), yp = rf(y + 1, H);
    const float dx = ffma_(fadd_(rdx(B, ym, x, W), rdx(B, yp, x, W)), c1, fmul_(rdx(B, y, x, W), c0));
    const float dy = fsub_(rdy(B, yp, x, W, c0, c1), rdy(B, ym, x, W, c0, c1));
    const long long HW = (long long)H * W, i = (long long)y * W + x;
    cov[i] = fmul_(dx, dx); cov[HW + i] = fmul_(dx, dy); cov[2 * HW + i] = fmul_(dy, dy);
}
// 3a. box sum, row pass (5 wide, float64)
extern "C" __global__ void tx_box_row(const float* __restrict__ cov, int H, int W, double* __restrict__ rs) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (x >= W || y >= H) return;
    const long long HW = (long long)H * W;
    for (int ch = 0; ch < 3; ++ch) {
        const float* c = cov + ch * HW + (long long)y * W;
        double s = f2d_(c[rf(x - 2, W)]);
        s = __dadd_rn(s, f2d_(c[rf(x - 1, W)]));
        s = __dadd_rn(s, f2d_(c[x]));
        s = __dadd_rn(s, f2d_(c[rf(x + 1, W)]));
        s = __dadd_rn(s, f2d_(c[rf(x + 2, W)]));
        rs[ch * HW + (long long)y * W + x] = s;
    }
}
// 3b. box sum, column pass: OpenCV's running sum from the top, one thread per column and plane
extern "C" __global__ void tx_box_col(const double* __restrict__ rs, int H, int W, float* __restrict__ out) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= 3 * W) return;
    const int ch = t / W, x = t - ch * W;
    const long long HW = (long long)H * W;
    const double* R = rs + ch * HW + x;
    float* o = out + ch * HW + x;
    double S = 0.0;
    for (int u = -2; u <= 1; ++u) S = __dadd_rn(S, R[(long long)rf(u, H) * W]);
    for (int y = 0; y < H; ++y) {
        const double s0 = __dadd_rn(S, R[(long long)rf(y + 2, H) * W]);
        o[(long long)y * W] = d2f_(s0);
        S = __dsub_rn(s0, R[(long long)rf(y - 2, H) * W]);
    }
}
// 4. Harris response divided by the ideal corner (the image as one row of N pixels)
extern "C" __global__ void tx_harris(const float* __restrict__ box, int N, float kf, double kd, float ref,
                                     float* __restrict__ R) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float a = box[i], b = box[N + i], c = box[2 * N + i];
    const float acbb = fsub_(fmul_(a, c), fmul_(b, b));
    const float t = fadd_(a, c);
    const int m = N % 8, nsc = m >= 4 ? m % 4 : m;
    float v;
    if (i < N - m) v = fsub_(acbb, fmul_(kf, fmul_(t, t)));
    else if (i < N - nsc) v = fsub_(acbb, fmul_(fmul_(kf, t), t));
    else {
        const double td = f2d_(t);
        v = d2f_(__dsub_rn(f2d_(acbb), __dmul_rn(__dmul_rn(kd, td), td)));
    }
    R[i] = fdiv_(v, ref);
}
// 5. peaks: R >= thr and not below any of the 8 neighbours, 3-pixel border off; appended (unordered)
extern "C" __global__ void tx_peaks(const float* __restrict__ R, int H, int W, float thr, int cap,
                                    int* __restrict__ cnt, int* __restrict__ idx, float* __restrict__ val) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (x >= W || y >= H || y < 3 || y >= H - 3 || x < 3 || x >= W - 3) return;
    const float v = R[y * W + x];
    if (!(v >= thr)) return;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx)
            if ((dy || dx) && !(v >= R[(y + dy) * W + x + dx])) return;
    const int k = atomicAdd(cnt, 1);
    if (k < cap) { idx[k] = y * W + x; val[k] = v; }
}
'''

NAMES = ('tx_blur_row', 'tx_blur_col', 'tx_sobel', 'tx_box_row', 'tx_box_col', 'tx_harris', 'tx_peaks')
CAP = 1 << 16


@functools.lru_cache(maxsize=1)
def _kernels():
    import cupy as cp
    # no contraction to fused multiply-add (the kernels write every rounding step out); subnormal numbers: the PTX
    # helpers at the top of the source (CuPy adds -ftz=true to every compile)
    mod = cp.RawModule(code=_SRC, options=('--fmad=false',))
    return {n: mod.get_function(n) for n in NAMES}


@functools.lru_cache(maxsize=8)
def _gauss(sigma: float):
    import cupy as cp
    import cv2
    ks = int(round(sigma * 4 * 2 + 1)) | 1                       # OpenCV's size for float images (GaussianBlur)
    k = cv2.getGaussianKernel(ks, sigma, cv2.CV_32F).ravel()
    return cp.asarray(k), ks // 2


def supported(P: dict, H: int, W: int) -> bool:
    """The kernels repeat OpenCV for these values only (block 5, aperture 3, a blur, images of at least 16 x 16)."""
    return int(P['block']) == 5 and P['blur'] > 0 and H >= 16 and W >= 16


class _Buffers:
    """Scratch arrays of one image size (CuPy's memory pool keeps them cheap)."""

    def __init__(self, N: int, nb: int):
        import cupy as cp
        self.tmp, self.B, self.R = (cp.empty(N, cp.float32) for _ in range(3))
        self.cov, self.box = cp.empty(3 * N, cp.float32), cp.empty(3 * N, cp.float32)
        self.rs = cp.empty(3 * N, cp.float64)
        self.cnt = cp.zeros(nb, cp.int32)
        self.idx = cp.empty((nb, CAP), cp.int32)
        self.val = cp.empty((nb, CAP), cp.float32)


def response(im, ss: int, H: int, W: int, P: dict, ref: float, buf: _Buffers | None = None):
    """Harris response divided by the ideal corner, (H * W,) float32 on the device, of the uint8 image ``im`` (rows of
    stride ``ss``): ``cv2.cornerHarris(cv2.GaussianBlur(im.astype(float32), (0, 0), blur / pixel), 5, 3, k) / ref``."""
    K = _kernels()
    i32, f32, f64 = np.int32, np.float32, np.float64
    buf = buf or _Buffers(H * W, 1)
    k, r = _gauss(P['blur'] / P['pixel'])
    grid, blk = ((W + 127) // 128, H), (128,)
    N = H * W
    s = 1.0 / ((1 << (3 - 1)) * int(P['block']))                  # cornerEigenValsVecs: aperture 3, float image
    c0, c1 = np.float32(s * 2), np.float32(s)                     # Sobel smoothing kernel [1, 2, 1] * s as float32
    K['tx_blur_row'](grid, blk, (im, i32(H), i32(W), i32(ss), k, i32(r), buf.tmp))
    K['tx_blur_col'](grid, blk, (buf.tmp, i32(H), i32(W), k, i32(r), buf.B))
    K['tx_sobel'](grid, blk, (buf.B, i32(H), i32(W), c0, c1, buf.cov))
    K['tx_box_row'](grid, blk, (buf.cov, i32(H), i32(W), buf.rs))
    K['tx_box_col'](((3 * W + 127) // 128,), blk, (buf.rs, i32(H), i32(W), buf.box))
    K['tx_harris'](((N + 255) // 256,), (256,), (buf.box, i32(N), f32(P['k']), f64(P['k']), f32(ref), buf.R))
    return buf.R


def peaks(img, ss: int, H: int, W: int, bands: list, P: dict, ref: float):
    """Peaks of the Harris response of the uint8 band images on the device (band b at ``img[b * ss * ss:]``, rows of
    stride ``ss``, shape H x W), for the bands in ``bands``: {band: (row-major flat indices, values float32)} on the
    host, with one download for all bands."""
    K = _kernels()
    i32, f32 = np.int32, np.float32
    grid, blk = ((W + 127) // 128, H), (128,)
    buf = _Buffers(H * W, len(bands))
    for q, b in enumerate(bands):
        R = response(img[b * ss * ss:], ss, H, W, P, ref, buf)
        K['tx_peaks'](grid, blk, (R, i32(H), i32(W), f32(P['min_response']), i32(CAP), buf.cnt[q:], buf.idx[q],
                                  buf.val[q]))
    n = buf.cnt.get()
    if (n > CAP).any():
        raise RuntimeError('topview_exact: more peaks than room')
    m = int(n.max()) if len(n) else 0
    I, V = (buf.idx[:, :m].get(), buf.val[:, :m].get()) if m else (np.zeros((len(bands), 0), np.int32),
                                                                   np.zeros((len(bands), 0), np.float32))
    out = {}
    for q, b in enumerate(bands):
        o = np.argsort(I[q, :n[q]], kind='stable')
        out[b] = (I[q, :n[q]][o].astype(np.int64), V[q, :n[q]][o])
    return out


@functools.lru_cache(maxsize=8)
def matches_opencv(pixel: float, blur: float, block: int, k: float, ref: float) -> bool:
    """Self-check, once per process and parameter set: the kernels give the installed OpenCV's response bit for bit on
    12 synthetic band images (walls and single pixels; widths and heights 16-301, every rest of H W modulo 8). False
    (another OpenCV build or processor dispatch): the caller keeps the OpenCV corner step on the host."""
    import cupy as cp
    import cv2
    P = dict(pixel=pixel, blur=blur, block=block, k=k)
    if not supported(P, 16, 16):
        return False
    rng = np.random.default_rng(12345)
    shapes = [(16, 16), (301, 17), (17, 299)] + [tuple(int(v) for v in rng.integers(40, 300, 2)) for _ in range(9)]
    for H, W in shapes:
        img = np.zeros((H, W), np.uint8)
        for _ in range(30):
            r0, c0, L = int(rng.integers(0, H)), int(rng.integers(0, W)), int(rng.integers(3, 50))
            if rng.random() < 0.5:
                img[r0, c0:c0 + L] = 1
            else:
                img[r0:r0 + L, c0] = 1
        img[rng.random((H, W)) < 0.01] = 1
        Rg = response(cp.asarray(img).reshape(-1), W, H, W, P, ref).get().reshape(H, W)
        Rc = cv2.cornerHarris(cv2.GaussianBlur(img.astype(np.float32), (0, 0), blur / pixel), int(block), 3, k) / ref
        if not np.array_equal(Rg, Rc):
            import warnings
            warnings.warn('topview_exact: the GPU corner step differs from this OpenCV build; OpenCV runs on the host')
            return False
    return True
