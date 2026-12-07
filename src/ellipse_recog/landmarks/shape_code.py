"""Shape code of a landmark (docs/tuple_selectivity.md, task 4): 32 bits of occupancy around the landmark, a front-end
attribute (off by default; the engine tests it only with the option ``attr_filter`` of ``ours_gpu``).

Points of a levelled cloud (sensor at the origin) 0.3-6 m above the local ground (lowest point of the 3 x 3 cells of
2 m) within 3 m horizontally of the landmark. Cells: 2 height layers (0.3-2 m, 2-6 m above the ground) x 2 rings
(0.4-1.5 m, 1.5-3.0 m) x 8 sectors of the offsets turned by an angle phi; a bit is set when at least 2 distinct
0.15 m pixels (of the turned offsets) fall into its cell. Bit index = (layer * 2 + ring) * 8 + sector.

- map side: phi = the yaw of the keyframe (the code in the map frame); the code of a map landmark is the bitwise
  majority of the non-empty codes of its observations;
- query side: the code at ``banks`` angles phi = 2 pi k / banks; a candidate with heading theta reads bank
  round(theta / (2 pi / banks)).

``codes_torch`` is the GPU version (PyTorch) of the processor reference ``codes_numpy``.
"""
from __future__ import annotations

import math

import numpy as np

PIX = 0.15
_W = (np.uint64(1) << np.arange(32, dtype=np.uint64))


def _ground(p):
    from .topview_corners import ground_at, ground_grid
    g, go = ground_grid(p, 2.0)
    return p[:, 2] - ground_at(g, go, 2.0, p[:, :2])


def codes_numpy(points: np.ndarray, x: np.ndarray, phis) -> np.ndarray:
    """Codes (n, k) uint32 of the landmarks x (n, 3) for each angle of phis (k,)."""
    from scipy.spatial import cKDTree
    phis = np.atleast_1d(np.asarray(phis, np.float64))
    n, k = len(x), len(phis)
    out = np.zeros((n, k), np.uint32)
    p = np.asarray(points, np.float64)
    if not n or len(p) < 10:
        return out
    hp = _ground(p)
    keep = np.isfinite(hp) & (hp > 0.3) & (hp < 6.0)
    q, hq = p[keep], hp[keep]
    nbs = cKDTree(q[:, :2]).query_ball_point(np.asarray(x, np.float64)[:, :2], 3.0)
    c, s = np.cos(phis)[:, None], np.sin(phis)[:, None]
    for i in range(n):
        idx = np.asarray(nbs[i], int)
        if not len(idx):
            continue
        d = q[idx, :2] - x[i, :2]
        h = hq[idx]
        ex = c * d[None, :, 0] - s * d[None, :, 1]
        ey = s * d[None, :, 0] + c * d[None, :, 1]
        r = np.hypot(d[:, 0], d[:, 1])[None, :].repeat(k, 0)
        sec = (((np.arctan2(ey, ex) + np.pi) / (2 * np.pi) * 8).astype(np.int64)) % 8
        ring = np.where(r < 0.4, -1, np.where(r < 1.5, 0, np.where(r < 3.0, 1, -1)))
        layer = np.where(h < 2.0, 0, 1)[None, :].repeat(k, 0)
        ok = ring >= 0
        if not ok.any():
            continue
        bank = np.arange(k)[:, None].repeat(len(d), 1)
        cell = bank * 32 + (layer * 2 + ring) * 8 + sec
        px = np.floor(ex / PIX).astype(np.int64) + (1 << 19)
        py = np.floor(ey / PIX).astype(np.int64) + (1 << 19)
        key = np.unique((cell[ok] << 40) | (px[ok] << 20) | py[ok])
        cnt = np.bincount(key >> 40, minlength=32 * k).reshape(k, 32)
        out[i] = ((cnt >= 2).astype(np.uint64) * _W).sum(1).astype(np.uint32)
    return out


def codes_torch(points, x, banks: int = 36, device: str = 'cuda', phis=None, kernel: bool = False):
    """GPU version: codes (n, banks) int64 (values < 2^32) of the landmarks x (n, 3) at phi = 2 pi k / banks (or at
    the angles ``phis``, then banks = len(phis)). ``points`` (N, 3) float32 levelled cloud (numpy or torch).
    ``kernel``: the turned offsets, distinct pixels and cell counts in one CUDA kernel (``_codes_kernel``, one block per
    landmark and bank, a hash set in shared memory) in place of the PyTorch expansion over the banks."""
    if phis is not None:
        phis = np.atleast_1d(np.asarray(phis, np.float64))
        banks = len(phis)
    import torch
    p = torch.as_tensor(np.asarray(points, np.float32) if not torch.is_tensor(points) else points,
                        device=device).double()
    xl = torch.as_tensor(np.asarray(x, np.float64), device=device)
    n = len(xl)
    assert n * banks * 32 < 1 << 22, 'too many landmarks for the key layout'
    out = torch.zeros((n, banks), dtype=torch.int64, device=device)
    if not n or len(p) < 10:
        return out
    # ground: lowest point of the 3 x 3 cells of 2 m (topview_corners.ground_grid)
    gc = 2.0
    o = torch.floor(p[:, :2].min(0).values / gc) * gc
    ij = torch.floor((p[:, :2] - o) / gc).long()
    gw, gh = (ij.max(0).values + 1).tolist()
    low = torch.full((gw * gh,), float('inf'), dtype=torch.float64, device=device)
    low.scatter_reduce_(0, ij[:, 0] * gh + ij[:, 1], p[:, 2], 'amin')
    low = low.view(1, 1, gw, gh)
    big = torch.where(torch.isfinite(low), low, torch.full_like(low, 1e9))
    g = -torch.nn.functional.max_pool2d(-big, 3, 1, 1).view(gw, gh)
    h = p[:, 2] - g[ij[:, 0], ij[:, 1]]
    keep = (g[ij[:, 0], ij[:, 1]] < 1e8) & (h > 0.3) & (h < 6.0)
    q, hq = p[keep], h[keep]
    if not len(q):
        return out
    # landmark-point pairs within 3 m: a grid of 3 m cells, the 3 x 3 cells of each landmark
    cs = 3.0
    qo = torch.floor(torch.minimum(q[:, :2].min(0).values, xl[:, :2].min(0).values) / cs) - 1
    qc = (torch.floor(q[:, :2] / cs) - qo).long()
    qk = qc[:, 0] * 100000 + qc[:, 1]
    order = torch.argsort(qk)
    qk_s = qk[order]
    xc = (torch.floor(xl[:, :2] / cs) - qo).long()
    li, pi = [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            kk = (xc[:, 0] + dx) * 100000 + (xc[:, 1] + dy)
            a = torch.searchsorted(qk_s, kk)
            b = torch.searchsorted(qk_s, kk, right=True)
            cnt = b - a
            tot = int(cnt.sum().item())
            if not tot:
                continue
            lid = torch.repeat_interleave(torch.arange(n, device=device), cnt)
            start = torch.repeat_interleave(a, cnt)
            off = torch.arange(tot, device=device) - torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
            li.append(lid)
            pi.append(order[start + off])
    if not li:
        return out
    li, pi = torch.cat(li), torch.cat(pi)
    d = q[pi, :2] - xl[li, :2]
    r = torch.hypot(d[:, 0], d[:, 1])
    sel = (r >= 0.4) & (r < 3.0)
    li, d, r, hh = li[sel], d[sel], r[sel], hq[pi[sel]]
    ring = (r >= 1.5).long()
    layer = (hh >= 2.0).long()
    phis = (2 * math.pi * torch.arange(banks, device=device, dtype=torch.float64) / banks if phis is None
            else torch.as_tensor(phis, device=device))
    if kernel:
        return _codes_kernel(li, d, layer * 2 + ring, n, phis)
    w = (torch.ones(32, dtype=torch.int64, device=device) << torch.arange(32, device=device))
    lc = (layer * 2 + ring)[None, :] * 8
    out = torch.empty((n, banks), dtype=torch.int64, device=device)
    step = max(1, int(4_000_000 // max(len(d), 1)))           # banks per chunk: at most about 4 M pair-banks at once
    for b0 in range(0, banks, step):
        ph = phis[b0:b0 + step]
        k = len(ph)
        c, s = torch.cos(ph)[:, None], torch.sin(ph)[:, None]
        ex = c * d[None, :, 0] - s * d[None, :, 1]
        ey = s * d[None, :, 0] + c * d[None, :, 1]
        sec = (torch.floor((torch.atan2(ey, ex) + math.pi) / (2 * math.pi) * 8).long()) % 8
        cell = lc + sec                                                           # (k, m)
        px = torch.floor(ex / PIX).long() + (1 << 19)
        py = torch.floor(ey / PIX).long() + (1 << 19)
        del ex, ey, sec
        bank = torch.arange(k, device=device)[:, None].expand_as(cell)
        grp = (li[None, :] * k + bank) * 32 + cell
        key = torch.unique(((grp << 40) | (px << 20) | py).reshape(-1))
        del grp, px, py, cell, bank
        cnt = torch.bincount(key >> 40, minlength=n * k * 32).view(n, k, 32)
        out[:, b0:b0 + k] = ((cnt >= 2).long() * w).sum(-1)
    return out


_KSRC = r"""
extern "C" __global__ void shape_codes(const long long* __restrict__ start, const long long* __restrict__ count,
        const double* __restrict__ dx, const double* __restrict__ dy, const long long* __restrict__ lr,
        const double* __restrict__ phis, int banks, long long* __restrict__ out)
{
    // one block per (landmark, bank): the distinct (cell, pixel) keys of the turned offsets in a shared hash set
    const int lm = blockIdx.x / banks, b = blockIdx.x % banks;
    __shared__ int keys[4096];
    __shared__ int cnt[32];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) keys[i] = -1;
    if (threadIdx.x < 32) cnt[threadIdx.x] = 0;
    __syncthreads();
    const double c = cos(phis[b]), s = sin(phis[b]);
    const long long s0 = start[lm], n = count[lm];
    for (long long i = threadIdx.x; i < n; i += blockDim.x) {
        const double x = dx[s0 + i], y = dy[s0 + i];
        const double ex = c * x - s * y, ey = s * x + c * y;
        int sec = (int)floor((atan2(ey, ex) + 3.141592653589793) / (2 * 3.141592653589793) * 8) % 8;
        const int cell = (int)lr[s0 + i] * 8 + sec;
        const int px = (int)floor(ex / 0.15) + 64, py = (int)floor(ey / 0.15) + 64;
        const int key = (cell << 16) | (px << 8) | py;
        unsigned int h = ((unsigned int)key * 2654435761u) >> 20;          // 12 bits
        while (true) {
            const int old = atomicCAS(&keys[h], -1, key);
            if (old == -1) { atomicAdd(&cnt[cell], 1); break; }
            if (old == key) break;
            h = (h + 1) & 4095;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        long long code = 0;
        for (int k = 0; k < 32; ++k)
            if (cnt[k] >= 2) code |= 1LL << k;
        out[(long long)lm * banks + b] = code;
    }
}
"""


def _codes_kernel(li, d, lr, n, phis):
    """The bank part of ``codes_torch`` in one CUDA kernel (same rule: a bit is set when 2 or more distinct 0.15 m
    pixels of the turned offsets fall into its cell)."""
    import cupy as cp
    import torch
    banks = len(phis)
    order = torch.argsort(li, stable=True)
    li, d, lr = li[order], d[order], lr[order]
    count = torch.bincount(li, minlength=n)
    start = torch.cumsum(count, 0) - count
    out = torch.zeros((n, banks), dtype=torch.int64, device=li.device)
    if not len(li):
        return out
    fn = _kfn()
    args = [cp.asarray(t.contiguous()) for t in (start, count, d[:, 0], d[:, 1], lr.long(), phis.double())]
    stream = torch.cuda.current_stream()
    with cp.cuda.Stream.from_external(stream):
        fn((n * banks,), (128,), (*args, np.int32(banks), cp.asarray(out)))
    return out


_KFN = []


def _kfn():
    if not _KFN:
        import cupy as cp
        _KFN.append(cp.RawKernel(_KSRC, 'shape_codes'))
    return _KFN[0]
