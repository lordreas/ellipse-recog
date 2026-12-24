"""Batch stages of the tuple-hash back-end on the GPU, written with PyTorch operations.

Every stage reproduces the processor code of ``tuplehash`` and ``methods/ours.py`` (checked stage by
stage on 2026-11-11): orderings and descriptors of all tuples, descriptor lookup in a hash grid,
4-point fits, match counts against the map objects, pose bins. These functions are the reference
for the custom kernels and the common base of the batch methods; ``scripts/bench/exhaustive_gpu.py``
is the benchmark that uses them.
"""
from __future__ import annotations

import math
import time
from itertools import permutations, product

import numpy as np
import torch

DEV = torch.device('cuda')
ORD = torch.tensor(list(permutations(range(4))), device=DEV)            # (24, 4)


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


# ---- stage 1: all valid orderings of every tuple and their descriptors ---------------------------
def variants(P: torch.Tensor, noise: float):
    """P (T, 4, 3). Same rule as ``Descriptor.variants`` (frame descriptor, 3D, 4 points)."""
    pp = P[:, ORD]                                                     # (T, 24, 4, 3)
    dist = (pp[..., :, None, :] - pp[..., None, :, :]).norm(dim=-1)
    slack = 6 * noise + 1e-10
    good = dist[..., 0, 1] >= dist.amax((-1, -2)) - slack
    sums = dist.sum(-1)
    good &= sums[..., 0] <= sums[..., 1] + 4 * slack
    u = pp[..., 1, :] - pp[..., 0, :]
    length = u.norm(dim=-1)
    u = u / length.clamp_min(1e-30)[..., None]
    rel = pp[..., 2:, :] - pp[..., None, 0, :]                         # (T, 24, 2, 3)
    along = (rel * u[..., None, :]).sum(-1)
    perp = rel - along[..., None] * u[..., None, :]
    height = perp.norm(dim=-1)
    good &= height[..., 0] >= height.amax(-1) - slack
    v = perp[..., 0, :] / height[..., 0].clamp_min(1e-30)[..., None]
    w = torch.linalg.cross(u, v, dim=-1)
    cv, cw = (rel * v[..., None, :]).sum(-1), (rel * w[..., None, :]).sum(-1)
    h = torch.stack([length, along[..., 0], cv[..., 0], along[..., 1], cv[..., 1], cw[..., 1]], -1)
    good &= (length > 1e-8) & (height[..., 0] > 1e-6 * length) & torch.isfinite(h).all(-1)
    ti, oi = torch.nonzero(good, as_tuple=True)
    return h[ti, oi], ti, oi


# ---- stage 2: descriptor lookup ------------------------------------------------------------------
def expand(start, count):
    """Flat entry indices of ranges [start, start+count) and the range each entry belongs to."""
    rep = torch.repeat_interleave(torch.arange(len(count), device=DEV), count)
    first = torch.cumsum(count, 0) - count
    return start[rep] + torch.arange(len(rep), device=DEV) - first[rep], rep


class HashGrid:
    """Radius search in descriptor space. Cell = 2 x radius, so a ball touches 2 cells per axis."""

    def __init__(self, hashes: np.ndarray, radius: float):
        h = torch.as_tensor(hashes, dtype=torch.float32, device=DEV)
        self.r, self.c, self.dim = radius, 2 * radius, h.shape[1]
        self.lo = h.min(0).values - self.c
        idx = torch.floor((h - self.lo) / self.c).long()
        self.bits = int(idx.max().item() + 2).bit_length()
        assert self.bits * self.dim <= 62
        key = self._pack(idx)
        order = torch.argsort(key)
        self.h, self.rows = h[order], order
        self.ukeys, count = torch.unique_consecutive(key[order], return_counts=True)
        self.start, self.count = torch.cumsum(count, 0) - count, count
        self.offsets = torch.tensor(list(product((0, 1), repeat=self.dim)), device=DEV)

    def _pack(self, idx):
        key = torch.zeros(idx.shape[:-1], dtype=torch.long, device=DEV)
        for d in range(self.dim):
            key = (key << self.bits) | idx[..., d]
        return key

    def query(self, q: torch.Tensor):
        """q (Q, dim) float32. Returns (query row, map tuple row) of all pairs within the radius."""
        base = torch.floor((q - self.r - self.lo) / self.c).long()
        cells = base[:, None, :] + self.offsets[None]                   # (Q, 2^dim, dim)
        ok = ((cells >= 0) & (cells < (1 << self.bits))).all(-1)
        key = self._pack(cells.clamp(0, (1 << self.bits) - 1))
        pos = torch.searchsorted(self.ukeys, key).clamp_max(len(self.ukeys) - 1)
        ok &= self.ukeys[pos] == key
        qrow = torch.arange(len(q), device=DEV)[:, None].expand_as(key)[ok]
        entry, rep = expand(self.start[pos[ok]], self.count[pos[ok]])
        qrow = qrow[rep]
        keep = ((self.h[entry] - q[qrow]) ** 2).sum(-1) <= self.r * self.r
        return qrow[keep], self.rows[entry[keep]]


# ---- stage 3: 4-point fits -----------------------------------------------------------------------
def kabsch(S: torch.Tensor, Tm: torch.Tensor, solver: str = 'horn'):
    """Batched proper rigid fit, as ``fit_rigid``: Tm ~ S @ R.T + t. S, Tm (C, 4, 3) float64.

    ``svd`` is the Kabsch solution of ``fit_rigid``. ``horn`` gives the same rotation from the largest
    eigenvector of Horn's symmetric 4 x 4 matrix; the batched 4 x 4 eigen-solver on the GPU is about
    ten times faster than the batched 3 x 3 singular value decomposition in double precision.
    """
    sc, tc = S.mean(1), Tm.mean(1)
    s, t = S - sc[:, None], Tm - tc[:, None]
    m = s.transpose(1, 2) @ t                                          # m[a, b] = sum_i s_a t_b
    if solver == 'svd':
        U, _, Vt = torch.linalg.svd(m)
        V = Vt.transpose(1, 2)
        sign = torch.linalg.det(V @ U.transpose(1, 2))
        V = V.clone()
        V[:, :, -1] *= sign[:, None]
        R = V @ U.transpose(1, 2)
    else:
        xx, xy, xz, yx, yy, yz, zx, zy, zz = m.reshape(-1, 9).unbind(1)
        n = torch.stack([xx + yy + zz, yz - zy, zx - xz, xy - yx,
                         yz - zy, xx - yy - zz, xy + yx, zx + xz,
                         zx - xz, xy + yx, -xx + yy - zz, yz + zy,
                         xy - yx, zx + xz, yz + zy, -xx - yy + zz], 1).reshape(-1, 4, 4)
        q = torch.linalg.eigh(n).eigenvectors[:, :, -1]                # unit quaternion (w, x, y, z)
        w, x, y, z = q.unbind(1)
        R = torch.stack([w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y),
                         2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x),
                         2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z], 1).reshape(-1, 3, 3)
    shift = tc - (R @ sc[..., None]).squeeze(-1)
    err = S @ R.transpose(1, 2) + shift[:, None] - Tm
    return R, shift, err.pow(2).sum(-1).mean(-1).sqrt()


# ---- stage 4: match counts of all hypotheses -----------------------------------------------------
class ObjectGrid:
    """Map objects in a dense 2D grid (cell = 2 x radius, 4 cells per lookup), 3D distance test."""

    def __init__(self, xyz: np.ndarray, radius: float, center=None):
        # center: the origin of the float32 positions (default the mean; a precision test, docs/scale_limits.md)
        self.center = torch.as_tensor(xyz.mean(0) if center is None else center, device=DEV)
        x = (torch.as_tensor(xyz, device=DEV) - self.center).float()
        self.r, self.c, self.n = radius, 2 * radius, len(x)
        self.lo = x[:, :2].min(0).values - self.c
        ij = torch.floor((x[:, :2] - self.lo) / self.c).long()
        self.nx, self.ny = (int(v) + 2 for v in ij.max(0).values)
        cell = ij[:, 0] * self.ny + ij[:, 1]
        order = torch.argsort(cell)
        self.x, self.ids = x[order], order
        count = torch.bincount(cell, minlength=self.nx * self.ny)
        self.start, self.count = torch.cumsum(count, 0) - count, count
        self.offsets = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], device=DEV)

    def counts(self, R, t, q, qv, mv, chunk=4096):
        """Unique map objects within the radius of the moved query objects, per hypothesis.

        R (H, 3, 3), t (H, 3) float64 map frame; q (N, 3) float64; qv, mv (H, 4) excluded vertices.
        Same rule as the verifier: nearest map object per query object, tuple objects excluded,
        each map object counted once.
        """
        out = torch.zeros(len(R), dtype=torch.long, device=DEV)
        big = torch.iinfo(torch.long).max
        N = len(q)
        for a in range(0, len(R), chunk):
            Rc, tc = R[a:a + chunk], t[a:a + chunk]
            H = len(Rc)
            p = (q[None] @ Rc.transpose(1, 2) + (tc - self.center)[:, None]).float().reshape(-1, 3)
            base = torch.floor((p[:, :2] - self.r - self.lo) / self.c).long()
            cells = base[:, None, :] + self.offsets[None]                # (H*N, 4, 2)
            ok = (cells[..., 0] >= 0) & (cells[..., 0] < self.nx) & (cells[..., 1] >= 0) & (cells[..., 1] < self.ny)
            cid = (cells[..., 0] * self.ny + cells[..., 1]).clamp(0, self.nx * self.ny - 1)
            cnt = torch.where(ok, self.count[cid], torch.zeros_like(cid)).reshape(-1)
            entry, rep = expand(self.start[cid].reshape(-1), cnt)
            pidx = rep // 4
            d2 = ((self.x[entry] - p[pidx]) ** 2).sum(-1)
            keep = d2 <= self.r * self.r
            packed = ((d2[keep] / (self.r * self.r) * 1048575).long() << 40) | entry[keep]   # 40-bit entry
            best = torch.full((H * N,), big, dtype=torch.long, device=DEV)
            best.scatter_reduce_(0, pidx[keep], packed, 'amin')
            has = (best != big).reshape(H, N)
            mid = self.ids[(best & ((1 << 40) - 1)).clamp_max(self.n - 1)].reshape(H, N)
            has.scatter_(1, qv[a:a + chunk], False)
            has &= ~(mid[:, :, None] == mv[a:a + chunk][:, None, :]).any(-1)
            hrow = torch.arange(H, device=DEV)[:, None].expand(H, N)[has]
            uniq = torch.unique(hrow * self.n + mid[has])
            out[a:a + chunk] = torch.bincount(uniq // self.n, minlength=H)
        return out


# ---- pose votes (diagnosis) ----------------------------------------------------------------------
def vote_bins(t, yaw, cell, yaw_step, shift):
    """Hypotheses per pose bin (x, y, yaw). Returns the bin of every hypothesis and the bin sizes."""
    ny = int(round(2 * math.pi / yaw_step))
    kx = torch.floor(t[:, 0] / cell + shift).long()
    ky = torch.floor(t[:, 1] / cell + shift).long()
    ka = torch.floor(yaw / yaw_step + shift).long() % ny
    key = ((kx - kx.min()) * (int(ky.max() - ky.min()) + 1) + (ky - ky.min())) * ny + ka
    _, inv, cnt = torch.unique(key, return_inverse=True, return_counts=True)
    return inv, cnt
