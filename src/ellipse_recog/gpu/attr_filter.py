"""Landmark attributes tested on the candidates of the triple lookup (docs/tuple_selectivity.md, task 4; option
``attr_filter`` of ``ours_gpu``, off by default).

Per map landmark: its type (``LandmarkMap.tag``: 0 object, 1 top-view corner) and a 32-bit shape code in the map frame
(``landmarks/shape_code.py``). Per query landmark: its type and its shape code at ``banks`` rotations. A candidate
(slot = 6 x query triple + ordering, layout row of the map triple) is kept when

- ``type``: each of its three landmark pairs has the same type;
- ``code_sum`` = K >= 0: the Hamming distances of the three landmark pairs, summed over the pairs where both codes are
  non-zero, are at most K; the query code is read at the bank of the candidate's heading theta = (direction of A->B in
  the map) - (direction of A->B in the query), the horizontal frame of the descriptor.

The twin mask of a kept candidate (bits 48-53: earlier orderings of the same query triple that hit the same map
triple) keeps only the orderings that pass the same test, so the distinct-pair votes count each kept pair once. The
kept candidates stay in the lookup's order (stable compaction), so the engine's cap keeps the first ones of the
reference order among the kept ones.
"""
from __future__ import annotations

import functools

import numpy as np
import torch

SRC = r'''
typedef long long i64;
__device__ __forceinline__ bool pass_test(int t, int o, const int* __restrict__ pool, const int* __restrict__ perm3,
        const int* m, const double* __restrict__ xq, const double* __restrict__ xm,
        const signed char* __restrict__ qtag, const signed char* __restrict__ mtag,
        const long long* __restrict__ qcode, const unsigned int* __restrict__ mcode, int nbank, int use_type, int ksum,
        int spread)
{
    int q[3];
    for (int k = 0; k < 3; ++k) q[k] = pool[3 * t + perm3[3 * o + k]];
    if (use_type)
        for (int k = 0; k < 3; ++k)
            if (qtag[q[k]] != mtag[m[k]]) return false;
    if (ksum >= 0) {
        const double pq = atan2(xq[3 * q[1] + 1] - xq[3 * q[0] + 1], xq[3 * q[1]] - xq[3 * q[0]]);
        const double pm = atan2(xm[3 * m[1] + 1] - xm[3 * m[0] + 1], xm[3 * m[1]] - xm[3 * m[0]]);
        const double step = 6.283185307179586 / nbank;
        int b = (int)llround((pm - pq) / step) % nbank;
        if (b < 0) b += nbank;
        int s = 0;
        for (int k = 0; k < 3; ++k) {
            const unsigned int c = mcode[m[k]];
            if (!c) continue;
            int best = 33;
            for (int d = -spread; d <= spread; ++d) {
                const int bb = (b + d + nbank) % nbank;
                const unsigned int a = (unsigned int)qcode[(i64)q[k] * nbank + bb];
                if (!a) { best = 0; break; }
                const int hd = __popc(a ^ c);
                best = hd < best ? hd : best;
            }
            s += best;
        }
        if (s > ksum) return false;
    }
    return true;
}

extern "C" __global__ void tri_attr_keep(const i64* __restrict__ cand, i64 n, const int* __restrict__ pool,
        const int* __restrict__ perm3, const int* __restrict__ mtup, const double* __restrict__ xq,
        const double* __restrict__ xm, const signed char* __restrict__ qtag, const signed char* __restrict__ mtag,
        const long long* __restrict__ qcode, const unsigned int* __restrict__ mcode, int nbank, int use_type, int ksum,
        int spread, i64* __restrict__ out, unsigned char* __restrict__ keep)
{
    const i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const i64 c = cand[i];
    const int slot = (int)((c >> 32) & 0xffff), mask = (int)((c >> 48) & 63);
    const i64 row = c & 0xffffffffLL;
    const int t = slot / 6, o = slot % 6;
    int m[3];
    for (int k = 0; k < 3; ++k) m[k] = mtup[3 * row + k];
    const bool ok = pass_test(t, o, pool, perm3, m, xq, xm, qtag, mtag, qcode, mcode, nbank, use_type, ksum, spread);
    keep[i] = ok;
    int nm = 0;
    if (ok && mask) {
        for (int o2 = 0; o2 < 6; ++o2)
            if (((mask >> o2) & 1) && pass_test(t, o2, pool, perm3, m, xq, xm, qtag, mtag, qcode, mcode, nbank,
                                                use_type, ksum, spread)) nm |= 1 << o2;
    }
    out[i] = (c & ((1LL << 48) - 1)) | ((i64)nm << 48);
}
'''


@functools.lru_cache(None)
def _kernel():
    import cupy as cp
    return cp.RawModule(code=SRC, options=('--std=c++17',)).get_function('tri_attr_keep')


def _arg(a):
    import cupy as cp
    if isinstance(a, torch.Tensor):
        return cp.asarray(a)
    return a


class AttrFilter:
    """Map attributes on the GPU and the test of the candidates. ``opts``: type (bool), code_sum (int, -1 = off),
    banks (int)."""

    def __init__(self, mtag: np.ndarray, mcode: np.ndarray | None, opts: dict, device: str = 'cuda'):
        from ..core.triples import PERM3
        self.use_type = int(bool(opts.get('type', False)))
        self.ksum = int(opts.get('code_sum', -1))
        self.banks = int(opts.get('banks', 36))
        self.spread = int(opts.get('spread', 1))         # banks on each side of the heading's bank (best of 2 s + 1)
        self.mtag = torch.as_tensor(np.asarray(mtag, np.int8), device=device)
        n = len(self.mtag)
        code = np.zeros(n, np.uint32) if mcode is None else np.asarray(mcode, np.uint32)
        if len(code) != n:
            raise ValueError('map codes and map landmarks differ in number')
        self.mcode = torch.as_tensor(code.view(np.int32), device=device)
        self.perm3 = torch.as_tensor(np.asarray(PERM3, np.int32), device=device)
        self.need_code = self.ksum >= 0

    def keep(self, cand: torch.Tensor, pool: torch.Tensor, mtup: torch.Tensor, xq: torch.Tensor, xm: torch.Tensor,
             qtag: torch.Tensor, qcode: torch.Tensor | None):
        """The kept candidates (stable order, twin masks of the kept orderings)."""
        import cupy as cp
        n = len(cand)
        if not n:
            return cand
        if qcode is None:
            qcode = torch.zeros((len(xq), self.banks), dtype=torch.int64, device=cand.device)
        out = torch.empty_like(cand)
        keep = torch.empty(n, dtype=torch.uint8, device=cand.device)
        args = (cand.contiguous(), np.int64(n), pool.contiguous(), self.perm3, mtup.contiguous(), xq.contiguous(),
                xm.contiguous(), qtag.contiguous(), self.mtag, qcode.contiguous(), self.mcode, np.int32(self.banks),
                np.int32(self.use_type), np.int32(self.ksum), np.int32(self.spread), out, keep)
        grid = ((n + 255) // 256,)
        stream = torch.cuda.current_stream()
        with cp.cuda.Stream.from_external(stream):
            _kernel()(grid, (256,), tuple(_arg(a) for a in args))
        return out[keep.bool()]
