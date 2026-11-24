"""Attribute key of the lookup (option of 2026-11-24, off by default; agent "key", docs/sat_key.md).

A landmark may carry attributes (an edge direction, an orientation, a shape number, ...). A tuple form states which
attribute numbers of a tuple join its lookup key; the lookup then returns only the pairs whose descriptors lie within
the radius AND whose attribute numbers agree within their tolerances. The kernels are in ``cuda/lookup_key.cu`` (the
buckets of ``cuda/lookup_inplace.cu`` with the key test before the radius test).

Interface (triples; the members A, B, C of a tuple are in its canonical order, the probe of an ordering has its own
A, B, C):

- ``AttrSpec`` describes one object attribute and the tuple numbers made from it:
  - ``kind = 'ab'``: an angle in the map frame (period ``period``, e.g. pi / 2 for the Harris edge direction modulo
    90 deg, 2 pi for a full-circle orientation). Tuple number of member k: (attribute_k - angle(AB)) modulo the
    period: it does not change with the heading. ``bound = True`` widens the tolerance per probe by
    asin((r + 1e-3) / sqrt(S_q)) (r the lookup radius, S_q the sum of the squared horizontal distances of the query
    triple's points to their centroid): then a candidate that passes the direction test under the heading of its
    own triple fit (``kernels_scale.dir_filter``) always passes the key (proof in docs/sat_key.md).
  - ``kind = 'diff'``: an angle; tuple numbers (attribute_k - attribute_A) modulo the period for k = B, C (no
    dependence on AB). With a tolerance of twice the direction test's it is also lossless.
  - ``kind = 'raw'``: a number that does not change with the pose (a shape number, a polarity, a size): tuple number
    = the attribute of member k; periodic (``period``) or linear (``period = None``, codes over [lo, hi]; values
    outside go to the end codes).
  - ``members``: the members whose numbers join the key (default all three; 'diff': (1, 2)).
  - ``col``: the column of the attribute in the object attribute array (one array (N, J) per map and per query).
  - ``tol``: tolerance of one tuple number (same unit as the attribute); a probe number with tol >= period / 2 or a
    NaN value accepts every code.
- ``AttrKey(specs, radius)``: K = the number of tuple numbers (at most 12). ``map_codes`` gives the 8-bit codes of the
  map tuples (255 = NaN: such a number never rejects), ``probe_ranges`` the accepted code range of every probe.
- The backend: ``TripleBackend.set_attr_key(key, map_attrs)`` and per query ``backend.qattr = query_attrs``
  (N, J) float32 on the GPU, or for the Harris directions ``TripleBackend.set_dir_key(mode, tol_deg)`` (the
  directions of ``set_directions``; per query ``backend.qdir``). Config: ``extra['dir_key'] = 'bound' | 'fixed' |
  'diff'`` and ``extra['dir_key_deg']`` (the key tolerance of 'fixed'), read by ``aerial/pieces.PieceEngine`` and
  ``aerial/tri_gpu.TriGpuEngine``.

Codes: 255 levels per number (periodic: step period / 255; linear: (hi - lo) / 255). The test is conservative: a map
number passes iff its code interval overlaps [v - tol, v + tol] of the probe (circular when periodic), so the key
accepts every pair within the tolerance and a few within tolerance + one step (0.35 deg for a period of 90 deg).
Cost: K bytes per map tuple on the GPU; per probe K int32.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .kernels import _arg, _blocks, i32

SRC = Path(__file__).with_name('cuda') / 'lookup_key.cu'
_CODE = (SRC.with_name('item_math.cuh').read_text() + SRC.with_name('tup.cuh').read_text()
         + SRC.with_name('lookup_inplace.cu').read_text() + SRC.read_text())
AK_MAX = 12                     # numbers per tuple (AK_MAX of cuda/lookup_key.cu)
LEVELS = 255                    # codes 0..254; 255 = no value
EPS = 1e-6                      # code units: margin of the probe ranges (rounding)
ALL = 0x10000


@dataclass(frozen=True)
class AttrSpec:
    kind: str = 'ab'
    period: float | None = math.pi / 2
    tol: float = math.radians(10.0)
    bound: bool = False
    lo: float = 0.0
    hi: float = 1.0
    members: tuple = (0, 1, 2)
    col: int = 0

    def __post_init__(self):
        if self.kind not in ('ab', 'diff', 'raw'):
            raise ValueError(f'unknown attribute kind {self.kind!r}')
        if self.kind in ('ab', 'diff') and not self.period:
            raise ValueError('an angle attribute needs its period')
        if self.kind == 'diff' and 0 in self.members:
            raise ValueError("'diff' numbers are B - A and C - A: members (1, 2)")
        if self.bound and self.kind != 'ab':
            raise ValueError("bound is for 'ab' numbers")

    @property
    def step(self) -> float:
        return (self.period if self.period else (self.hi - self.lo)) / LEVELS


@functools.lru_cache(None)
def _module(D: int, fmt: int, sub: int, K: int):
    import cupy as cp
    names = [f'ak_count<{D}, {fmt}, {sub}, {K}>', f'ak_write<{D}, {fmt}, {sub}, {K}>']
    m = cp.RawModule(code=_CODE, options=('--std=c++17', '--fmad=false'), name_expressions=names)
    return m, names


@functools.lru_cache(None)
def _ranges_fn():
    import cupy as cp
    from .kernels import _table
    from .kernels_tri import PERM3
    code = _table('PERM3', PERM3) + SRC.with_name('attr_ranges.cu').read_text()
    return cp.RawModule(code=code, options=('--std=c++17', '--fmad=false')).get_function('ak_ranges')


def _launch(fn, grid: int, block: int, *args):
    import cupy as cp
    call = lambda: fn((max(int(grid), 1),), (int(block),), tuple(_arg(a) for a in args))  # noqa: E731
    stream = torch.cuda.current_stream()
    if stream.cuda_stream == 0 and cp.cuda.get_current_stream().ptr == 0:
        call()
    else:
        with cp.cuda.Stream.from_external(stream):
            call()


class AttrKey:
    """The tuple numbers of the specs, their codes (map) and code ranges (probes). Torch, float64."""

    def __init__(self, specs, radius: float):
        self.specs = tuple(specs)
        self.radius = float(radius)
        self.K = sum(len(s.members) for s in self.specs)
        if not 1 <= self.K <= AK_MAX:
            raise ValueError(f'the key holds 1 to {AK_MAX} numbers, not {self.K}')

    # ---- tuple numbers ---------------------------------------------------------------------------------------
    def numbers(self, P: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        """P (T, 3, >=2) member positions in tuple order, A (T, 3, J) member attributes -> (T, K) float64."""
        cols = []
        ang = None
        for s in self.specs:
            a = A[:, :, s.col].double()
            if s.kind == 'ab':
                if ang is None:
                    d = P[:, 1, :2] - P[:, 0, :2]
                    ang = torch.atan2(d[:, 1], d[:, 0])
                for k in s.members:
                    cols.append(torch.remainder(a[:, k] - ang, s.period))
            elif s.kind == 'diff':
                for k in s.members:
                    cols.append(torch.remainder(a[:, k] - a[:, 0], s.period))
            else:
                for k in s.members:
                    cols.append(torch.remainder(a[:, k], s.period) if s.period else a[:, k])
        return torch.stack(cols, 1)

    def _spec_of_number(self):
        out = []
        for s in self.specs:
            out += [s] * len(s.members)
        return out

    def codes(self, v: torch.Tensor) -> torch.Tensor:
        """(T, K) numbers -> (K, T) uint8 codes (255 = NaN)."""
        out = torch.empty((self.K, len(v)), dtype=torch.uint8, device=v.device)
        for k, s in enumerate(self._spec_of_number()):
            x = v[:, k]
            c = torch.floor((x - (0.0 if s.period else s.lo)) / s.step).clamp(0, LEVELS - 1)
            c = torch.where(torch.isnan(x), torch.full_like(c, 255), c)
            out[k] = c.to(torch.uint8)
        return out.contiguous()

    def ranges(self, v: torch.Tensor, tol: torch.Tensor) -> torch.Tensor:
        """(P, K) numbers and tolerances -> (P, K) int32 code ranges lo | hi << 8, or ALL (no test)."""
        out = torch.empty(v.shape, dtype=torch.int32, device=v.device)
        for k, s in enumerate(self._spec_of_number()):
            x, t = v[:, k], tol[:, k]
            if s.period:
                a = torch.floor((x - t) / s.step - EPS)
                b = torch.floor((x + t) / s.step + EPS)
                full = (b - a + 1 >= LEVELS) | (t >= s.period / 2)
                lo, hi = torch.remainder(a, LEVELS), torch.remainder(b, LEVELS)
            else:
                a = torch.floor((x - t - s.lo) / s.step - EPS).clamp(0, LEVELS - 1)
                b = torch.floor((x + t - s.lo) / s.step + EPS).clamp(0, LEVELS - 1)
                full = torch.zeros_like(x, dtype=torch.bool)
                lo, hi = a, b
            full |= torch.isnan(x) | torch.isnan(t)
            r = lo.nan_to_num(0).long() | (hi.nan_to_num(0).long() << 8)
            out[:, k] = torch.where(full, torch.full_like(r, ALL), r).int()
        return out.contiguous()

    def tolerances(self, P: torch.Tensor) -> torch.Tensor:
        """(T, K) tolerances of the probe tuples with positions P (T, 3, >=2): the spec's, plus the bound term."""
        T = len(P)
        cols = []
        rho = None
        for s in self.specs:
            t = torch.full((T,), float(s.tol), dtype=torch.float64, device=P.device)
            if s.bound:
                if rho is None:
                    c = P[:, :, :2] - P[:, :, :2].mean(1, keepdim=True)
                    S = (c ** 2).sum((1, 2))
                    rho = (self.radius + 1e-3) / torch.sqrt(S).clamp_min(1e-30)
                big = rho >= 1.0
                t = t + torch.asin(rho.clamp(max=1.0)) + 1e-6
                if s.period:
                    t = torch.where(big, torch.full_like(t, s.period), t)
            cols += [t] * len(s.members)
        return torch.stack(cols, 1)

    # ---- map and probes ---------------------------------------------------------------------------------------
    def map_codes(self, xm: torch.Tensor, mtup: torch.Tensor, attrs: torch.Tensor, chunk: int = 1 << 20):
        """Codes (K, M) uint8 of the map tuples ``mtup`` (M, 3) int32 (rows in canonical order) on the GPU."""
        M = len(mtup)
        out = torch.empty((self.K, M), dtype=torch.uint8, device=mtup.device)
        for a0 in range(0, M, chunk):
            t = mtup[a0:a0 + chunk].long()
            v = self.numbers(xm[t], attrs[t])
            out[:, a0:a0 + len(t)] = self.codes(v)
        return out.contiguous()

    def probe_ranges(self, x: torch.Tensor, pool: torch.Tensor, attrs: torch.Tensor) -> torch.Tensor:
        """Code ranges (6 cap, K) int32 of every probe (slot = 6 * triple + ordering, as ``kernels_tri.descriptors``);
        rows of the pool beyond the number of triples are undefined (clamped indices; those probes are not good).
        One kernel (``cuda/attr_ranges.cu``), the arithmetic of ``probe_ranges_torch``."""
        dev = x.device
        if getattr(self, '_tables', None) is None or self._tables[0].device != dev:
            ik, dk = [], []
            kinds = {'ab': 0, 'diff': 1, 'raw': 2}
            for s in self.specs:
                for m in s.members:
                    ik += [kinds[s.kind], int(m), int(s.col) | (int(s.bound) << 16)]
                    dk += [float(s.period or 0.0), 0.0 if s.period else float(s.lo), float(s.step), float(s.tol)]
            self._tables = (torch.as_tensor(ik, dtype=torch.int32, device=dev),
                            torch.as_tensor(dk, dtype=torch.float64, device=dev))
        cap = len(pool)
        out = torch.empty((6 * cap, self.K), dtype=torch.int32, device=dev)
        a = attrs.float().contiguous()
        _launch(_ranges_fn(), _blocks(6 * cap, 128), 128, x.contiguous(), pool.contiguous(), i32(cap), i32(len(x)), a,
                i32(a.shape[1]), i32(self.K), *self._tables, np.float64(self.radius), out)
        return out

    def probe_ranges_torch(self, x: torch.Tensor, pool: torch.Tensor, attrs: torch.Tensor) -> torch.Tensor:
        """``probe_ranges`` in torch operations (the reference of the kernel; slower: about 50 small operations)."""
        from .kernels_tri import PERM3
        perm = torch.as_tensor(PERM3, device=x.device).long()
        idx = pool.long().clamp(0, len(x) - 1)[:, perm].reshape(-1, 3)          # (6 cap, 3) in ordering order
        P = x[idx]
        v = self.numbers(P, attrs[idx])
        return self.ranges(v, self.tolerances(P))


class KeyLookup:
    """The in-place lookup of an ``InplaceGrid`` with the attribute key. ``codes`` (K, M) in the layout order of the
    grid. Without sub-cells: the same buckets and reference order, the pairs restricted to those that pass the key.
    With sub-cells (``sub=1``): the keyed sub-cells (``cuda/lookup_key.cu``): the entries of every sub-cell are sorted
    by a coarse cell of key number 0 (``nkc`` cells, one more for no value) and a probe reads only the coarse cells of
    its range; this PERMUTES the grid's map triples, descriptors and reference rows inside each sub-cell (the grid
    serves one key at a time). Same pairs as without sub-cells, in another order (a cap keeps the first cap pairs of
    this order)."""

    def __init__(self, grid, key: AttrKey, codes: torch.Tensor, nkc: int = 16):
        from .lookup_inplace import FMTS
        if grid.fmt == 'rel8' or grid.proj is not None:
            raise ValueError('the attribute key supports the in-place grid without rel8 and proj')
        if grid.width != 3 or grid.mtup is None:
            raise ValueError('the attribute key is for triples in the plain form')
        self.grid, self.key = grid, key
        self.codes = codes
        self.fmt = FMTS[grid.fmt]
        self.sub = bool(grid.sub)
        self.nkc = int(nkc)
        self.sub2 = None
        self.fn = None
        if self.sub:
            self._relayout()
        self._pack()

    def _relayout(self, chunk: int = 1 << 22):
        """Sort the entries of every sub-cell by the coarse cell of key number 0; the start table of every
        (sub-cell, coarse cell)."""
        g = self.grid
        dev = g.mtup.device
        nsub = len(g.substart) - 1
        nk1 = self.nkc + 1
        sizes = (g.substart[1:] - g.substart[:-1]).long()
        key = torch.empty(g.M, dtype=torch.int64, device=dev)
        sid = torch.repeat_interleave(torch.arange(nsub, device=dev), sizes)
        for a0 in range(0, g.M, chunk):
            c0 = self.codes[0, a0:a0 + chunk].long()
            coarse = torch.where(c0 == 255, torch.full_like(c0, self.nkc), (c0 * self.nkc) // 255)
            key[a0:a0 + chunk] = sid[a0:a0 + chunk] * nk1 + coarse
        del sid
        perm = torch.sort(key, stable=True).indices
        cnt = torch.bincount(key, minlength=nsub * nk1)
        del key
        self.sub2 = torch.zeros(nsub * nk1 + 1, dtype=torch.int32, device=dev)
        self.sub2[1:] = torch.cumsum(cnt, 0).int()
        del cnt
        g.mtup = g.mtup[perm].contiguous()
        g.tup = (g.mtup,) + tuple(g.tup[1:])
        if g.fmt != 'none':
            g.store = g.store[:, perm].contiguous()
        if g.orig is not None:
            g.orig = g.orig[perm].contiguous()
        self.codes = self.codes[:, perm].contiguous()
        g.keyed_by = id(self)

    def _pack(self, chunk: int = 1 << 22):
        """The codes as the kernels read them: 4 per 32-bit word ((ceil(K / 4), M) int32, missing numbers 255)."""
        K, M = self.codes.shape
        NW = (K + 3) // 4
        self.words = torch.empty((NW, M), dtype=torch.int32, device=self.codes.device)
        for a0 in range(0, M, chunk):
            c = torch.full((4 * NW, min(chunk, M - a0)), 255, dtype=torch.int64, device=self.codes.device)
            c[:K] = self.codes[:, a0:a0 + chunk].long()
            c = c.reshape(NW, 4, -1)
            w = c[:, 0] | (c[:, 1] << 8) | (c[:, 2] << 16) | (c[:, 3] << 24)
            self.words[:, a0:a0 + chunk] = torch.where(w >= 1 << 31, w - (1 << 32), w).int()
        self.codes = None                                # the words hold them

    def nbytes(self) -> int:
        return int(self.words.numel()) * 4 + (int(self.sub2.numel()) * 4 if self.sub2 is not None else 0)

    def candidates(self, h: torch.Tensor, good: torch.Tensor, ranges: torch.Tensor, cap: int | None = None,
                   nper: int = 6):
        """``InplaceGrid.candidates`` with the key (``ranges`` (P, K) of ``AttrKey.probe_ranges``). Returns
        (candidate keys (n,) int64 with the twin masks in bits 48 and up, number of all pairs that pass the key)."""
        g = self.grid
        if self.sub and getattr(g, 'keyed_by', None) != id(self):
            raise ValueError('the grid was sorted for another key')
        if self.fn is None:
            m, names = _module(g.D, self.fmt, int(self.sub), self.key.K)
            self.fn = (m.get_function(names[0]), m.get_function(names[1]), m.get_function('ip_cut'))
        count_fn, write_fn, cut_fn = self.fn
        P = len(good)
        assert len(ranges) == P and ranges.shape[1] == self.key.K
        dev = h.device
        nb = P << g.D
        counts = torch.empty(nb, dtype=torch.int32, device=dev)
        from .lookup_inplace import MAX_WARPS
        warps = min(max(nb, 1), MAX_WARPS)
        common = (h, i32(g.D), good, i32(P), None, g.store, np.int64(g.M), g.dpar, g.ukeys, g.cstart, self.sub2,
                  i32(self.nkc), g.lo, *g.scal, g.xm, *g.tup, self.words, i32(self.key.K), ranges)
        _launch(count_fn, _blocks(32 * warps, 256), 256, *common, counts)
        cum = torch.cumsum(counts, 0, dtype=torch.int64)
        info = torch.tensor([0, -1, -1], dtype=torch.int64, device=dev)
        _launch(cut_fn, _blocks(nb, 256), 256, counts, cum, np.int64(nb), np.int64(cap if cap is not None else -1), info)
        n_all, end, start = (int(v) for v in info.cpu().numpy())
        over = cap is not None and n_all > cap
        straddle = over and end > cap
        size = (end if straddle else cap) if over else n_all
        out = torch.empty(size, dtype=torch.int64, device=dev)
        if size:
            limit = cap if over else 1 << 62
            _launch(write_fn, _blocks(32 * warps, 256), 256, *common, counts, cum, np.int64(limit), out, i32(nper))
        if over:
            out = out[:cap]
        return out, n_all
