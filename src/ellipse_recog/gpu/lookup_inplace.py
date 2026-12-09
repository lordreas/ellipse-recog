"""Lookup that tests in place (item S1 of ``docs/scale_plan.md``): kernels in ``cuda/lookup_inplace.cu``.

``InplaceGrid(hashes, radius, ...)`` is built from the reference grid ``torch_ops.HashGrid`` (cells of 2 x radius;
the build uses torch once, at map load) and answers ``candidates(h, good, cap)``: the candidate keys
(probe << 32 | layout row) of every pair within the radius, the float32 test of ``HashGrid.query``. With a cap,
exactly the first ``cap`` pairs in the reference order (probe, cell offset, map row) are kept, as the engine's
``max_candidates``; their order is not the reference order (no later stage depends on it).

Working memory per query: one int32 count and one int64 prefix sum per bucket (probe x 2^D cell offsets) and
8 bytes per kept pair; it does not depend on the number of examined map tuples nor on the map size.

The map arrays are stored in the layout order: ``mtup`` (map tuples, int32, one row per layout row) replaces the
tuple array of the caller, so a candidate's layout row indexes them directly. Options:

- ``sub``: cells of 1 x radius inside the reference cells (2^D sub-cells, only those within the radius are read);
- ``fmt``: storage of the map descriptors: ``f32`` (exact), ``f16``, ``fx16`` (16-bit fixed point, ``step``),
  ``rel8`` (8 bits relative to the (sub-)cell: step = cell / 256), ``none`` (recomputed at lookup time from the
  three map objects of a triple or the four of a quad, exact; docs/scale_quads.md for the quads), ``x16`` (sub-cell
  layout of triples, ``compute_store``: 16-bit fixed point with an exact test of the pairs near the radius, the pairs
  of ``f32``; ``x16c`` counts the exact tests; docs/scale_lookup.md section 14), ``x8`` (the same with 8 bits
  relative to the entry's sub-cell, step = edge / 256; ``x8c`` counts);
- ``idx=16`` (``pack``): 8-byte map triples (anchor and two 16-bit offsets in an order of the objects along the
  drive, decoded to the original indices) and 8-byte map quads (25-bit anchor, three 13-bit offsets, ``pack4``);
  compact pipeline only;
- ``proj``: (D, W) matrix; the map and probe descriptors are projected to D numbers (4-number triples).

Glue left in libraries (no compute stage): torch allocations, ``torch.cumsum`` (prefix sum over the buckets) and
``torch.argsort`` of the one bucket that straddles the cap (``sub`` only).
"""
from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import torch

from .kernels import _arg, _blocks, f32, f64, i32

SRC = Path(__file__).with_name('cuda') / 'lookup_inplace.cu'
# read at import: a running process compiles the source it started with; item_math.cuh: the per-item maths shared
# with the CPU engine
_CODE = (SRC.with_name('item_math.cuh').read_text() + SRC.with_name('tup.cuh').read_text() + SRC.read_text())
MARGIN = 1e-3                    # metres added to the radius for the box pruning (float rounding)
FMTS = {'f32': 0, 'f16': 1, 'fx16': 2, 'rel8': 3, 'none': 4, 'x16': 5, 'x16c': 6, 'x8': 7, 'x8c': 8}
BYTES = {'f32': 4, 'f16': 2, 'fx16': 2, 'rel8': 1, 'none': 0, 'x16': 2, 'x16c': 2, 'x8': 1, 'x8c': 1}
MAX_WARPS = 170 * 64


@functools.lru_cache(None)
def _module(D: int, sub: int, fmt: int):
    import cupy as cp
    names = [f'ip_count<{D}, {sub}, {fmt}>', f'ip_write<{D}, {sub}, {fmt}>', f'ip_occ<{D}>', f'ip_occ_sub<{D}>']
    m = cp.RawModule(code=_CODE, options=('--std=c++17', '--fmad=false'), name_expressions=names)
    return m, names


def _launch(fn, grid: int, block: int, *args):
    import cupy as cp
    call = lambda: fn((max(int(grid), 1),), (int(block),), tuple(_arg(a) for a in args))  # noqa: E731
    stream = torch.cuda.current_stream()
    if stream.cuda_stream == 0 and cp.cuda.get_current_stream().ptr == 0:
        call()
    else:
        with cp.cuda.Stream.from_external(stream):
            call()


# 4-number variants of the triple descriptor [L, c_along, c_across, zB - zA, zC - zA] (orthonormal rows, so the
# 4-number distance is at most the 5-number one: every 5-number pair within the radius is kept)
_S = 0.5 ** 0.5
PROJ = {
    'drop_dzc': [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0]],
    'drop_dzb': [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 0, 1]],
    'merge_dz': [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, _S, _S]],
    'drop_along': [[1, 0, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1]],
    'drop_across': [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1]],
    'drop_length': [[0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1]],
}


def parse_spec(spec: str) -> dict:
    """``'inplace'`` or ``'inplace:sub=1,fmt=rel8,proj=merge_dz,step=0.002'`` -> TripleBackend lookup options."""
    name, _, rest = spec.partition(':')
    if name != 'inplace':
        raise ValueError(f'not an in-place lookup: {spec!r}')
    out = dict(kind='inplace')
    for a in (rest.split(',') if rest else []):
        k, v = a.split('=')
        if k == 'sub':
            out['sub'] = bool(int(v))
        elif k == 'fmt':
            out['fmt'] = v
        elif k == 'proj':
            out['proj'] = np.asarray(PROJ[v], np.float64)
        elif k == 'step':
            out['step'] = float(v)
        elif k == 'idx':
            out['idx'] = int(v)
        elif k == 'quota':                            # sub-cell layout with a fixed quota (section 12)
            out['quota'] = int(v)
        elif k == 'qmode':
            out['qmode'] = v
        elif k == 'order':                            # sub-cell layout with a map-only order of the entries (off)
            out['order'] = v
        else:
            raise ValueError(f'unknown in-place lookup option {k!r}')
    return out


def lexicographic(tuples: np.ndarray) -> bool:
    """Whether the map tuple order is the lexicographic order of the sorted object indices of each tuple (the order
    of ``core.tuples.map_tuples``; then the reference row order is recomputed from the tuples). Triples and quads,
    object indices below 2^21."""
    t = np.asarray(tuples)
    if t.shape[1] not in (3, 4) or len(t) < 2 or int(t.max()) >= 1 << 21:
        return False
    s = np.sort(t, 1).astype(np.int64)
    if t.shape[1] == 3:
        k = (s[:, 0] << 42) | (s[:, 1] << 21) | s[:, 2]
        return bool(np.all(k[1:] > k[:-1]))
    hi, lo = (s[:, 0] << 21) | s[:, 1], (s[:, 2] << 21) | s[:, 3]
    return bool(np.all((hi[1:] > hi[:-1]) | ((hi[1:] == hi[:-1]) & (lo[1:] > lo[:-1]))))


class InplaceGrid:
    def __init__(self, hashes: np.ndarray, radius: float, *, tuples: np.ndarray, xm: np.ndarray | None = None,
                 sub: bool = False, fmt: str = 'f32', proj: np.ndarray | None = None, step: float | None = None,
                 keep_layout: bool = False, device: str = 'cuda'):
        from .torch_ops import HashGrid
        if fmt not in FMTS:
            raise ValueError(f'unknown descriptor storage {fmt!r}; known: {sorted(FMTS)}')
        hashes = np.asarray(hashes, np.float64)
        tuples = np.asarray(tuples)
        self.W = hashes.shape[1]
        self.proj = None
        hp = hashes
        if proj is not None:
            proj = np.asarray(proj, np.float64)
            assert proj.shape[1] == self.W
            hp = hashes @ proj.T
            self.proj = torch.as_tensor(proj, dtype=torch.float32, device=device).contiguous()
        if fmt == 'none' and (xm is None or (tuples.shape[1], hashes.shape[1]) not in ((3, 5), (4, 6))):
            raise ValueError("fmt 'none' recomputes the descriptors of triples (5 numbers) or quads (6 numbers): give "
                             "the tuples and the map objects")
        if fmt == 'none' and proj is not None and tuples.shape[1] != 3:
            raise ValueError('proj is for triples')
        if fmt == 'none' and not sub and proj is None:
            # the reference grid built in chunks (gpu/mapload.py, docs/scale_limits.md item 4): the same layout, no
            # whole-array temporaries on the host or the GPU (the hashes may be a memory map of the engine cache)
            from .mapload import hash_grid_chunked
            g = hash_grid_chunked(hp, radius, device=device)
        else:
            g = HashGrid(hp, radius)                    # the reference grid (torch, once at map load)
        D = g.dim
        self.D, self.sub, self.fmt = D, bool(sub), fmt
        self.M = len(hp)
        self.radius = float(radius)
        order = g.rows                                  # original row of every entry, HashGrid's order
        count = g.count
        ncells = len(g.ukeys)
        cstart = torch.zeros(ncells + 1, dtype=torch.int64, device=device)
        cstart[1:] = torch.cumsum(count, 0)
        self.substart = None
        lo32 = g.lo.float()
        half = float(g.r)                               # sub-cell = 1 x radius (HashGrid cell = 2 x radius)
        if sub:
            # sub-cell of every entry: one bit per axis, from the float32 value and the reference cell (float64)
            rank = torch.repeat_interleave(torch.arange(ncells, device=device), count)
            key = torch.repeat_interleave(g.ukeys, count)
            s = torch.zeros(self.M, dtype=torch.int64, device=device)
            mask = (1 << g.bits) - 1
            for d in range(D):
                c = (key >> (g.bits * (D - 1 - d))) & mask
                mid = lo32[d].double() + (2 * c + 1).double() * half
                s = (s << 1) | (g.h[:, d].double() >= mid).long()
            del key, c, mid
            perm = torch.sort(rank * (1 << D) + s, stable=True)
            k2, perm = perm.values, perm.indices
            sc = torch.bincount(k2, minlength=ncells << D)
            self.substart = torch.zeros((ncells << D) + 1, dtype=torch.int32, device=device)
            self.substart[1:] = torch.cumsum(sc, 0).int()
            del k2, sc, rank, s
            layout = order[perm]
        else:
            perm = None
            layout = order
        layout_np = layout.cpu().numpy() if keep_layout or sub else None
        self.layout = layout_np if keep_layout else None
        # map tuples in the layout order (the caller's tuple array): uploaded in chunks, gathered on the GPU
        from .mapload import gather_rows
        self.mtup = gather_rows(tuples, layout, device=device)
        self.width = tuples.shape[1]
        # map triples as the kernels read them (tup.cuh): plain form; the packed form replaces it (pack())
        self.tup = (self.mtup, None, None, None, None, i32(0))
        self.form = 'plain'                             # 'plain' (int32 per object), 'pack4' (8-byte quads), 'pack3'
        # descriptor storage (D, M), structure of arrays; none without stored descriptors (fmt 'none')
        hl = torch.as_tensor(hp, dtype=torch.float64, device=device)[layout] if fmt != 'none' else None
        self.dpar = torch.zeros(D + 1, dtype=torch.float32, device=device)
        if fmt == 'f32':
            self.store = hl.float().T.contiguous()
        elif fmt == 'f16':
            self.store = hl.half().T.contiguous()
        elif fmt == 'fx16':
            lo_v, hi_v = hl.min(0).values, hl.max(0).values
            mid = (lo_v + hi_v) / 2
            stp = float(step) if step else float((hi_v - lo_v).max()) / 65000.0
            code = torch.round((hl - mid) / stp).clamp(-32767, 32767)
            self.store = code.short().T.contiguous()
            self.dpar[:D] = mid.float()
            self.dpar[D] = stp
            self.step = stp
        elif fmt == 'rel8':
            # corner of each entry's (sub-)cell, from the reference cell index of the entry
            ranks = torch.repeat_interleave(torch.arange(ncells, device=device), count)
            keys = g.ukeys[ranks]
            if perm is not None:
                keys = keys[perm]
            mask = (1 << g.bits) - 1
            code = torch.empty((self.M, D), dtype=torch.uint8, device=device)
            for d in range(D):
                c = (keys >> (g.bits * (D - 1 - d))) & mask
                if sub:
                    sd = (hl[:, d] >= lo32[d].double() + (2 * c + 1).double() * half).long()
                    corner = lo32[d].double() + (2 * c + sd).double() * half
                    width = half
                else:
                    corner = lo32[d].double() + c.double() * (2 * half)
                    width = 2 * half
                code[:, d] = torch.floor((hl[:, d] - corner) / (width / 256.0)).clamp(0, 255).to(torch.uint8)
            self.store = code.T.contiguous()
            self.step = (half if sub else 2 * half) / 256.0
            del ranks, keys
        else:
            self.store = torch.zeros(1, dtype=torch.float32, device=device)
        del hl
        self.xm = None
        if fmt == 'none':                     # the caller's tensor when it is one (no second copy)
            self.xm = xm if torch.is_tensor(xm) else torch.as_tensor(np.asarray(xm, np.float64), device=device)
        # cell table and scalars of the reference grid
        self.ukeys = g.ukeys.clone()          # unique_consecutive keeps the storage of its whole input
        self.cstart = cstart.int().contiguous()
        self.ncells = ncells
        self.top_step = 1 << (ncells.bit_length() - 1)
        self.lo = lo32.contiguous()
        self.bits = g.bits
        # scalars of the float32 test as tri_lookup evaluates them; cell boxes in float64 (pruning, MARGIN)
        self.scal = (f32(g.r), np.float32(1.0) / np.float32(g.c), np.float32(g.r * g.r), f64(2 * half), f64(half),
                     f64((half + MARGIN) ** 2), i32(g.bits), i32(ncells), i32(self.top_step))
        # reference order inside the bucket that straddles the cap (sub only): HashGrid's entry order. It is the
        # original row order when its sort kept equal cell keys in row order (checked here); then the original row
        # is recomputed from the tuples when their order is lexicographic, else stored; if the sort did not keep
        # the row order, the entry's position in HashGrid's order is stored (4 bytes per tuple).
        self.orig = None
        if sub:
            rows_np = order.cpu().numpy()
            starts = np.zeros(len(rows_np), bool)
            starts[cstart[:-1].cpu().numpy()] = True
            stable = bool(np.all((rows_np[1:] > rows_np[:-1]) | starts[1:]))
            if not stable:                      # layout row i is HashGrid entry perm[i]
                self.orig = torch.as_tensor(perm.cpu().numpy().astype(np.int32), device=device)
            elif not lexicographic(tuples):
                self.orig = torch.as_tensor(layout_np.astype(np.int32), device=device)
            self.stable = stable
        del g, order, layout, cstart
        self.fn = None

    # ---- the layout written at map-build time (gpu/layout_cache.py, docs/scale_limits.md item 3b) ----------------
    @classmethod
    def from_layout(cls, path, xm, device: str = 'cuda') -> 'InplaceGrid':
        """The grid of ``InplaceGrid(hashes, radius, tuples=..., xm=xm, fmt='none')`` (and ``pack`` for the 8-byte quads)
        from its layout file: every array uploaded in chunks into its final GPU tensor, no other GPU memory."""
        from .layout_cache import upload_rows
        from .mapload import npz_mmap
        z = np.load(path, allow_pickle=False)
        self = cls.__new__(cls)
        form = str(z['form'])
        D, W, M, r = int(z['dim']), int(z['width']), int(z['M']), float(z['radius'])
        self.W, self.proj, self.D, self.sub, self.fmt = D, None, D, False, 'none'
        self.M, self.radius, self.width = M, r, W
        self.substart = self.layout = self.orig = self.fn = None
        if form in ('sub', 'subf32'):                 # sub-cell order (docs/scale_lookup.md section 11)
            mm = npz_mmap(path, ('mtup', 'orig') + (('hstore',) if form == 'subf32' else ()))
            self.mtup = upload_rows(mm['mtup'], device)
            self.tup = (self.mtup, None, None, None, None, i32(0))
            self.sub = True
            self.substart = torch.as_tensor(z['substart'], device=device).contiguous()
            self.orig = upload_rows(mm['orig'], device)
            self.stable = True
            if form == 'subf32':                      # descriptors (D, M) float32, filled in chunks of rows
                hs = mm['hstore']
                self.store = torch.empty((D, M), dtype=torch.float32, device=device)
                from .mapload import CHUNK, read_rows
                for a in range(0, M, CHUNK):
                    part = torch.as_tensor(np.ascontiguousarray(read_rows(hs, a, a + CHUNK)), device=device)
                    self.store[:, a:a + len(part)] = part.T
                self.fmt = 'f32'
        elif form == 'plain':
            self.mtup = upload_rows(npz_mmap(path, ('mtup',))['mtup'], device)
            self.tup = (self.mtup, None, None, None, None, i32(0))
        elif form == 'pack4':
            self.pk = upload_rows(npz_mmap(path, ('pk',))['pk'], device)
            exrow, ext = z['exrow'], z['ext']
            self.n2o = torch.as_tensor(z['n2o'], device=device)
            self.exrow = torch.as_tensor(exrow, device=device) if len(exrow) else \
                torch.zeros(1, dtype=torch.int64, device=device)
            self.ext = torch.as_tensor(ext, device=device).contiguous() if len(exrow) else \
                torch.zeros(4, dtype=torch.int32, device=device)
            self.n_exceptions = int(len(exrow))
            self.tup = (None, self.pk, self.n2o, self.exrow, self.ext, i32(len(exrow)))
            self.mtup = None
        else:
            raise ValueError(f'{path}: unknown layout form {form!r}')
        self.form = form
        self.dpar = torch.zeros(D + 1, dtype=torch.float32, device=device)
        if self.fmt != 'f32':
            self.store = torch.zeros(1, dtype=torch.float32, device=device)
        self.xm = xm if torch.is_tensor(xm) else torch.as_tensor(np.asarray(xm, np.float64), device=device)
        self.ukeys = torch.as_tensor(z['ukeys'], device=device).contiguous()
        self.cstart = torch.as_tensor(z['cstart'], device=device).contiguous()
        self.ncells = int(len(z['ukeys']))
        self.top_step = 1 << (self.ncells.bit_length() - 1)
        self.lo = torch.as_tensor(z['lo'], device=device).contiguous()
        self.bits = int(z['bits'])
        half = r
        self.scal = (f32(r), np.float32(1.0) / np.float32(2 * r), np.float32(r * r), f64(2 * half), f64(half),
                     f64((half + MARGIN) ** 2), i32(self.bits), i32(self.ncells), i32(self.top_step))
        return self

    @classmethod
    def from_cache_sub(cls, cache, radius: float, xm, store: bool = False, device: str = 'cuda',
                       log=print, quota: int | None = None, qmode: str = 'even',
                       order: str | None = None) -> 'InplaceGrid':
        """The sub-cell grid (``sub``, fmt 'none' or with ``store`` 'f32') of an engine cache through its layout file
        (``layout_cache.build_layout_sub``; built if missing or out of date). ``order``: the layout file whose entries
        are placed inside each sub-cell by a map-only order (``layout_cache.reorder_layout_sub``, form name
        'sub-<order>'; off by default; it must exist)."""
        from .layout_cache import build_layout_sub, layout_path, valid
        if order and quota:
            raise ValueError('lookup options order and quota cannot be used together')
        if order:
            path = layout_path(cache, radius, f'sub-{order}')
            if not valid(path, cache, radius):
                raise FileNotFoundError(f'{path}: no valid ordered layout (layout_cache.reorder_layout_sub)')
        elif quota:                                   # fixed quota per sub-cell (docs/scale_lookup.md section 12)
            import json
            from .layout_cache import _source, build_layout_quota
            path = layout_path(cache, radius, f'subq{int(quota)}{qmode[0]}')
            if not valid(path, cache, radius):
                from .mapload import npz_mmap
                m = npz_mmap(cache, ('tuples', 'hashes'))
                build_layout_quota([(m['tuples'], m['hashes'], 0, False)], path, radius, int(quota), qmode,
                                   source=json.dumps(_source(cache)), device=device, log=log)
        else:
            path = layout_path(cache, radius, 'sub')
            if not valid(path, cache, radius):
                build_layout_sub(cache, radius, False, device=device, log=log)
        g = cls.from_layout(path, xm, device)
        if store:                                     # the descriptors in the layout order, computed on the GPU
            g.compute_store(store if isinstance(store, str) else 'f32')
        return g

    def compute_store(self, fmt: str = 'f32') -> None:
        """Store the float32 descriptor of every map triple in the layout order (fmt 'f32', 20 bytes per triple), computed
        from the map objects by the operations of the radius test without stored descriptors (the same values)."""
        import cupy as cp  # noqa: F401
        m, names = _module(self.D, int(self.sub), FMTS['f32'])
        fn = m.get_function('ip_store_desc')
        if fmt in ('x16', 'x16c'):
            return self._store_x16(fn, fmt)
        if fmt in ('x8', 'x8c'):
            return self._store_x8(fn, fmt)
        dt = torch.float16 if fmt == 'f16' else torch.float32
        self.store = torch.empty((self.D, self.M), dtype=dt, device=self.mtup.device)
        step = 1 << 24                                # rows per chunk (the float32 scratch of one chunk)
        for a in range(0, self.M, step):
            n = min(step, self.M - a)
            tmp = torch.empty((self.D, n), dtype=torch.float32, device=self.mtup.device)
            _launch(fn, _blocks(n, 256), 256, self.xm, self.mtup[a:a + n], np.int64(n), tmp)
            self.store[:, a:a + n] = tmp              # 16 bits: the radius test changes (10 bytes per triple)
            del tmp
        self.fmt = fmt
        self.fn = None

    def _store_x16(self, fn, fmt: str, step: int = 1 << 24) -> None:
        """16-bit fixed point of the float32 descriptors (value = mid + code * stp per dimension, as FMT 2) and the
        largest coding error of each dimension, measured on every entry with the float32 operations of the kernel
        (dpar[D + 1 + d] = 1.01 x that error + 1e-7). Two passes over chunks: range, then codes and errors."""
        if self.D != 5 or self.proj is not None or self.width != 3:
            raise ValueError("fmt 'x16' is for triples without projection")
        dev = self.mtup.device
        D = self.D
        lo = torch.full((D,), float('inf'), dtype=torch.float64, device=dev)
        hi = torch.full((D,), float('-inf'), dtype=torch.float64, device=dev)

        def chunk(a, n):
            tmp = torch.empty((D, n), dtype=torch.float32, device=dev)
            _launch(fn, _blocks(n, 256), 256, self.xm, self.mtup[a:a + n], np.int64(n), tmp)
            return tmp
        for a in range(0, self.M, step):
            t = chunk(a, min(step, self.M - a)).double()
            lo = torch.minimum(lo, t.min(1).values)
            hi = torch.maximum(hi, t.max(1).values)
            del t
        mid = ((lo + hi) / 2).float()
        stp = float((hi - lo).max()) / 65000.0
        stp32 = torch.tensor(stp, dtype=torch.float32, device=dev)
        self.store = torch.empty((D, self.M), dtype=torch.int16, device=dev)
        err = torch.zeros(D, dtype=torch.float32, device=dev)
        for a in range(0, self.M, step):
            n = min(step, self.M - a)
            t = chunk(a, n)
            code = torch.round((t.double() - mid.double()[:, None]) / stp).clamp(-32767, 32767)
            dec = mid[:, None] + code.float() * stp32           # the kernel: __fadd_rn(mid, __fmul_rn(code, stp))
            err = torch.maximum(err, (dec - t).abs().max(1).values)
            self.store[:, a:a + n] = code.short()
            del t, code, dec
        self.dpar = torch.zeros(2 * D + 1, dtype=torch.float32, device=dev)
        self.dpar[:D] = mid
        self.dpar[D] = stp32
        self.dpar[D + 1:] = err * 1.01 + 1e-7
        self.step = stp
        self.x16_err = err.cpu().numpy()
        self.fmt = fmt
        self.fn = None

    def _store_x8(self, fn, fmt: str, step: int = 1 << 24) -> None:
        """8 bits per number relative to the corner of the entry's sub-cell (value = corner + (code + 0.5) x edge / 256,
        the decoding of FMT 3 with the corner as the kernel computes it) and the largest coding error of each dimension,
        measured on every entry with the float32 operations of the kernel (dpar[D + 1 + d], as x16). One pass over
        chunks."""
        if self.D != 5 or self.proj is not None or self.width != 3 or not self.sub:
            raise ValueError("fmt 'x8' is for triples in the sub-cell layout without projection")
        dev = self.mtup.device
        D = self.D
        half = float(self.radius)
        stp32 = torch.tensor(half / 256.0, dtype=torch.float32, device=dev)
        mask = (1 << self.bits) - 1
        sub = self.substart.long()
        self.store = torch.empty((D, self.M), dtype=torch.uint8, device=dev)
        err = torch.zeros(D, dtype=torch.float32, device=dev)
        for a in range(0, self.M, step):
            n = min(step, self.M - a)
            t = torch.empty((D, n), dtype=torch.float32, device=dev)
            _launch(fn, _blocks(n, 256), 256, self.xm, self.mtup[a:a + n], np.int64(n), t)
            j = torch.searchsorted(sub, torch.arange(a, a + n, device=dev), right=True) - 1    # sub-cell of the entry
            key = self.ukeys.long()[j >> D]
            s = j & ((1 << D) - 1)
            for d in range(D):
                c = (key >> (self.bits * (D - 1 - d))) & mask
                corner = (self.lo[d].double() + (2 * c + ((s >> (D - 1 - d)) & 1)).double() * half).float()
                code = torch.floor((t[d].double() - corner.double()) / (half / 256.0)).clamp(0, 255)
                dec = (code.float() + 0.5) * stp32 + corner            # the kernel: corner + (code + 0.5) * step
                err[d] = torch.maximum(err[d], (dec - t[d]).abs().max())
                self.store[d, a:a + n] = code.to(torch.uint8)
                del c, corner, code, dec
            del t, j, key, s
        self.dpar = torch.zeros(2 * D + 1, dtype=torch.float32, device=dev)
        self.dpar[D + 1:] = err * 1.01 + 1e-7
        self.step = half / 256.0
        self.x16_err = err.cpu().numpy()
        self.fmt = fmt
        self.fn = None

    def x16_counts(self, reset: bool = True) -> tuple[int, int]:
        """fmt 'x16c' / 'x8c': (entries tested, entries tested exactly) since the last reset."""
        import cupy as cp
        m, _ = _module(self.D, int(self.sub), FMTS[self.fmt])
        ptr = m.get_global('ip_x16_count')
        arr = cp.ndarray((2,), dtype=cp.uint64, memptr=ptr)
        out = tuple(int(v) for v in arr.get())
        if reset:
            arr[:] = 0
        return out

    @classmethod
    def from_cache(cls, cache, radius: float, xm, objorder=None, device: str = 'cuda', log=print) -> 'InplaceGrid':
        """The grid of an engine cache without stored descriptors through its layout file (built if missing or out of
        date); ``objorder``: the 8-byte quads (the 16-byte form above 2^25 objects)."""
        from .layout_cache import build_layout, form_of, layout_path, valid
        from .mapload import npz_mmap
        width = int(npz_mmap(cache, ('tuples',))['tuples'].shape[1])
        path = layout_path(cache, radius, form_of(width, objorder))
        if not valid(path, cache, radius, objorder):
            try:
                build_layout(cache, radius, objorder, device=device, log=log)
            except OSError as e:              # no room or no write access next to the cache: build at the load
                log(f'layout file of {Path(cache).name} not written ({e}); the grid is built at the load')
                m = npz_mmap(cache, ('tuples', 'hashes'))
                g = cls(m['hashes'], radius, tuples=m['tuples'], xm=xm, fmt='none', device=device)
                if objorder is not None:
                    g.pack(objorder)
                return g
        return cls.from_layout(path, xm, device)

    # ---- 8-byte map triples ------------------------------------------------------------------------------
    def pack(self, objorder: np.ndarray, limit: int | None = None) -> None:
        """Map triples as 8 bytes (``cuda/tup.cuh``): the anchor in the object order ``objorder`` (original object
        indices in their new order, e.g. by the first map keyframe that saw them) and two signed 16-bit offsets;
        triples whose offsets do not fit go to a side table. The kernels decode the original indices, so the
        answers do not change. Only the compact pipeline (S2) reads this form. Quads: ``pack4``."""
        if self.width == 4:
            return self.pack4(objorder, 4095 if limit is None else limit)
        limit = 32767 if limit is None else limit
        dev = self.mtup.device
        t = self.mtup.cpu().numpy().astype(np.int64)
        objorder = np.asarray(objorder, np.int64)
        n = len(objorder)
        assert n < 1 << 31 and np.array_equal(np.sort(objorder), np.arange(n)), 'objorder must permute the objects'
        new = np.empty(n, np.int64)
        new[objorder] = np.arange(n)
        nt = new[t]
        o1, o2 = nt[:, 1] - nt[:, 0], nt[:, 2] - nt[:, 0]
        ok = (np.abs(o1) <= limit) & (np.abs(o2) <= limit)            # limit < 32767: tests of the side table
        lo = np.where(ok, o1, -32768) & 0xffff
        hi = np.where(ok, o2, 0) & 0xffff
        pk = np.empty((len(t), 2), np.int32)
        pk[:, 0] = nt[:, 0]
        pk[:, 1] = (lo | (hi << 16)).astype(np.uint32).view(np.int32)
        exrow = np.flatnonzero(~ok).astype(np.int64)
        self.pk = torch.as_tensor(pk, device=dev).contiguous()
        self.n2o = torch.as_tensor(objorder.astype(np.int32), device=dev)
        self.exrow = torch.as_tensor(exrow, device=dev) if len(exrow) else torch.zeros(1, dtype=torch.int64, device=dev)
        self.ext = (torch.as_tensor(t[~ok].astype(np.int32), device=dev).contiguous() if len(exrow)
                    else torch.zeros(3, dtype=torch.int32, device=dev))
        self.n_exceptions = int(len(exrow))
        self.tup = (None, self.pk, self.n2o, self.exrow, self.ext, i32(len(exrow)))
        self.mtup = None
        self.form = 'pack3'

    def pack4(self, objorder: np.ndarray, limit: int = 4095, chunk: int = 1 << 22) -> None:
        """Map quads as 8 bytes (``quad_objs`` of ``cuda/tup.cuh``, docs/scale_quads.md item 9): the anchor (25 bits)
        in the object order ``objorder`` and three signed 13-bit offsets of the other members; quads whose offsets
        exceed ``limit`` (at most 4095) go to a side table (four int32 and the row, rows sorted). The kernels decode
        the original indices, so the answers do not change. Only the compact pipeline reads this form. Packed
        ``chunk`` rows at a time (the same words; docs/scale_limits.md item 4)."""
        from .limits import quad8_fits
        assert 0 < limit <= 4095
        dev = self.mtup.device
        objorder = np.asarray(objorder, np.int64)
        n = len(objorder)
        if not quad8_fits(n):         # more objects than the 25-bit anchor holds: the 16-byte form stays (same answers)
            self.form = 'plain'
            return
        assert np.array_equal(np.sort(objorder), np.arange(n)), 'objorder must permute the objects'
        new = np.empty(n, np.int64)
        new[objorder] = np.arange(n)
        M = len(self.mtup)
        pk = torch.empty(M, dtype=torch.int64, device=dev)
        exrows, exts = [], []
        for a in range(0, M, chunk):
            t = self.mtup[a:a + chunk].cpu().numpy().astype(np.int64)
            nt = new[t]
            off = nt[:, 1:] - nt[:, :1]
            ok = (np.abs(off) <= limit).all(1)
            f = np.where(ok[:, None], off, 0) & 0x1fff
            f[~ok, 0] = 0x1000                                        # -4096: the side table
            w = (np.where(ok, nt[:, 0], 0).astype(np.uint64) | (f[:, 0].astype(np.uint64) << np.uint64(25))
                 | (f[:, 1].astype(np.uint64) << np.uint64(38)) | (f[:, 2].astype(np.uint64) << np.uint64(51)))
            pk[a:a + len(t)] = torch.as_tensor(w.view(np.int64), device=dev)
            exrows.append(np.flatnonzero(~ok).astype(np.int64) + a)
            exts.append(t[~ok].astype(np.int32))
            del t, nt, off, ok, f, w
        exrow = np.concatenate(exrows) if exrows else np.zeros(0, np.int64)
        self.pk = pk
        self.n2o = torch.as_tensor(objorder.astype(np.int32), device=dev)
        self.exrow = torch.as_tensor(exrow, device=dev) if len(exrow) else torch.zeros(1, dtype=torch.int64, device=dev)
        self.ext = (torch.as_tensor(np.concatenate(exts), device=dev).contiguous() if len(exrow)
                    else torch.zeros(4, dtype=torch.int32, device=dev))
        self.n_exceptions = int(len(exrow))
        self.tup = (None, self.pk, self.n2o, self.exrow, self.ext, i32(len(exrow)))
        self.mtup = None
        self.form = 'pack4'

    # ---- memory ------------------------------------------------------------------------------------------
    def nbytes(self) -> dict:
        """GPU bytes of the map structure: tuples, descriptors, cell tables, objects (fmt none), reference rows."""
        tb = (self.mtup.nbytes if self.mtup is not None else
              self.pk.nbytes + self.n2o.nbytes + self.exrow.nbytes + self.ext.nbytes)
        out = dict(tuples=tb, descriptors=self.store.nbytes if self.fmt != 'none' else 0,
                   cells=self.ukeys.nbytes + self.cstart.nbytes + (self.substart.nbytes if self.substart is not None
                                                                     else 0),
                   rows=self.orig.nbytes if self.orig is not None else 0)
        return out

    # ---- query -------------------------------------------------------------------------------------------
    def _fns(self):
        if self.fn is None:
            m, names = _module(self.D, int(self.sub), FMTS[self.fmt])
            self.fn = (m.get_function(names[0]), m.get_function(names[1]))
            self.occ_fn = m.get_function(names[2])
            self.occ_sub_fn = m.get_function(names[3])
            self.cut = m.get_function('ip_cut')
            self.rowkey = m.get_function('ip_rowkey')
            self.rowkey4 = m.get_function('ip_rowkey4')
        return self.fn

    def _scal(self, radius: float | None):
        """Scalars of the kernels; ``radius`` (docs/scale_lookup.md, lever d; None = the grid's radius): a smaller
        test radius on the same cells (radius test and box pruning with it; the cells of 2 x the grid's radius)."""
        if radius is None:
            return self.scal
        r = float(radius)
        if not 0 < r <= self.radius:
            raise ValueError(f'test radius {r} must lie in (0, {self.radius}]')
        s = list(self.scal)
        s[2] = np.float32(r * r)
        s[5] = f64((r + MARGIN) ** 2)
        return tuple(s)

    def occupancy(self, h: torch.Tensor, good: torch.Tensor, ccap: int = 0, radius: float | None = None,
                  cskip: int = 0) -> torch.Tensor:
        """Map tuples the passes would read per bucket (P, 2^D) int32 (docs/scale_lookup.md, lever a): the size of
        the reference cell of every (probe, cell offset) within the radius (at most ``ccap`` when > 0), 0 for a probe
        that is not good. No radius test of the entries, so it costs one cell search per bucket."""
        self._fns()
        P = len(good)
        occ = torch.empty(P << self.D, dtype=torch.int32, device=h.device)
        sc = self._scal(radius)
        if self.sub:                                  # the sub-cells within the radius, at most ccap entries each
            _launch(self.occ_sub_fn, _blocks(P << self.D, 256), 256, h, i32(self.W if self.proj is not None else self.D),
                    good, i32(P), self.proj, self.ukeys, self.substart, self.lo, *sc, i32(ccap), i32(cskip), occ)
            return occ.view(P, 1 << self.D)
        _launch(self.occ_fn, _blocks(P << self.D, 256), 256, h, i32(self.W if self.proj is not None else self.D), good,
                i32(P), self.proj, self.ukeys, self.cstart, self.lo, *sc, i32(ccap), i32(cskip), occ)
        return occ.view(P, 1 << self.D)

    def candidates(self, h: torch.Tensor, good: torch.Tensor, cap: int | None, nper: int = 0, aux: bool = False,
                   ccap: int = 0, radius: float | None = None, cskip: int = 0):
        """h (P, W) float64 probes, good (P,) uint8. Returns (candidate keys (n,) int64, number of all pairs).
        One wait for the host: the number of pairs. ``nper`` > 0 (orderings per query tuple, item S2): bits 48 and
        up of a key hold its twin mask (earlier orderings of the same tuple that hit the same map tuple); with
        ``aux`` (quads: 24 orderings) the masks go to a side array instead and the result is (keys, number of all
        pairs, masks (n,) int32). Options of docs/scale_lookup.md (off by default): ``ccap`` > 0 reads at most
        ``ccap`` map tuples of a cell (lever c, SUB = 0 only), ``cskip`` > 0 skips the cells with more than ``cskip`` map
        tuples (SUB = 0 only), ``radius`` a smaller test radius (lever d)."""
        count_fn, write_fn = self._fns()
        P = len(good)
        dev = h.device
        nb = P << self.D
        assert P < 1 << 31
        counts = torch.empty(nb, dtype=torch.int32, device=dev)
        warps = min(max(nb, 1), MAX_WARPS)
        common = (h, i32(self.W if self.proj is not None else self.D), good, i32(P), self.proj, self.store,
                  np.int64(self.M), self.dpar, self.ukeys, self.cstart, self.substart, self.lo, *self._scal(radius),
                  self.xm, *self.tup)
        _launch(count_fn, _blocks(32 * warps, 256), 256, *common, counts, i32(ccap), i32(cskip))
        cum = torch.cumsum(counts, 0, dtype=torch.int64)
        info = torch.tensor([0, -1, -1], dtype=torch.int64, device=dev)
        _launch(self.cut, _blocks(nb, 256), 256, counts, cum, np.int64(nb), np.int64(cap if cap is not None else -1),
                info)
        n_all, end, start = (int(v) for v in info.cpu().numpy())
        over = cap is not None and n_all > cap
        straddle = over and end > cap                   # else the cap falls on a bucket border
        size = (end if straddle else cap) if over else n_all
        out = torch.empty(size, dtype=torch.int64, device=dev)
        tw = torch.zeros(size, dtype=torch.int32, device=dev) if aux else None
        if size:
            limit = cap if over else 1 << 62
            _launch(write_fn, _blocks(32 * warps, 256), 256, *common, counts, cum, np.int64(limit), out, i32(nper), tw,
                    i32(ccap), i32(cskip))
        if over:
            if self.sub and straddle:               # the straddling bucket in the reference row order
                seg = out[start:end]
                if self.width == 4 and self.orig is None:     # quads: two keys (lexicographic, 4 indices)
                    hi, lo = torch.empty_like(seg), torch.empty_like(seg)
                    _launch(self.rowkey4, _blocks(len(seg), 256), 256, seg, np.int64(len(seg)), *self.tup, hi, lo)
                    perm = torch.sort(lo, stable=True).indices
                    perm = perm[torch.sort(hi[perm], stable=True).indices]
                else:
                    key = torch.empty_like(seg)
                    _launch(self.rowkey, _blocks(len(seg), 256), 256, seg, np.int64(len(seg)), *self.tup, self.orig,
                            key)
                    perm = torch.argsort(key)
                out[start:end] = seg[perm]
                if tw is not None:
                    tw[start:end] = tw[start:end][perm]
            out = out[:cap]
            if tw is not None:
                tw = tw[:cap]
        return (out, n_all, tw) if aux else (out, n_all)
