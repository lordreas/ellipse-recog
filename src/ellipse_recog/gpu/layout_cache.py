"""The in-place lookup in its final order on disk (docs/scale_limits.md, item 3b): the map load becomes an upload.

``InplaceGrid`` without stored descriptors (``fmt=none``, no sub-cells, no projection: every reference method) needs,
besides the map objects, only (a) the cell table of the reference grid (sorted cell keys, entry starts, origin, bit
width) and (b) the map tuples in the grid's layout order (plain int32, or the 8-byte quads of ``pack4``). Before, the
load built both on the GPU: every cell key (8 bytes per tuple), their sort (keys, order and the sort's scratch, about
32 bytes per tuple), then the tuples twice (before and after the gather). The GPU peak was 49-58 bytes per map tuple
against 11-19 bytes resident.

``build_layout`` computes (a) and (b) once, the first time a map is loaded, and writes them next to the engine cache:
the cell keys on the GPU in chunks (``mapload.grid_keys``, the same float32 operations per row), copied to the host,
sorted there (numpy's stable argsort: the order of ``torch.argsort`` on the GPU, which sorts integer keys with a stable
radix sort; checked on the real maps by ``scripts/limits/sort_check.py``), the tuples gathered and packed in chunks and
streamed to the file. ``InplaceGrid.from_layout`` then reads the file in chunks into the final GPU arrays: the load
peak is the resident map plus one chunk. The file is valid for one engine cache (name, size, modification time) and,
for the 8-byte quads, one object order (its SHA-1); otherwise it is built again.

Disk: 12 bytes per cell plus 8 bytes per 8-byte quad (with the side table) or 4 bytes per object of a tuple (16 per
quad, 12 per triple). Host memory of the build: the keys, their order and the sort's scratch (about 24 bytes per tuple).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .mapload import CHUNK, NpzWriter, grid_keys, npz_mmap, read_rows

VERSION = 1


def layout_path(cache: Path, radius: float, form: str) -> Path:
    """The layout file of an engine cache: ``<cache stem>.layout-<form>-r<radius>.npz`` next to it."""
    cache = Path(cache)
    return cache.with_name(f'{cache.stem}.layout-{form}-r{float(radius):g}.npz')


def _source(cache: Path) -> dict:
    st = Path(cache).stat()
    return dict(name=Path(cache).name, size=int(st.st_size), mtime_ns=int(st.st_mtime_ns))


def _order_sha1(objorder) -> str:
    return hashlib.sha1(np.ascontiguousarray(objorder, np.int64).tobytes()).hexdigest()


def form_of(width: int, objorder) -> str:
    """'pack4' for quads with an object order that the 25-bit anchor holds, else 'plain' (four or three int32)."""
    from .limits import quad8_fits
    return 'pack4' if objorder is not None and width == 4 and quad8_fits(len(objorder)) else 'plain'


def valid(path: Path, cache: Path, radius: float, objorder=None) -> bool:
    if not Path(path).exists():
        return False
    try:
        z = np.load(path, allow_pickle=False)
        ok = (int(z['version']) == VERSION and json.loads(str(z['source'])) == _source(cache)
              and float(z['radius']) == float(radius))
        if ok and str(z['form']) == 'pack4':
            ok = str(z['objorder_sha1']) == _order_sha1(objorder)
        return bool(ok)
    except Exception:  # noqa: BLE001  (a broken or old file is built again)
        return False


def pack4_words(t: np.ndarray, new: np.ndarray, limit: int = 4095):
    """The words of ``InplaceGrid.pack4`` for rows ``t`` (n, 4) int64 of original indices; ``new`` the inverse of the
    object order. Returns (words (n,) int64, the rows' positions in ``t`` that go to the side table)."""
    nt = new[t]
    off = nt[:, 1:] - nt[:, :1]
    ok = (np.abs(off) <= limit).all(1)
    f = np.where(ok[:, None], off, 0) & 0x1fff
    f[~ok, 0] = 0x1000                                            # -4096: the side table
    w = (np.where(ok, nt[:, 0], 0).astype(np.uint64) | (f[:, 0].astype(np.uint64) << np.uint64(25))
         | (f[:, 1].astype(np.uint64) << np.uint64(38)) | (f[:, 2].astype(np.uint64) << np.uint64(51)))
    return w.view(np.int64), np.flatnonzero(~ok)


def build_layout(cache: Path, radius: float, objorder=None, device='cuda', chunk: int = CHUNK, log=print) -> Path:
    """Write the layout file of an engine cache (see the module text) and return its path."""
    import time
    cache = Path(cache)
    t0 = time.perf_counter()
    m = npz_mmap(cache, ('tuples', 'hashes'))
    tuples, hashes = m['tuples'], m['hashes']
    M, D = hashes.shape
    W = tuples.shape[1]
    form = form_of(W, objorder)
    lo, bits, key = grid_keys(hashes, radius, device, chunk, host=True)
    order = np.argsort(key, kind='stable')               # the layout: the order of torch.argsort (stable radix sort)
    # the cell table from the sorted keys, one chunk at a time (no whole sorted copy of the keys)
    uparts, sparts, prev = [], [], None
    for a in range(0, M, chunk):
        sk = key[order[a:a + chunk]]
        first = np.ones(len(sk), bool)
        first[1:] = sk[1:] != sk[:-1]
        if prev is not None:
            first[0] = sk[0] != prev
        at = np.flatnonzero(first)
        uparts.append(sk[at])
        sparts.append(at.astype(np.int64) + a)
        prev = sk[-1]
    del key
    ukeys = np.concatenate(uparts)
    starts = np.concatenate(sparts)
    del uparts, sparts
    cstart = np.empty(len(starts) + 1, np.int32)
    cstart[:-1] = starts
    cstart[-1] = M
    del starts
    path = layout_path(cache, radius, form)
    tmp = path.with_name(path.stem + f'.tmp{os.getpid()}.npz')
    w = NpzWriter(tmp)
    try:
        w.add('version', VERSION)
        w.add('source', json.dumps(_source(cache)))
        w.add('radius', float(radius))
        w.add('form', form)
        w.add('dim', int(D))
        w.add('width', int(W))
        w.add('M', int(M))
        w.add('lo', lo.cpu().numpy().astype(np.float32))
        w.add('bits', int(bits))
        w.add('ukeys', ukeys)
        w.add('cstart', cstart)
        rows = (np.asarray(tuples)[order[a:a + chunk]] for a in range(0, M, chunk))
        if form == 'plain':
            w.stream('mtup', (M, W), np.int32, (r.astype(np.int32) for r in rows))
        else:
            objorder = np.asarray(objorder, np.int64)
            n = len(objorder)
            assert np.array_equal(np.sort(objorder), np.arange(n)), 'objorder must permute the objects'
            new = np.empty(n, np.int64)
            new[objorder] = np.arange(n)
            exrows, exts = [], []

            def words():
                for a, r in zip(range(0, M, chunk), rows):
                    r = r.astype(np.int64)
                    wd, bad = pack4_words(r, new)
                    exrows.append(bad.astype(np.int64) + a)
                    exts.append(r[bad].astype(np.int32))
                    yield wd

            w.stream('pk', (M,), np.int64, words())
            w.add('n2o', objorder.astype(np.int32))
            w.add('exrow', np.concatenate(exrows) if exrows else np.zeros(0, np.int64))
            w.add('ext', np.concatenate(exts) if exts else np.zeros((0, 4), np.int32))
            w.add('objorder_sha1', _order_sha1(objorder))
        w.close()
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()
    log(f'layout {path.name}: {M} tuples, {len(ukeys)} cells, form {form}, {time.perf_counter() - t0:.1f} s')
    return path


def upload_rows(a: np.ndarray, device='cuda', dtype=None, chunk: int = CHUNK):
    """An array of the layout file (a memory map) on the GPU, filled ``chunk`` rows at a time."""
    import torch
    dt = {np.dtype(np.int32): torch.int32, np.dtype(np.int64): torch.int64}[np.dtype(dtype or a.dtype)]
    out = torch.empty(a.shape, dtype=dt, device=device)
    for s in range(0, len(a), chunk):
        part = read_rows(a, s, s + chunk)
        out[s:s + len(part)] = torch.as_tensor(np.ascontiguousarray(part), device=device)
    return out


# ---- sub-cell order (docs/scale_lookup.md, section 11; off by default) ------------------------------------------------
def build_layout_sub(cache: Path, radius: float, store: bool = False, device='cuda', chunk: int = CHUNK,
                     log=print) -> Path:
    """The layout of ``InplaceGrid(..., sub=True, fmt='none' | 'f32')`` written in chunks: the entries of every reference
    cell (edge 2 r) sorted by their sub-cell (edge r, one bit per dimension: 2^D sub-cells per cell, the rule of
    ``InplaceGrid.__init__``: bit d = float32 value >= cell centre in float64), then by map row; the sub-cell starts; the
    original row of every entry (the reference order inside the bucket that straddles the candidate cap). ``store``:
    also the float32 descriptors in the layout order (form 'subf32', 4 D bytes per tuple), so the radius test reads them
    in order instead of recomputing them from three map objects."""
    import time
    import torch
    cache = Path(cache)
    t0 = time.perf_counter()
    m = npz_mmap(cache, ('tuples', 'hashes'))
    tuples, hashes = m['tuples'], m['hashes']
    M, D = hashes.shape
    W = tuples.shape[1]
    if W != 3:
        raise ValueError('sub-cell layout: triples only')
    lo, bits, key = grid_keys(hashes, radius, device, chunk, host=True)
    assert bits * D + D <= 62
    half = float(radius)
    mask = (1 << bits) - 1
    lo64 = lo.double()
    comb = np.empty(M, np.int64)
    for a in range(0, M, chunk):                      # sub-cell code of every row (GPU, in chunks)
        h = torch.as_tensor(read_rows(hashes, a, a + chunk), dtype=torch.float32, device=device).double()
        k = torch.as_tensor(key[a:a + len(h)], device=device)
        s = torch.zeros(len(h), dtype=torch.int64, device=device)
        for d in range(D):
            c = (k >> (bits * (D - 1 - d))) & mask
            mid = lo64[d] + (2 * c + 1).double() * half
            s = (s << 1) | (h[:, d] >= mid).long()
        comb[a:a + len(h)] = ((k << D) | s).cpu().numpy()
        del h, k, s
    del key
    order = np.argsort(comb, kind='stable')           # cell, then sub-cell, then map row
    NS = 1 << D
    uparts, sparts, prev = [], [], None
    cnt = None
    rank_base = 0
    for a in range(0, M, chunk):
        sc = comb[order[a:a + chunk]]
        sk = sc >> D
        first = np.ones(len(sk), bool)
        first[1:] = sk[1:] != sk[:-1]
        if prev is not None:
            first[0] = sk[0] != prev
        at = np.flatnonzero(first)
        uparts.append(sk[at])
        sparts.append(at.astype(np.int64) + a)
        rank = rank_base + np.cumsum(first) - 1
        rank_base = int(rank[-1]) + 1
        sub_idx = rank * NS + (sc & (NS - 1))
        bc = np.bincount(sub_idx)
        if cnt is None:
            cnt = bc
        else:
            if len(bc) > len(cnt):
                cnt = np.pad(cnt, (0, len(bc) - len(cnt)))
            cnt[:len(bc)] += bc
        prev = sk[-1]
    del comb
    ukeys = np.concatenate(uparts)
    starts = np.concatenate(sparts)
    ncells = len(ukeys)
    cnt = np.pad(cnt, (0, ncells * NS - len(cnt)))
    substart = np.zeros(ncells * NS + 1, np.int64)
    substart[1:] = np.cumsum(cnt)
    assert substart[-1] == M and M < 2 ** 31
    cstart = np.empty(ncells + 1, np.int32)
    cstart[:-1] = starts
    cstart[-1] = M
    form = 'subf32' if store else 'sub'
    path = layout_path(cache, radius, form)
    tmp = path.with_name(path.stem + f'.tmp{os.getpid()}.npz')
    w = NpzWriter(tmp)
    try:
        w.add('version', VERSION)
        w.add('source', json.dumps(_source(cache)))
        w.add('radius', float(radius))
        w.add('form', form)
        w.add('dim', int(D))
        w.add('width', int(W))
        w.add('M', int(M))
        w.add('lo', lo.cpu().numpy().astype(np.float32))
        w.add('bits', int(bits))
        w.add('ukeys', ukeys)
        w.add('cstart', cstart)
        w.add('substart', substart.astype(np.int32))
        w.stream('orig', (M,), np.int32, (order[a:a + chunk].astype(np.int32) for a in range(0, M, chunk)))
        w.stream('mtup', (M, W), np.int32, (np.asarray(tuples)[order[a:a + chunk]].astype(np.int32)
                                            for a in range(0, M, chunk)))
        if store:
            hv = np.asarray(hashes)
            w.stream('hstore', (M, D), np.float32, (hv[order[a:a + chunk]].astype(np.float32)
                                                    for a in range(0, M, chunk)))
        w.close()
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()
    log(f'layout {path.name}: {M} tuples, {ncells} cells, form {form}, {time.perf_counter() - t0:.1f} s')
    return path
