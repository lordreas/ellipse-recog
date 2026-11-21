"""Map load within the host memory rule (docs/scale_limits.md, item 4): no whole copy of the engine cache in RAM.

- ``npz_mmap``: the arrays of an uncompressed ``.npz`` (``np.savez``, the engine caches) as read-only memory maps
  (other code may index them as arrays); ``read_rows`` reads row ranges of such a map with plain file reads, so the
  load below maps no page of the file into the process (the pages stay reclaimable page cache);
- ``hash_grid_chunked``: the reference grid of ``torch_ops.HashGrid`` (cells of 2 x radius over the float32
  descriptors) built in chunks of rows: the same operations per row, the same cell keys, the same ``torch.argsort`` of
  all keys, so the same layout; without the sorted float32 descriptors (``h``), which only the sub-cells and the stored
  descriptor formats read;
- ``gather_rows``: ``tuples[layout]`` as int32 on the GPU: the tuples uploaded in chunks, gathered on the GPU.

Host memory of the load of an in-place lookup without stored descriptors: one chunk (``CHUNK`` rows); GPU: the cell
keys, their order and the sort's scratch (about 32 bytes per tuple), then the tuples twice (before and after the
gather) next to the map arrays. Measured in docs/scale_limits.md.
"""
from __future__ import annotations

import struct
import weakref
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

CHUNK = 1 << 22                 # rows per chunk (4,194,304: 96 MB of float32 quad descriptors, 192 MB of float64)
_SOURCES: dict = {}             # data address of a memory map of npz_mmap -> (file, offset, shape, dtype)


def npz_mmap(path: Path, names) -> dict:
    """``{name: array}`` of the members ``names`` of an ``.npz``: memory maps of the members stored without compression
    (``np.savez``), otherwise loaded (``np.savez_compressed``)."""
    path = Path(path)
    out = {}
    with zipfile.ZipFile(path) as zf, open(path, 'rb') as f:
        for info in zf.infolist():
            name = info.filename[:-4] if info.filename.endswith('.npy') else info.filename
            if name not in names:
                continue
            if info.compress_type != zipfile.ZIP_STORED:
                with zf.open(info) as m:
                    out[name] = np.lib.format.read_array(m, allow_pickle=False)
                continue
            f.seek(info.header_offset)
            head = f.read(30)
            if head[:4] != b'PK\x03\x04':
                raise ValueError(f'{path}: bad local header of {info.filename}')
            n, m = struct.unpack('<HH', head[26:30])
            f.seek(info.header_offset + 30 + n + m)
            version = np.lib.format.read_magic(f)
            reader = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}[version]
            shape, fortran, dtype = reader(f)
            if dtype.hasobject:
                raise ValueError(f'{path}: {name} holds Python objects')
            off = f.tell()
            a = np.memmap(path, dtype=dtype, mode='r', shape=shape, order='F' if fortran else 'C', offset=off)
            if not fortran and a.size:
                _SOURCES[a.ctypes.data] = (str(path), off, tuple(shape), dtype)
                weakref.finalize(a, _SOURCES.pop, a.ctypes.data, None)     # the entry lives as long as the map
            out[name] = a
    missing = set(names) - set(out)
    if missing:
        raise KeyError(f'{path}: no members {sorted(missing)}')
    return out


def read_rows(a: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Rows [lo, hi) of ``a`` as an array in RAM; a memory map of ``npz_mmap`` is read with a file read (no page of
    the file is mapped into the process), any other array is sliced."""
    hi = min(hi, len(a))
    # a memory map of npz_mmap, or a plain view of one (np.asarray of a memmap): the same data address and shape
    src = _SOURCES.get(a.ctypes.data) if a.size else None
    if src is None or src[2] != a.shape or src[3] != a.dtype or not a.flags.c_contiguous:
        return np.asarray(a[lo:hi])
    path, off, shape, dtype = src
    row = int(np.prod(shape[1:], dtype=np.int64)) * dtype.itemsize
    out = np.empty((hi - lo,) + tuple(shape[1:]), dtype)
    with open(path, 'rb', buffering=0) as f:
        f.seek(off + lo * row)
        view, got = memoryview(out).cast('B'), 0
        while got < len(view):
            k = f.readinto(view[got:])
            if not k:
                raise IOError(f'{path}: short read')
            got += k
    return out


def grid_keys(hashes: np.ndarray, radius: float, device='cuda', chunk: int = CHUNK, host: bool = False):
    """The cell keys of ``torch_ops.HashGrid(hashes, radius)``, computed on the GPU in chunks of rows (the same float32
    operations per row): (lo (D,) float32 tensor, bits, keys (M,) int64: a GPU tensor, or with ``host`` a numpy array
    filled chunk by chunk, so the GPU holds one chunk only). Three reads of ``hashes``: the minimum, the largest cell
    index (the bit width of the keys), the keys."""
    import torch
    M, dim = hashes.shape
    c = 2 * radius
    dev = torch.device(device)

    def h32(a):
        return torch.as_tensor(read_rows(hashes, a, a + chunk), dtype=torch.float32, device=dev)

    lo = None
    for a in range(0, M, chunk):                     # pass 1: the minimum (HashGrid: h.min(0).values - self.c)
        m = h32(a).min(0).values
        lo = m if lo is None else torch.minimum(lo, m)
    lo = lo - c
    imax = 0
    for a in range(0, M, chunk):                     # pass 2: the largest cell index
        imax = max(imax, int(torch.floor((h32(a) - lo) / c).long().max().item()))
    bits = int(imax + 2).bit_length()
    assert bits * dim <= 62
    key = np.empty(M, np.int64) if host else torch.empty(M, dtype=torch.long, device=dev)
    for a in range(0, M, chunk):                     # pass 3: the keys
        idx = torch.floor((h32(a) - lo) / c).long()
        k = torch.zeros(idx.shape[:-1], dtype=torch.long, device=dev)
        for d in range(dim):
            k = (k << bits) | idx[..., d]
        key[a:a + len(k)] = k.cpu().numpy() if host else k
        del idx, k
    return lo, bits, key


def hash_grid_chunked(hashes: np.ndarray, radius: float, device='cuda', chunk: int = CHUNK) -> SimpleNamespace:
    """``torch_ops.HashGrid(hashes, radius)`` without the sorted descriptors: fields ``rows`` (the argsort of the cell
    keys), ``ukeys``, ``start``, ``count``, ``lo``, ``bits``, ``dim``, ``r``, ``c``; ``h`` is None. Each operation of
    ``HashGrid.__init__`` runs on chunks of rows (element-wise, so the same numbers), the minimum and the maximum over
    the chunks, the sort over all keys."""
    import torch
    lo, bits, key = grid_keys(hashes, radius, device, chunk)
    order = torch.argsort(key)
    skey = key[order]
    del key
    ukeys, count = torch.unique_consecutive(skey, return_counts=True)
    del skey
    return SimpleNamespace(r=radius, c=2 * radius, dim=hashes.shape[1], lo=lo, bits=bits, rows=order, h=None,
                           ukeys=ukeys, start=torch.cumsum(count, 0) - count, count=count)


class NpzWriter:
    """An uncompressed ``.npz`` (the members and headers of ``np.savez``, so ``np.load`` and ``npz_mmap`` read it)
    written member by member; ``stream`` writes a large array from chunks of rows, so it never exists in RAM whole
    (the union of the engine caches, docs/scale_limits.md item 4)."""

    def __init__(self, path: Path):
        self.zf = zipfile.ZipFile(path, 'w', zipfile.ZIP_STORED, allowZip64=True)

    def add(self, name: str, value) -> None:
        with self.zf.open(name + '.npy', 'w', force_zip64=True) as f:
            np.lib.format.write_array(f, np.asanyarray(value), allow_pickle=False)

    def stream(self, name: str, shape: tuple, dtype, chunks) -> None:
        """``chunks``: arrays of rows in order, of the given dtype and row shape, ``shape[0]`` rows in all."""
        dtype = np.dtype(dtype)
        n = 0
        with self.zf.open(name + '.npy', 'w', force_zip64=True) as f:
            np.lib.format.write_array_header_2_0(f, {'descr': np.lib.format.dtype_to_descr(dtype),
                                                    'fortran_order': False, 'shape': tuple(int(v) for v in shape)})
            for c in chunks:
                c = np.ascontiguousarray(c, dtype)
                assert c.shape[1:] == tuple(shape[1:])
                f.write(c.tobytes())
                n += len(c)
        if n != shape[0]:
            raise ValueError(f'{name}: {n} rows written, {shape[0]} declared')

    def close(self) -> None:
        self.zf.close()


def gather_rows(tuples: np.ndarray, layout, device='cuda', chunk: int = CHUNK):
    """``torch.as_tensor(tuples[layout].astype(np.int32))`` on the GPU: the tuples uploaded ``chunk`` rows at a time
    (int32), then gathered on the GPU by ``layout`` (a GPU tensor or an array)."""
    import torch
    M, w = len(tuples), tuples.shape[1]
    full = torch.empty((M, w), dtype=torch.int32, device=device)
    for a in range(0, M, chunk):
        part = read_rows(tuples, a, a + chunk).astype(np.int32)
        full[a:a + len(part)] = torch.as_tensor(part, device=device)
    idx = layout if isinstance(layout, torch.Tensor) else torch.as_tensor(np.asarray(layout), device=device)
    out = full[idx.to(full.device).long()]
    del full
    return out.contiguous()
