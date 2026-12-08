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


# ---- sub-cell layout with a fixed quota per sub-cell, built in chunks (docs/scale_lookup.md section 12) ----------------
QMODES = ('even', 'first')


def quota_keep(pos: np.ndarray, n0: np.ndarray, quota: int, mode: str) -> np.ndarray:
    """Which entries of a sub-cell are kept: ``pos`` = place of the entry in the sub-cell's order (map row order, or a
    stored order), ``n0`` = entries of the sub-cell. 'even': the entries floor(i n0 / quota), i < quota (the entries the
    kernel reads with ``ccap = quota``); 'first': the first ``quota`` entries. Sub-cells with n0 <= quota keep all."""
    if mode == 'first':
        return (n0 <= quota) | (pos < quota)
    i = (pos * quota + n0 - 1) // n0                  # the smallest i with floor(i n0 / quota) >= pos
    return (n0 <= quota) | ((i < quota) & ((i * n0) // quota == pos))


def _sub_comb(h, lo, lo64, bits, D, half, c, mask, torch, device):
    """(cell key << D | sub-cell code) of float32 descriptor rows ``h`` (GPU), the operations of grid_keys and
    build_layout_sub."""
    idx = torch.floor((h - lo) / c).long()
    k = torch.zeros(len(h), dtype=torch.long, device=device)
    for d in range(D):
        k = (k << bits) | idx[:, d]
    hd = h.double()
    s = torch.zeros(len(h), dtype=torch.int64, device=device)
    for d in range(D):
        cc = (k >> (bits * (D - 1 - d))) & mask
        s = (s << 1) | (hd[:, d] >= lo64[d] + (2 * cc + 1).double() * half).long()
    return (k << D) | s


def build_layout_quota(blocks, path: Path, radius: float, quota: int, mode: str = 'even', source: str = '',
                       tmpdir: Path | None = None, device='cuda', chunk: int = CHUNK, log=print) -> Path:
    """The layout file of ``build_layout_sub`` with at most ``quota`` entries per sub-cell, built in chunks so that the
    whole table never exists (host memory: one chunk plus the counts of the sub-cells and the kept entries of one bucket).

    ``blocks``: list of (tuples (M, 3), hashes (M, 5) float64 (memory maps), object offset, mirror) in map-row order
    (a union cache is one block; the parts of a joint map are many: object indices shifted, the across-component of the
    descriptor negated for a mirrored part, as ``bench.union2``). Global map rows run over the blocks in order.
    The kept entries are those the kernel reads with ``ccap = quota`` on the full sub-cell layout ('even'), or the first
    ``quota`` of the map-row order ('first'), so the lookup gives the same candidates (with ``ccap = quota`` or none).
    Passes over the blocks: (1) minimum and maximum of the float32 descriptors (grid origin and key width), (2) entries per
    sub-cell, (3) the kept entries of every chunk (place in the sub-cell = entries of earlier chunks + rank in the chunk)
    to a temporary file, (4) the kept entries sorted by (sub-cell, map row) in buckets of sub-cells, written to the
    layout file."""
    import tempfile
    import time
    import torch
    if mode not in QMODES:
        raise ValueError(f'quota mode must be one of {QMODES}')
    t0 = time.perf_counter()
    path = Path(path)
    D = blocks[0][1].shape[1]
    c, half = 2.0 * float(radius), float(radius)

    def chunks():
        base = 0
        for t, h, off, mir in blocks:
            for a in range(0, len(h), chunk):
                hh = torch.as_tensor(read_rows(h, a, a + chunk), dtype=torch.float32, device=device)
                if mir:
                    hh[:, 2] = -hh[:, 2]
                yield base + a, t, a, off, hh
            base += len(h)
    M = int(sum(len(b[1]) for b in blocks))
    assert M < 2 ** 31
    # (1) grid origin and key width (grid_keys: lo = min - c; bits from the largest cell index, monotonic in the value)
    lo = hi = None
    for _, _, _, _, hh in chunks():
        mn, mx = hh.min(0).values, hh.max(0).values
        lo = mn if lo is None else torch.minimum(lo, mn)
        hi = mx if hi is None else torch.maximum(hi, mx)
    lo = lo - c
    imax = int(torch.floor((hi.reshape(1, -1) - lo) / c).long().max().item())
    bits = int(imax + 2).bit_length()
    assert bits * D + D <= 62
    mask = (1 << bits) - 1
    lo64 = lo.double()
    t1 = time.perf_counter()
    # (2) entries per sub-cell
    gk, gn = np.zeros(0, np.int64), np.zeros(0, np.int64)
    for _, _, _, _, hh in chunks():
        u, n = torch.unique(_sub_comb(hh, lo, lo64, bits, D, half, c, mask, torch, device), return_counts=True)
        k2 = np.concatenate([gk, u.cpu().numpy()])
        n2 = np.concatenate([gn, n.cpu().numpy()])
        gk, inv = np.unique(k2, return_inverse=True)
        gn = np.bincount(inv, weights=n2, minlength=len(gk)).astype(np.int64)
    kept_n = np.minimum(gn, quota)
    K = int(kept_n.sum())
    t2 = time.perf_counter()
    # (3) kept entries of every chunk: comb, map row, tuple (object indices shifted) to a temporary file
    tmpdir = Path(tmpdir or path.parent)
    tmp = tempfile.NamedTemporaryFile(dir=tmpdir, prefix='quota_', suffix='.bin', delete=False)
    rec = np.dtype([('comb', '<i8'), ('row', '<i4'), ('tup', '<i4', (3,))])
    seen = np.zeros(len(gk), np.int64)
    written = 0
    try:
        with open(tmp.name, 'wb') as f:
            for row0, t, a, off, hh in chunks():
                comb = _sub_comb(hh, lo, lo64, bits, D, half, c, mask, torch, device).cpu().numpy()
                o = np.argsort(comb, kind='stable')
                sc = comb[o]
                first = np.r_[True, sc[1:] != sc[:-1]]
                gstart = np.flatnonzero(first)
                rank = np.arange(len(sc)) - np.repeat(gstart, np.diff(np.r_[gstart, len(sc)]))
                gi = np.searchsorted(gk, sc)
                pos = seen[gi] + rank
                keep = quota_keep(pos, gn[gi], quota, mode)
                np.add.at(seen, gi[gstart], np.diff(np.r_[gstart, len(sc)]))
                sel = o[keep]
                r = np.empty(len(sel), rec)
                r['comb'] = comb[sel]
                r['row'] = row0 + sel
                r['tup'] = np.asarray(read_rows(t, a, a + chunk))[sel].astype(np.int64) + off
                f.write(r.tobytes())
                written += len(sel)
        assert written == K, (written, K)
        t3 = time.perf_counter()
        # (4) sort in buckets of sub-cells (at most about `chunk` kept entries each) and write
        kept = np.memmap(tmp.name, dtype=rec, mode='r', shape=(K,))
        cum = np.cumsum(kept_n)
        nb = max(1, int(np.ceil(K / (4 * chunk))))       # buckets of about 4 chunks of kept entries
        edges = np.searchsorted(cum, np.linspace(0, K, nb + 1)[1:-1])
        bounds = np.r_[gk[0] - 1 if len(gk) else 0, gk[edges], np.iinfo(np.int64).max]

        def bucket(j, field):
            lo_k, hi_k = bounds[j], bounds[j + 1]
            out = []
            for a in range(0, K, 4 * chunk):
                part = np.asarray(kept[a:a + 4 * chunk])
                m = (part['comb'] > lo_k) & (part['comb'] <= hi_k)
                out.append(part[m])
            b = np.concatenate(out) if out else np.zeros(0, rec)
            b = b[np.lexsort((b['row'], b['comb']))]
            return b[field]
        cells = gk >> D
        first = np.r_[True, cells[1:] != cells[:-1]]
        ukeys = cells[first]
        crank = np.cumsum(first) - 1
        NS = 1 << D
        sub_n = np.zeros(len(ukeys) * NS, np.int64)
        sub_n[crank * NS + (gk & (NS - 1))] = kept_n
        substart = np.zeros(len(sub_n) + 1, np.int64)
        substart[1:] = np.cumsum(sub_n)
        cstart = np.r_[substart[::NS][:len(ukeys)], K].astype(np.int64)
        assert substart[-1] == K
        tmpw = path.with_name(path.stem + f'.tmp{os.getpid()}.npz')
        w = NpzWriter(tmpw)
        try:
            w.add('version', VERSION)
            w.add('source', source)
            w.add('radius', float(radius))
            w.add('form', 'sub')
            w.add('dim', int(D))
            w.add('width', 3)
            w.add('M', int(K))
            w.add('lo', lo.cpu().numpy().astype(np.float32))
            w.add('bits', int(bits))
            w.add('ukeys', ukeys)
            w.add('cstart', cstart.astype(np.int32))
            w.add('substart', substart.astype(np.int32))
            w.add('quota', int(quota))
            w.add('quota_mode', mode)
            w.add('M_full', int(M))
            w.stream('orig', (K,), np.int32, (bucket(j, 'row') for j in range(len(bounds) - 1)))
            w.stream('mtup', (K, 3), np.int32, (bucket(j, 'tup') for j in range(len(bounds) - 1)))
            w.close()
            tmpw.replace(path)
        finally:
            if tmpw.exists():
                tmpw.unlink()
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    t4 = time.perf_counter()
    log(f'layout {path.name}: {M} triples, kept {K} ({100 * K / max(M, 1):.1f}%, quota {quota} {mode}), '
        f'{len(ukeys)} cells; s: grid {t1 - t0:.0f}, counts {t2 - t1:.0f}, select {t3 - t2:.0f}, '
        f'sort and write {t4 - t3:.0f}')
    return path


# ---- map-only order of the entries inside a sub-cell (docs/tuple_selectivity.md section 5.1; off by default) ----------
def read_slots(n0: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Read level of position ``p`` in a sub-cell of ``n0`` entries: the smallest j such that the capped read of
    K = 2^j entries (``lookup_inplace.cu``: positions floor(i n0 / K), i < K) reads ``p``. The position sets are nested
    (K = 2^j reads a subset of K = 2^(j+1)), so placing the best entries at the lowest levels makes every capped read
    with a power of two K take the best K entries of the order, with the present kernel."""
    n0 = np.asarray(n0, np.int64)
    p = np.asarray(p, np.int64)
    lev = np.full(len(p), 62, np.int64)
    for j in range(0, 40):
        K = np.int64(1) << np.int64(j)
        # p is read iff some integer i has i n0 / K in [p, p + 1): ceil(p K / n0) n0 < (p + 1) K
        c = -((-p * K) // n0)
        hit = (c * n0 < (p + 1) * K) & (lev == 62)
        lev[hit] = j
        if (lev < 62).all():
            break
    return lev


def reorder_layout_sub(base: Path, out: Path, score, chunk: int = 1 << 24, log=print) -> Path:
    """A sub-cell layout (form 'sub') whose entries inside each sub-cell are placed by a map-only order: ``score(mtup, sid)``
    -> (n,) float, higher = read first (ties: the old order); ``sid`` = sub-cell of each row (within the chunk). Rank r of a sub-cell goes to the r-th position by read
    level (``read_slots``), so a read capped at K = 2^j takes the K best entries. Cells, sub-cells, ``substart`` and
    the source stay those of ``base``; ``orig`` and ``mtup`` are permuted with the entries."""
    import time
    from .mapload import npz_mmap
    t0 = time.perf_counter()
    z = np.load(base, allow_pickle=False)
    if str(z['form']) != 'sub':
        raise ValueError('reorder: a sub-cell layout without stored descriptors (form sub) is needed')
    ss = np.asarray(z['substart'], np.int64)
    M = int(z['M'])
    mm = npz_mmap(base, ('mtup', 'orig'))
    tmp = out.with_name(out.stem + f'.tmp{os.getpid()}.npz')

    def ranges():                                       # chunks of whole sub-cells
        a = 0
        while a < M:
            b = int(ss[np.searchsorted(ss, min(a + chunk, M), 'right') - 1])
            if b <= a:
                b = int(ss[np.searchsorted(ss, a, 'right')])
            yield a, b
            a = b
    perm_parts = []
    for a, b in ranges():
        t = np.asarray(read_rows(mm['mtup'], a, b))
        i0 = np.searchsorted(ss, a, 'right') - 1
        i1 = np.searchsorted(ss, b, 'left')
        bounds = ss[i0:i1 + 1]
        sid = np.repeat(np.arange(len(bounds) - 1), np.diff(bounds))
        sc = np.asarray(score(t, sid), np.float64)
        n0 = np.diff(bounds)[sid]
        p = np.arange(b - a) - (bounds[:-1] - a)[sid]
        rank_of_entry = np.lexsort((p, -sc, sid))      # entries by (sub-cell, score desc, old position)
        slot_of_pos = np.lexsort((p, read_slots(n0, p), sid))   # positions by (sub-cell, read level, position)
        perm = np.empty(b - a, np.int64)
        perm[slot_of_pos] = rank_of_entry               # the r-th slot of a sub-cell takes its r-th best entry
        perm_parts.append(perm + a)
    perm = np.concatenate(perm_parts)
    w = NpzWriter(tmp)
    try:
        for k in ('version', 'source', 'radius', 'form', 'dim', 'width', 'M', 'lo', 'bits', 'ukeys', 'cstart',
                  'substart'):
            w.add(k, z[k])
        w.stream('orig', (M,), np.int32, (np.asarray(mm['orig'])[perm[a:a + chunk]].astype(np.int32)
                                          for a in range(0, M, chunk)))
        w.stream('mtup', (M, 3), np.int32, (np.asarray(mm['mtup'])[perm[a:a + chunk]].astype(np.int32)
                                            for a in range(0, M, chunk)))
        w.close()
        tmp.replace(out)
    finally:
        if tmp.exists():
            tmp.unlink()
    log(f'ordered layout {out.name}: {M} tuples, {time.perf_counter() - t0:.1f} s')
    return out
