"""Minimal PCD reader (ascii, binary, binary_compressed with LZF) for the DigiForests ground scans."""
from __future__ import annotations

from pathlib import Path

import numpy as np

_NP = {('F', 4): np.float32, ('F', 8): np.float64, ('U', 1): np.uint8, ('U', 2): np.uint16, ('U', 4): np.uint32,
       ('I', 1): np.int8, ('I', 2): np.int16, ('I', 4): np.int32, ('U', 8): np.uint64, ('I', 8): np.int64}


def _lzf_decompress(src: bytes, out_len: int) -> bytes:
    out = bytearray(out_len)
    i = o = 0
    n = len(src)
    while i < n:
        ctrl = src[i]
        i += 1
        if ctrl < 32:                         # literal run
            ln = ctrl + 1
            out[o:o + ln] = src[i:i + ln]
            i += ln
            o += ln
        else:                                 # back reference
            ln = ctrl >> 5
            ref = o - ((ctrl & 0x1f) << 8) - 1
            if ln == 7:
                ln += src[i]
                i += 1
            ref -= src[i]
            i += 1
            ln += 2
            for k in range(ln):               # may overlap
                out[o + k] = out[ref + k]
            o += ln
    return bytes(out)


def read_pcd(path: str | Path) -> dict[str, np.ndarray]:
    raw = Path(path).read_bytes()
    header, pos = {}, 0
    while True:
        end = raw.index(b'\n', pos)
        line = raw[pos:end].decode('ascii', 'replace').strip()
        pos = end + 1
        if not line or line.startswith('#'):
            continue
        key, *vals = line.split()
        header[key.upper()] = vals
        if key.upper() == 'DATA':
            break
    fields = header['FIELDS']
    size = [int(v) for v in header['SIZE']]
    typ = header['TYPE']
    count = [int(v) for v in header.get('COUNT', ['1'] * len(fields))]
    n = int(header['POINTS'][0])
    dtypes = [_NP[(t, s)] for t, s in zip(typ, size)]
    mode = header['DATA'][0]
    out = {}
    if mode == 'ascii':
        a = np.loadtxt(raw[pos:].decode().splitlines(), ndmin=2)
        c = 0
        for f, k, dt in zip(fields, count, dtypes):
            out[f] = a[:, c:c + k].astype(dt).squeeze()
            c += k
    elif mode == 'binary':
        dt = np.dtype([(f if f != '_' else f'_{i}', d, (k,) if k > 1 else ()) for i, (f, d, k) in
                       enumerate(zip(fields, dtypes, count))])
        a = np.frombuffer(raw, dt, count=n, offset=pos)
        out = {f: np.asarray(a[f]) for f in a.dtype.names}
    elif mode == 'binary_compressed':
        comp, unc = np.frombuffer(raw, np.uint32, count=2, offset=pos)
        buf = _lzf_decompress(raw[pos + 8:pos + 8 + int(comp)], int(unc))
        off = 0
        for f, d, k in zip(fields, dtypes, count):     # column-major layout
            nb = n * k * np.dtype(d).itemsize
            out[f] = np.frombuffer(buf, d, count=n * k, offset=off).reshape(n, k).squeeze()
            off += nb
    else:
        raise ValueError(f'unknown PCD data mode {mode}')
    return out
