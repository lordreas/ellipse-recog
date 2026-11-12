"""Download EuRoC MAV sequences (ASL format) from the ETH Research Collection, one sequence at a time.

Source: https://www.research-collection.ethz.ch/handle/20.500.11850/690084 (record of the EuRoC MAV
dataset, licence CC BY 4.0 per the record). The record holds one zip per room; each room zip holds a .bag and
an ASL .zip per sequence. Only the ASL .zip entries are fetched, by HTTP range requests on the room zip, and
extracted to ``data/datasets/euroc/<SEQUENCE>/mav0/...``.

Usage: env -u PYTHONPATH uv run python -I scripts/vio/fetch_euroc.py V1_01_easy V1_02_medium ...
       (no argument: all eleven sequences)
"""
from __future__ import annotations

import os
import struct
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path

API = 'https://www.research-collection.ethz.ch/server/api/core/bitstreams/{}/content'
ROOMS = {
    'machine_hall': ('7b2419c1-62b5-4714-b7f8-485e5fe3e5fe', 12683729426),
    'vicon_room1': ('02ecda9a-298f-498b-970c-b7c44334d880', 6042263426),
    'vicon_room2': ('ea12bc01-3677-4b4c-853d-87c7870b8c44', 6013384949),
}
SEQS = ['MH_01_easy', 'MH_02_easy', 'MH_03_medium', 'MH_04_difficult', 'MH_05_difficult',
        'V1_01_easy', 'V1_02_medium', 'V1_03_difficult', 'V2_01_easy', 'V2_02_medium', 'V2_03_difficult']
ROOT = Path(__file__).resolve().parents[2] / 'data' / 'datasets' / 'euroc'
DL = ROOT / '_download'


def room_of(seq: str) -> str:
    return {'MH': 'machine_hall', 'V1': 'vicon_room1', 'V2': 'vicon_room2'}[seq[:2]]


def fetch(url: str, start: int, end: int, out: Path) -> None:
    """Bytes [start, end] inclusive into ``out`` (resumes a partial file)."""
    have = out.stat().st_size if out.exists() else 0
    need = end - start + 1
    while have < need:
        subprocess.run(['curl', '-s', '--fail', '--retry', '10', '--retry-delay', '5', '-A', 'Mozilla/5.0',
                        '-r', f'{start + have}-{end}', url], stdout=open(out, 'ab'), check=False)
        new = out.stat().st_size
        if new == have:
            raise RuntimeError(f'no progress on {url} at {start + have}')
        have = new
    if have != need:
        raise RuntimeError(f'size {have} != {need} for {out}')


def central_directory(room: str) -> dict[str, tuple[int, int, int]]:
    """name -> (local header offset, compressed size, method) of the room zip."""
    uuid, size = ROOMS[room]
    url = API.format(uuid)
    tail = DL / f'{room}.tail'
    if not tail.exists():
        fetch(url, size - 65536, size - 1, tail)
    b = tail.read_bytes()
    base = size - len(b)
    i = b.rfind(b'PK\x05\x06')
    cd_size, cd_off = struct.unpack('<II', b[i + 12:i + 20])
    j = b.rfind(b'PK\x06\x06')     # zip64 end of central directory
    if j >= 0:
        cd_size, cd_off = struct.unpack('<QQ', b[j + 40:j + 56])
    if cd_off < base:
        cd = DL / f'{room}.cd'
        if not cd.exists():
            fetch(url, cd_off, cd_off + cd_size - 1, cd)
        c = cd.read_bytes()
    else:
        c = b[cd_off - base:cd_off - base + cd_size]
    out, p = {}, 0
    while p + 46 <= len(c) and c[p:p + 4] == b'PK\x01\x02':
        method, = struct.unpack('<H', c[p + 10:p + 12])
        csize, usize = struct.unpack('<II', c[p + 20:p + 28])
        nlen, elen, klen = struct.unpack('<HHH', c[p + 28:p + 34])
        off, = struct.unpack('<I', c[p + 42:p + 46])
        name = c[p + 46:p + 46 + nlen].decode('utf-8', 'replace')
        extra = c[p + 46 + nlen:p + 46 + nlen + elen]
        q = 0
        while q + 4 <= len(extra):
            hid, hlen = struct.unpack('<HH', extra[q:q + 4])
            if hid == 1:
                vals = extra[q + 4:q + 4 + hlen]
                k = 0
                if usize == 0xFFFFFFFF:
                    usize, = struct.unpack('<Q', vals[k:k + 8]); k += 8
                if csize == 0xFFFFFFFF:
                    csize, = struct.unpack('<Q', vals[k:k + 8]); k += 8
                if off == 0xFFFFFFFF:
                    off, = struct.unpack('<Q', vals[k:k + 8]); k += 8
            q += 4 + hlen
        out[name] = (off, csize, method)
        p += 46 + nlen + elen + klen
    return out


def get(seq: str) -> None:
    dest = ROOT / seq
    if (dest / 'mav0' / 'state_groundtruth_estimate0' / 'data.csv').exists():
        print(seq, 'present')
        return
    room = room_of(seq)
    uuid, _ = ROOMS[room]
    url = API.format(uuid)
    cd = central_directory(room)
    name = f'{room}/{seq}/{seq}.zip'
    off, csize, method = cd[name]
    head = DL / f'{seq}.head'
    fetch(url, off, off + 29, head)
    h = head.read_bytes()
    assert h[:4] == b'PK\x03\x04', 'bad local header'
    nlen, elen = struct.unpack('<HH', h[26:30])
    start = off + 30 + nlen + elen
    raw = DL / f'{seq}.zip.part'
    print(seq, f'{csize / 1e9:.2f} GB, method {method}', flush=True)
    fetch(url, start, start + csize - 1, raw)
    inner = DL / f'{seq}.zip'
    if method == 0:
        raw.rename(inner)
    elif method == 8:
        d = zlib.decompressobj(-15)
        with open(raw, 'rb') as f, open(inner, 'wb') as g:
            while chunk := f.read(1 << 24):
                g.write(d.decompress(chunk))
            g.write(d.flush())
        raw.unlink()
    else:
        raise RuntimeError(f'method {method}')
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(inner) as z:
        for m in z.infolist():
            if m.filename.startswith('/') or '..' in Path(m.filename).parts:
                raise RuntimeError(f'unsafe path {m.filename}')
        z.extractall(dest)
    inner.unlink()
    head.unlink()
    print(seq, 'done', flush=True)


if __name__ == '__main__':
    DL.mkdir(parents=True, exist_ok=True)
    for s in sys.argv[1:] or SEQS:
        get(s)
