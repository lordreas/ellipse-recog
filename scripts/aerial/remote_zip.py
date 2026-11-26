"""Read single members of a remote zip archive with HTTP range requests (no full download).

Used for the dataset survey (docs/aerial_datasets.md): the metadata tables of large archives on hosts that offer
range requests (Zenodo). Nothing is executed from the archive; members are returned as bytes.

    env -u PYTHONPATH uv run python scripts/aerial/remote_zip.py URL [--list] [--get NAME --out PATH]
"""
from __future__ import annotations

import argparse
import io
import urllib.request
import zipfile

UA = {'User-Agent': 'dataset-survey/0.1'}


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests, with a small block cache."""

    def __init__(self, url: str, block: int = 1 << 20):
        self.url, self.pos, self.block, self.cache = url, 0, block, {}
        req = urllib.request.Request(url, headers={**UA, 'Range': 'bytes=0-0'})
        with urllib.request.urlopen(req, timeout=60) as r:
            cr = r.headers.get('Content-Range')
            if not cr:
                raise OSError('host does not offer range requests')
            self.size = int(cr.split('/')[-1])
            self.url = r.geturl()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _blk(self, k):
        if k not in self.cache:
            a, b = k * self.block, min(self.size, (k + 1) * self.block) - 1
            req = urllib.request.Request(self.url, headers={**UA, 'Range': f'bytes={a}-{b}'})
            with urllib.request.urlopen(req, timeout=120) as r:
                self.cache[k] = r.read()
        return self.cache[k]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while n > 0:
            k, o = divmod(self.pos, self.block)
            b = self._blk(k)[o:o + n]
            out += b
            self.pos += len(b)
            n -= len(b)
        return bytes(out)

    def readinto(self, buf):
        b = self.read(len(buf))
        buf[:len(b)] = b
        return len(b)


def open_zip(url: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url), buffer_size=1 << 20))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('url')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--get', nargs='*', default=[])
    ap.add_argument('--get-list', default=None, help='text file with one member name per line')
    ap.add_argument('--out', default='.')
    a = ap.parse_args()
    z = open_zip(a.url)
    if a.list:
        for i in z.infolist():
            print(i.file_size, i.filename)
    import os
    names = list(a.get)
    if a.get_list:
        names += [s.strip() for s in open(a.get_list) if s.strip()]
    for name in names:
        dst = os.path.join(a.out, name.replace('/', '__'))
        with open(dst, 'wb') as f:
            f.write(z.read(name))
        print('wrote', dst)


if __name__ == '__main__':
    main()
