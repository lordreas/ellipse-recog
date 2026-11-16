"""Resumable parallel download of Boreas sequences from the public bucket.

Files are fetched in priority order so that a usable sparse subset of every
sequence is on disk early: pose and calibration files first, then every 10th
LiDAR scan with its paired image, then every 2nd scan, then the rest, then
radar and videos. Every file is checked against the size in the bucket listing.
When all files of a sequence are present, ``<seq>/.complete`` is written; the
data layer refuses sequences without it unless ``BOREAS_ALLOW_INCOMPLETE=1``.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import shutil
import sys
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .paths import boreas_root

BUCKET = 'https://boreas.s3.amazonaws.com/'
MARGIN = 20 * 10**9


@dataclass(frozen=True)
class Item:
    key: str
    size: int
    priority: float


def list_bucket(prefix: str) -> list[tuple[str, int]]:
    out, token = [], None
    while True:
        url = f'{BUCKET}?list-type=2&prefix={urllib.parse.quote(prefix)}'
        if token:
            url += '&continuation-token=' + urllib.parse.quote(token)
        for attempt in range(6):
            try:
                text = urllib.request.urlopen(url, timeout=60).read().decode()
                break
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(2 ** attempt)
        out += [(k, int(z)) for k, z in re.findall(r'<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>', text, flags=re.S)]
        m = re.search(r'<NextContinuationToken>([^<]+)</NextContinuationToken>', text)
        if not m:
            return out
        token = m.group(1)


def _stamp(key: str) -> int | None:
    m = re.search(r'/(\d{13,})\.\w+$', key)
    return int(m.group(1)) if m else None


def prioritise(listing: list[tuple[str, int]], first: set[str] = frozenset()) -> list[Item]:
    """Assign download priorities (lower first); keys in ``first`` come right after metadata."""
    lidar = sorted((s, k) for k, _ in listing if '/lidar/' in k and (s := _stamp(k)) is not None)
    level = {}
    for i, (_, k) in enumerate(lidar):
        level[k] = 1 if i % 10 == 0 else (3 if i % 2 == 0 else 5)
    cam = sorted((s, k) for k, _ in listing if '/camera/' in k and (s := _stamp(k)) is not None)
    cam_level = {}
    if cam and lidar:
        cs = np.array([s for s, _ in cam])
        for s, k in lidar:
            j = int(np.clip(np.searchsorted(cs, s), 1, len(cs) - 1))
            j = j - 1 if abs(cs[j - 1] - s) <= abs(cs[j] - s) else j
            key = cam[j][1]
            cam_level[key] = min(cam_level.get(key, 99), level[k] + 1)
    items = []
    for k, z in listing:
        if k.endswith('/'):
            continue
        part = k.split('/')[1] if k.count('/') >= 2 else ''
        if part in ('applanix', 'calib') or k.endswith('route.html'):
            p = 0
        elif part == 'lidar':
            p = level.get(k, 5)
        elif part == 'camera':
            p = cam_level.get(k, 6)
        else:
            p = 7
        if k in first and p > 0:
            p = 0.5
        items.append(Item(k, z, p))
    return items


class Progress:
    def __init__(self, total: int, log):
        self.total, self.done, self.files, self.start = total, 0, 0, time.time()
        self.lock, self.log, self.last = threading.Lock(), log, 0.0

    def add(self, n: int):
        with self.lock:
            self.done += n
            self.files += 1
            now = time.time()
            if now - self.last > 30:
                self.last = now
                rate = self.done / max(now - self.start, 1e-9)
                eta = (self.total - self.done) / max(rate, 1)
                self.log(f'{self.done/1e9:.1f}/{self.total/1e9:.1f} GB, {self.files} files, '
                         f'{rate/1e6:.1f} MB/s, eta {eta/3600:.1f} h')


def fetch(item: Item, root: Path, progress: Progress) -> None:
    target = root / item.key
    if target.exists() and target.stat().st_size == item.size:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + '.part')
    url = BUCKET + urllib.parse.quote(item.key)
    for attempt in range(8):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, 'wb') as f:
                shutil.copyfileobj(r, f, 1 << 20)
            if tmp.stat().st_size != item.size:
                raise OSError(f'size mismatch {tmp.stat().st_size} != {item.size}')
            os.replace(tmp, target)
            progress.add(item.size)
            return
        except OSError:
            if attempt == 7:
                raise
            time.sleep(min(2 ** attempt, 60))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sequences', nargs='+', required=True)
    ap.add_argument('--root', type=Path, default=None)
    ap.add_argument('--folders', nargs='*', default=None,
                    help='restrict to these top-level folders (e.g. applanix calib); default all')
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--log', type=Path, default=None)
    ap.add_argument('--first', type=Path, nargs='*', default=[],
                    help='CSV files with sequence, lidar_stamp, camera_stamp columns (e.g. configs/splits/*/map.csv): '
                         'these scans and images are fetched first')
    ap.add_argument('--only', action='store_true',
                    help='fetch only the frames of the --first files (plus applanix and calib), not whole sequences')
    ap.add_argument('--no-images', action='store_true', help='with --first: do not fetch the paired images')
    args = ap.parse_args(argv)
    root = args.root or boreas_root()
    root.mkdir(parents=True, exist_ok=True)
    logf = open(args.log, 'a') if args.log else None

    def log(msg):
        line = time.strftime('%Y-%m-%d %H:%M:%S ') + msg
        print(line, flush=True)
        if logf:
            logf.write(line + '\n')
            logf.flush()

    first = set()
    for f in args.first:
        import csv
        with open(f) as fh:
            for row in csv.DictReader(fh):
                first.add(f"{row['sequence']}/lidar/{int(float(row['lidar_stamp']))}.bin")
                if not args.no_images:
                    first.add(f"{row['sequence']}/camera/{int(float(row['camera_stamp']))}.png")
    items, full = [], {}
    for seq in args.sequences:
        listing = list_bucket(seq + '/')
        if not listing:
            log(f'{seq}: not found in bucket')
            return 1
        full[seq] = listing
        (root / seq).mkdir(parents=True, exist_ok=True)
        (root / seq / '.listing.json').write_text(json.dumps(listing))
        its = prioritise(listing, first)
        if args.folders is not None:
            its = [i for i in its if i.key.split('/')[1] in args.folders]
        if args.only:
            its = [i for i in its if i.key in first or i.key.split('/')[1] in ('applanix', 'calib')]
        items += its
        log(f'{seq}: {len(listing)} files, {sum(z for _, z in listing)/1e9:.1f} GB in bucket; '
            f'selected {len(its)} files, {sum(i.size for i in its)/1e9:.1f} GB')
    todo = [i for i in items if not ((root / i.key).exists() and (root / i.key).stat().st_size == i.size)]
    remaining = sum(i.size for i in todo)
    free = shutil.disk_usage(root).free
    log(f'to download: {len(todo)} files, {remaining/1e9:.1f} GB; free {free/1e9:.1f} GB')
    if free < remaining + MARGIN:
        log(f'refusing: need {(remaining + MARGIN)/1e9:.1f} GB free (remaining + 20 GB margin)')
        return 2
    todo.sort(key=lambda i: (i.priority, _stamp(i.key) or 0, i.key))
    progress = Progress(remaining, log)
    failed = []
    with cf.ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fetch, i, root, progress): i for i in todo}
        for fut in cf.as_completed(futures):
            if fut.exception() is not None:
                failed.append(futures[fut].key)
                log(f'FAILED {futures[fut].key}: {fut.exception()}')
    for seq, listing in full.items():
        missing = [k for k, z in listing
                   if not k.endswith('/') and not ((root / k).exists() and (root / k).stat().st_size == z)]
        if not missing:
            (root / seq / '.complete').write_text(json.dumps(
                {'files': len(listing), 'bytes': sum(z for _, z in listing),
                 'finished': time.strftime('%Y-%m-%d %H:%M:%S')}))
            log(f'{seq}: complete')
        else:
            log(f'{seq}: {len(missing)} files missing')
    if logf:
        logf.close()
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
