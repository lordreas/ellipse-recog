"""Download satellite tiles around the AMtown flight for the larger map (user decision of 2026-11-21: private use).

Standard XYZ Web-Mercator tiles, 256 x 256 JPEG, written as <root>/<zoom>/<x>/<y>.jpg (the layout of the student's
cache). The source is the one of the student's tiles (the first tile was compared byte for byte). Order: rings
around the centre of the student's box, so the map grows outwards and a smaller box is complete early.

Polite by construction: a global rate limit, a generic client name, no retries against a refusal. The script stops
(exit code 2) after `--max-refused` refusals in a row (HTTP 403 / 429) and never works around a block.

    env -u PYTHONPATH uv run python scripts/aerial/fetch_tiles.py --half-km 25 --zoom 19 --rate 6
"""
from __future__ import annotations

import argparse
import math
import shutil
import sys
import threading
import time
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parents[2]
MAPS = REPO / 'data/datasets/mars_lvig/AMtown01/maps'
URL = 'https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}'
CENTRE = (39.922115, 44.828340)          # centre of the student's tile box (latitude, longitude)


def tile_of(lat: float, lon: float, z: int) -> tuple[float, float]:
    n = 2 ** z
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return x, y


def ring_order(cx: int, cy: int, half: int):
    """Tiles of the square of half-width `half` tiles, ring by ring from the centre."""
    yield cx, cy
    for r in range(1, half + 1):
        for x in range(cx - r, cx + r + 1):
            yield x, cy - r
            yield x, cy + r
        for y in range(cy - r + 1, cy + r):
            yield cx - r, y
            yield cx + r, y


class Limiter:
    def __init__(self, rate: float):
        self.dt, self.t, self.lock = 1.0 / rate, time.monotonic(), threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            self.t = max(self.t + self.dt, now)
            delay = self.t - now
        if delay > 0:
            time.sleep(delay)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--half-km', type=float, default=25.0)
    ap.add_argument('--zoom', type=int, default=19)
    ap.add_argument('--rate', type=float, default=6.0, help='requests per second, all threads together')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--source', default='google_sat')
    ap.add_argument('--max-refused', type=int, default=20)
    ap.add_argument('--max-tiles', type=int, default=0, help='stop after this many downloads (0 = no limit)')
    a = ap.parse_args()

    z = a.zoom
    root = MAPS / a.source / str(z)
    student = MAPS / 'student_tiles' / str(z)
    fx, fy = tile_of(*CENTRE, z)
    cx, cy = int(fx), int(fy)
    m_per_tile = 40075016.686 / 2 ** z * math.cos(math.radians(CENTRE[0]))
    half = int(math.ceil(a.half_km * 1000.0 / m_per_tile))
    total = (2 * half + 1) ** 2
    print(f'centre tile {z}/{cx}/{cy}, {m_per_tile:.1f} m per tile, half-width {half} tiles, {total} tiles', flush=True)

    limiter, lock = Limiter(a.rate), threading.Lock()
    state = {'done': 0, 'new': 0, 'missing': 0, 'refused_row': 0, 'stop': False, 'bytes': 0}
    tiles = ring_order(cx, cy, half)
    miss_log = (MAPS / a.source / f'missing_{z}.txt')
    miss_log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    def work():
        s = requests.Session()
        s.headers['User-Agent'] = 'research-client/0.1'
        while True:
            with lock:
                if state['stop'] or (a.max_tiles and state['new'] >= a.max_tiles):
                    return
                try:
                    x, y = next(tiles)
                except StopIteration:
                    return
            p = root / str(x) / f'{y}.jpg'
            if not p.exists():
                src = student / str(x) / f'{y}.jpg'
                if src.exists():                       # already on disk from the student: copy, no request
                    p.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, p)
                else:
                    ok = False
                    for attempt in range(3):
                        limiter.wait()
                        try:
                            r = s.get(URL.format(x=x, y=y, z=z), timeout=20)
                        except requests.RequestException as e:      # network hiccup: retry
                            print(f'tile {z}/{x}/{y}: {type(e).__name__}', flush=True)
                            time.sleep(2.0 + 3 * attempt)
                            continue
                        if r.status_code == 200 and r.headers.get('content-type', '').startswith('image') and len(r.content) > 100:
                            p.parent.mkdir(parents=True, exist_ok=True)
                            tmp = p.with_suffix('.part')
                            tmp.write_bytes(r.content)
                            tmp.replace(p)
                            with lock:
                                state['new'] += 1
                                state['bytes'] += len(r.content)
                                state['refused_row'] = 0
                            ok = True
                            break
                        if r.status_code in (403, 429):            # a refusal: count it, never work around it
                            with lock:
                                state['refused_row'] += 1
                                if state['refused_row'] >= a.max_refused:
                                    state['stop'] = True
                                    print(f'STOP: {state["refused_row"]} refusals in a row (HTTP {r.status_code})', flush=True)
                            time.sleep(30.0)
                            break
                        if r.status_code == 404:
                            break
                        time.sleep(2.0 + 3 * attempt)
                    if not ok:
                        with lock:
                            state['missing'] += 1
                            with miss_log.open('a') as f:
                                f.write(f'{x} {y}\n')
            with lock:
                state['done'] += 1
                d = state['done']
                if d % 5000 == 0:
                    el = time.monotonic() - t0
                    ring_km = (math.sqrt(d) / 2) * m_per_tile / 1000.0
                    print(f'{d} of {total} tiles checked, {state["new"]} new ({state["bytes"] / 1e6:.0f} MB), '
                          f'{state["missing"]} missing, box about +-{ring_km:.1f} km, {el / 3600:.2f} h', flush=True)

    threads = [threading.Thread(target=work, daemon=True) for _ in range(a.threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f'END: {state["done"]} of {total} checked, {state["new"]} new, {state["missing"]} missing, '
          f'{(time.monotonic() - t0) / 3600:.2f} h, stopped by refusals: {state["stop"]}', flush=True)
    return 2 if state['stop'] else 0


if __name__ == '__main__':
    sys.exit(main())
