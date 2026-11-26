"""Download the satellite tiles of a latitude / longitude box (user decision of 2026-11-26: maps for the new flight
areas, private use; only the lead runs this).

Same source, tile layout and rules as fetch_tiles.py: standard XYZ Web-Mercator tiles, 256 x 256 JPEG, written as
<root>/<zoom>/<x>/<y>.jpg. Polite by construction: a global rate limit, a generic client name, no retries against a
refusal. The script stops (exit code 2) after `--max-refused` refusals in a row (HTTP 403 / 429) and never works
around a block. A run can be started again: tiles on disk are skipped.

Order: by the distance to the nearest of the given centres (the flight areas), so that the map grows outwards around
every flight area and a smaller map around each is complete early.

    env -u PYTHONPATH uv run python scripts/aerial/fetch_tiles_box.py \
        --box 22.09039 113.91845 22.53066 114.38377 \
        --centres 22.41590,114.04301 22.20596,114.25960 \
        --root data/datasets/mars_lvig/HK/maps/google_sat --zoom 19 --rate 6
"""
from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
import requests

from fetch_tiles import URL, Limiter, tile_of

REPO = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--box', type=float, nargs=4, required=True, metavar=('LAT0', 'LON0', 'LAT1', 'LON1'))
    ap.add_argument('--centres', nargs='+', required=True, help='lat,lon of each flight area')
    ap.add_argument('--root', required=True, help='tile root (relative to the repository), without the zoom level')
    ap.add_argument('--zoom', type=int, default=19)
    ap.add_argument('--rate', type=float, default=6.0, help='requests per second, all threads together')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--max-refused', type=int, default=20)
    ap.add_argument('--max-tiles', type=int, default=0, help='stop after this many downloads (0 = no limit)')
    ap.add_argument('--count-only', action='store_true')
    a = ap.parse_args()

    z = a.zoom
    root = (REPO / a.root).resolve() / str(z)
    lat0, lon0, lat1, lon1 = a.box
    fx0, fy1 = tile_of(lat0, lon0, z)                              # south-west corner: smallest x, largest y
    fx1, fy0 = tile_of(lat1, lon1, z)
    xs = np.arange(int(fx0), int(fx1) + 1)
    ys = np.arange(int(fy0), int(fy1) + 1)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    cen = np.array([tile_of(*map(float, c.split(',')), z) for c in a.centres])
    d = np.min(np.hypot(X[..., None] + 0.5 - cen[:, 0], Y[..., None] + 0.5 - cen[:, 1]), axis=-1)
    order = np.argsort(d.ravel(), kind='stable')
    tx, ty, td = X.ravel()[order], Y.ravel()[order], d.ravel()[order]
    total = len(tx)
    m_per_tile = 40075016.686 / 2 ** z * math.cos(math.radians(0.5 * (lat0 + lat1)))
    print(f'box {xs[0]}..{xs[-1]} x {ys[0]}..{ys[-1]} at zoom {z}: {total} tiles, {m_per_tile:.1f} m per tile, '
          f'{total * m_per_tile ** 2 / 1e6:.0f} km2, root {root}', flush=True)
    if a.count_only:
        return 0

    limiter, lock = Limiter(a.rate), threading.Lock()
    state = {'next': 0, 'done': 0, 'new': 0, 'missing': 0, 'refused_row': 0, 'stop': False, 'bytes': 0}
    miss_log = root.parent / f'missing_{z}.txt'
    miss_log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    def work():
        s = requests.Session()
        s.headers['User-Agent'] = 'research-client/0.1'
        while True:
            with lock:
                if state['stop'] or (a.max_tiles and state['new'] >= a.max_tiles) or state['next'] >= total:
                    return
                k = state['next']
                state['next'] += 1
            x, y = int(tx[k]), int(ty[k])
            p = root / str(x) / f'{y}.jpg'
            if not p.exists():
                ok = False
                for attempt in range(3):
                    limiter.wait()
                    try:
                        r = s.get(URL.format(x=x, y=y, z=z), timeout=20)
                    except requests.RequestException as e:          # network hiccup: retry
                        print(f'tile {z}/{x}/{y}: {type(e).__name__}', flush=True)
                        time.sleep(2.0 + 3 * attempt)
                        continue
                    if (r.status_code == 200 and r.headers.get('content-type', '').startswith('image')
                            and len(r.content) > 100):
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
                    if r.status_code in (403, 429):                # a refusal: count it, never work around it
                        with lock:
                            state['refused_row'] += 1
                            if state['refused_row'] >= a.max_refused:
                                state['stop'] = True
                                print(f'STOP: {state["refused_row"]} refusals in a row (HTTP {r.status_code})',
                                      flush=True)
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
                dn = state['done']
                if dn % 5000 == 0:
                    el = time.monotonic() - t0
                    print(f'{dn} of {total} tiles checked, {state["new"]} new ({state["bytes"] / 1e6:.0f} MB), '
                          f'{state["missing"]} missing, radius about {td[min(k, total - 1)] * m_per_tile / 1000.0:.1f} km '
                          f'around each centre, {el / 3600:.2f} h', flush=True)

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
