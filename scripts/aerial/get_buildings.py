"""Download the Microsoft Global ML Building Footprints (ODbL) within ``--radius-km`` of the AMtown site.

Files: data/datasets/mars_lvig/buildings_ms/<Location>_<quadkey>.csv.gz (GeoJSON lines with height, confidence).
    env -u PYTHONPATH uv run python scripts/aerial/get_buildings.py
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import os

import requests

LINKS = 'https://minedbuildings.z5.web.core.windows.net/global-buildings/dataset-links.csv'
OUT = '/home/leonard/git/ellipse-recog/data/datasets/mars_lvig/buildings_ms'


def tile(lat, lon, z):
    n = 2 ** z
    x = int((lon + 180) / 360 * n)
    la = math.radians(lat)
    y = int((1 - math.log(math.tan(la) + 1 / math.cos(la)) / math.pi) / 2 * n)
    return x, y


def quadkey(x, y, z):
    s = ''
    for i in range(z, 0, -1):
        m = 1 << (i - 1)
        s += str((1 if x & m else 0) + (2 if y & m else 0))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lat', type=float, default=39.92)
    ap.add_argument('--lon', type=float, default=44.825)
    ap.add_argument('--radius-km', type=float, default=50.0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    s = requests.Session()
    s.headers['User-Agent'] = 'research-client/0.1'
    txt = s.get(LINKS, timeout=60).text
    open(f'{OUT}/dataset-links.csv', 'w').write(txt)
    dlat = a.radius_km / 111.0
    dlon = a.radius_km / (111.0 * math.cos(math.radians(a.lat)))
    x0, y1 = tile(a.lat - dlat, a.lon - dlon, 9)
    x1, y0 = tile(a.lat + dlat, a.lon + dlon, 9)
    keys = {quadkey(x, y, 9) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)}
    for r in csv.DictReader(io.StringIO(txt)):
        if r['QuadKey'] not in keys:
            continue
        dst = f"{OUT}/{r['Location']}_{r['QuadKey']}.csv.gz"
        if os.path.exists(dst):
            continue
        b = s.get(r['Url'], timeout=300).content
        open(dst + '.part', 'wb').write(b)
        os.replace(dst + '.part', dst)
        print(r['Location'], r['QuadKey'], len(b))


if __name__ == '__main__':
    main()
