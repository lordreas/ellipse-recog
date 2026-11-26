"""Download the official open orthophotos that cover the VPAIR map box (``aerial/vpair_map.BOX``).

Sources (licences checked on the official pages on 2026-11-26; docs/aerial_datasets.md, section "VPAIR map"):
- North Rhine-Westphalia, Geobasis NRW, DOP10 (0.1 m, RGB + near infrared, JPEG 2000, 1 km tiles, ETRS89 / UTM 32N),
  open data portal https://www.opengeodata.nrw.de/produkte/geobasis/lusat/akt/dop/dop_jp2_f10/ (file list
  ``index.xml``), "Datenlizenz Deutschland - Zero - Version 2.0".
- Rhineland-Palatinate, LVermGeo RP, DOP20 (0.2 m, RGB, JPEG 2000, 2 km tiles, ETRS89 / UTM 32N), file lists per
  district as Metalink (``https://geobasis-rlp.de/data/dop20rgb/current/meta4/dop20rgb_jp2_07<district>.meta4``:
  Ahrweiler 07131, Neuwied 07138; SHA-256 per file), "Datenlizenz Deutschland - Namensnennung - Version 2.0".

Only the 1 km (NRW) and 2 km (RP) tiles that the box plus ``--margin`` m touches. One file at a time, a pause between
requests, a generic client name; no retry against a refusal: HTTP 401 / 403 / 429 or an HTML page instead of a file
stops the script (exit code 2). Resumable (a finished file of the right size is skipped). Log of every request:
``<RAW>/fetch_log.csv``.

    env -u PYTHONPATH uv run python scripts/aerial/vpair_map_fetch.py --index      # the file lists (3 requests)
    env -u PYTHONPATH uv run python scripts/aerial/vpair_map_fetch.py --plan       # what is needed, no download
    env -u PYTHONPATH uv run python scripts/aerial/vpair_map_fetch.py [--only NAME ...] [--max-files N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import requests

from ellipse_recog.aerial import geo, utm
from ellipse_recog.aerial import vpair_map as VM

UA = 'research-client/0.1'
NRW_URL = 'https://www.opengeodata.nrw.de/produkte/geobasis/lusat/akt/dop/dop_jp2_f10/'
RLP_META = 'https://geobasis-rlp.de/data/dop20rgb/current/meta4/dop20rgb_jp2_{}.meta4'
RLP_DISTRICTS = {'07131': 'Ahrweiler', '07138': 'Neuwied'}
REFUSE = {401, 403, 429}


def utm_cells(margin: float, size_km: int) -> set[tuple[int, int]]:
    """Lower-left corners (km) of the UTM 32 tiles of ``size_km`` that the output tiles (``vpair_map.tile_range``)
    touch, widened by ``margin`` m."""
    x0, y0, x1, y1 = VM.tile_range()
    X, Y = np.meshgrid(np.arange(x0 * 256, (x1 + 1) * 256 + 1, 128.0), np.arange(y0 * 256, (y1 + 1) * 256 + 1, 128.0))
    lat, lon = geo.pixel_to_latlon(X.ravel(), Y.ravel(), VM.Z)
    ue, un = utm.latlon_to_utm(lat, lon)
    ue = np.r_[ue, ue - margin, ue + margin, ue, ue]
    un = np.r_[un, un, un, un - margin, un + margin]
    k = 1000 * size_km
    return set(zip((ue // k * size_km).astype(int).tolist(), (un // k * size_km).astype(int).tolist()))


def read_index(raw: Path):
    """{name: (url, size, sha256 or None, state, year, (E km, N km), tile km)} of every needed file."""
    out = {}
    txt = (raw / 'index' / 'nrw_dop_jp2_f10_index.xml').read_text()
    nrw = {}
    for m in re.finditer(r'name="(dop10rgbi_32_(\d+)_(\d+)_1_nw_(\d+)\.jp2)" size="(\d+)"', txt):
        nrw[(int(m.group(2)), int(m.group(3)))] = (m.group(1), int(m.group(5)), m.group(4))
    rlp = {}
    for d in RLP_DISTRICTS:
        t = (raw / 'index' / f'rlp_dop20rgb_jp2_{d}.meta4').read_text()
        for m in re.finditer(r'<file name="(dop20rgb_32_(\d+)_(\d+)_2_rp_(\d+)\.jp2)">\s*<size>(\d+)</size>\s*'
                             r'<hash type="sha-256">(\w+)</hash>\s*<url>([^<]+)</url>', t):
            rlp[(int(m.group(2)), int(m.group(3)))] = (m.group(1), int(m.group(5)), m.group(6), m.group(7), m.group(4))
    return nrw, rlp


def plan(raw: Path, margin: float):
    nrw, rlp = read_index(raw)
    need1, need2 = utm_cells(margin, 1), utm_cells(margin, 2)
    files = {}
    for c in sorted(need1 & set(nrw)):
        name, size, year = nrw[c]
        files[name] = dict(url=NRW_URL + name, size=size, sha256=None, state='NRW', year=year, cell=c, km=1)
    missing = need1 - set(nrw)
    for c in sorted(need2 & set(rlp)):
        name, size, sha, url, year = rlp[c]
        cover = any((c[0] + i, c[1] + j) in missing for i in (0, 1) for j in (0, 1))
        files[name] = dict(url=url, size=size, sha256=sha, state='RP', year=year, cell=c, km=2, covers_missing=cover)
    # cells of 1 km that no NRW tile covers must lie in a listed RP tile
    uncovered = [c for c in need1 - set(nrw) if (c[0] // 2 * 2, c[1] // 2 * 2) not in rlp]
    return files, dict(nrw_cells_needed=len(need1), nrw_files=sum(f['state'] == 'NRW' for f in files.values()),
                       nrw_cells_missing=len(need1 - set(nrw)), rp_files=sum(f['state'] == 'RP' for f in files.values()),
                       rp_files_needed=sum(f['state'] == 'RP' and f['covers_missing'] for f in files.values()),
                       cells_without_any_file=len(uncovered),
                       gb=round(sum(f['size'] for f in files.values()) / 1e9, 2))


class Log:
    def __init__(self, path: Path):
        self.path = path
        new = not path.exists()
        self.f = open(path, 'a')
        if new:
            self.f.write('time,url,status,bytes,seconds\n')
        self.n = 0

    def __call__(self, url, status, nbytes, sec):
        self.n += 1
        self.f.write(f'{time.strftime("%Y-%m-%dT%H:%M:%S")},{url},{status},{nbytes},{sec:.2f}\n')
        self.f.flush()


def get_small(s: requests.Session, url: str, dst: Path, log: Log):
    t0 = time.time()
    r = s.get(url, timeout=60)
    log(url, r.status_code, len(r.content), time.time() - t0)
    if r.status_code in REFUSE or r.status_code != 200:
        print(f'refused or failed: {url} HTTP {r.status_code}; stop', flush=True)
        sys.exit(2)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(r.content)


def get_file(s: requests.Session, f: dict, dst: Path, log: Log) -> bool:
    tmp = dst.with_name(dst.name + '.part')
    t0 = time.time()
    with s.get(f['url'], stream=True, timeout=120) as r:
        if r.status_code in REFUSE:
            log(f['url'], r.status_code, 0, time.time() - t0)
            print(f'refused: {f["url"]} HTTP {r.status_code}; stop (no retry)', flush=True)
            sys.exit(2)
        ctype = r.headers.get('Content-Type', '')
        if r.status_code != 200 or 'html' in ctype:
            log(f['url'], r.status_code, 0, time.time() - t0)
            print(f'not a file: {f["url"]} HTTP {r.status_code} {ctype}; stop', flush=True)
            sys.exit(2)
        h = hashlib.sha256()
        n = 0
        with open(tmp, 'wb') as fo:
            for chunk in r.iter_content(1 << 20):
                fo.write(chunk)
                h.update(chunk)
                n += len(chunk)
    log(f['url'], 200, n, time.time() - t0)
    if n != f['size'] or (f['sha256'] and h.hexdigest() != f['sha256']):
        print(f'{dst.name}: size {n} (want {f["size"]}) or SHA-256 differs; file dropped', flush=True)
        tmp.unlink()
        return False
    tmp.replace(dst)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default=str(VM.RAW))
    ap.add_argument('--margin', type=float, default=150.0, help='m around the box (tile windows reach past it)')
    ap.add_argument('--index', action='store_true', help='fetch the file lists only')
    ap.add_argument('--plan', action='store_true', help='print what is needed and exit')
    ap.add_argument('--only', nargs='*', default=None)
    ap.add_argument('--max-files', type=int, default=None)
    ap.add_argument('--all-rp', action='store_true', help='also the RP tiles over cells that have an NRW tile')
    ap.add_argument('--pause', type=float, default=1.0, help='s between requests')
    a = ap.parse_args()
    raw = Path(a.raw)
    raw.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.headers['User-Agent'] = UA
    log = Log(raw / 'fetch_log.csv')
    if a.index:
        get_small(s, NRW_URL, raw / 'index' / 'nrw_dop_jp2_f10_index.xml', log)
        for d in RLP_DISTRICTS:
            time.sleep(a.pause)
            get_small(s, RLP_META.format(d), raw / 'index' / f'rlp_dop20rgb_jp2_{d}.meta4', log)
        print(f'{log.n} requests', flush=True)
        return
    files, summ = plan(raw, a.margin)
    json.dump(dict(summary=summ, files=files), open(raw / 'plan.json', 'w'), indent=1)
    print(json.dumps(summ), flush=True)
    if a.plan:
        return
    names = a.only if a.only else sorted(files, key=lambda k: (files[k]['state'] != 'NRW', k))
    if not a.only and not a.all_rp:            # RP tiles only where no NRW tile exists (NRW border tiles are full)
        names = [k for k in names if files[k]['state'] == 'NRW' or files[k]['covers_missing']]
    t_start, done, nbytes = time.time(), 0, 0
    for name in names:
        f = files[name]
        dst = raw / ('nrw' if f['state'] == 'NRW' else 'rlp') / name
        if dst.exists() and dst.stat().st_size == f['size']:
            continue
        if a.max_files is not None and done >= a.max_files:
            break
        dst.parent.mkdir(parents=True, exist_ok=True)
        ok = False
        for attempt in range(3):                     # network time-outs only (a refusal exits inside get_file)
            try:
                ok = get_file(s, f, dst, log)
                break
            except requests.exceptions.RequestException as e:
                log(f['url'], f'error:{type(e).__name__}', 0, 0.0)
                print(f'{time.strftime("%H:%M:%S")} {name}: {type(e).__name__}; wait 60 s (attempt {attempt + 1})',
                      flush=True)
                time.sleep(60)
        else:
            print(f'{name}: three network errors in a row; stop', flush=True)
            sys.exit(2)
        if ok:
            done += 1
            nbytes += f['size']
        if done % 25 == 0:
            el = time.time() - t_start
            print(f'{time.strftime("%H:%M:%S")} {done} files, {nbytes / 1e9:.2f} GB, {nbytes / 1e6 / max(el, 1e-9):.1f} MB/s',
                  flush=True)
        time.sleep(a.pause)
    el = time.time() - t_start
    print(f'done: {done} files, {nbytes / 1e9:.2f} GB in {el / 60:.1f} min; {log.n} requests this run', flush=True)


if __name__ == '__main__':
    main()
