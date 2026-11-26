"""Build the VPAIR map (``aerial/vpair_map``): official orthophotos (ETRS89 / UTM 32N) -> XYZ Web-Mercator tiles of
256 px at zoom 19 (0.189 m per pixel at 50.65 N) in the layout of ``satellite.TileCache``.

Stage ``cells`` (one decode per source file): every needed 1 km UTM cell as a 0.2 m RGB raster (``<RAW>/cells02/
<E>_<N>.npy``, BGR, 5000 x 5000, pixel k centred at E = E_cell + 0.2 (k + 0.5)). Source per cell: the NRW DOP10
tile if one exists (decoded at 0.1 m, then 2 x 2 box average), else the quarter of the RP DOP20 tile (0.2 m as it is).
Per cell a JSON with the source, the flight date (NRW: tile metadata) and the share of no-data pixels (all bands 0).
Stage ``tiles``: each output tile belongs to the UTM cell that holds its centre; per cell a 0.2 m mosaic of the cell
and 100 m of its 8 neighbours; every tile pixel centre (Web Mercator, WGS84 = ETRS89 taken as equal) -> geodetic ->
UTM 32 (``aerial/utm``, exact per tile corner, bilinear inside a tile: error below 1 mm) -> bilinear sample of the
mosaic -> JPEG quality 90. Resampling chain: 0.1 m -> 0.2 m (box 2 x 2) -> 0.189 m (bilinear); RP: 0.2 m -> 0.189 m.
Stage ``overview``: a 10 m per pixel overview of the map (UTM) with the source of every cell.

Resumable (done cells are skipped). Memory: about 1.3 GB per worker in ``cells``, 0.6 GB in ``tiles``. The cell
rasters (80 GB on the external drive) are temporary: run ``overview`` before deleting them.

    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/aerial/vpair_map_build.py cells --workers 6
    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/aerial/vpair_map_build.py tiles --workers 8
    scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/vpair_map_build.py overview
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from ellipse_recog.aerial import geo, utm
from ellipse_recog.aerial import vpair_map as VM

G = 0.2                      # m per pixel of the cell rasters
CELL_PX = 5000
MARGIN_PX = 500              # 100 m of the neighbours around a home cell
JPEG_Q = 90
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def cells_dir(raw: Path) -> Path:
    return raw / 'cells02'


def nrw_dates(raw: Path) -> dict:
    z = zipfile.ZipFile(raw / 'meta' / 'dop_meta.zip')
    rows = z.read('dop_nw.csv').decode('utf-8', 'replace').splitlines()
    i = next(k for k, r in enumerate(rows) if r.startswith('Kachelname;'))
    head = rows[i].split(';')
    out = {}
    for r in rows[i + 1:]:
        v = r.split(';')
        if len(v) == len(head):
            d = dict(zip(head, v))
            out[d['Kachelname']] = dict(date=d['Aktualitaet'], flight=d['Bildflugnummer'], camera=d['Kamera_Sensor'],
                                       surface=d['Bezugsflaeche'], foliage=d['Belaubungszustand'])
    return out


def read_jp2(path: Path) -> np.ndarray:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as im:
        im.load()
        return np.asarray(im)


def _cell_job(job):
    """job = (kind, file, [(cell, quadrant)], meta). Writes the cell rasters; returns their JSON records."""
    kind, fpath, cells, meta, raw = job
    out = []
    todo = [(c, q) for c, q in cells if not (cells_dir(raw) / f'{c[0]}_{c[1]}.npy').exists()]
    if not todo:
        return out
    t0 = time.time()
    a = read_jp2(Path(fpath))
    t_dec = time.time() - t0
    for c, q in todo:
        if kind == 'NRW':                                  # 10000 x 10000 x RGBI at 0.1 m -> 5000 x 5000 BGR
            nod = float((a == 0).all(-1).mean())
            bgr = cv2.resize(np.ascontiguousarray(a[..., 2::-1]), (CELL_PX, CELL_PX), interpolation=cv2.INTER_AREA)
        else:                                              # 10000 x 10000 RGB at 0.2 m (2 km); quadrant (qe, qn)
            qe, qn = q
            r0 = 0 if qn == 1 else CELL_PX                 # rows from the north
            sub = a[r0:r0 + CELL_PX, qe * CELL_PX:(qe + 1) * CELL_PX]
            nod = float((sub == 0).all(-1).mean())
            bgr = np.ascontiguousarray(sub[..., ::-1])
        dst = cells_dir(raw) / f'{c[0]}_{c[1]}.npy'
        np.save(str(dst) + '.tmp.npy', bgr)
        os.replace(str(dst) + '.tmp.npy', dst)
        thumb = cv2.resize(bgr, (100, 100), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(cells_dir(raw) / f'{c[0]}_{c[1]}_thumb.png'), thumb)
        rec = dict(cell=list(c), state=kind, file=Path(fpath).name, quadrant=list(q) if q else None, nodata=nod,
                   decode_s=round(t_dec, 1), **meta)
        json.dump(rec, open(cells_dir(raw) / f'{c[0]}_{c[1]}.json', 'w'))
        out.append(rec)
    return out


def stage_cells(a):
    raw = Path(a.raw)
    cells_dir(raw).mkdir(parents=True, exist_ok=True)
    plan = json.load(open(raw / 'plan.json'))['files']
    from vpair_map_fetch import utm_cells
    need = utm_cells(150.0, 1)
    dates = nrw_dates(raw)
    nrw = {tuple(f['cell']): (n, f) for n, f in plan.items() if f['state'] == 'NRW'}
    rp = {tuple(f['cell']): (n, f) for n, f in plan.items() if f['state'] == 'RP'}
    jobs = []
    for c in sorted(need & set(nrw)):
        n, f = nrw[c]
        meta = dict(year=f['year'], **dates.get(n[:-4], {}))
        jobs.append(('NRW', str(raw / 'nrw' / n), [(c, None)], meta, raw))
    by_rp = {}
    for c in sorted(need - set(nrw)):
        k = (c[0] // 2 * 2, c[1] // 2 * 2)
        by_rp.setdefault(k, []).append((c, (c[0] - k[0], c[1] - k[1])))
    for k, lst in sorted(by_rp.items()):
        n, f = rp[k]
        jobs.append(('RP', str(raw / 'rlp' / n), lst, dict(year=f['year']), raw))
    missing = [j for j in jobs if not os.path.exists(j[1])]
    if missing:
        print(f'{len(missing)} source files not downloaded yet, e.g. {missing[0][1]}; they are skipped', flush=True)
        jobs = [j for j in jobs if os.path.exists(j[1])]
    t0 = time.time()
    n = 0
    with Pool(a.workers, maxtasksperchild=4) as pool:
        for recs in pool.imap_unordered(_cell_job, jobs):
            n += len(recs)
            if n and n % 50 == 0:
                print(f'{time.strftime("%H:%M:%S")} {n} cells written ({time.time() - t0:.0f} s)', flush=True)
    print(f'cells: {n} written in {time.time() - t0:.0f} s; {len(need)} needed', flush=True)


# ---- tiles ---------------------------------------------------------------------------------------------------------
def tile_corners_utm(tx: np.ndarray, ty: np.ndarray):
    """UTM (E, N) of the 4 corners of each tile: arrays (T, 2, 2) indexed [tile, corner row (top/bottom), col]."""
    X = np.stack([tx * 256, (tx + 1) * 256], -1)[:, None, :].repeat(2, 1).astype(float)
    Y = np.stack([ty * 256, (ty + 1) * 256], -1)[:, :, None].repeat(2, 2).astype(float)
    lat, lon = geo.pixel_to_latlon(X, Y, VM.Z)
    return utm.latlon_to_utm(lat, lon)


def tile_pixel_utm(tx: np.ndarray, ty: np.ndarray):
    """UTM (E, N) of every pixel centre of each tile, (T, 256, 256): bilinear between the exact corners."""
    E, N = tile_corners_utm(tx, ty)
    f = (np.arange(256) + 0.5) / 256.0
    fy, fx = f[None, :, None], f[None, None, :]

    def bil(C):
        return ((1 - fy) * ((1 - fx) * C[:, 0, 0, None, None] + fx * C[:, 0, 1, None, None])
                + fy * ((1 - fx) * C[:, 1, 0, None, None] + fx * C[:, 1, 1, None, None]))
    return bil(E), bil(N)


def home_cells():
    """{cell: [(x, y), ...]} for every output tile (cell = UTM 1 km cell of the tile centre)."""
    x0, y0, x1, y1 = VM.tile_range()
    X, Y = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
    X, Y = X.ravel(), Y.ravel()
    lat, lon = geo.pixel_to_latlon(X * 256 + 128.0, Y * 256 + 128.0, VM.Z)
    e, n = utm.latlon_to_utm(lat, lon)
    ce, cn = (e // 1000).astype(int), (n // 1000).astype(int)
    out = {}
    for k in range(len(X)):
        out.setdefault((int(ce[k]), int(cn[k])), []).append((int(X[k]), int(Y[k])))
    return out


def _tiles_job(job):
    cell, tiles, raw, root = job
    done_f = root / '_build' / 'done' / f'{cell[0]}_{cell[1]}'
    if done_f.exists():
        return json.loads(done_f.read_text())
    t0 = time.time()
    S = CELL_PX + 2 * MARGIN_PX
    mos = np.zeros((S, S, 3), np.uint8)
    have = np.zeros((S, S), np.uint8)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            f = cells_dir(raw) / f'{cell[0] + di}_{cell[1] + dj}.npy'
            if not f.exists():
                continue
            arr = np.load(f, mmap_mode='r')
            c0, r0 = di * CELL_PX + MARGIN_PX, -dj * CELL_PX + MARGIN_PX   # mosaic position of the cell's pixel (0, 0)
            m0c, m1c = max(0, c0), min(S, c0 + CELL_PX)
            m0r, m1r = max(0, r0), min(S, r0 + CELL_PX)
            if m0c >= m1c or m0r >= m1r:
                continue
            mos[m0r:m1r, m0c:m1c] = arr[m0r - r0:m1r - r0, m0c - c0:m1c - c0]
            have[m0r:m1r, m0c:m1c] = 255
    e_left = cell[0] * 1000.0 - MARGIN_PX * G
    n_top = (cell[1] + 1) * 1000.0 + MARGIN_PX * G
    z = VM.Z
    written = partial = empty = 0
    nbytes = 0
    tiles = np.array(tiles)
    for b in range(0, len(tiles), 64):
        tb = tiles[b:b + 64]
        E, N = tile_pixel_utm(tb[:, 0], tb[:, 1])
        mx = ((E - e_left) / G - 0.5).astype(np.float32).reshape(-1, 256)
        my = ((n_top - N) / G - 0.5).astype(np.float32).reshape(-1, 256)
        img = cv2.remap(mos, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        ok = cv2.remap(have, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        for k, (x, y) in enumerate(tb):
            t_ok = ok[k * 256:(k + 1) * 256]
            if not t_ok.any():
                empty += 1
                continue
            if not t_ok.all():
                partial += 1
            p = root / VM.SOURCE / str(z) / str(int(x)) / f'{int(y)}.jpg'
            p.parent.mkdir(parents=True, exist_ok=True)
            enc = cv2.imencode('.jpg', img[k * 256:(k + 1) * 256], [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])[1]
            tmp = p.with_name(p.name + '.tmp')
            tmp.write_bytes(enc.tobytes())
            os.replace(tmp, p)
            written += 1
            nbytes += len(enc)
    rec = dict(cell=list(cell), tiles=len(tiles), written=written, partial=partial, empty=empty, bytes=nbytes,
               seconds=round(time.time() - t0, 1))
    done_f.parent.mkdir(parents=True, exist_ok=True)
    done_f.write_text(json.dumps(rec))
    return rec


def stage_tiles(a):
    raw, root = Path(a.raw), Path(a.root)
    hc = home_cells()
    jobs = [(c, t, raw, root) for c, t in sorted(hc.items())]
    if a.cells:
        want = {tuple(int(v) for v in s.split('_')) for s in a.cells}
        jobs = [j for j in jobs if j[0] in want]
    # a home cell runs only when every planned cell of its 3 x 3 neighbourhood is converted (else it would leave gaps)
    from vpair_map_fetch import utm_cells
    plan = json.load(open(raw / 'plan.json'))['files']
    src = {tuple(f['cell']) for f in plan.values() if f['state'] == 'NRW'}
    rp = {tuple(f['cell']) for f in plan.values() if f['state'] == 'RP'}
    planned = {c for c in utm_cells(150.0, 1) if c in src or (c[0] // 2 * 2, c[1] // 2 * 2) in rp}
    ready = {tuple(int(v) for v in f.stem.split('_')) for f in cells_dir(raw).glob('*.npy') if '.tmp' not in f.name}
    n_all = len(jobs)
    jobs = [j for j in jobs if all((j[0][0] + di, j[0][1] + dj) not in planned or (j[0][0] + di, j[0][1] + dj) in ready
                                   for di in (-1, 0, 1) for dj in (-1, 0, 1))]
    print(f'{sum(len(t) for t in hc.values())} tiles in {len(hc)} home cells; {len(jobs)} of {n_all} ready', flush=True)
    t0 = time.time()
    recs = []
    with Pool(a.workers, maxtasksperchild=50) as pool:
        for r in pool.imap_unordered(_tiles_job, jobs):
            recs.append(r)
            if len(recs) % 50 == 0:
                w = sum(x['written'] for x in recs)
                print(f'{time.strftime("%H:%M:%S")} {len(recs)} cells, {w} tiles, '
                      f'{sum(x["bytes"] for x in recs) / 1e9:.2f} GB ({time.time() - t0:.0f} s)', flush=True)
    print(f'this run: {len(recs)} home cells, {sum(r["written"] for r in recs)} tiles in {time.time() - t0:.0f} s',
          flush=True)
    recs = [json.loads(f.read_text()) for f in (root / '_build' / 'done').glob('*')]   # every cell done so far
    S_ = dict(home_cells_done=len(recs), home_cells=len(hc), tiles=sum(len(t) for t in hc.values()),
              written=sum(r['written'] for r in recs), partial=sum(r['partial'] for r in recs),
              empty=sum(r['empty'] for r in recs), gb_jpeg=round(sum(r['bytes'] for r in recs) / 1e9, 3),
              cpu_s=round(sum(r['seconds'] for r in recs), 1), tile_range=list(VM.tile_range()), z=VM.Z,
              jpeg_quality=JPEG_Q, box_enu=list(VM.BOX), origin=list(VM.ORIGIN))
    (root / VM.SOURCE).mkdir(parents=True, exist_ok=True)
    json.dump(S_, open(root / VM.SOURCE / 'build_summary.json', 'w'), indent=1)
    print(json.dumps(S_), flush=True)


# ---- overview ------------------------------------------------------------------------------------------------------
def stage_overview(a):
    """10 m per pixel overview in UTM from the cell thumbnails, with the flight track (figure) and a per-cell table."""
    raw, root = Path(a.raw), Path(a.root)
    recs = [json.load(open(f)) for f in sorted(cells_dir(raw).glob('*.json'))]
    ce = np.array([r['cell'] for r in recs])
    e0, n0 = ce.min(0)
    e1, n1 = ce.max(0) + 1
    ov = np.zeros(((n1 - n0) * 100, (e1 - e0) * 100, 3), np.uint8)
    for r in recs:
        th = cv2.imread(str(cells_dir(raw) / f'{r["cell"][0]}_{r["cell"][1]}_thumb.png'))
        c, rr = (r['cell'][0] - e0) * 100, (n1 - 1 - r['cell'][1]) * 100
        ov[rr:rr + 100, c:c + 100] = th
    fig = ov.copy()
    # RP cells framed
    for r in recs:
        if r['state'] == 'RP':
            c, rr = (r['cell'][0] - e0) * 100, (n1 - 1 - r['cell'][1]) * 100
            cv2.rectangle(fig, (c, rr), (c + 99, rr + 99), (0, 200, 255), 1)
    # map box (ENU, VPAIR frame) and the flight track
    from ellipse_recog.aerial.vpair import VpairFrames
    F = VpairFrames()

    def to_px(lat, lon):
        ue, un = utm.latlon_to_utm(lat, lon)
        return np.c_[(ue / 1000.0 - e0) * 100, (n1 - un / 1000.0) * 100]
    bx = VM.BOX
    t = np.linspace(0, 1, 50)
    be = np.r_[bx[0] + t * (bx[2] - bx[0]), np.full(50, bx[2]), bx[2] - t * (bx[2] - bx[0]), np.full(50, bx[0])]
    bn = np.r_[np.full(50, bx[1]), bx[1] + t * (bx[3] - bx[1]), np.full(50, bx[3]), bx[3] - t * (bx[3] - bx[1])]
    la, lo, _ = geo.enu_to_geodetic(be, bn, np.zeros_like(be), VM.ORIGIN)
    cv2.polylines(fig, [to_px(la, lo).astype(np.int32)], True, (255, 255, 255), 2)
    la, lo = F.z['lat'], F.z['lon']
    cv2.polylines(fig, [to_px(la, lo).astype(np.int32)], False, (0, 0, 255), 2)
    os.makedirs(root / VM.SOURCE / '_overview', exist_ok=True)
    cv2.imwrite(str(root / VM.SOURCE / '_overview' / 'overview_10m.jpg'), ov, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(root / VM.SOURCE / '_overview' / 'overview_track.jpg'), fig, [cv2.IMWRITE_JPEG_QUALITY, 90])
    with open(root / VM.SOURCE / 'sources.csv', 'w', newline='') as fo:
        w = csv.writer(fo)
        w.writerow(['utm32_e_km', 'utm32_n_km', 'state', 'file', 'year', 'date', 'nodata_share'])
        for r in recs:
            w.writerow([r['cell'][0], r['cell'][1], r['state'], r['file'], r.get('year', ''), r.get('date', ''),
                        f"{r['nodata']:.5f}"])
    (root / VM.SOURCE / 'README.txt').write_text(
        'VPAIR reference map: XYZ Web-Mercator tiles, 256 px, zoom 19, JPEG quality 90, resampled from the official\n'
        'open orthophotos (ETRS89 / UTM 32N) by scripts/aerial/vpair_map_build.py (ellipse-recog).\n\n'
        'North Rhine-Westphalia: Geobasis NRW, DOP10 (2025), https://www.opengeodata.nrw.de/produkte/geobasis/lusat/\n'
        '  akt/dop/dop_jp2_f10/ - Datenlizenz Deutschland - Zero - Version 2.0 (https://www.govdata.de/dl-de/zero-2-0)\n'
        'Rhineland-Palatinate (south-east corner; cells listed in sources.csv): (c) GeoBasis-DE / LVermGeoRP2026,\n'
        '  dl-de/by-2-0, www.lvermgeo.rlp.de [Daten bearbeitet] - Datenlizenz Deutschland - Namensnennung - Version 2.0\n'
        '  (https://www.govdata.de/dl-de/by-2-0); data set: DOP20 RGB, https://geobasis-rlp.de/data/dop20rgb/current/\n\n'
        'Every use of this map or of a figure made from it must carry the RP source note above.\n')
    print(f'overview: {len(recs)} cells, {ov.shape[1]} x {ov.shape[0]} px; '
          f'NRW {sum(r["state"] == "NRW" for r in recs)}, RP {sum(r["state"] == "RP" for r in recs)}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['cells', 'tiles', 'overview'])
    ap.add_argument('--raw', default=str(VM.RAW))
    ap.add_argument('--root', default=str(VM.TILE_ROOT))
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--cells', nargs='*', default=None, help='tiles: only these home cells E_N (km; test)')
    a = ap.parse_args()
    {'cells': stage_cells, 'tiles': stage_tiles, 'overview': stage_overview}[a.stage](a)


if __name__ == '__main__':
    main()
