"""Map front-end of a large satellite map: the frozen landmark detectors on the zoom-19 tiles of a map area
(``aerial/mapdef.py``; default AMtown, the tiles of data/datasets/mars_lvig/AMtown01/maps/google_sat/19/...), chunk by
chunk, outwards from the centre.

Chunks: 160 m windows with 120 m cores on the chunk grid of the map (AMtown: the grid of the flight-area map, core
origin east -358.38 m, north -260.49 m, so that the flight-area chunks are a subset). A chunk is processed when every
tile of its window is on disk and older than a minute (a tile being written is not read) or listed as missing by the
download (open sea: no tile, no pixel, no corner). One pass processes every such chunk; with ``--watch M`` the job
sleeps M minutes and repeats until the whole box is done. Resumable: done chunks are skipped.

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/bigmap_frontend.py --half-km 25 \
        --detectors harris05_d5k [--watch 5] [--sam]
    ... bigmap_frontend.py --area vpair --detectors harris05_d5k harris05_d5k_ow4 harris05_d12k_ow4 --shard 0/6
(the frozen reference needs only harris05_d5k; the first 43.7 km2 of AMtown also have harris05, harris05_d2k and lsd025)
Output: <map bigmap folder>/<detector>/<i>_<j>.npz (ENU of the core points in the map frame, tiles as they are; AMtown:
data/work/demos/aerial/cache/bigmap), <bigmap>/progress*.json (chunks done, km2, km2 per hour) and
<bigmap>/stats/<k>of<n>.jsonl (per chunk: valid share of the window, tiles absent, per detector the points of the core,
of the window and the density cap of the window). Tiles stay on this machine.

Corner detectors that differ only in the edge direction (``orient``, ``osigma_m``, ``owin_m``) give the same points;
the points are computed once per chunk and the directions added (``detect``; same arrays as separate calls).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

from ellipse_recog.aerial import geo
from ellipse_recog.aerial import mapdef as MD
from ellipse_recog.aerial import satellite as S
from ellipse_recog.aerial.detectors import DETECTORS, ORIENT_FIELDS, corners, orientations

# AMtown constants (kept for the scripts and modules that import them)
TILES = S.STUDENT_ROOT                                    # .../AMtown01/maps; source folder 'google_sat'
SRC, Z, G = 'google_sat', 19, 0.25
CORE, OVER = MD.CORE, MD.OVER
E0, N0 = MD.AMTOWN.chunk_origin                           # core origin of the flight-area chunks
CENTRE = MD.AMTOWN.centre                                 # centre of the flight-area box (ENU)
BIG = MD.AMTOWN.bigmap
ORIENT_KEYS = ('orient', 'osigma_m', 'owin_m')


def chunk_box(i, j, md=None):
    return MD.get(md).chunk_box(i, j)


def tiles_of(we0, wn0, we1, wn1, md=None):
    md = MD.get(md)
    lat, lon, _ = geo.enu_to_geodetic(np.array([we0, we1]), np.array([wn0, wn1]), np.zeros(2), md.origin)
    x, y = geo.latlon_to_pixel(lat, lon, md.zoom)
    tx0, tx1 = int(min(x) // 256), int(max(x) // 256)
    ty0, ty1 = int(min(y) // 256), int(max(y) // 256)
    return [(tx, ty) for tx in range(tx0, tx1 + 1) for ty in range(ty0, ty1 + 1)]


def have_tiles(tl, settle_s: float = 60.0, md=None, missing=frozenset()):
    """Every tile on disk and older than ``settle_s`` (a tile being written is not read), or known to be missing."""
    md = MD.get(md)
    now = time.time()
    for tx, ty in tl:
        if (tx, ty) in missing:
            continue
        try:
            if now - os.path.getmtime(md.tile_path(tx, ty)) < settle_s:
                return False
        except FileNotFoundError:
            return False
    return True


def chunk_list(half_km, md=None):
    """All chunk indices whose core meets the map box (+-half_km around the centre, or the fixed box of the map if
    ``half_km`` is None), nearest first."""
    return MD.get(md).chunk_list(None if half_km is None else half_km * 1000.0)


def detect(img, valid, gsd, dets):
    """{detector: result} of the detectors on one raster. Corner detectors with the same arguments apart from the
    edge direction share one point computation (``corners`` with orient=None), then get their own directions exactly
    as ``corners`` adds them."""
    out, base = {}, {}
    for d in dets:
        fn, kw = DETECTORS[d]
        if fn is not corners:
            out[d] = fn(img, valid, gsd, **kw)
            continue
        key = json.dumps({k: v for k, v in kw.items() if k not in ORIENT_KEYS}, sort_keys=True)
        if key not in base:
            base[key] = corners(img, valid, gsd, **{k: v for k, v in kw.items() if k not in ORIENT_KEYS})
        b = base[key]
        r = {k: b[k].copy() for k in ('xy', 'score', 'kind', 'dir1', 'dir2', 'size')}
        if kw.get('orient'):
            o = orientations(img, r['xy'], gsd, kw.get('osigma_m', 0.5), kw.get('owin_m', 2.0))
            r.update(o)
            r['dir1'] = o[kw['orient']]
        out[d] = r
    return out


def process_chunk(md, cache, i, j, dets, missing=frozenset(), skip_done: bool = True):
    """Detect, cut to the core and save the chunk (i, j) for every detector; returns the stats record."""
    ce0, cn0, ce1, cn1 = md.chunk_box(i, j)
    we0, wn0, we1, wn1 = ce0 - OVER, cn0 - OVER, ce1 + OVER, cn1 + OVER
    img, valid = md.raster(cache, we0, wn0, we1, wn1, G)
    en_of = lambda xy: np.c_[we0 + (xy[:, 0] + 0.5) * G, wn1 - (xy[:, 1] + 0.5) * G]  # noqa: E731
    todo = [d for d in dets if not (skip_done and os.path.exists(f'{md.bigmap}/{d}/{i}_{j}.npz'))]
    res = detect(img, valid, G, todo)
    absent = [list(t) for t in tiles_of(we0, wn0, we1, wn1, md) if not md.tile_path(*t).exists()]
    rec = dict(ij=[int(i), int(j)], valid=round(float(valid.mean()), 5), absent=absent, d={})
    va = float(valid.sum()) * G * G / 1e6
    for d in todo:
        r = res[d]
        en = en_of(r['xy'])
        ok = (en[:, 0] >= ce0) & (en[:, 0] < ce1) & (en[:, 1] >= cn0) & (en[:, 1] < cn1)
        extra = {k: r[k][ok] for k in ORIENT_FIELDS if k in r}      # edge directions (corners with orient)
        dst = f'{md.bigmap}/{d}/{i}_{j}.npz'
        np.savez(dst + '.tmp.npz', x=en[ok], score=r['score'][ok], kind=r['kind'][ok], dir1=r['dir1'][ok],
                 dir2=r['dir2'][ok], size=r['size'][ok], **extra)
        os.replace(dst + '.tmp.npz', dst)
        dens = DETECTORS[d][1].get('density')
        cap = max(1, int(round(dens * va))) if dens else -1
        rec['d'][d] = [int(ok.sum()), len(r['xy']), cap]
    return rec, img, valid, (we0, wn0, we1, wn1), (ce0, cn0, ce1, cn1)


class Sam:
    """SAM segments with outline vertices and CLIP classes of one chunk (the steps of sat_frontend.py)."""

    def __init__(self):
        import torch
        from ellipse_recog.aerial import segments as SG
        from ellipse_recog.landmarks.appearance import clip_images, clip_model
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from clip_segments import PROMPTS
        torch.cuda.set_per_process_memory_fraction(0.3)
        self.SG, self.clip_images = SG, clip_images
        model, _, tok = clip_model('ViT-B-16')
        with torch.no_grad():
            tt = model.encode_text(tok(PROMPTS).to(next(model.parameters()).device)).float()
            self.tt = torch.nn.functional.normalize(tt, dim=-1).cpu().numpy()
        self.fi = {n: k for k, n in enumerate(SG.FEATURES)}

    def __call__(self, img, valid):
        seg, corners_ = self.SG.segments(img, valid, corner_eps=0.75 / G)
        rgb, h, w = img[:, :, ::-1], img.shape[0], img.shape[1]
        crops = []
        for row in seg:
            side = max(4.0 / G, 1.6 * np.sqrt(row[self.fi['area_px']]))
            half = int(np.ceil(side / 2))
            cx, cy = int(round(row[self.fi['cx']])), int(round(row[self.fi['cy']]))
            cc = rgb[max(0, cy - half):min(h, cy + half), max(0, cx - half):min(w, cx + half)]
            crops.append(np.ascontiguousarray(cc) if cc.size else np.zeros((8, 8, 3), np.uint8))
        emb = self.clip_images(crops) if crops else np.zeros((0, 512), np.float32)
        lg = 100.0 * emb @ self.tt.T
        prob = np.exp(lg - lg.max(1, keepdims=True)) if len(lg) else lg
        prob = prob / prob.sum(1, keepdims=True) if len(prob) else prob
        return seg, corners_, prob.astype(np.float32)


def one_pass(a, sam) -> int:
    """Process every chunk whose tiles are there; returns the number of chunks of the box still to do."""
    md = MD.get(a.area)
    big = md.bigmap
    names = a.detectors + (['sam'] if a.sam else [])
    for d in names:
        os.makedirs(f'{big}/{d}', exist_ok=True)
    os.makedirs(f'{big}/stats', exist_ok=True)
    cache = md.cache(size=256)
    missing = frozenset(md.missing_tiles())
    k_, n_ = (int(v) for v in a.shard.split('/'))
    pp = f'{big}/progress.json' if n_ == 1 else f'{big}/progress_{k_}of{n_}.json'   # one file per parallel job
    prog = json.load(open(pp)) if os.path.exists(pp) else dict(done=0, seconds=0.0, km2=0.0)
    sf = open(f'{big}/stats/{k_}of{n_}.jsonl', 'a')
    t_start = time.time()
    n_new = left = 0
    pass_s = 0.0
    for (i, j) in chunk_list(a.half_km, md)[k_::n_]:
        if all(os.path.exists(f'{big}/{d}/{i}_{j}.npz') for d in names):
            continue
        ce0, cn0, ce1, cn1 = md.chunk_box(i, j)
        we0, wn0, we1, wn1 = ce0 - OVER, cn0 - OVER, ce1 + OVER, cn1 + OVER
        if time.time() - t_start > a.max_hours * 3600 or not have_tiles(tiles_of(we0, wn0, we1, wn1, md), md=md,
                                                                         missing=missing):
            left += 1                                      # not downloaded yet (rings outwards)
            continue
        t0 = time.time()
        rec, img, valid, win, core = process_chunk(md, cache, i, j, a.detectors, missing)
        if a.sam and not os.path.exists(f'{big}/sam/{i}_{j}.npz'):
            seg, corners_, prob = sam(img, valid)
            dst = f'{big}/sam/{i}_{j}.npz'
            np.savez(dst + '.tmp.npz', seg=seg, corners=corners_, prob=prob, gsd=G, height=80.0,
                     window=np.array(win), core=np.array(core),
                     nadir=np.array([(0.5 * (win[0] + win[2]) - win[0]) / G - 0.5, (win[3] - 0.5 * (win[1] + win[3])) / G - 0.5]),
                     centre_en=np.array([0.5 * (win[0] + win[2]), 0.5 * (win[1] + win[3])]), shape=img.shape[:2])
            os.replace(dst + '.tmp.npz', dst)
        sf.write(json.dumps(rec) + '\n')
        sf.flush()
        n_new += 1
        prog['done'] += 1
        prog['seconds'] += time.time() - t0
        pass_s += time.time() - t0
        prog['km2'] += CORE * CORE / 1e6
        if n_new % 500 == 0:
            prog['km2_per_hour'] = prog['km2'] / max(prog['seconds'], 1e-9) * 3600
            json.dump(prog, open(pp, 'w'), indent=1)
            print(f"{prog['done']} chunks, {prog['km2']:.1f} km2, {prog['km2_per_hour']:.1f} km2/h", flush=True)
    sf.close()
    prog['km2_per_hour'] = prog['km2'] / max(prog['seconds'], 1e-9) * 3600
    if a.sam:
        import torch
        prog['gpu_peak_mb'] = torch.cuda.max_memory_allocated() / 2 ** 20
    json.dump(prog, open(pp, 'w'), indent=1)
    rate = n_new * CORE * CORE / 1e6 / max(pass_s, 1e-9) * 3600
    print(f"{time.strftime('%Y-%m-%d %H:%M')} pass: {n_new} new chunks ({rate:.0f} km2/h with "
          f"{' '.join(names)}); total {prog['done']} chunks, "
          f"{prog['km2']:.1f} km2, {prog.get('km2_per_hour', 0):.1f} km2/h (processing time only); "
          f"{left} chunks of the {md.name} box ({md.tag(None if a.half_km is None else a.half_km * 1000)}) wait for tiles",
          flush=True)
    return left


def read_stats(md) -> dict:
    """{(i, j): last stats record} of every stats file of the map."""
    out = {}
    for f in sorted(glob.glob(f'{MD.get(md).bigmap}/stats/*.jsonl')):
        for line in open(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:                   # a line being written
                continue
            out[tuple(r['ij'])] = r
    return out


def redo_filled(a) -> int:
    """Remove the chunk files whose window lacked a tile that is on disk now (a failed request fetched later), so
    that the next pass computes them again. Returns the number of chunks removed."""
    md = MD.get(a.area)
    n = 0
    for ij, r in read_stats(md).items():
        if r['absent'] and any(md.tile_path(*t).exists() for t in r['absent']):
            for d in a.detectors:
                f = f'{md.bigmap}/{d}/{ij[0]}_{ij[1]}.npz'
                if os.path.exists(f):
                    os.remove(f)
            n += 1
    print(f'{n} chunks with a tile that came later: removed, compute them again', flush=True)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--area', default='amtown', help='map definition (aerial/mapdef.py): ' + ', '.join(MD.MAPS))
    ap.add_argument('--half-km', type=float, default=None,
                    help='square of +-half_km around the map centre (AMtown default 25); none: the fixed box')
    ap.add_argument('--detectors', nargs='*', default=[])
    ap.add_argument('--sam', action='store_true', help='SAM segments with outline vertices and CLIP classes (GPU)')
    ap.add_argument('--max-hours', type=float, default=1e9)
    ap.add_argument('--watch', type=float, default=0.0, help='minutes between passes until the box is done (0: one pass)')
    ap.add_argument('--shard', default='0/1', help='k/n: only every n-th chunk from the k-th (parallel jobs)')
    ap.add_argument('--left', action='store_true', help='only print the chunks of the box not done; exit 0 when none')
    ap.add_argument('--redo-filled', action='store_true',
                    help='first remove the chunks whose window lacked a tile that is on disk now')
    a = ap.parse_args()
    md = MD.get(a.area)
    if a.half_km is None and md.box is None:
        if not md.is_amtown:
            raise SystemExit(f'map {md.name}: give --half-km (no fixed box)')
        a.half_km = 25.0                                   # the old default of the AMtown front-end
    if a.left:
        cl = chunk_list(a.half_km, md)
        n = sum(not all(os.path.exists(f'{md.bigmap}/{d}/{i}_{j}.npz') for d in a.detectors) for i, j in cl)
        print(f'{md.name} {md.tag(None if a.half_km is None else a.half_km * 1000)}: {len(cl) - n} of {len(cl)} '
              f'chunks done, {n} left', flush=True)
        sys.exit(0 if n == 0 else 1)
    if a.redo_filled:
        redo_filled(a)
    sam = Sam() if a.sam else None
    while True:
        left = one_pass(a, sam)
        if not a.watch or left == 0:
            break
        time.sleep(60 * a.watch)


if __name__ == '__main__':
    main()
