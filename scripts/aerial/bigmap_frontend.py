"""Map front-end of the REAL larger satellite map (part 3): the frozen landmark detectors on the zoom-19 tiles of the
download (data/datasets/mars_lvig/AMtown01/maps/google_sat/19/...), chunk by chunk, outwards from the centre.

Chunks: 160 m windows with 120 m cores on the grid of the flight-area map (core origin east -358.38 m, north -260.49
m), so that the flight-area chunks are a subset. A chunk is processed when every tile of its window is on disk and
older than a minute (a tile being written is not read). One pass processes every such chunk; with ``--watch M`` the
job sleeps M minutes and repeats until the whole box is done. Resumable: done chunks are skipped.

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/bigmap_frontend.py --half-km 25 \
        --detectors harris05_d5k [--watch 5] [--sam]
(the frozen reference needs only harris05_d5k; the first 43.7 km2 also have harris05, harris05_d2k and lsd025)
Output: data/work/demos/aerial/cache/bigmap/<detector>/<i>_<j>.npz (ENU of the core points, tiles as they are), and
bigmap/progress.json (chunks done, km2, km2 per hour). Tiles stay on this machine.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

from ellipse_recog.aerial import geo
from ellipse_recog.aerial import satellite as S
from ellipse_recog.aerial.data import OUT
from ellipse_recog.aerial.detectors import DETECTORS, ORIENT_FIELDS

TILES = S.STUDENT_ROOT                                    # .../AMtown01/maps; source folder 'google_sat'
SRC, Z, G = 'google_sat', 19, 0.25
CORE, OVER = 120.0, 20.0
E0, N0 = -358.3789313493773, -260.4912037668371           # core origin of the flight-area chunks
CENTRE = (285.4, 234.6)                                   # centre of the flight-area box (ENU)
BIG = f'{OUT}/cache/bigmap'


def chunk_box(i, j):
    ce0, cn0 = E0 + i * CORE, N0 + j * CORE
    return ce0, cn0, ce0 + CORE, cn0 + CORE


def tiles_of(we0, wn0, we1, wn1):
    lat, lon, _ = geo.enu_to_geodetic(np.array([we0, we1]), np.array([wn0, wn1]), np.zeros(2))
    x, y = geo.latlon_to_pixel(lat, lon, Z)
    tx0, tx1 = int(min(x) // 256), int(max(x) // 256)
    ty0, ty1 = int(min(y) // 256), int(max(y) // 256)
    return [(tx, ty) for tx in range(tx0, tx1 + 1) for ty in range(ty0, ty1 + 1)]


def have_tiles(tl, settle_s: float = 60.0):
    """Every tile on disk and older than ``settle_s`` (a tile being written is not read)."""
    now = time.time()
    for tx, ty in tl:
        try:
            if now - os.path.getmtime(S.tile_path(TILES, SRC, Z, tx, ty)) < settle_s:
                return False
        except FileNotFoundError:
            return False
    return True


def chunk_list(half_km):
    """All chunk indices whose core meets the box of +-half_km around the centre, nearest first."""
    h = half_km * 1000.0
    i0 = int(math.floor((CENTRE[0] - h - E0) / CORE))
    i1 = int(math.floor((CENTRE[0] + h - E0) / CORE))
    j0 = int(math.floor((CENTRE[1] - h - N0) / CORE))
    j1 = int(math.floor((CENTRE[1] + h - N0) / CORE))
    out = [(i, j) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)]

    def ring(ij):
        return max(abs(E0 + (ij[0] + 0.5) * CORE - CENTRE[0]), abs(N0 + (ij[1] + 0.5) * CORE - CENTRE[1]))
    return sorted(out, key=ring)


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
        seg, corners = self.SG.segments(img, valid, corner_eps=0.75 / G)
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
        return seg, corners, prob.astype(np.float32)


def one_pass(a, sam) -> int:
    """Process every chunk whose tiles are there; returns the number of chunks of the box still to do."""
    names = a.detectors + (['sam'] if a.sam else [])
    for d in names:
        os.makedirs(f'{BIG}/{d}', exist_ok=True)
    cache = S.TileCache(SRC, Z, TILES, size=256)
    k_, n_ = (int(v) for v in a.shard.split('/'))
    pp = f'{BIG}/progress.json' if n_ == 1 else f'{BIG}/progress_{k_}of{n_}.json'   # one file per parallel job
    prog = json.load(open(pp)) if os.path.exists(pp) else dict(done=0, seconds=0.0, km2=0.0)
    t_start = time.time()
    n_new = left = 0
    pass_s = 0.0
    for (i, j) in chunk_list(a.half_km)[k_::n_]:
        if all(os.path.exists(f'{BIG}/{d}/{i}_{j}.npz') for d in names):
            continue
        ce0, cn0, ce1, cn1 = chunk_box(i, j)
        we0, wn0, we1, wn1 = ce0 - OVER, cn0 - OVER, ce1 + OVER, cn1 + OVER
        if time.time() - t_start > a.max_hours * 3600 or not have_tiles(tiles_of(we0, wn0, we1, wn1)):
            left += 1                                      # not downloaded yet (rings outwards)
            continue
        t0 = time.time()
        img, valid = S.raster(cache, we0, wn0, we1, wn1, G)
        en_of = lambda xy: np.c_[we0 + (xy[:, 0] + 0.5) * G, wn1 - (xy[:, 1] + 0.5) * G]  # noqa: E731
        for d in a.detectors:
            dst = f'{BIG}/{d}/{i}_{j}.npz'
            if os.path.exists(dst):
                continue
            fn, kw = DETECTORS[d]
            r = fn(img, valid, G, **kw)
            en = en_of(r['xy'])
            ok = (en[:, 0] >= ce0) & (en[:, 0] < ce1) & (en[:, 1] >= cn0) & (en[:, 1] < cn1)
            extra = {k: r[k][ok] for k in ORIENT_FIELDS if k in r}      # edge directions (corners with orient)
            np.savez(dst + '.tmp.npz', x=en[ok], score=r['score'][ok], kind=r['kind'][ok], dir1=r['dir1'][ok],
                     dir2=r['dir2'][ok], size=r['size'][ok], **extra)
            os.replace(dst + '.tmp.npz', dst)
        if a.sam and not os.path.exists(f'{BIG}/sam/{i}_{j}.npz'):
            seg, corners, prob = sam(img, valid)
            dst = f'{BIG}/sam/{i}_{j}.npz'
            np.savez(dst + '.tmp.npz', seg=seg, corners=corners, prob=prob, gsd=G, height=80.0,
                     window=np.array([we0, wn0, we1, wn1]), core=np.array([ce0, cn0, ce1, cn1]),
                     nadir=np.array([(0.5 * (we0 + we1) - we0) / G - 0.5, (wn1 - 0.5 * (wn0 + wn1)) / G - 0.5]),
                     centre_en=np.array([0.5 * (we0 + we1), 0.5 * (wn0 + wn1)]), shape=img.shape[:2])
            os.replace(dst + '.tmp.npz', dst)
        n_new += 1
        prog['done'] += 1
        prog['seconds'] += time.time() - t0
        pass_s += time.time() - t0
        prog['km2'] += CORE * CORE / 1e6
        if n_new % 500 == 0:
            prog['km2_per_hour'] = prog['km2'] / max(prog['seconds'], 1e-9) * 3600
            json.dump(prog, open(pp, 'w'), indent=1)
            print(f"{prog['done']} chunks, {prog['km2']:.1f} km2, {prog['km2_per_hour']:.1f} km2/h", flush=True)
    prog['km2_per_hour'] = prog['km2'] / max(prog['seconds'], 1e-9) * 3600
    if a.sam:
        import torch
        prog['gpu_peak_mb'] = torch.cuda.max_memory_allocated() / 2 ** 20
    json.dump(prog, open(pp, 'w'), indent=1)
    rate = n_new * CORE * CORE / 1e6 / max(pass_s, 1e-9) * 3600
    print(f"{time.strftime('%Y-%m-%d %H:%M')} pass: {n_new} new chunks ({rate:.0f} km2/h with "
          f"{' '.join(names)}); total {prog['done']} chunks, "
          f"{prog['km2']:.1f} km2, {prog.get('km2_per_hour', 0):.1f} km2/h (processing time only); "
          f"{left} chunks of the +-{a.half_km:g} km box wait for tiles", flush=True)
    return left


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--half-km', type=float, default=25.0)
    ap.add_argument('--detectors', nargs='*', default=[])
    ap.add_argument('--sam', action='store_true', help='SAM segments with outline vertices and CLIP classes (GPU)')
    ap.add_argument('--max-hours', type=float, default=1e9)
    ap.add_argument('--watch', type=float, default=0.0, help='minutes between passes until the box is done (0: one pass)')
    ap.add_argument('--shard', default='0/1', help='k/n: only every n-th chunk from the k-th (parallel jobs)')
    ap.add_argument('--left', action='store_true', help='only print the chunks of the box not done; exit 0 when none')
    a = ap.parse_args()
    if a.left:
        cl = chunk_list(a.half_km)
        n = sum(not all(os.path.exists(f'{BIG}/{d}/{i}_{j}.npz') for d in a.detectors) for i, j in cl)
        print(f'+-{a.half_km:g} km: {len(cl) - n} of {len(cl)} chunks done, {n} left', flush=True)
        sys.exit(0 if n == 0 else 1)
    sam = Sam() if a.sam else None
    while True:
        left = one_pass(a, sam)
        if not a.watch or left == 0:
            break
        time.sleep(60 * a.watch)


if __name__ == '__main__':
    main()
