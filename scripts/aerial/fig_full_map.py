"""Figure: the whole satellite map (2,460 km2) from above, with a scale bar and the rectangle of the flight site.

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/aerial/fig_full_map.py

The zoom-19 tiles are read once at 1/32 of their size (8 x 8 pixels per tile) into a cached mosaic
(data/work/demos/aerial/sat/mosaic_full_z19_r8.jpg); the figure resamples it to the map frame at 15 m per pixel.
The figure shows satellite tiles: it is for private use.
Output: data/work/demos/aerial/fig/example/sat_0_full_map.png
"""
from __future__ import annotations

import json
import os
from multiprocessing import Pool

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from ellipse_recog.aerial import geo
from ellipse_recog.aerial import satellite as S
from ellipse_recog.aerial.data import OUT, Frames
from ellipse_recog.aerial.satmap import SHIFT

ROOT = S.STUDENT_ROOT / 'google_sat' / '19'
PX = 8                                                            # pixels per tile in the cached mosaic
CACHE = f'{OUT}/sat/mosaic_full_z19_r{PX}'
RUN = f'{OUT}/pieces_runs/ky_h24800_p5o200_dircd12k_h25_kbL_t12q4k_b512'


def column(tx):
    d = ROOT / str(tx)
    ys = sorted(int(f[:-4]) for f in os.listdir(d) if f.endswith('.jpg'))
    out = {}
    for ty in ys:
        t = cv2.imread(str(d / f'{ty}.jpg'), cv2.IMREAD_REDUCED_COLOR_8)
        if t is not None:
            out[ty] = cv2.resize(t, (PX, PX), interpolation=cv2.INTER_AREA)
    return tx, out


def mosaic():
    if os.path.exists(CACHE + '.jpg'):
        return cv2.imread(CACHE + '.jpg'), json.load(open(CACHE + '.json'))
    xs = sorted(int(d) for d in os.listdir(ROOT))
    with Pool(8) as pool:
        cols = pool.map(column, xs, chunksize=4)
    ty0 = min(min(c) for _, c in cols if c)
    ty1 = max(max(c) for _, c in cols if c)
    img = np.zeros(((ty1 - ty0 + 1) * PX, (xs[-1] - xs[0] + 1) * PX, 3), np.uint8)
    for tx, c in cols:
        for ty, t in c.items():
            img[(ty - ty0) * PX:(ty - ty0 + 1) * PX, (tx - xs[0]) * PX:(tx - xs[0] + 1) * PX] = t
    meta = dict(tx0=xs[0], ty0=ty0, px=PX, tiles=int(sum(len(c) for _, c in cols)))
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    cv2.imwrite(CACHE + '.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    json.dump(meta, open(CACHE + '.json', 'w'))
    return img, meta


def main():
    img, meta = mosaic()
    print('mosaic', img.shape, meta)
    run = json.load(open(f'{RUN}/meta.json'))
    lo, hi = np.array(run['lo']), np.array(run['hi'])                  # the map box in the frame of the landmarks
    sh = np.asarray(json.load(open(SHIFT))['shift_en'])
    gsd = 15.0
    w, h = int((hi[0] - lo[0]) / gsd), int((hi[1] - lo[1]) / gsd)
    E, N = np.meshgrid(lo[0] + sh[0] + (np.arange(w) + 0.5) * gsd, hi[1] + sh[1] - (np.arange(h) + 0.5) * gsd)
    lat, lon, _ = geo.enu_to_geodetic(E.ravel(), N.ravel(), np.zeros(E.size))
    px, py = geo.latlon_to_pixel(lat, lon, 19)
    mx = ((px / 256.0 - meta['tx0']) * PX - 0.5).reshape(h, w).astype(np.float32)
    my = ((py / 256.0 - meta['ty0']) * PX - 0.5).reshape(h, w).astype(np.float32)
    k = 2 * int(np.ceil(gsd / (geo.ground_resolution(geo.ORIGIN[0], 19) * 256 / PX))) + 1
    ras = cv2.remap(cv2.GaussianBlur(img, (k, k), 0), mx, my, cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    F = Frames()
    fl = F.enu[F.ok][:, :2]
    f0, f1 = fl.min(0) - 100.0, fl.max(0) + 100.0
    fig, ax = plt.subplots(figsize=(9.2, 9.0))
    ax.imshow(cv2.cvtColor(ras, cv2.COLOR_BGR2RGB), extent=(lo[0] / 1000, hi[0] / 1000, lo[1] / 1000, hi[1] / 1000))
    ax.add_patch(Rectangle(f0 / 1000, *((f1 - f0) / 1000), fill=False, ec='#ff2a2a', lw=1.8,
                           label=f'flight site ({(f1 - f0)[0] / 1000:.1f} km x {(f1 - f0)[1] / 1000:.1f} km)'))
    x0, y0 = lo[0] / 1000 + 2.5, lo[1] / 1000 + 2.5
    ax.plot([x0, x0 + 10], [y0, y0], c='white', lw=5, solid_capstyle='butt')
    ax.plot([x0, x0 + 10], [y0, y0], c='black', lw=2.5, solid_capstyle='butt', label='10 km')
    ax.set_xlabel('east (km)')
    ax.set_ylabel('north (km)')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=9, frameon=False)
    fig.suptitle(f'The satellite map: {(hi - lo).prod() / 1e6:,.0f} km2')
    fig.tight_layout()
    out = f'{OUT}/fig/example/sat_0_full_map.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    print('wrote', out)


if __name__ == '__main__':
    main()
