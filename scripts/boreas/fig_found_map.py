"""Figures: where the LiDAR scans are found on the map (Boreas Glen Shields test split, Boreas RT freeway split);
plain style.

    scripts/tools/mem_run.sh 8 nice -n 10 env -u PYTHONPATH uv run python scripts/boreas/fig_found_map.py [gs] [fw]

Results: the held-out runs of the object check (`lv-ho-gs-test`, `lv-ho-fw`; method `ours_gpu_tri_comb_lv2o3`, the
triples reference with the object check), class per query from `data/work/demos/limits/tables/<run>-perquery.csv`
(`cls_obj`; found = within 2 m and 5 deg, wrong place = beyond 15 m), recomputed here from `te_obj` / `re_obj` and
checked against the expected counts. Query position = translation of the truth pose `gt` of the run's result rows
(drawing side only). Green = found, red = missed (no answer or a near answer), black cross = wrong place.

Backdrop: top view of the LiDAR map: the dense map of the map split (`refine.py`: every map keyframe of the map
drive, one per 2 m, scan points 2.5-80 m from the sensor, motion-compensated, placed with the map poses and merged in
0.25 m voxels), counted per 0.5 m cell (number of occupied voxels in the column), log grey scale. Cached as 100 m
tiles of 200 x 200 counts in data/work/demos/limits/fig/density_<map split>_c0.5.npz. The thin dark line is the map
drive (map keyframes).

Freeway: direction of travel per scan from `scripts/boreas/freeway_direction.py` (heading of the query against the
heading of the nearest map keyframe: under 90 deg = same direction as the map drive, 90 deg or more = opposite); the
scans of other drives (set FN, Glen Shields) are in neither direction and are not drawn in the freeway figures.

Whole route: `boreas_found_map.png` (every query within the map window: map drive + margin, cell 1 m);
`freeway_found_map_same.png`, `freeway_found_map_opposite.png` (the freeway scans of one direction each; 10 m cells,
about 10 m per pixel and markers of about 5 pixels, so that a run of misses of 100 m or more shows at full size; the
map drive under the markers). The single freeway figure of both directions (`freeway_found_map.png`) is no longer
written.
Zooms (`*_found_map_zoom1.png`, `*_zoom2.png`; 400 m squares cut down to the content, 0.5 m cells): Glen Shields: the
squares with the most misses (the second at least 300 m from the first); freeway: zoom 1 = the square with the most
misses of the same-direction set FA, zoom 2 = the square where the other carriageway (FC) is found and missed in equal
parts (largest min(found, missed)), at least 2 km from zoom 1; both directions drawn (circle = same direction,
triangle = opposite direction).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ellipse_recog.boreas import splits as splits_mod  # noqa: E402
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from freeway_direction import direction  # noqa: E402

W = work_root()
FIG = W / 'demos' / 'limits' / 'fig'
METHOD = 'ours_gpu_tri_comb_lv2o3'
# key -> run, map split, figure stem, heading name, expected (found, queries), margin of the whole-route window (m)
SPLITS = {'gs': ('lv-ho-gs-test', 'outbound', 'boreas', 'Boreas Glen Shields test split', (3822, 4442), 150.0),
          'fw': ('lv-ho-fw', 'freeway', 'freeway', 'Boreas RT freeway split', (8500, 16647), 400.0)}
TILE, CELL = 100.0, 0.5
N = int(TILE / CELL)
ZOOM = 400.0
MISS_SCALE = {'gs': 1.6, 'fw': 1.0}                               # missed marker size against found
GREEN, RED, LINE = '#1fb84f', '#ff2020', '#0a2d9c'
# freeway direction -> (marker in the zooms, size factor, name in the zoom legend, name in the whole-route heading)
DIRS = {'same': ('o', 1.0, 'same direction', 'same direction as the map drive'),
        'opposite': ('^', 1.4, 'opposite direction', 'opposite direction to the map drive')}
FW_AXES_W = 6.6                                                    # whole-route freeway axes width (in): ~10 m per pixel


# ---- backdrop -------------------------------------------------------------------------------------------------
def tile_hist(p: np.ndarray, key) -> np.ndarray:
    ij = np.clip(np.floor((p[:, :2] - np.asarray(key, float) * TILE) / CELL).astype(np.int64), 0, N - 1)
    return np.bincount(ij[:, 0] * N + ij[:, 1], minlength=N * N).reshape(N, N)        # [ix, iy]


def density(split: str) -> dict:
    """{(i, j): counts (N x N, [ix, iy]) of the 100 m tile i, j} of the dense map of the split (cached)."""
    cache = FIG / f'density_{split}_c{CELL:g}.npz'
    if cache.exists():
        z = np.load(cache)
        return {tuple(int(v) for v in k): h for k, h in zip(z['keys'], z['counts'])}
    d = W / 'dense_map' / split
    tiles = {}
    if (d / 'tiles').is_dir():                                    # tiled dense map: one file per 100 m tile
        for f in sorted((d / 'tiles').glob('*.npy')):
            key = tuple(int(v) for v in f.stem.split('_'))
            tiles[key] = tile_hist(np.load(f), key)
    else:                                                         # one file, 0.25 m voxels
        p = np.load(d / 'points_0.25.npy', mmap_mode='r')
        for s in range(0, len(p), 4_000_000):
            q = np.asarray(p[s:s + 4_000_000])
            keys = np.floor(q[:, :2] / TILE).astype(np.int64)
            uk, inv = np.unique(keys, axis=0, return_inverse=True)
            inv = inv.ravel()
            o = np.argsort(inv, kind='stable')
            cuts = np.searchsorted(inv[o], np.arange(len(uk) + 1))
            for j, key in enumerate(map(tuple, uk.tolist())):
                h = tile_hist(q[o[cuts[j]:cuts[j + 1]]], key)
                tiles[key] = tiles[key] + h if key in tiles else h
    info = json.loads((d / 'info.json').read_text())
    keys = np.array(sorted(tiles), np.int32)
    counts = np.stack([np.minimum(tiles[tuple(k)], 65535).astype(np.uint16) for k in keys.tolist()])
    FIG.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, keys=keys, counts=counts, cell=CELL, tile=TILE, scans=info['scans'],
                        points=info['points'])
    print(f'density {split}: {len(keys)} tiles from {info["points"] / 1e6:.1f} M points of {info["scans"]} scans -> {cache}')
    return {tuple(k): c for k, c in zip(keys.tolist(), counts)}


def render(tiles: dict, box, k: int):
    """Counts summed over k x k cells (cell CELL * k) over the tiles that meet the box; (image rows = north, extent)."""
    assert N % k == 0
    n = N // k
    i0, j0 = int(np.floor(box[0] / TILE)), int(np.floor(box[1] / TILE))
    i1, j1 = int(np.floor(box[2] / TILE)), int(np.floor(box[3] / TILE))
    img = np.zeros(((j1 - j0 + 1) * n, (i1 - i0 + 1) * n), np.float32)
    for (i, j), h in tiles.items():
        if i0 <= i <= i1 and j0 <= j <= j1:
            img[(j - j0) * n:(j - j0 + 1) * n, (i - i0) * n:(i - i0 + 1) * n] = \
                h.reshape(n, k, n, k).sum((1, 3)).T
    return img, (i0 * TILE, (i1 + 1) * TILE, j0 * TILE, (j1 + 1) * TILE)


def ax_img(ax, img, ext, gain=1.6):
    """Log grey scale, empty cells white; a larger ``gain`` gives a lighter image."""
    nz = img[img > 0]
    cmap = plt.get_cmap('Greys').copy()
    cmap.set_bad('white')
    ax.imshow(np.ma.masked_equal(img, 0), origin='lower', extent=ext, cmap=cmap, interpolation='nearest',
              norm=LogNorm(vmin=max(1.0, float(np.percentile(nz, 1))), vmax=float(np.percentile(nz, 99.7)) * gain),
              zorder=1)


# ---- results --------------------------------------------------------------------------------------------------
def queries(key: str) -> pd.DataFrame:
    run, _, _, _, (n_found, n_all), _ = SPLITS[key]
    t = pd.read_csv(W / 'demos' / 'limits' / 'tables' / f'{run}-perquery.csv')
    rows = [json.loads(s) for s in (W / 'runs' / run / 'results' / f'{METHOD}.jsonl').read_text().splitlines()
            if s.strip()]
    gt = {r['uid']: np.asarray(r['gt'], float).reshape(4, 4)[:2, 3] for r in rows}
    t['x'] = [gt[u][0] for u in t.uid]
    t['y'] = [gt[u][1] for u in t.uid]
    te, re_ = t.te_obj.to_numpy(float), t.re_obj.to_numpy(float)
    found = (te <= 2.0) & (re_ <= 5.0)
    wrong = te > 15.0                                             # NaN (no answer) gives False
    t['cls'] = np.where(found, 'found', np.where(wrong, 'wrong', 'missed'))
    same = ((t.cls == 'found') == (t.cls_obj == 'found')) & ((t.cls == 'wrong') == (t.cls_obj == 'wrong'))
    assert same.all(), 'recomputed classes differ from cls_obj'
    got = (int(found.sum()), len(t))
    if got != (n_found, n_all):
        raise SystemExit(f'{run}: {got[0]} found of {got[1]}, expected {n_found} of {n_all}: stop')
    print(f'{run}: {got[0]} found of {got[1]}, missed {int((t.cls == "missed").sum())} '
          f'(near {int((t.cls_obj == "near").sum())}), wrong place {int(wrong.sum())}')
    return t


def markers(ax, q: pd.DataFrame, size: float, lw: float, miss_scale: float = 1.0):
    """Found first, missed on top, wrong place on top of all; the legend labels carry the counts drawn.
    ``miss_scale`` > 1 enlarges the missed markers where they are few (Glen Shields: 5 of 3,827)."""
    for cls, colour, z, f in (('found', GREEN, 3, 1.0), ('missed', RED, 4, miss_scale)):
        s = q[q.cls == cls]
        ax.scatter(s.x, s.y, s=size * f, c=colour, edgecolors='black', linewidths=lw, zorder=z, label=f'{cls} ({len(s)})')
    s = q[q.cls == 'wrong']
    if len(s):
        ax.scatter(s.x, s.y, s=size * 2, marker='x', c='black', linewidths=1.2, zorder=5, label=f'wrong place ({len(s)})')


def markers_dir(ax, q: pd.DataFrame, size: float, lw: float):
    """Freeway zooms: both directions, circle = same direction, triangle = opposite direction; green = found, red =
    missed; four legend entries with the counts drawn (wrong place on top, if any)."""
    for dn, (mk, f, lab, _) in DIRS.items():
        for cls, colour, z in (('found', GREEN, 3), ('missed', RED, 4)):
            s = q[(q.direction == dn) & (q.cls == cls)]
            ax.scatter(s.x, s.y, s=size * f, marker=mk, c=colour, edgecolors='black', linewidths=lw, zorder=z,
                       label=f'{lab}, {cls} ({len(s)})')
    s = q[q.cls == 'wrong']
    if len(s):
        ax.scatter(s.x, s.y, s=size * 2, marker='x', c='black', linewidths=1.2, zorder=5, label=f'wrong place ({len(s)})')


def drive(m: pd.DataFrame) -> np.ndarray:
    """(2, n) line of the map keyframes, broken where two keyframes in a row are more than 10 m apart (the outbound
    map leaves out the return leg)."""
    xy = m[['x', 'y']].to_numpy(float)
    cut = np.flatnonzero(np.hypot(*np.diff(xy, axis=0).T) > 10.0) + 1
    return np.insert(xy, cut, np.nan, axis=0).T


def inside(q, box):
    return q[(q.x >= box[0]) & (q.x <= box[2]) & (q.y >= box[1]) & (q.y <= box[3])]


def save(fig, ax, title, path, ncol=4, markerscale=1.5, order=None):
    """``order``: legend entries in this order of drawing (the rest after them); columns are filled top down."""
    fig.tight_layout()
    ah = ax.get_position().height * fig.get_figheight()           # axes height (in): legend 0.45 in below the axes
    h, lab = ax.get_legend_handles_labels()
    idx = list(order or []) + [i for i in range(len(h)) if i not in (order or [])]
    ax.legend([h[i] for i in idx], [lab[i] for i in idx], loc='upper center', bbox_to_anchor=(0.5, -0.45 / ah),
              ncol=ncol, fontsize=9, frameon=False, markerscale=markerscale)
    fig.suptitle(title, y=ax.get_position().y1 + 0.1 / fig.get_figheight(), va='bottom')   # 0.1 in above the axes
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('wrote', path)


def window(key, m):
    margin = SPLITS[key][5]
    lo, hi = m[['x', 'y']].min().to_numpy() - margin, m[['x', 'y']].max().to_numpy() + margin
    return lo, hi


def whole(key, q, m, tiles, part=None):
    """Whole route; ``part`` (freeway) = 'same' / 'opposite': only the scans of that direction, written to
    `<stem>_found_map_<part>.png`."""
    _, _, stem, name, _, _ = SPLITS[key]
    lo, hi = window(key, m)
    box = (lo[0], lo[1], hi[0], hi[1])
    big = (hi - lo).max() > 20_000
    s = 1000.0                                                    # axes in km
    qi = inside(q, box)
    if part is None:
        k = 40 if big else 2                                      # cell 20 m (freeway) or 1 m (Glen Shields)
        aw = 5.2 if big else 9.0                                  # axes width (in)
        qd, z_line, path = qi, 6, FIG / f'{stem}_found_map.png'
        # freeway: small markers without an edge (an edge darkens markers of 2 pixels)
        size, lw, ms = (7.0 if big else 9.0), (0.0 if big else 0.3), 1.5
        title = f'{name}: LiDAR scans found on the map'
    else:
        # one direction: cell 10 m, about 10 m per pixel at 150 dpi, markers of about 5 pixels (50 m) without an
        # edge, the map drive under the markers; missed on top of found; a lighter backdrop
        k, aw = 20, FW_AXES_W
        qd, z_line, path = qi[qi.direction == part], 2, FIG / f'{stem}_found_map_{part}.png'
        size, lw, ms = 5.8, 0.0, 2.5
        title = f'{name}, {DIRS[part][3]}: LiDAR scans found on the map'
    fig, ax = plt.subplots(figsize=(aw + 1.2, aw * (hi - lo)[1] / (hi - lo)[0] + 1.6))
    img, ext = render(tiles, box, k)
    ax_img(ax, img, [e / s for e in ext], (6.0 if part is None else 12.0) if big else 1.6)
    if part is not None:
        ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.plot(*drive(m) / s, c=LINE, lw=0.6, zorder=z_line, label='map drive')
    markers(ax, qd.assign(x=qd.x / s, y=qd.y / s), size, lw, MISS_SCALE[key])
    ax.set_xlim(lo[0] / s, hi[0] / s)
    ax.set_ylim(lo[1] / s, hi[1] / s)
    ax.set_aspect('equal')
    ax.set_xlabel('east (km)')
    ax.set_ylabel('north (km)')
    save(fig, ax, title, path, markerscale=ms)
    if part is not None:
        print(f'  {part}: {len(qd)} scans drawn, found {int((qd.cls == "found").sum())}, missed '
              f'{int((qd.cls == "missed").sum())}, wrong place {int((qd.cls == "wrong").sum())}; outside the window '
              f'{int((q.direction == part).sum()) - len(qd)}')
    return qi


def zoom_box(q, m, c):
    """ZOOM square at ``c``, cut down to the map drive and the queries inside it plus 50 m (the dense map reaches
    80 m) on each side, so that no wide empty band is drawn."""
    h = ZOOM / 2
    box = np.array([c[0] - h, c[1] - h, c[0] + h, c[1] + h])
    xy = np.r_[inside(m, box)[['x', 'y']].to_numpy(), inside(q, box)[['x', 'y']].to_numpy()]
    lo, hi = np.maximum(box[:2], xy.min(0) - 50.0), np.minimum(box[2:], xy.max(0) + 50.0)
    return tuple(np.r_[lo, hi])


def zoom(key, q, m, tiles, c, idx):
    _, _, stem, name, _, _ = SPLITS[key]
    box = zoom_box(q, m, c)
    qi = inside(q, box)
    aw = 9.0
    fig, ax = plt.subplots(figsize=(aw + 1.2, aw * (box[3] - box[1]) / (box[2] - box[0]) + 1.4))
    img, ext = render(tiles, box, 1)
    ax_img(ax, img, ext)
    # freeway: the map drive under the markers (the same-direction scans lie on it)
    ax.plot(*drive(m), c=LINE, lw=1.1, zorder=2 if key == 'fw' else 6, label='map drive')
    if key == 'fw':                                               # both directions, other drives not drawn
        markers_dir(ax, qi, 34.0, 0.6)
    else:
        markers(ax, qi, 34.0, 0.6, MISS_SCALE[key])
    ax.set_xlim(box[0], box[2])
    ax.set_ylim(box[1], box[3])
    ax.set_aspect('equal')
    ax.set_xlabel('east (m)')
    ax.set_ylabel('north (m)')
    # freeway legend: column 1 found, column 2 missed (rows: same, opposite direction), column 3 map drive
    save(fig, ax, f'{name}: LiDAR scans found on the map, zoom {idx}', FIG / f'{stem}_found_map_zoom{idx}.png',
         ncol=3 if key == 'fw' else 4, order=[1, 3, 2, 4, 0] if key == 'fw' else None)
    print(f'  zoom {idx} box ({box[0]:.0f}, {box[1]:.0f}) - ({box[2]:.0f}, {box[3]:.0f}): by set and class',
          qi.groupby(['set', 'cls']).size().to_dict())
    if key == 'fw':
        print('    by direction and class', qi.groupby(['direction', 'cls']).size().to_dict())


def in_square(pts: np.ndarray, c) -> np.ndarray:
    return pts[np.all(np.abs(pts - c) <= ZOOM / 2, axis=1)]


def densest(pts: np.ndarray, score=None) -> np.ndarray:
    """Centre of the ZOOM square, placed at one of ``pts``, with the largest score (default: the number of ``pts``
    in it); returned as the middle of the box of the ``pts`` in that square."""
    if score is None:
        tr = cKDTree(pts)
        score = np.array([len(tr.query_ball_point(p, ZOOM / 2, p=np.inf)) for p in pts])
    c = pts[int(np.argmax(score))]
    s = in_square(pts, c)
    return 0.5 * (s.min(0) + s.max(0))


def zoom_centres(key, q):
    miss = q[q.cls != 'found']
    if key == 'gs':                                               # the most misses; the second at least 300 m away
        c1 = densest(miss[['x', 'y']].to_numpy())
        far = miss[np.hypot(miss.x - c1[0], miss.y - c1[1]) > 300.0]
        return [c1] + ([densest(far[['x', 'y']].to_numpy())] if len(far) >= 2 else [])
    # freeway: 1. the most misses of the same-direction set FA; 2. the other carriageway (FC) found and missed in
    # equal parts (largest min(found, missed) of FC in the square), at least 2 km from zoom 1
    c1 = densest(miss[miss.set == 'FA'][['x', 'y']].to_numpy())
    fc = q[(q.set == 'FC') & (np.hypot(q.x - c1[0], q.y - c1[1]) > 2000.0)]
    p, f = fc[['x', 'y']].to_numpy(), (fc.cls == 'found').to_numpy()
    tf, tm = cKDTree(p[f]), cKDTree(p[~f])
    score = np.array([min(len(tf.query_ball_point(x, ZOOM / 2, p=np.inf)), len(tm.query_ball_point(x, ZOOM / 2, p=np.inf)))
                      for x in p])
    return [c1, densest(p, score)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('which', nargs='*', default=['gs', 'fw'], choices=['gs', 'fw'])
    a = ap.parse_args()
    for key in a.which:
        run, split = SPLITS[key][:2]
        q = queries(key)
        m = splits_mod.load_map(split)
        tiles = density(split)
        if key == 'fw':                                           # direction per scan, from the heading (`yaw`)
            yaw = pd.read_csv(W / 'runs' / run / 'queries.csv', usecols=['uid', 'yaw'])
            q = q.merge(yaw, on='uid', how='left', validate='one_to_one')
            q = q.join(direction(q, m)[['direction']])
            print('  scans by direction and class', q.groupby(['direction', 'cls']).size().to_dict())
            qi = [whole(key, q, m, tiles, part) for part in DIRS][0]
        else:
            qi = whole(key, q, m, tiles)
        print(f'  whole route: {len(qi)} of {len(q)} queries in the window; outside by set and class',
              q[~q.uid.isin(qi.uid)].groupby(['set', 'cls']).size().to_dict())
        for idx, c in enumerate(zoom_centres(key, qi), 1):        # misses within the map window only
            zoom(key, q, m, tiles, c, idx)


if __name__ == '__main__':
    main()
