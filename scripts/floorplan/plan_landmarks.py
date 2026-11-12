"""Item F1: plan landmarks of one floor, automatically, from the binary plan mask (no windows).

The mask is the DXF (main walls and columns) rasterised at 0.01 m per pixel in the plan frame (origin at the
bottom-left pixel). The DXF itself has another origin; the mask is used because it is already in the
ground-truth frame.

Steps: walls/columns = black pixels; closing with a small kernel (joins the hollow window-frame outlines of
the facade columns to their column), holes filled, blobs below ``min_area`` dropped; each blob outline is
approximated by a polygon (tolerance ``eps``); a vertex whose outline turns by more than ``turn_deg`` is a
landmark. Kinds:
- 0 corner: a vertex of a wall blob;
- 1 wall end: a short end edge (< ``end_len``) between two convex vertices of a wall blob, replaced by its
  midpoint;
- 2 column corner: a vertex of a compact blob (column);
- 3 column centre: the centroid of a compact blob.
Landmarks linked by pairs closer than ``merge`` are merged into their centroid (one landmark per small
structure; the image cannot resolve finer detail).

    env -u PYTHONPATH uv run python scripts/floorplan/plan_landmarks.py 1 2
writes ``data/work/demos/floorplan/map_floor_<F>.npz`` and a figure ``figs/plan_landmarks_floor_<F>.png``.
"""
from __future__ import annotations

import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree

from common import DATA, MASK_NAME, PLAN_RES, WORK

KINDS = ['corner', 'wall_end', 'column_corner', 'column_centre']


def mask_path(floor: str):
    return DATA / f'floorplans/binary_masks/masks_no-window/BuchsIT_{MASK_NAME[floor]}_mask_nowindows.png'


def plan_image_path(floor: str):
    return DATA / f'floorplans/png_format/floor_{floor}.png'


def load_occupancy(floor: str, close_px: int = 9, min_area: float = 0.03):
    m = cv2.imread(str(mask_path(floor)), cv2.IMREAD_GRAYSCALE)
    occ = (m < 128).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (close_px, close_px))
    occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, k)
    # fill holes: draw the outer contours filled
    cnts, _ = cv2.findContours(occ, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(occ)
    keep = [c for c in cnts if cv2.contourArea(c) * PLAN_RES ** 2 >= min_area]
    cv2.drawContours(filled, keep, -1, 1, thickness=cv2.FILLED)
    return filled, m.shape


def px_to_m(p, H):
    """Pixel (col, row) -> plan metres (x right, y up, origin at the bottom-left pixel)."""
    p = np.asarray(p, float)
    return np.stack([(p[..., 0] + 0.5) * PLAN_RES, (H - p[..., 1] - 0.5) * PLAN_RES], -1)


def extract(floor: str, eps: float = 0.04, turn_deg: float = 30.0, end_len: float = 0.35,
            column_max_area: float = 2.5, column_max_aspect: float = 3.0, merge: float = 0.25):
    occ, (H, W) = load_occupancy(floor)
    cnts, _ = cv2.findContours(occ, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts, kinds, blob = [], [], []
    polys = []
    for b, c in enumerate(cnts):
        area = cv2.contourArea(c) * PLAN_RES ** 2
        (cx, cy), (w, h), _ = cv2.minAreaRect(c)
        aspect = max(w, h) / max(min(w, h), 1)
        column = area <= column_max_area and aspect <= column_max_aspect
        poly = cv2.approxPolyDP(c, eps / PLAN_RES, True)[:, 0, :].astype(float)
        P = px_to_m(poly, H)
        polys.append(P)
        n = len(P)
        if n < 3:
            continue
        # turn angle and convexity per vertex (outline orientation from the signed area)
        e_in = P - np.roll(P, 1, 0)
        e_out = np.roll(P, -1, 0) - P
        ang = np.degrees(np.arctan2(e_in[:, 0] * e_out[:, 1] - e_in[:, 1] * e_out[:, 0],
                                    (e_in * e_out).sum(1)))
        sgn = np.sign(0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))
        convex = ang * sgn > 0
        turn = np.abs(ang) > turn_deg
        used = np.zeros(n, bool)
        if not column:
            for i in range(n):   # short end edges i -> i+1 between two convex turning vertices
                j = (i + 1) % n
                if turn[i] and turn[j] and convex[i] and convex[j] and np.linalg.norm(P[j] - P[i]) < end_len \
                        and not used[i] and not used[j]:
                    pts.append(0.5 * (P[i] + P[j])); kinds.append(1); blob.append(b)
                    used[i] = used[j] = True
        for i in range(n):
            if turn[i] and not used[i]:
                pts.append(P[i]); kinds.append(2 if column else 0); blob.append(b)
        if column:
            M = cv2.moments(c)
            pts.append(px_to_m([M['m10'] / M['m00'], M['m01'] / M['m00']], H)); kinds.append(3); blob.append(b)
    x = np.array(pts)
    kind = np.array(kinds)
    blob = np.array(blob)
    # merge clusters: landmarks linked by pairs closer than `merge` become one (centroid; kind of the most
    # frequent member, ties to the lowest kind)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    pr = np.array(sorted(cKDTree(x).query_pairs(merge)), int).reshape(-1, 2)
    A = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(x), len(x)))
    nc, lab = connected_components(A, directed=False)
    xm = np.array([x[lab == c].mean(0) for c in range(nc)])
    km = np.array([np.bincount(kind[lab == c], minlength=4).argmax() for c in range(nc)])
    bm = np.array([blob[lab == c][0] for c in range(nc)])
    x, kind, blob = xm, km, bm
    keep = np.ones(len(x), bool)
    return dict(x=x[keep], kind=kind[keep], blob=blob[keep], polys=polys, H=H, W=W, occ=occ)


TYPES = ['column_centre', 'facade_jamb', 'wall_corner_or_end', 'interior_column_corner']


def facade_flags(L: dict, close_m: float = 4.0, near_m: float = 1.5) -> np.ndarray:
    """True for landmarks of column blobs whose centre is within ``near_m`` of the outside of the building
    (footprint = occupancy closed with a ``close_m`` kernel, holes filled)."""
    from scipy import ndimage
    occ = L['occ']
    H, W = occ.shape
    k = int(close_m / PLAN_RES / 4) | 1
    small = cv2.resize(occ, (W // 4, H // 4), interpolation=cv2.INTER_AREA) > 0
    closed = cv2.morphologyEx(small.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fill = np.zeros_like(closed)
    cv2.drawContours(fill, cnts, -1, 1, cv2.FILLED)
    dist = ndimage.distance_transform_edt(fill > 0) * PLAN_RES * 4          # metres to the outside
    centre = {}
    for b in np.unique(L['blob']):
        sel = (L['blob'] == b) & (L['kind'] == 3)
        if sel.any():
            centre[b] = L['x'][sel][0]
    out = np.zeros(len(L['x']), bool)
    for i, (b, k_) in enumerate(zip(L['blob'], L['kind'])):
        if k_ in (2, 3) and b in centre:
            c = centre[b]
            r = int((H - c[1] / PLAN_RES) / 4)
            cc = int(c[0] / PLAN_RES / 4)
            out[i] = dist[np.clip(r, 0, dist.shape[0] - 1), np.clip(cc, 0, dist.shape[1] - 1)] < near_m
    return out


def plan_types(kind: np.ndarray, facade: np.ndarray) -> np.ndarray:
    """Typed class shared with the image front-end: 0 column centre, 1 facade jamb (corner of a facade column),
    2 wall corner or wall end, 3 interior column corner."""
    t = np.full(len(kind), 2)
    t[kind == 3] = 0
    t[(kind == 2) & facade] = 1
    t[(kind == 2) & ~facade] = 3
    return t


def save_map(floor: str, L: dict):
    out = WORK / f'map_floor_{floor}.npz'
    ext = np.array([0.0, L['W'] * PLAN_RES, 0.0, L['H'] * PLAN_RES])
    fac = facade_flags(L)
    np.savez(out, x=L['x'], kind=L['kind'], blob=L['blob'], kind_names=np.array(KINDS), facade=fac,
             type=plan_types(L['kind'], fac), type_names=np.array(TYPES),
             bg_image=str(plan_image_path(floor)), bg_mask=str(mask_path(floor)), bg_extent=ext)
    return out


def figure(floor: str, L: dict):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ext = [0, L['W'] * PLAN_RES, 0, L['H'] * PLAN_RES]
    m = cv2.imread(str(mask_path(floor)), cv2.IMREAD_GRAYSCALE)
    fig, ax = plt.subplots(figsize=(16, 9.5))
    ax.imshow(m[::2, ::2], cmap='gray', extent=ext, alpha=0.6)
    cols = ['tab:red', 'tab:orange', 'tab:blue', 'tab:green']
    for k, name in enumerate(KINDS):
        s = L['kind'] == k
        ax.plot(L['x'][s, 0], L['x'][s, 1], '.', ms=5, color=cols[k], label=f'{name} ({s.sum()})')
    occ = L['x'][:, 0] > 0
    ax.set_xlim(L['x'][occ, 0].min() - 2, L['x'][occ, 0].max() + 2)
    ax.set_ylim(L['x'][occ, 1].min() - 2, L['x'][occ, 1].max() + 2)
    ax.set_aspect('equal'); ax.legend(loc='upper right'); ax.set_title(f'floor {floor}: {len(L["x"])} plan landmarks')
    fig.tight_layout()
    p = WORK / 'figs' / f'plan_landmarks_floor_{floor}.png'
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


def main(floors):
    for f in floors:
        L = extract(f)
        out = save_map(f, L)
        p = figure(f, L)
        d, _ = cKDTree(L['x']).query(L['x'], k=2)
        print(f'floor {f}: {len(L["x"])} landmarks', {KINDS[k]: int((L["kind"] == k).sum()) for k in range(4)},
              f'nearest-neighbour spacing median {np.median(d[:, 1]):.2f} m, p10 {np.percentile(d[:, 1], 10):.2f}, '
              f'p90 {np.percentile(d[:, 1], 90):.2f}', out.name, p.name)
        M = np.load(out)
        print('   types', {TYPES[k]: int((M['type'] == k).sum()) for k in range(4)}, 'facade columns',
              int(((M['kind'] == 3) & M['facade']).sum()), 'of', int((M['kind'] == 3).sum()))


if __name__ == '__main__':
    main(sys.argv[1:] or ['1', '2'])
