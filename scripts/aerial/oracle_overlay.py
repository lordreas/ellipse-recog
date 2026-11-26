"""ORACLE truth check of a prepared sequence against the satellite tiles that are already on this machine.

For a few frames: the levelled drone image (true height above ground, 0.5 m per pixel) beside the satellite tiles
sampled in the same pixel grid at the true pose, and a checkerboard blend of both (figure). Per frame, the offset
of the satellite against the drone image is measured by normalised cross-correlation of the gradient magnitudes
inside a search window of +-``--search`` m (the median over the frames is the georeference shift of the tiles
against the truth, comparable to ``demos/aerial/sat/sat_shift.json`` of AMtown01). Uses the truth: evaluation and
diagnosis only. No tile is downloaded; missing tiles stay black.

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/oracle_overlay.py AMtown02 --n 40 --figs 4
Output: data/work/demos/aerial_datasets/oracle/<seq>_offsets.csv, <seq>_summary.json, fig/<seq>_overlay_<i>.jpg
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

from ellipse_recog.aerial import geo
from ellipse_recog.aerial import satellite as S
from ellipse_recog.aerial import uavscenes as U

OUT = '/home/leonard/git/ellipse-recog/data/work/demos/aerial_datasets/oracle'


def sample_tiles(cache: S.TileCache, E: np.ndarray, N: np.ndarray, origin) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear sample of the zoom-z tiles at ENU points (E, N arrays of one shape). Returns (image, valid)."""
    lat, lon, _ = geo.enu_to_geodetic(E.ravel(), N.ravel(), np.zeros(E.size), origin)
    px, py = geo.latlon_to_pixel(lat, lon, cache.z)
    px, py = px.reshape(E.shape), py.reshape(E.shape)
    tx0, ty0 = int(px.min() // 256), int(py.min() // 256)
    tx1, ty1 = int(px.max() // 256), int(py.max() // 256)
    big = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), np.uint8)
    have = np.zeros(big.shape[:2], np.uint8)
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            t = cache.get(tx, ty)
            if t is None:
                continue
            if t.shape[:2] != (256, 256):
                t = cv2.resize(t, (256, 256), interpolation=cv2.INTER_AREA)
            big[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = t
            have[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = 255
    mx = (px - tx0 * 256 - 0.5).astype(np.float32)
    my = (py - ty0 * 256 - 0.5).astype(np.float32)
    img = cv2.remap(big, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ok = cv2.remap(have, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return img, ok


def grad(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) if img.ndim == 3 else img.astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('seq')
    ap.add_argument('--n', type=int, default=40, help='frames (evenly spaced over the queries)')
    ap.add_argument('--figs', type=int, default=4)
    ap.add_argument('--gsd', type=float, default=0.5)
    ap.add_argument('--search', type=float, default=20.0)
    ap.add_argument('--tiles', default=str(S.STUDENT_ROOT))
    ap.add_argument('--source', default='google_sat')
    ap.add_argument('--z', type=int, default=19)
    a = ap.parse_args()
    F = U.SeqFrames(a.seq)
    cache = S.TileCache(a.source, a.z, root=__import__('pathlib').Path(a.tiles), size=256)
    qs = F.queries()
    pick = qs[np.linspace(0, len(qs) - 1, min(a.n, len(qs))).astype(int)]
    os.makedirs(f'{OUT}/fig', exist_ok=True)
    rows = []
    fig_at = set(pick[np.linspace(0, len(pick) - 1, a.figs).astype(int)]) if a.figs else set()
    m = int(round(a.search / a.gsd))
    for i in pick:
        H = float(F.agl[i])
        img, valid, nad = F.query_image(int(i), None, a.gsd, H)
        R, t, s = F.true_similarity(int(i), None, H)
        h, w = img.shape[:2]
        # drone pixel grid extended by the search margin -> ENU at the true pose
        u, v = np.meshgrid(np.arange(-m, w + m, dtype=float), np.arange(-m, h + m, dtype=float))
        q = np.stack([(u - nad[0]) * a.gsd, -(v - nad[1]) * a.gsd], -1)
        p = q @ (s * R).T + t
        sat, sok = sample_tiles(cache, p[..., 0], p[..., 1], F.origin)
        if sok.mean() < 0.5:
            rows.append((int(i), np.nan, np.nan, np.nan, np.nan, float(sok.mean())))
            continue
        gd, gs = grad(img), grad(sat)
        # central part of the drone image as template (the levelled image has empty corners)
        y0, y1, x0, x1 = int(0.2 * h), int(0.8 * h), int(0.2 * w), int(0.8 * w)
        tmpl = gd[y0:y1, x0:x1]
        res = cv2.matchTemplate(gs[y0:y1 + 2 * m, x0:x1 + 2 * m], tmpl, cv2.TM_CCOEFF_NORMED)
        _, peak, _, loc = cv2.minMaxLoc(res)
        r2 = res.copy()
        cv2.circle(r2, loc, 6, -1.0, -1)
        second = float(r2.max())
        du, dv = loc[0] - m, loc[1] - m          # drone pixel (x, y) matches satellite pixel (x + du, y + dv)
        dq = np.array([du * a.gsd, -dv * a.gsd])
        d_en = (s * R) @ dq                       # satellite position minus drone position of the same ground point
        rows.append((int(i), float(d_en[0]), float(d_en[1]), float(peak), float(second), float(sok.mean())))
        if i in fig_at:
            sat0 = sat[m:m + h, m:m + w]
            blend = img.copy()
            cb = ((np.arange(h)[:, None] // 40 + np.arange(w)[None, :] // 40) % 2).astype(bool)
            blend[cb] = sat0[cb]
            fig = np.concatenate([img, sat0, blend], 1)
            cv2.putText(fig, f'{a.seq} frame {i}  H {H:.0f} m  offset sat-drone E {d_en[0]:+.1f} N {d_en[1]:+.1f} m  ncc {peak:.2f}/{second:.2f}',
                        (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(f'{OUT}/fig/{a.seq}_overlay_{i}.jpg', fig, [cv2.IMWRITE_JPEG_QUALITY, 85])
    r = np.array(rows, float)
    np.savetxt(f'{OUT}/{a.seq}_offsets.csv', r, delimiter=',', fmt='%.3f',
               header='frame,d_east,d_north,ncc_peak,ncc_second,tile_cover', comments='')
    conf = np.isfinite(r[:, 1]) & (r[:, 3] > 0.25) & (r[:, 3] > 1.2 * r[:, 4])
    d = r[conf, 1:3]
    S_ = dict(seq=a.seq, frames=len(r), with_tiles=int(np.isfinite(r[:, 1]).sum()), confident=int(conf.sum()),
              median_offset_en=np.median(d, 0).round(2).tolist() if len(d) else None,
              spread_median_m=float(np.median(np.linalg.norm(d - np.median(d, 0), axis=1))) if len(d) else None,
              within_3m_of_median=int((np.linalg.norm(d - np.median(d, 0), axis=1) < 3).sum()) if len(d) else 0,
              rule='confident: NCC peak > 0.25 and > 1.2 x second peak (6 px away); offset = satellite - drone')
    json.dump(S_, open(f'{OUT}/{a.seq}_summary.json', 'w'), indent=1)
    print(json.dumps(S_))


if __name__ == '__main__':
    main()
