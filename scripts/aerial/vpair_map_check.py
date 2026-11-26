"""ORACLE checks of the VPAIR map (``aerial/vpair_map``) on the EVEN segments only (the odd segments are locked for
the final report: no image, render or pose of an odd segment is read here). Truth side: evaluation and diagnosis only.

Per query of an even segment (``VpairFrames.queries()``, every 9th image):
(a) query - map: the levelled query (truth tilt, true height above ground, 0.5 m per pixel) against the map sampled
    in the same pixel grid at the true pose, turned by -3..3 deg (1 deg steps); normalised cross-correlation of the
    gradient magnitudes within +-``--search`` m. Offset = map position minus truth position of the same ground point
    (east, north): the georeference shift of the map against the truth (as ``demos/aerial/sat/sat_shift.json``).
(b) render - map: the dataset's own nadir render (north-up, Geobasis NRW orthophotos of 2019-2021, flat ground at the
    central depth) at the query position against a north-up raster of the map, turn -4..4 deg in 0.5 deg steps.
(c) query - render: as (a) with the render instead of the map (the check of docs/aerial_datasets.md section 4).
Also the expected part of (a) from the projection of the local frame: the map maps (E, N) through the tangent plane at
height 0, the levelled query puts the ground at its own height in the frame; ``proj`` = that difference.

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/vpair_map_check.py --figs 6
Output: data/work/demos/aerial_datasets/oracle/vpair_map_check.csv, vpair_map_check.json, vpair_map_shift.json,
fig/vpair_map_overlay_<i>.jpg, fig/vpair_map_render_<i>.jpg
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys

import cv2
import numpy as np

from ellipse_recog.aerial import camera as C
from ellipse_recog.aerial import geo
from ellipse_recog.aerial import vpair as V
from ellipse_recog.aerial import vpair_map as VM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oracle_overlay import grad, sample_tiles  # noqa: E402

OUT = '/home/leonard/git/ellipse-recog/data/work/demos/aerial_datasets/oracle'
EVEN = (0, 2, 4, 6, 8, 10)


def match(big: np.ndarray, small: np.ndarray, m: int):
    """NCC of gradient magnitudes of ``small`` (central 60%) inside ``big`` (same grid + m px margin)."""
    h, w = small.shape[:2]
    y0, y1, x0, x1 = int(0.2 * h), int(0.8 * h), int(0.2 * w), int(0.8 * w)
    res = cv2.matchTemplate(grad(big)[y0:y1 + 2 * m, x0:x1 + 2 * m], grad(small)[y0:y1, x0:x1], cv2.TM_CCOEFF_NORMED)
    _, pk, _, loc = cv2.minMaxLoc(res)
    r2 = res.copy()
    cv2.circle(r2, loc, 6, -1.0, -1)
    return pk, float(r2.max()), loc[0] - m, loc[1] - m


def query_vs_map(F, cache, i, gsd, srch, turns):
    """(peak, second, turn, d_east, d_north, cover, image, map patch) of the best turn; offset = map - truth."""
    H = float(F.agl[i])
    img, valid, nad = F.query_image(int(i), None, gsd, H)
    R0, t, s = F.true_similarity(int(i), None, H)
    h, w = img.shape[:2]
    m = int(round(srch / gsd))
    u, v = np.meshgrid(np.arange(-m, w + m, dtype=float), np.arange(-m, h + m, dtype=float))
    q = np.stack([(u - nad[0]) * gsd, -(v - nad[1]) * gsd], -1)
    best = None
    for turn in turns:
        R = C.rot2(math.radians(turn)) @ R0
        p = q @ (s * R).T + t
        sat, sok = sample_tiles(cache, p[..., 0], p[..., 1], VM.ORIGIN)
        if sok.mean() < 0.5:
            return None
        pk, sec, du, dv = match(sat, img, m)
        if best is None or pk > best[0]:
            d_en = (s * R) @ np.array([du * gsd, -dv * gsd])
            best = (pk, sec, turn, float(d_en[0]), float(d_en[1]), float(sok.mean()), img, sat[m:m + h, m:m + w])
    return best


def north_up_query(F, i, half, gsd):
    H = float(F.agl[i])
    img, valid, nad = F.query_image(int(i), None, 0.5, H)
    R, t, s = F.true_similarity(int(i), None, H)
    n = int(round(2 * half / gsd))
    e = -half + (np.arange(n) + 0.5) * gsd
    E, N = np.meshgrid(e, -e)
    q = (np.stack([E, N], -1).reshape(-1, 2) @ R) / s
    uv = C.query_to_pixels(q, nad, 0.5).reshape(n, n, 2).astype(np.float32)
    return cv2.remap(img, uv[..., 0], uv[..., 1], cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def north_up_ref(ref, depth, half, gsd, turn_deg=0.0):
    """North-up patch of the render (nadir, north-up, camera K), flat ground at the central depth, turned by turn_deg
    (counter-clockwise: the render's grid north is turned by turn_deg from true north)."""
    h, w = ref.shape[:2]
    d = float(np.median(depth[int(0.4 * h):int(0.6 * h), int(0.4 * w):int(0.6 * w)]))
    n = int(round(2 * half / gsd))
    e = -half + (np.arange(n) + 0.5) * gsd
    E, N = np.meshgrid(e, -e)
    a = math.radians(turn_deg)
    Er, Nr = math.cos(a) * E + math.sin(a) * N, -math.sin(a) * E + math.cos(a) * N
    u = (Er * V.K[0, 0] / d + V.K[0, 2]).astype(np.float32)
    v = (-Nr * V.K[1, 1] / d + V.K[1, 2]).astype(np.float32)
    return cv2.remap(ref, u, v, cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def projection_term(F, i):
    """Map position minus truth position of the ground point under the camera from the frame projection alone."""
    return VM.projection_offset(F.enu[i], F.agl[i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gsd', type=float, default=0.5)
    ap.add_argument('--search', type=float, default=30.0)
    ap.add_argument('--figs', type=int, default=6)
    ap.add_argument('--every', type=int, default=1, help='every k-th even-segment query')
    ap.add_argument('--segments', type=int, nargs='*', default=list(EVEN), help='even segments only')
    ap.add_argument('--tag', default='', help='suffix of the output files (tests)')
    a = ap.parse_args()
    if any(s not in EVEN for s in a.segments):
        sys.exit('only even segments (the odd ones are locked)')
    F = V.VpairFrames()
    seg = F.z['segment']
    qs = F.queries()
    qs = qs[np.isin(seg[qs], a.segments)][::a.every]
    assert not np.isin(seg[qs], (1, 3, 5, 7, 9)).any()
    cache = VM.cache(size=256)
    zf = F._archive()
    os.makedirs(f'{OUT}/fig', exist_ok=True)
    fig_at = set(qs[np.linspace(0, len(qs) - 1, a.figs).astype(int)].tolist()) if a.figs else set()
    rows = []
    half, g1, s1 = 120.0, 1.0, 40.0
    m1 = int(s1 / g1)
    for k, i in enumerate(qs):
        i = int(i)
        r = query_vs_map(F, cache, i, a.gsd, a.search, range(-3, 4))
        if r is None:
            rows.append([i, seg[i]] + [np.nan] * 16)
            continue
        pk, sec, turn, de, dn, cov, img, sat0 = r
        # (b) render - map, (c) query - render, north-up at 1 m per pixel around the true position
        name = F.z['name'][i]
        ref = F.reference(i)
        dep = np.load(io.BytesIO(zf.read(f'reference_views/depth_{name[:-4]}.npy')))
        t = F.enu[i, :2]
        mp, mok = VM.raster(t[0] - half - s1, t[1] - half - s1, t[0] + half + s1, t[1] + half + s1, g1, cache)
        bb = None
        for turn_r in np.arange(-4.0, 4.01, 0.5):
            pr = north_up_ref(ref, dep, half, g1, turn_r)
            pkb, secb, du, dv = match(mp, pr, m1)
            if bb is None or pkb > bb[0]:
                bb = (pkb, secb, turn_r, -du * g1, dv * g1)      # render position minus map position = -(map - render)
        pr0 = north_up_ref(ref, dep, half + s1, g1, 0.0)
        pq = north_up_query(F, i, half, g1)
        pkc, secc, du, dv = match(pr0, pq, m1)
        pe, pn = projection_term(F, i)
        rows.append([i, seg[i], pk, sec, turn, de, dn, bb[0], bb[1], bb[2], bb[3], bb[4], pkc, secc, du * g1,
                     -dv * g1, pe, pn])
        if i in fig_at:
            h, w = img.shape[:2]
            cb = ((np.arange(h)[:, None] // 40 + np.arange(w)[None, :] // 40) % 2).astype(bool)
            bl = img.copy()
            bl[cb] = sat0[cb]
            cv2.imwrite(f'{OUT}/fig/vpair_map_overlay_{i}.jpg', np.concatenate([img, sat0, bl], 1),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            prt = north_up_ref(ref, dep, half, g1, 0.0)
            mp0 = mp[m1:m1 + prt.shape[0], m1:m1 + prt.shape[1]]
            cb = ((np.arange(prt.shape[0])[:, None] // 30 + np.arange(prt.shape[1])[None, :] // 30) % 2).astype(bool)
            bl = prt.copy()
            bl[cb] = mp0[cb]
            cv2.imwrite(f'{OUT}/fig/vpair_map_render_{i}.jpg', np.concatenate([prt, mp0, bl], 1),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
        if k % 20 == 0:
            print(f'{k}/{len(qs)} frame {i} seg {seg[i]}: map-truth ({de:+.1f}, {dn:+.1f}) m turn {turn} ncc {pk:.2f}; '
                  f'render-map ({bb[3]:+.1f}, {bb[4]:+.1f}) turn {bb[2]:+.1f}', flush=True)
    cols = ['index', 'segment', 'qm_ncc', 'qm_second', 'qm_turn_deg', 'qm_d_east', 'qm_d_north',
            'rm_ncc', 'rm_second', 'rm_turn_deg', 'rm_d_east', 'rm_d_north',
            'qr_ncc', 'qr_second', 'qr_d_east', 'qr_d_north', 'proj_east', 'proj_north']
    r = np.array(rows, float)
    np.savetxt(f'{OUT}/vpair_map_check{a.tag}.csv', r, delimiter=',', fmt='%.3f', header=','.join(cols), comments='')
    c = {k: r[:, j] for j, k in enumerate(cols)}

    def conf(p, s2):
        return np.isfinite(p) & (p > 0.2) & (p > 1.2 * s2)

    def stats(ok, de, dn, extra=None):
        if not ok.any():
            return dict(n=0)
        d = np.c_[de[ok], dn[ok]]
        med = np.median(d, 0)
        out = dict(n=int(ok.sum()), median_en=med.round(2).tolist(),
                   median_length_m=round(float(np.median(np.linalg.norm(d, axis=1))), 2),
                   spread_m=round(float(np.median(np.linalg.norm(d - med, axis=1))), 2),
                   p90_length_m=round(float(np.percentile(np.linalg.norm(d, axis=1), 90)), 2))
        if extra is not None:
            out.update(extra)
        return out
    rde, rdn = c['qm_d_east'] - c['proj_east'], c['qm_d_north'] - c['proj_north']
    okq, okr, okc = conf(c['qm_ncc'], c['qm_second']), conf(c['rm_ncc'], c['rm_second']), conf(c['qr_ncc'], c['qr_second'])
    res = dict(frames=len(r), segments=list(a.segments),
               rule='confident: NCC peak > 0.2 and > 1.2 x the second peak (6 px away)',
               query_minus_map=dict(meaning='map position minus truth position (east, north), m',
                                    all=stats(okq, c['qm_d_east'], c['qm_d_north'],
                                              dict(turn_median_deg=float(np.median(c['qm_turn_deg'][okq])) if okq.any() else None,
                                                   turn_counts={int(k): int(v) for k, v in zip(*np.unique(c['qm_turn_deg'][okq], return_counts=True))})),
                                    per_segment={int(s): stats(okq & (c['segment'] == s), c['qm_d_east'], c['qm_d_north'])
                                                 for s in a.segments}),
               render_minus_map=dict(meaning='render position minus map position (east, north), m; turn = angle of the '
                                             "render's up direction from true north, counter-clockwise positive",
                                     all=stats(okr, c['rm_d_east'], c['rm_d_north'],
                                               dict(turn_median_deg=float(np.median(c['rm_turn_deg'][okr])) if okr.any() else None))),
               render_minus_query=dict(meaning='render position minus truth position (no turn)',
                                       all=stats(okc, c['qr_d_east'], c['qr_d_north'])),
               projection_term=dict(meaning='expected map minus truth from the frame projection (tangent plane at U = 0)',
                                    per_segment={int(s): np.nanmedian(np.c_[c['proj_east'], c['proj_north']][c['segment'] == s], 0).round(2).tolist()
                                                 for s in a.segments}),
               residual_after_projection=dict(meaning='query_minus_map minus the projection term of the same frame',
                                              all=stats(okq, rde, rdn),
                                              per_segment={int(s): stats(okq & (c['segment'] == s), rde, rdn)
                                                           for s in a.segments}))
    json.dump(res, open(f'{OUT}/vpair_map_check{a.tag}.json', 'w'), indent=1)
    sh = dict(shift_en=res['query_minus_map']['all'].get('median_en'),
              per_segment={k: v.get('median_en') for k, v in res['query_minus_map']['per_segment'].items()},
              residual_after_projection=res['residual_after_projection']['all'].get('median_en'),
              meaning='map minus truth (east, north) in m, VPAIR frame; measured on the even segments only (ORACLE); '
                      'subtract from map points to put them in the truth frame (as sat_shift.json)',
              source=VM.SOURCE, frames=int(okq.sum()))
    json.dump(sh, open(f'{OUT}/vpair_map_shift{a.tag}.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
