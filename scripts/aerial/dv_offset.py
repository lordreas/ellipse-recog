"""ORACLE (evaluation only): the georeference offset between the truth frame of a development flight and the
satellite tiles (agent "devrun", docs/aerial_dev.md). The rule of ``oracle_overlay.py`` (agent "datasets") on EVERY
query frame instead of 40: the levelled drone image at the true pose (true height above ground, 0.5 m per pixel)
against the zoom-19 tiles sampled in the same pixel grid; normalised cross-correlation of the gradient magnitudes of
the central part of the drone image (60% of each side) within +-20 m; a frame is confident if the peak is above 0.25
and above 1.2 times the second peak (6 px away). The offset (satellite minus drone, east and north) is the median of
the confident frames. A template of the central 30% is computed as a check (relief: the scale of the image is right
only near the nadir point).

The map landmarks of the AMtown01 map are the satellite corners minus ``sat_shift`` (satellite minus AMtown01 bag
truth), so the truth of this flight in the map frame is ``t_map = t_uavscenes + offset - sat_shift``
(``shift_eval``). It enters only the labels and the control tiles of the baseline; never a method.

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/aerial/dv_offset.py AMtown02 [--workers 4]
Output: data/work/demos/aerial_dev/oracle/<seq>_offsets.csv, <seq>_offset.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dv_common as DC  # noqa: E402
from oracle_overlay import grad, sample_tiles  # noqa: E402

GSD, SEARCH = 0.5, 20.0
FRACS = (0.6, 0.3)
_W = {}


def job(args):
    name, i = args
    cv2.setNumThreads(1)
    if 'S' not in _W:
        _W['S'] = DC.UavSeq(name, offset=False)
        from ellipse_recog.aerial import mapdef as MD
        _W['cache'] = MD.get(_W['S'].area).cache(size=256)     # the tiles of the flight's map
    seq, cache = _W['S'], _W['cache']
    F = seq.F
    H = float(F.agl[i])
    img, valid, nad = F.query_image(int(i), None, GSD, H)
    R, t, s = F.true_similarity(int(i), None, H)          # ORACLE: raw UAVScenes truth (no offset)
    h, w = img.shape[:2]
    m = int(round(SEARCH / GSD))
    u, v = np.meshgrid(np.arange(-m, w + m, dtype=float), np.arange(-m, h + m, dtype=float))
    q = np.stack([(u - nad[0]) * GSD, -(v - nad[1]) * GSD], -1)
    p = q @ (s * R).T + t
    sat, sok = sample_tiles(cache, p[..., 0], p[..., 1], F.origin)
    row = dict(frame=int(i), agl=H, tile_cover=float(sok.mean()))
    if sok.mean() < 0.5:
        return row
    gd, gs = grad(img), grad(sat)
    for fr in FRACS:
        b = (1 - fr) / 2
        y0, y1, x0, x1 = int(b * h), int((1 - b) * h), int(b * w), int((1 - b) * w)
        res = cv2.matchTemplate(gs[y0:y1 + 2 * m, x0:x1 + 2 * m], gd[y0:y1, x0:x1], cv2.TM_CCOEFF_NORMED)
        _, peak, _, loc = cv2.minMaxLoc(res)
        r2 = res.copy()
        cv2.circle(r2, loc, 6, -1.0, -1)
        second = float(r2.max())
        d_en = (s * R) @ np.array([(loc[0] - m) * GSD, -(loc[1] - m) * GSD])   # satellite minus drone
        k = f'c{int(round(fr * 100))}'
        row.update({f'{k}_de': float(d_en[0]), f'{k}_dn': float(d_en[1]), f'{k}_peak': float(peak),
                    f'{k}_second': second, f'{k}_conf': bool(peak > 0.25 and peak > 1.2 * second)})
    return row


def summary(df, k):
    c = df[df[f'{k}_conf'].fillna(False).astype(bool)]
    d = c[[f'{k}_de', f'{k}_dn']].to_numpy()
    if not len(d):
        return dict(confident=0)
    med = np.median(d, 0)
    r = np.linalg.norm(d - med, axis=1)
    return dict(confident=int(len(d)), offset_en=med.round(3).tolist(), spread_median_m=float(np.median(r)),
                within_3m=int((r < 3).sum()), iqr_e=np.percentile(d[:, 0], [25, 75]).round(2).tolist(),
                iqr_n=np.percentile(d[:, 1], [25, 75]).round(2).tolist())


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument('seq')
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    seq = DC.UavSeq(a.seq, offset=False)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(job, [(a.seq, int(i)) for i in seq.frames], chunksize=4))
    df = pd.DataFrame(rows)
    os.makedirs(f'{DC.DEV}/oracle', exist_ok=True)
    df.to_csv(f'{DC.DEV}/oracle/{a.seq}_offsets.csv', index=False)
    s60, s30 = summary(df, 'c60'), summary(df, 'c30')
    off = np.asarray(s60['offset_en'], float)
    from ellipse_recog.aerial import mapdef as MD
    sh = MD.get(seq.area).shift()                       # the map's calibration shift (AMtown: sat_shift.json; HK: none)
    out = dict(seq=a.seq, frames=len(df), with_tiles=int((df.tile_cover >= 0.5).sum()), template_60=s60,
               template_30=s30, offset_sat_minus_drone=off.tolist(), sat_shift_map=sh.tolist(),
               shift_eval=(off - sh).round(3).tolist(),
               rule=('ORACLE. Per query frame: gradient NCC of the central 60% of the levelled drone image (true '
                     'height, 0.5 m) against the zoom-19 tiles at the true pose, +-20 m; confident: peak > 0.25 and > '
                     '1.2 x second peak; offset = median of the confident frames (satellite minus drone). shift_eval '
                     '= offset - sat_shift (the map landmarks are the satellite corners minus sat_shift).'),
               seconds=time.time() - t0)
    json.dump(out, open(DC.offset_path(a.seq), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
