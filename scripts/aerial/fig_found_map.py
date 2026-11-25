"""Figures: where the drone images (MARS-LVIG AMtown01) are found on the satellite map; plain style.

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/fig_found_map.py

Backdrop: the zoom-19 satellite tiles of the flight site in the map frame, north up, at 0.5 m per pixel (cached in
data/work/demos/aerial/sat/flight_site_g0.5.jpg; the tiles and the figures stay on this machine). Markers: one per
query at its true place (the true nadir point of ``Frames.true_similarity``; truth on the drawing side only), green =
found (within 10 m and 5 deg), red = missed (no answer, or an answer that is not found), black cross = wrong place
(answer beyond 50 m). The thin line is the true nadir point of every frame of the flight. Nothing is computed: the
classes come from stored per-query files in data/work/demos/aerial/results/.

1. sat_found_imagecheck.png: decision with the image check of the best 300 hypotheses (triples with 12 query
   neighbours, single images, 2,460 km2), tune part (circles) and report part (squares).
2. sat_found_noimage.png: decision without images, tune and report part: the second geometric check of the best 300
   passes the tail rule 1e-3 in one view, or two views (overlap at most 0.1, later view allowed, first hypotheses,
   image motion, 10 m + 10% and 5 deg) agree (docs/scale_plan.md sections 10.23 and 10.24).
3. sat_found_compare.png: both decisions per query: found by both, by the image check only, without images only,
   by neither.

Outputs: data/work/demos/aerial/fig/example/sat_found_{imagecheck,noimage,compare}.png
"""
from __future__ import annotations

import csv
import json
import os

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from ellipse_recog.aerial import satellite as S
from ellipse_recog.aerial.data import OUT, Frames, Mount
from ellipse_recog.aerial.satmap import SHIFT

RES = f'{OUT}/results'
FIG = f'{OUT}/fig/example'
GSD = 0.5
CACHE = f'{OUT}/sat/flight_site_g{GSD:g}'
MARGIN = 120.0                                                    # m around the flight
# decision with the image check (single images, triples with 12 query neighbours, 2,460 km2, best 300)
IC = {'tune': 'ic-h1000-tk2460-t12-g512-s0-ordnfa-gpu05-mean_z-thrall100-n300.csv',
      'report': 'ic-h1000-r3-report-B24.8km-P5o200-t12-s0-g512-s0-ordnfa-gpu05-mean_z-thrall100-n300.csv'}
# decision without images (tune part): one view (second geometric check, tail rule 1e-3, best 300) or two views
ONE = 'g2-tk2460-t12-s0-rts-lsd-n300-tail.csv'
TWO = 'sq-g2-s0-2460-image-indep-both.csv'
TWO_SETTING = dict(n='2', k='2', N='1', tol_m='10.0', tol_rel='0.1', tol_deg='5.0', ov_max='0.1')
NI_REPORT = 'ni-report-s0-both.csv'                              # held-out run of 10.24 (frozen thresholds)
EXPECT = {('ic', 'tune'): 178, ('ic', 'report'): 106, ('noimage', 'tune'): 177, ('noimage', 'report'): 99}
CMP = (('both', '#1fd655', 'found by both'), ('image', '#3aa0ff', 'image check only'),
       ('geometry', '#ffb000', 'without images only'), ('neither', '#ff2020', 'found by neither'))
GREEN, RED, LINE = '#1fd655', '#ff2020', '#1e90ff'
SHAPE = {'tune': 'o', 'report': 's'}


def status_of(r) -> str:
    """found / wrong / missed (no answer, a near answer) of one accepted-or-not row."""
    if r['accepted'] != 'True':
        return 'missed'
    if r['found'] == 'True':
        return 'found'
    return 'wrong' if r['wrong_place'] == 'True' else 'missed'


def image_check(part: str) -> dict[int, str]:
    return {int(r['frame']): ('found' if r['found'] == 'True' else 'wrong' if r['wrong_place'] == 'True' else 'missed')
            for r in csv.DictReader(open(f'{RES}/{IC[part]}'))}


def no_image() -> dict[int, str]:
    one = {int(r['frame']): r for r in csv.DictReader(open(f'{RES}/{ONE}'))}
    two = {int(r['frame']): r for r in csv.DictReader(open(f'{RES}/{TWO}'))
           if all(r[k] == v for k, v in TWO_SETTING.items())}
    assert len(one) == 204 and len(two) == 204, (len(one), len(two))
    out = {}
    for f, r in one.items():
        # the one-view answer first; else the two-view answer (where both answer, the place is the same: checked)
        a, b = status_of(r), status_of(two[f])
        out[f] = a if r['accepted'] == 'True' else b
        if r['accepted'] == 'True' and two[f]['accepted'] == 'True':
            assert a == b, (f, a, b)
    return out


def no_image_report() -> dict[int, str]:
    out = {int(r['frame']): status_of(r) for r in csv.DictReader(open(f'{RES}/{NI_REPORT}'))}
    assert len(out) == 203, len(out)
    return out


def check(name, part, st):
    n = sum(v == 'found' for v in st.values())
    if n != EXPECT[(name, part)]:
        raise SystemExit(f'{name} {part}: {n} found, expected {EXPECT[(name, part)]}: stop')
    print(f'{name} {part}: {len(st)} queries, found {n}, missed {sum(v == "missed" for v in st.values())}, '
          f'wrong place {sum(v == "wrong" for v in st.values())}')


def backdrop(box):
    """Satellite raster of the map-frame box (the tiles are read at box + shift: the map frame is the tile frame
    minus the calibration shift of the evaluation)."""
    if os.path.exists(CACHE + '.jpg'):
        meta = json.load(open(CACHE + '.json'))
        if np.allclose(meta['box'], box):
            return cv2.cvtColor(cv2.imread(CACHE + '.jpg'), cv2.COLOR_BGR2RGB)
    sh = np.asarray(json.load(open(SHIFT))['shift_en'])
    img, valid = S.raster(S.TileCache('google_sat', 19, S.STUDENT_ROOT, size=256), box[0] + sh[0], box[1] + sh[1],
                          box[2] + sh[0], box[3] + sh[1], GSD)
    img[~valid] = 255
    cv2.imwrite(CACHE + '.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    json.dump(dict(box=list(map(float, box)), gsd=GSD, valid=float(valid.mean())), open(CACHE + '.json', 'w'))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def draw(ax, xy, st, marker, part_label, size):
    """Found first, missed on top, wrong place on top of all; the legend label carries the count."""
    for cls, colour, z in (('found', GREEN, 4), ('missed', RED, 5)):
        k = np.array([s == cls for s in st])
        ax.scatter(xy[k, 0], xy[k, 1], s=size, marker=marker, c=colour, edgecolors='black', linewidths=0.5, zorder=z,
                   label=f'{part_label}{cls} ({int(k.sum())})')
    k = np.array([s == 'wrong' for s in st])
    if k.any():
        ax.scatter(xy[k, 0], xy[k, 1], s=size * 1.6, marker='x', c='black', linewidths=1.4, zorder=6,
                   label=f'{part_label}wrong place ({int(k.sum())})')


def draw_compare(ax, xy, st, marker, part_label, size):
    for z, (cls, colour, text) in enumerate(CMP):
        k = np.array([s == cls for s in st])
        ax.scatter(xy[k, 0], xy[k, 1], s=size, marker=marker, c=colour, edgecolors='black', linewidths=0.5,
                   zorder=4 + z if cls != 'neither' else 4, label=f'{part_label}{text} ({int(k.sum())})')


def figure(name, title, parts, sat, box, path, draw=None):
    draw = draw or globals()['draw']
    aw = 10.0                                                     # axes width (in); the height follows the box
    fig, ax = plt.subplots(figsize=(aw + 1.0, aw * (box[3] - box[1]) / (box[2] - box[0]) + 1.9))
    ax.imshow(sat, extent=(box[0], box[2], box[1], box[3]), alpha=0.85, zorder=1)
    ax.plot(path[:, 0], path[:, 1], c=LINE, lw=0.8, zorder=2, label='flight (true nadir point)')
    for part, (xy, st) in parts.items():
        draw(ax, xy, st, SHAPE[part], f'{part} part, ' if len(parts) > 1 else '', 22)
    ax.set_xlim(box[0], box[2])
    ax.set_ylim(box[1], box[3])
    ax.set_aspect('equal')
    ax.set_xlabel('east (m)')
    ax.set_ylabel('north (m)')
    h, lb = ax.get_legend_handles_labels()                       # one column per part, the flight last
    if len(parts) > 1:                                            # pad the flight column to the column length
        per = (len(h) - 1) // len(parts)
        blank = [plt.Line2D([], [], linestyle='none')] * (per - 1)
        ax.legend(h[1:] + h[:1] + blank, lb[1:] + lb[:1] + [''] * (per - 1), loc='upper center',
                  bbox_to_anchor=(0.5, -0.07), ncol=len(parts) + 1, fontsize=9, frameon=False)
    else:
        ax.legend(h[1:] + h[:1], lb[1:] + lb[:1], loc='upper center', bbox_to_anchor=(0.5, -0.07), ncol=len(h),
                  fontsize=9, frameon=False)
    fig.tight_layout()
    fig.suptitle(title, y=ax.get_position().y1 + 0.012, va='bottom')   # just above the axes (equal aspect)
    os.makedirs(FIG, exist_ok=True)
    out = f'{FIG}/{name}'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('wrote', out)


def main():
    st = {('ic', p): image_check(p) for p in ('tune', 'report')}
    st[('noimage', 'tune')] = no_image()
    st[('noimage', 'report')] = no_image_report()
    for p in ('tune', 'report'):
        assert set(st[('noimage', p)]) == set(st[('ic', p)])
    for (name, part), s in st.items():
        check(name, part, s)
    F, mount = Frames(), Mount.load()

    def place(i):                                                 # true nadir point in the map frame
        return F.true_similarity(int(i), mount, 80.0)[1]
    path = np.array([place(i) for i in np.flatnonzero(F.ok)])
    lo, hi = path.min(0) - MARGIN, path.max(0) + MARGIN
    box = (float(np.floor(lo[0])), float(np.floor(lo[1])), float(np.ceil(hi[0])), float(np.ceil(hi[1])))
    sat = backdrop(box)
    parts = {}
    for (name, part), s in st.items():
        fr = sorted(s)
        parts[(name, part)] = (np.array([place(f) for f in fr]), [s[f] for f in fr])
    figure('sat_found_imagecheck.png', 'Drone images found on the 2,460 km2 satellite map: decision with the image check',
           {p: parts[('ic', p)] for p in ('tune', 'report')}, sat, box, path)
    figure('sat_found_noimage.png', 'Drone images found on the 2,460 km2 satellite map: decision without images',
           {p: parts[('noimage', p)] for p in ('tune', 'report')}, sat, box, path)
    cmp = {}
    for p in ('tune', 'report'):
        xy, a = parts[('ic', p)]
        b = parts[('noimage', p)][1]
        c = [('both' if x == 'found' and y == 'found' else 'image' if x == 'found' else 'geometry' if y == 'found'
              else 'neither') for x, y in zip(a, b)]
        print(f'compare {p}:', {k: c.count(k) for k, _, _ in CMP})
        cmp[p] = (xy, c)
    figure('sat_found_compare.png', 'Drone images found on the 2,460 km2 satellite map: image check against the '
           'decision without images', cmp, sat, box, path, draw=draw_compare)


if __name__ == '__main__':
    main()
