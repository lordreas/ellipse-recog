"""Figure of one query: the levelled drone image with its landmarks (left) next to the map around the answer
(right: satellite raster if on disk, building footprints, map landmarks), matched pairs joined by lines.

    scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/fig_query.py --run RUN_ID --frame F
Output: data/work/demos/aerial/fig/query_<run>_<frame>.png
"""
from __future__ import annotations

import argparse
import json
import math
import os
import tomllib

import matplotlib

matplotlib.use('Agg')
import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.patches import ConnectionPatch  # noqa: E402

from ellipse_recog.aerial import buildings  # noqa: E402
from ellipse_recog.aerial import maps as MP  # noqa: E402
from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial.camera import query_to_pixels  # noqa: E402
from ellipse_recog.aerial.data import OUT, Frames, Mount  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--frame', type=int, required=True)
    ap.add_argument('--title', default=None)
    a = ap.parse_args()
    summ = json.load(open(f'{OUT}/results/summary.json'))[a.run]
    z = np.load(f'{OUT}/debug/{a.run}/{a.frame:06d}.npz')
    F, M = Frames(), Mount.load()
    d = Q._load(a.frame)
    g, H = float(d['gsd']), float(d['height'])
    img, valid, nad = F.query_image(a.frame, M, g, H)
    strip = int(z['strip'])
    q = z['q_x'][:, :2]
    qf = float(z['q_factor']) if 'q_factor' in z.files else 1.0
    if 'q_factor' not in z.files:                    # runs of the first part: the measured height scaled the query
        import tomllib
        rc = tomllib.load(open(f'{REPO}/configs/aerial/{summ["config"]}', 'rb')).get('run', {})
        if rc.get('height_source') == 'rangefinder':
            qf = float(F.agl[a.frame]) / float(rc.get('height', 80.0))
    # landmarks of the query in the image of the reference frame (strips extend beyond it)
    uv = query_to_pixels(q / qf, nad, g)
    m = MP.build_map(summ['map'], summ['half_m'])
    acc = bool(z['accepted'])
    Rt, tt, st = z['true_R'], z['true_t'], float(z['true_s'])
    if acc:
        Re, te, se = z['est_R'][:2, :2], z['est_t'][:2], float(z['est_s'])
    else:
        gR, gt, gs = z['group_R'], z['group_t'], z['group_s']
        Re, te, se = (gR[0], gt[0], float(gs[0])) if len(gt) else (Rt, tt, st)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7.5))
    ax1.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax1.scatter(uv[:, 0], uv[:, 1], s=30, facecolors='none', edgecolors='yellow', linewidths=1.2,
                label=f'query landmarks ({len(q)})')
    if strip and len(uv):                            # a strip reaches beyond the reference image
        ax1.set_xlim(min(0, uv[:, 0].min() - 10), max(img.shape[1], uv[:, 0].max() + 10))
        ax1.set_ylim(max(img.shape[0], uv[:, 1].max() + 10), min(0, uv[:, 1].min() - 10))
    else:
        ax1.set_xlim(0, img.shape[1])
        ax1.set_ylim(img.shape[0], 0)
    L = 20 / g
    ax1.plot([15, 15 + L], [img.shape[0] - 15] * 2, 'w-', lw=4)
    ax1.text(15 + L / 2, img.shape[0] - 25, '20 m', color='w', ha='center', fontsize=11)
    ax1.set_title(f'drone image, frame {a.frame}' + (f' (strip of {2 * strip + 1} images, landmarks of all)' if strip else '')
                  + '\nlevelled with gravity, heading unknown', fontsize=11)
    ax1.axis('off')
    # right: map around the answer (north up)
    c = te                                           # the answer, or the best group of a refused query
    half = 110
    box = (c[0] - half, c[1] - half, c[0] + half, c[1] + half)
    sat = None
    satmap_ = summ['map'].startswith(('sat_', 'mixsat_', 'big_'))
    if satmap_:                                       # student tiles (this machine only), drawn with the calibration
        from ellipse_recog.aerial import satellite as S
        from ellipse_recog.aerial import satmap as SM
        sh = np.asarray(json.load(open(SM.SHIFT))['shift_en'])
        cache = (S.TileCache('google_sat', 19, S.STUDENT_ROOT, size=256) if summ['map'].startswith('big_')
                 else S.student_cache(20))           # the larger map: zoom-19 tiles of the download
        sat, sv = S.raster(cache, box[0] + sh[0], box[1] + sh[1], box[2] + sh[0], box[3] + sh[1], 0.5)
        if sv.mean() < 0.3:
            sat = None
    if sat is not None:
        ax2.imshow(cv2.cvtColor(sat, cv2.COLOR_BGR2RGB), extent=(box[0], box[2], box[1], box[3]))
    if not satmap_:
        b = buildings.load()
        st_, P, cen = b['outline_start'], b['outline'], b['centroid']
        sel = np.flatnonzero((np.abs(cen[:, 0] - c[0]) < half + 30) & (np.abs(cen[:, 1] - c[1]) < half + 30))
        ax2.add_collection(PolyCollection([P[st_[k]:st_[k + 1]] for k in sel], facecolor='#d9d9d9', edgecolor='#636363',
                                          lw=0.6))
    m = type(m)(m.x[:, :2], meta=m.meta)
    mx = m.x[(np.abs(m.x[:, 0] - c[0]) < half) & (np.abs(m.x[:, 1] - c[1]) < half)]
    ax2.scatter(mx[:, 0], mx[:, 1], s=14, c='#2166ac', label='map landmarks')
    # true and estimated footprint of the reference image
    hgt, wid = img.shape[:2]
    corners = np.array([[0, 0], [wid, 0], [wid, hgt], [0, hgt], [0, 0]], float)
    qc = np.c_[corners[:, 0] - nad[0], -(corners[:, 1] - nad[1])] * g * qf
    ft = st * qc @ Rt.T + tt
    ax2.plot(ft[:, 0], ft[:, 1], 'g--', lw=1.5, label='true footprint')
    fe = se * qc @ Re.T + te
    ax2.plot(fe[:, 0], fe[:, 1], 'r-' if acc else 'r:', lw=1.5, label='answer footprint' if acc else 'best group (refused)')
    pm = se * q @ Re.T + te
    ax2.scatter(pm[:, 0], pm[:, 1], s=30, facecolors='none', edgecolors='orange', linewidths=1.0,
                label='query landmarks at the answer' if acc else 'query landmarks at the best group')
    mt = z['matches']
    for qi, mi in mt[:60]:
        con = ConnectionPatch(xyA=uv[qi], coordsA=ax1.transData, xyB=m.x[mi], coordsB=ax2.transData, color='#e7298a',
                              lw=0.8, alpha=0.8)
        fig.add_artist(con)
        ax2.plot(*m.x[mi], 'o', ms=8, mfc='none', mec='#e7298a', mew=1.5)
    ax2.plot([box[0] + 10, box[0] + 60], [box[1] + 10] * 2, 'k-', lw=4)
    ax2.text(box[0] + 35, box[1] + 16, '50 m', ha='center', fontsize=11)
    ax2.annotate('N', xy=(box[2] - 15, box[3] - 10), xytext=(box[2] - 15, box[3] - 45),
                 arrowprops=dict(arrowstyle='->', lw=2), ha='center', fontsize=12)
    ax2.set_xlim(box[0], box[2])
    ax2.set_ylim(box[1], box[3])
    ax2.set_aspect('equal')
    err = math.hypot(*(te - tt))
    src = ('satellite map (zoom-19 tiles of the download)' if summ['map'].startswith('big_') else
           'satellite map (student tiles)' if satmap_ else 'building map (Microsoft footprints)')
    ax2.set_title(f'{src}; {len(mt)} matched pairs (magenta)\n'
                  + (f'answer {err:.1f} m from the truth, scale {se:.2f} (true {st:.2f})' if acc else
                     f'refused; best group {err:.0f} m from the truth'), fontsize=11)
    ax2.legend(loc='lower right', fontsize=8)
    ax2.set_xticks([])
    ax2.set_yticks([])
    fig.suptitle(a.title or f'{a.run}', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(f'{OUT}/fig', exist_ok=True)
    fig.savefig(f'{OUT}/fig/query_{a.run}_{a.frame}.png', dpi=100)


if __name__ == '__main__':
    main()
