"""Plain example figures of the satellite version (one heading, axis labels, a legend; no other text): one tune
query that the method finds in the 2,460 km2 map.

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/aerial/example_figs.py [--frame N]

1. the map: density of the corners, the 100 pieces, the flight;
2. the corners with their edge direction in the drone image and in the satellite map;
3. the hash of a triple with its three directions, in the drone image and in the map;
4. the hash of a pair with its two directions;
5. the vote: the verified vote bins of all pieces over the map;
6. votes and counts of these bins, with the true place;
7. the answer: the drone corners at the answered pose on the map.

Figures 2, 3, 4 and 7 show satellite tiles and drone images: they stay on this machine. The truth is used to choose
the example hashes, to mark the true place and to print the error. Stored results of the tune run
``tk-ky2460-t12q4k`` (triples, 12 query neighbours) are read; nothing is computed on the GPU.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys
import tomllib
from itertools import combinations

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ft_oracle_count import pose3  # noqa: E402

from ellipse_recog.aerial import maps as MP  # noqa: E402
from ellipse_recog.aerial import pieces as PC  # noqa: E402
from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial import satellite as S  # noqa: E402
from ellipse_recog.aerial.data import OUT, Frames, Mount  # noqa: E402
from ellipse_recog.aerial.satmap import SHIFT, map_dirs  # noqa: E402
from ellipse_recog.aerial.tri_gpu import DirCount  # noqa: E402
from ellipse_recog.core.triples import canonical_2d  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IMG = f'{OUT}/cache/img025/drone'
FIG = f'{OUT}/fig/example'
ID = 'tk2460-t12-g512-s0-ordnfa'                                   # hypothesis list and image check of the run
RUN = f'{OUT}/pieces_runs/ky_h24800_p5o200_dircd12k_h25_kbL_t12q4k_b512'
MAP = 'big_d_harris05_d5k_z19'
IMAGERY = True                                                     # False (--plain): corners only, no tile, no drone image
GREY, BLUE, ORANGE, GREEN, RED, YELLOW, PINK = '#8c8c8c', '#0072B2', '#E69F00', '#009E73', '#D55E00', '#F0E442', '#CC79A7'


def below(ax, ncol=2, y=-0.1, **kw):
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, y), ncol=ncol, fontsize=8, frameon=False, **kw)


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.tight_layout()
    fig.savefig(f'{FIG}/{name}', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('wrote', f'{FIG}/{name}')


def crosses(ax, p, ang, half, colour, lw=1.3, flip_y=False, label=None, z=6):
    """An edge direction is known modulo 90 deg: a cross of two lines at each point (NaN = no direction)."""
    ok = np.isfinite(ang)
    segs = []
    for a in (ang[ok], ang[ok] + math.pi / 2):
        d = np.c_[np.cos(a), -np.sin(a) if flip_y else np.sin(a)] * half
        segs += list(np.stack([p[ok] - d, p[ok] + d], 1))
    ax.add_collection(LineCollection(segs, colors=colour, linewidths=lw, zorder=z))
    ax.plot([], [], marker='+', ms=9, mew=lw, c=colour, ls='none', label=label)


def image_axes(ax, xlabel):
    ax.set_xlabel(xlabel)
    ax.set_xticks([])
    ax.set_yticks([])


def sat_crop(box):
    if not IMAGERY:
        return np.full((2, 2, 3), 255, np.uint8)
    sh = np.asarray(json.load(open(SHIFT))['shift_en'])
    sat, _ = S.raster(S.TileCache('google_sat', 19, S.STUDENT_ROOT, size=256), box[0] + sh[0], box[1] + sh[1],
                      box[2] + sh[0], box[3] + sh[1], 0.25)
    return cv2.cvtColor(sat, cv2.COLOR_BGR2RGB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frame', type=int, default=5841, help='tune query (0 = the accepted one with the median image score)')
    ap.add_argument('--hash-rank', type=int, nargs=2, default=[0, 0], help='which of the well-fitting triples and pairs to show (0 = the largest)')
    ap.add_argument('--hash-tol', type=float, nargs=2, default=[0.5, 3.5], help='largest shape residual (m) and direction difference (deg) of the shown tuples')
    ap.add_argument('--plain', action='store_true', help='corners only: no satellite tile and no drone image is drawn')
    a = ap.parse_args()
    global IMAGERY, FIG, YELLOW
    if a.plain:
        IMAGERY, FIG, YELLOW = False, FIG + '_plain', '#555555'
    res = f'{OUT}/results'
    rows = [r for r in csv.DictReader(open(f'{res}/ic-h1000-{ID}-gpu05-mean_z-thrall100-n300.csv'))
            if r['found'] == 'True']
    rows.sort(key=lambda r: float(r['score']))
    r = next(x for x in rows if int(x['frame']) == a.frame) if a.frame else rows[len(rows) // 2]
    frame, k = int(r['frame']), int(r['chosen'])
    z = np.load(f'{res}/pc-hyp1000-pc-{ID}.npz')
    i = int(np.flatnonzero(z['frame'] == frame)[0])
    t_ans, head_ans = z['t'][i][k][:2], float(z['head'][i][k])

    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    var = V['d_harris05_d5k_ow4_z19']
    q, _, _ = Q.frame_points(frame, var)
    qd = Q.frame_dirs(frame, var)
    F = Frames()
    R_true, t_true, s = F.true_similarity(frame, Mount.load(), 80.0)
    head_true = math.atan2(R_true[1, 0], R_true[0, 0])
    print(f'frame {frame}: hypothesis {k} of the list, image score {float(r["score"]):.1f}, '
          f'{np.linalg.norm(t_ans - t_true):.1f} m and '
          f'{abs(math.degrees((head_ans - head_true + math.pi) % (2 * math.pi) - math.pi)):.1f} deg from the truth')
    Ra = np.array([[math.cos(head_ans), -math.sin(head_ans)], [math.sin(head_ans), math.cos(head_ans)]])
    p = s * q @ Ra.T + t_ans                                       # drone corners at the answered pose
    mp = MP.build_map(MAP, 5000.0, V)
    mx = np.asarray(mp.x)[:, :2]
    md = map_dirs(MAP, 5000.0, 'harris05_d5k_ow4')
    counter = DirCount(mx, md, 2.0, math.pi / 2)
    R3, t3 = pose3(head_ans, t_ans)
    n_dir, pairs = counter.count(R3, t3, np.c_[s * q, np.zeros(len(q))], qd, math.radians(10.0))

    img = cv2.cvtColor(cv2.imread(f'{IMG}/{frame:06d}.png'), cv2.COLOR_BGR2RGB)
    if not IMAGERY:
        img = np.full_like(img, 255)
    m = np.load(f'{IMG}/{frame:06d}.npz')
    g, nad, h = float(m['gsd']), m['nadir'], float(m['height'])
    mpp = g * 80.0 / h                                             # metres of the query frame per pixel
    px = q / mpp * np.array([1, -1]) + nad
    c, half = p.mean(0), 80.0
    box = (c[0] - half, c[1] - half, c[0] + half, c[1] + half)
    sat = sat_crop(box)
    inb = (np.abs(mx[:, 0] - c[0]) < half) & (np.abs(mx[:, 1] - c[1]) < half)
    # the count of the method uses a denser corner set on both sides (12,000 per km2)
    meta = json.load(open(f'{RUN}/meta.json'))
    cvar = V[meta['count_variant']]
    qc, _, _ = Q.frame_points(frame, cvar)
    qcd = Q.frame_dirs(frame, cvar)
    xc, dc = PC.piece_count_set(np.array(box[:2]) - 20.0, np.array(box[2:]) + 20.0, 0.0, meta['half'], meta['count_variant'])
    n_c, pairs_c = DirCount(xc, dc, 2.0, math.pi / 2).count(R3, t3, np.c_[s * qc, np.zeros(len(qc))], qcd, math.radians(10.0))
    pxc, pc = qc / mpp * np.array([1, -1]) + nad, s * qc @ Ra.T + t_ans
    print(f'count at the answered pose: {n_dir} of {len(q)} (triple set), {n_c} of {len(qc)} (count set)')

    # 1. the map
    lo, hi, size = np.array(meta['lo']), np.array(meta['hi']), meta['size']
    xall = PC.box_landmarks(MAP, meta['half'])[:, :2]
    cell = 250.0
    H, xe, ye = np.histogram2d(xall[:, 0], xall[:, 1], bins=[np.arange(lo[0], hi[0] + cell, cell),
                                                              np.arange(lo[1], hi[1] + cell, cell)])
    fig, (ax, a2) = plt.subplots(1, 2, figsize=(14.5, 6.6))
    im = ax.pcolormesh(xe / 1000, ye / 1000, (H / (cell / 1000) ** 2).T, cmap='Greys', vmin=0, vmax=10000)
    for kx in range(meta['n'][0] + 1):
        ax.plot([min(lo[0] + kx * size, hi[0]) / 1000] * 2, [lo[1] / 1000, hi[1] / 1000], c=BLUE, lw=0.6,
                label='map pieces (5 km)' if kx == 0 else None)
    for ky in range(meta['n'][1] + 1):
        ax.plot([lo[0] / 1000, hi[0] / 1000], [min(lo[1] + ky * size, hi[1]) / 1000] * 2, c=BLUE, lw=0.6)
    fl = F.enu[F.ok][:, :2]
    ax.plot(fl[:, 0] / 1000, fl[:, 1] / 1000, c=RED, lw=1.5, label='drone flight')
    ax.set_xlabel('whole map: east (km)')
    ax.set_ylabel('north (km)')
    ax.set_aspect('equal')
    fig.colorbar(im, ax=ax, label='map corners per km2', shrink=0.8)
    below(ax)
    fc, fw = 0.5 * (fl.min(0) + fl.max(0)), 0.5 * np.ptp(fl, 0).max() + 150.0
    nf = (np.abs(mx[:, 0] - fc[0]) < fw) & (np.abs(mx[:, 1] - fc[1]) < fw)
    a2.scatter(mx[nf, 0], mx[nf, 1], s=0.6, c=GREY, label=f'map corners ({int(nf.sum()):,})')
    a2.plot(fl[:, 0], fl[:, 1], c=RED, lw=1.5, label='drone flight')
    a2.plot(*np.array([box[:2], [box[2], box[1]], box[2:], [box[0], box[3]], box[:2]]).T, c=BLUE, lw=1.8,
            label='the drone image of the example')
    a2.set_xlim(fc[0] - fw, fc[0] + fw)
    a2.set_ylim(fc[1] - fw, fc[1] + fw)
    a2.set_xlabel('flight area: east (m)')
    a2.set_ylabel('north (m)')
    a2.set_aspect('equal')
    below(a2, ncol=3)
    fig.suptitle(f'The satellite map: {(hi - lo).prod() / 1e6:,.0f} km2, {len(xall) / 1e6:.1f} million corners')
    save(fig, 'sat_1_map.png')

    # 2. corners with their edge direction
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 7.0))
    a1.imshow(img)
    a1.scatter(px[:, 0], px[:, 1], s=14, c=YELLOW, label=f'corners ({len(px)})', zorder=7)
    crosses(a1, px, qd, 2.5 / mpp, YELLOW, flip_y=True, label='edge direction (modulo 90 deg)')
    image_axes(a1, 'drone image' if IMAGERY else 'corners of the drone image')
    below(a1, y=-0.06)
    a2.imshow(sat, extent=(box[0], box[2], box[1], box[3]))
    a2.scatter(mx[inb, 0], mx[inb, 1], s=14, c=YELLOW, label=f'map corners ({int(inb.sum())})', zorder=7)
    crosses(a2, mx[inb], md[inb], 2.5, YELLOW, label='edge direction (modulo 90 deg)')
    a2.set_xlim(box[0], box[2])
    a2.set_ylim(box[1], box[3])
    image_axes(a2, ('satellite map' if IMAGERY else 'map corners') + ' at the place of the query (160 m x 160 m, north up)')
    below(a2, y=-0.06)
    fig.suptitle('Landmarks: Harris corners with an edge direction')
    save(fig, 'sat_2_corners.png')

    # 3. and 4. a hash that the query and the map share (chosen with the answered pose: matched corners only)
    qm = dict(pairs.tolist())                                      # query corner -> map corner
    _, qnb = cKDTree(q).query(q, 13)
    _, mnb = cKDTree(mx).query(mx[list(qm.values())], 9)
    mnb = dict(zip(qm.values(), mnb.tolist()))
    # candidates: tuples that the query and the map share and that agree closely (shape within 0.6 m after a rigid
    # fit, each direction within 4 deg), so that the example shows the same building corners in both views
    cand = {2: [], 3: []}
    for qa in qm:
        nb = [b for b in qnb[qa, 1:] if b in qm and qm[b] in mnb[qm[qa]] and np.isfinite(qd[b])]
        if not np.isfinite(qd[qa]):
            continue
        for kk in (2, 3):
            for rest in combinations(nb, kk - 1):
                iq_ = [qa, *rest]
                pts, mpt = s * q[iq_], mx[[qm[j] for j in iq_]]
                d = [np.linalg.norm(pts[u] - pts[v]) for u, v in combinations(range(kk), 2)]
                if min(d) < 15 or max(d) > 60:
                    continue
                edge = 24.0 / (s * mpp)                              # the window of the figure must lie inside the image
                cpx = px[iq_].mean(0)
                if cpx.min() < edge or cpx[0] > img.shape[1] - edge or cpx[1] > img.shape[0] - edge:
                    continue
                a0, b0 = pts - pts.mean(0), mpt - mpt.mean(0)
                ang = math.atan2((a0[:, 0] * b0[:, 1] - a0[:, 1] * b0[:, 0]).sum(), (a0 * b0).sum())
                Rf = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
                resid = np.linalg.norm(a0 @ Rf.T - b0, axis=1).max()
                dd = np.abs((np.degrees(qd[iq_] + ang - md[[qm[j] for j in iq_]]) + 45.0) % 90.0 - 45.0).max()
                if resid > a.hash_tol[0] or dd > a.hash_tol[1] or not np.isfinite(dd):
                    continue
                e1, e2 = pts[1] - pts[0], pts[-1] - pts[0]
                cand[kk].append((min(d) if kk == 2 else abs(e1[0] * e2[1] - e1[1] * e2[0]), resid, dd, iq_))
    best = {}
    for kk, rank in ((3, a.hash_rank[0]), (2, a.hash_rank[1])):
        cand[kk].sort(key=lambda c: -c[0])
        seen, uniq = set(), []
        for c in cand[kk]:
            key = tuple(sorted(c[3]))
            if key not in seen:
                seen.add(key)
                uniq.append(c)
        c = uniq[min(rank, len(uniq) - 1)]
        print(f'{kk} points: {len(uniq)} close tuples; shown: rank {rank}, shape residual {c[1]:.2f} m, direction difference {c[2]:.1f} deg')
        best[kk] = (c[0], c[3])
    for kk, name, title in ((3, 'sat_3_hash_triple.png', 'Hash of a triple: three corners and their three edge directions'),
                            (2, 'sat_4_hash_pair.png', 'Hash of a pair: two corners and their two edge directions')):
        iq = np.array(best[kk][1])
        im_ = np.array([qm[j] for j in iq])
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 7.0))
        loop = np.r_[np.arange(kk), 0] if kk == 3 else np.arange(2)

        def numbers(pts, dirs):                                    # the hash: lengths (m), directions against AB (deg)
            if kk == 3:
                h, order, _ = canonical_2d(pts[None])
                h, order = h[0], order[0]
            else:
                h, order = np.array([np.linalg.norm(pts[1] - pts[0])]), np.array([0, 1])
            ab = pts[order[1]] - pts[order[0]]
            rel = (np.degrees(dirs[order] - math.atan2(ab[1], ab[0])) + 45.0) % 90.0 - 45.0
            return 'hash = (' + ', '.join(f'{v:.1f}' for v in h) + ' m; ' + ', '.join(f'{v:+.0f}' for v in rel) + ' deg)'
        cq, cm = px[iq].mean(0), mx[im_].mean(0)
        w = 0.5 * max(np.ptp(mx[im_], 0).max(), 30.0) + 14.0       # half window (m), the same ground size in both
        # the drone image turned north up by the answered pose: both panels then show the same ground window
        bx = (cm[0] - w, cm[1] - w, cm[0] + w, cm[1] + w)
        g2 = 0.125
        nn = int(2 * w / g2)
        E, N = np.meshgrid(bx[0] + (np.arange(nn) + 0.5) * g2, bx[3] - (np.arange(nn) + 0.5) * g2)
        qq = (np.c_[E.ravel(), N.ravel()] - t_ans) @ Ra / s          # R^T (p - t) / s
        src = qq / mpp * np.array([1, -1]) + nad
        north = cv2.remap(img, src[:, 0].reshape(nn, nn).astype(np.float32), src[:, 1].reshape(nn, nn).astype(np.float32),
                          cv2.INTER_LINEAR, borderValue=(255, 255, 255))
        a1.imshow(north, extent=(bx[0], bx[2], bx[1], bx[3]))
        a1.plot(p[iq][loop, 0], p[iq][loop, 1], c=ORANGE, lw=2.0, label='hash: ' + ('triple' if kk == 3 else 'pair'), zorder=6)
        a1.scatter(p[:, 0], p[:, 1], s=30, facecolors='none', edgecolors=YELLOW, lw=1.2, label='corners', zorder=7)
        crosses(a1, p[iq], qd[iq] + head_ans, 4.0, RED, lw=2.4, label='edge directions of the hash', z=8)
        a1.plot([], [], ' ', label=numbers(s * q[iq], qd[iq]))
        a1.set_xlim(bx[0], bx[2])
        a1.set_ylim(bx[1], bx[3])
        image_axes(a1, ('drone image' if IMAGERY else 'corners of the drone image') + ', turned north up')
        below(a1, ncol=2, y=-0.06)
        a2.imshow(sat_crop(bx), extent=(bx[0], bx[2], bx[1], bx[3]))
        a2.plot(mx[im_][loop, 0], mx[im_][loop, 1], c=ORANGE, lw=2.0, label='the same hash in the map', zorder=6)
        nb_ = (np.abs(mx[:, 0] - cm[0]) < w) & (np.abs(mx[:, 1] - cm[1]) < w)
        a2.scatter(mx[nb_, 0], mx[nb_, 1], s=30, facecolors='none', edgecolors=YELLOW, lw=1.2, label='map corners', zorder=7)
        crosses(a2, mx[im_], md[im_], 4.0, RED, lw=2.4, label='edge directions of the hash', z=8)
        a2.plot([], [], ' ', label=numbers(mx[im_], md[im_]))
        a2.set_xlim(bx[0], bx[2])
        a2.set_ylim(bx[1], bx[3])
        image_axes(a2, ('satellite map' if IMAGERY else 'map corners') + f' ({2 * w:.0f} m x {2 * w:.0f} m, north up)')
        below(a2, ncol=2, y=-0.06)
        fig.suptitle(title)
        save(fig, name)

    # 5. and 6. the vote over the whole map: the verified bins of all pieces (stored run)
    T, HD, BV, CN = [], [], [], []
    for f in sorted(glob.glob(f'{RUN}/s0/[0-9]*.npz')):
        zz = np.load(f)
        j = int(np.flatnonzero(zz['frame'] == frame)[0])
        ok = zz['g_bvotes'][j] > 0
        T.append(zz['g_t'][j][ok, :2])
        HD.append(zz['g_head'][j][ok])
        BV.append(zz['g_bvotes'][j][ok])
        CN.append(zz['g_count'][j][ok])
    T, HD, BV, CN = np.concatenate(T), np.concatenate(HD), np.concatenate(BV), np.concatenate(CN)
    dh = np.abs((HD - head_true + math.pi) % (2 * math.pi) - math.pi)
    true_bin = (np.linalg.norm(T - t_true, axis=1) < 10.0) & (dh < math.radians(5.0))
    print(f'{len(T)} verified bins; true place: {int(true_bin.sum())} bins, votes {BV[true_bin].max()}, count '
          f'{CN[true_bin].max()}; best other votes {BV[~true_bin].max()}, count {CN[~true_bin].max()}')
    fig, ax = plt.subplots(figsize=(8.2, 7.2))
    o = np.argsort(BV)
    sc = ax.scatter(T[o, 0] / 1000, T[o, 1] / 1000, s=2, c=BV[o], cmap='viridis_r', vmin=0, vmax=np.percentile(BV, 99.9))
    ax.scatter(t_true[0] / 1000, t_true[1] / 1000, s=260, facecolors='none', edgecolors=RED, lw=1.8, label='true place')
    ax.set_xlim(lo[0] / 1000, hi[0] / 1000)
    ax.set_ylim(lo[1] / 1000, hi[1] / 1000)
    ax.set_xlabel('east (km)')
    ax.set_ylabel('north (km)')
    ax.set_aspect('equal')
    fig.colorbar(sc, ax=ax, label='votes in the bin', shrink=0.8)
    ax.scatter([], [], s=8, c='#35b779', label=f'verified vote bins ({len(T):,}; 512 per piece)')
    below(ax)
    fig.suptitle('Vote of one drone image over the 2,460 km2 map')
    save(fig, 'sat_5_votes_map.png')

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5.2))
    for ax, v, xl in ((a1, BV, 'votes in the bin'), (a2, CN, 'query corners on map corners with the same direction (count)')):
        ax.hist(v[~true_bin], bins=np.arange(0, max(v.max(), 1) + 2) - 0.5, color=GREY, label='bins at other places')
        ax.axvline(v[true_bin].max(), c=RED, lw=2.0, label='bin at the true place')
        ax.set_yscale('log')
        ax.set_xlabel(xl)
        ax.set_ylabel('vote bins')
        below(ax, y=-0.14)
    fig.suptitle('Votes and counts of the verified bins of all 100 pieces')
    save(fig, 'sat_6_votes_counts.png')

    # 7. the answer (the dense count set of the method)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 7.0))
    a1.imshow(img)
    a1.scatter(pxc[:, 0], pxc[:, 1], s=24, facecolors='none', edgecolors=YELLOW, lw=1.1, label=f'drone corners, count set ({len(pxc)})')
    a1.scatter(pxc[pairs_c[:, 0], 0], pxc[pairs_c[:, 0], 1], s=24, c=PINK, label=f'on a map corner with the same direction ({n_c})')
    image_axes(a1, 'drone image' if IMAGERY else 'corners of the drone image')
    below(a1, y=-0.06)
    a2.imshow(sat, extent=(box[0], box[2], box[1], box[3]))
    a2.scatter(xc[:, 0], xc[:, 1], s=8, c=BLUE, label='map corners, count set')
    a2.scatter(pc[:, 0], pc[:, 1], s=24, facecolors='none', edgecolors=YELLOW, lw=1.1, label='drone corners at the answered pose')
    a2.scatter(pc[pairs_c[:, 0], 0], pc[pairs_c[:, 0], 1], s=24, c=PINK, label='on a map corner with the same direction')
    a2.set_xlim(box[0], box[2])
    a2.set_ylim(box[1], box[3])
    image_axes(a2, ('satellite map' if IMAGERY else 'map corners') + ' at the answered pose (160 m x 160 m, north up)')
    below(a2, ncol=3, y=-0.06)
    fig.suptitle('The answer: the drone corners placed on the map')
    save(fig, 'sat_7_answer.png')


if __name__ == '__main__':
    main()
