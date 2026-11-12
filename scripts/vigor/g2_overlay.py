"""Overlay figures of the landmarks of both views (G2/G3 check by eye).

    env -u PYTHONPATH uv run python scripts/vigor/g2_overlay.py --area m1 --variant mk1 --n 6

Per query: the turned panorama with its landmark pixels; the panorama top view with the query landmarks;
the mosaic in the query frame at the labelled pose after the local alignment of G3 (gate 1 m), with the
map landmarks (cyan) and the aligned query landmarks (red: found again, yellow: not).
"""
from __future__ import annotations

import argparse
import math

import matplotlib
import numpy as np
from scipy.spatial import cKDTree

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

import data as D  # noqa: E402
import frontend as FE  # noqa: E402
import landmarks as LM  # noqa: E402
import mosaic  # noqa: E402
import pano  # noqa: E402
import seg  # noqa: E402
from g3_diag import local_align, rot  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--area', default='m1')
    ap.add_argument('--variant', default='mk1')
    ap.add_argument('--part', default='tune')
    ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--pids', default='')
    a = ap.parse_args()
    Mp = FE.map_set(a.area, a.variant)
    tree = cKDTree(Mp['x'])
    Q = FE.queries(a.area, a.part)
    Q = Q[(Q.x.abs() < 470) & (Q.y.abs() < 470)]
    Q = Q[Q.pid.isin(a.pids.split(','))] if a.pids else Q.sample(a.n, random_state=a.seed)
    pv = FE.params(a.variant)
    p = pv[pv['kinds'][0]]
    R_ = p.get('tv_radius', p.get('radius', 20.0))
    p = dict(p, tv_res=p.get('tv_res', 0.08))
    fig, axs = plt.subplots(len(Q), 3, figsize=(30, 8.5 * len(Q)), gridspec_kw=dict(width_ratios=[2, 1, 1]))
    axs = np.atleast_2d(axs)
    for ax, (_, r) in zip(axs, Q.iterrows()):
        L = FE.query_set(r, a.variant)
        img, k, delta = pano.load(r.file)
        lab = seg.load(r.pid)
        tv, tl, valid = LM.pano_top_view(img, lab, R_, p['tv_res'])
        q = L['x']
        ax[0].imshow(img)
        ax[0].plot(L['uv'][:, 0], L['uv'][:, 1], 'r+', ms=10, mew=2)
        ax[0].set_title(f'{r.pid}  turned by {math.degrees(delta):.0f} deg, n={len(q)}, slope {r.slope:.3f}')
        ax[1].imshow(tv, extent=[-R_, R_, -R_, R_])
        ax[1].plot(q[:, 0], q[:, 1], 'r+', ms=12, mew=2)
        ax[1].set_title('panorama top view (h = 2.5 m)')
        R0, t0 = rot(float(L['delta'])), np.array([r.x, r.y])
        if len(q) >= 3:
            c, (s, da, sh, hit) = local_align(q, tree, R0, t0, 1.0)
        else:
            c, s, da, sh, hit = 0, 1.0, 0.0, np.zeros(2), np.zeros(len(q), bool)
        th = float(L['delta']) + da
        t = t0 + sh
        sv = mosaic.view(a.area, t, th, R_, p['tv_res'])
        ax[2].imshow(sv, extent=[-R_, R_, -R_, R_])
        Rm = rot(th)
        mq = (Mp['x'] - t) @ Rm                           # map landmarks in the aligned query frame (scale 1)
        m = (np.abs(mq) < R_).all(1)
        ax[2].plot(mq[m, 0], mq[m, 1], 'c+', ms=10, mew=1.5)
        qa = s * q
        ax[2].plot(qa[hit, 0], qa[hit, 1], 'rx', ms=10, mew=2)
        ax[2].plot(qa[~hit, 0], qa[~hit, 1], 'yx', ms=10, mew=2)
        ax[2].set_title(f'mosaic, aligned: shift ({sh[0]:+.2f}, {sh[1]:+.2f}) m, scale {s:.2f}, '
                        f'rot {math.degrees(da):+.0f} deg; found {c}/{len(q)}')
        for x in ax[1:]:
            x.set_xlim(-R_, R_)
            x.set_ylim(-R_, R_)
    out = D.OUT / 'fig' / f'g2_{a.area}_{a.variant}_overlay_{a.seed}.png'
    fig.savefig(out, dpi=45, bbox_inches='tight')
    print(out)


if __name__ == '__main__':
    main()
