"""Static figures of the demos (matplotlib), from the files every demo writes.

``python -m ellipse_recog.viz.figures <demo_dir> --variant <name> [--baseline <name>] [--only ...] [--max N]``
writes to ``<demo_dir>/figures/``:

- ``query_<variant>_<query>.png``: the sensor image with the landmarks (left), the map around the query
  with the poses, the placed landmarks and the matches (middle), the vote cloud over the whole map with
  a zoom on the best group (right);
- ``summary.png``: found, wrong and no answer per variant (and the feature-only baseline) and part,
  before and after ICP when the results have ``found_icp``; the not-in-map queries answered; the
  cumulative translation error.

``python -m ellipse_recog.viz.figures overview --demo <name>=<demo_dir>:<variant>[:<query>] ... --out x.png``
writes one slide figure with one example query per demo, side by side.

Colours: ``viz/style.py`` (Okabe-Ito, the same role has the same colour in every demo); matched and
unmatched landmarks also differ in marker shape.
"""
from __future__ import annotations

import argparse
import math
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

from . import demo_data as D  # noqa: E402
from .style import MPL, group_mpl  # noqa: E402

plt.rcParams.update({'font.size': 13, 'axes.titlesize': 14, 'axes.titleweight': 'bold', 'legend.fontsize': 12,
                     'figure.dpi': 110, 'savefig.dpi': 150, 'axes.edgecolor': '#555555', 'axes.linewidth': 0.8,
                     'font.family': 'DejaVu Sans'})
OUTCOME_TEXT = dict(found='found', wrong='WRONG answer', missed='no answer (in map)', rejected='no answer (not in map)',
                    unknown='')
OUTCOME_COLOUR = dict(found=MPL['found'], wrong=MPL['wrong'], missed='#7f7f7f', rejected='#7f7f7f', unknown='#7f7f7f')


# ---- background images --------------------------------------------------------------------------------
@lru_cache(maxsize=1)                   # one background image at a time (a satellite mosaic is 0.2 GB)
def _bg(path: str):
    return D.read_image(Path(path))


def _bg_window(m: D.DemoMap, win, max_px=2400):
    """Crop of the background image for the window (xmin, xmax, ymin, ymax) and its extent."""
    if m is None or m.bg_image is None:
        return None, None
    img = _bg(str(m.bg_image))
    if img is None:
        return None, None
    e = m.extent()
    H, W = img.shape[:2]
    ku, kv = W / (e[1] - e[0]), H / (e[3] - e[2])
    u0, u1 = int(max(0, math.floor((win[0] - e[0]) * ku))), int(min(W, math.ceil((win[1] - e[0]) * ku)))
    v0, v1 = int(max(0, math.floor((e[3] - win[3]) * kv))), int(min(H, math.ceil((e[3] - win[2]) * kv)))
    if u1 <= u0 or v1 <= v0:
        return None, None
    crop = img[v0:v1, u0:u1]
    step = max(1, int(math.ceil(max(crop.shape[:2]) / max_px)))
    crop = crop[::step, ::step]
    ext = [e[0] + u0 / ku, e[0] + u1 / ku, e[3] - v1 / kv, e[3] - v0 / kv]
    return crop, ext


def _scale_bar(ax, win, colour='#222222'):
    span = win[1] - win[0]
    raw = span / 5
    p = 10 ** math.floor(math.log10(raw))
    L = max(v * p for v in (1, 2, 5) if v * p <= raw)
    x0, y0 = win[0] + 0.05 * span, win[2] + 0.05 * (win[3] - win[2])
    ax.plot([x0, x0 + L], [y0, y0], color=colour, lw=3, solid_capstyle='butt', zorder=50)
    ax.text(x0 + L / 2, y0 + 0.015 * (win[3] - win[2]), f'{L:g} m', ha='center', va='bottom', fontsize=11,
            color=colour, zorder=50, bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.7))


def _arrow(ax, pose: D.Pose, length, colour, label=None, z=40, lw=3.0, ms=10):
    f = pose.forward[:2]
    f = f / max(np.linalg.norm(f), 1e-12) * length
    ax.annotate('', xy=pose.t[:2] + f, xytext=pose.t[:2], zorder=z,
                arrowprops=dict(arrowstyle='-|>,head_width=0.5,head_length=0.9', color=colour, lw=lw,
                                shrinkA=0, shrinkB=0))
    ax.plot(*pose.t[:2], 'o', ms=ms, mfc=colour, mec='white', mew=1.5, zorder=z + 1, label=label)


def _plain(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal')


# ---- panels -------------------------------------------------------------------------------------------
def panel_sensor(ax, q: D.Query, title='query sensor view'):
    matched = q.matched
    img, place = D.mosaic(q.images, max_width=2400) if q.images else (None, [])
    if img is not None:
        ax.imshow(img)
        uv, ok = D.landmark_pixels(q, place)
        vis = ok & (uv[:, 0] >= 0) & (uv[:, 0] < img.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < img.shape[0])
        ms = 6.0 if img.shape[1] <= 1.6 * img.shape[0] else 4.5          # smaller on wide panoramas
        a = vis & matched
        b = vis & ~matched
        ax.plot(uv[b, 0], uv[b, 1], 'X', ms=ms, mfc=MPL['unmatched'], mec='white', mew=0.5, ls='none', zorder=3)
        ax.plot(uv[a, 0], uv[a, 1], 'o', ms=ms + 0.5, mfc=MPL['matched'], mec='white', mew=0.7, ls='none', zorder=4)
        ax.set_xlim(0, img.shape[1])
        ax.set_ylim(img.shape[0], 0)
        ax.set_title(f'{title}: {int(vis.sum())} of {len(q.q_x)} landmarks in view', loc='left')
        _plain(ax)
        return
    # no image: the landmarks in the query's own frame, from above (x forward = up)
    x = q.q_x
    ax.plot(-x[matched, 1], x[matched, 0], 'o', ms=6, mfc=MPL['matched'], mec='white', mew=0.8, ls='none')
    ax.plot(-x[~matched, 1], x[~matched, 0], 'X', ms=7, mfc=MPL['unmatched'], mec='white', mew=0.8, ls='none')
    ax.plot(0, 0, '^', ms=12, color='#333333')
    r = 1.05 * max(np.abs(x[:, :2]).max(), 1e-6)
    ax.set_xlim(-r, r)
    ax.set_ylim(-r, r)
    _scale_bar(ax, [-r, r, -r, r])
    ax.set_title('query, own frame (top view)', loc='left')
    _plain(ax)


def _window(q: D.Query, m: D.DemoMap | None, outc: str):
    """Map window around the query: at the estimate for a wrong answer, else at the truth (or the estimate)."""
    place = q.est if (outc == 'wrong' or q.truth is None) and q.est is not None else q.truth
    if place is None:
        gt = q.extra.get('group_t')
        b = q.best_group()
        if gt is not None and b is not None and b < len(gt):
            place = D.Pose(np.eye(q.dim), np.asarray(gt)[b], 1.0)
    if place is None:
        e = m.extent() if m is not None else np.array([-1, 1, -1, 1.0])
        return list(e), None
    p = place.apply(q.q_x)[:, :2]
    c = place.t[:2]
    r = np.percentile(np.linalg.norm(p - c, axis=1), 95) * 1.15 if len(p) else 1.0
    bp = q.extra.get('best_pose')
    if not q.accepted and bp is not None:          # show the rejected best group too: near, or the window moves to it
        d = float(np.linalg.norm(bp.t[:2] - c))
        if d < 3 * r:
            r = max(r, 1.2 * d + 0.1 * r)
        else:
            pb = bp.apply(q.q_x)[:, :2]
            c, place = bp.t[:2], bp
            r = np.percentile(np.linalg.norm(pb - c, axis=1), 95) * 1.15 if len(pb) else r
    if m is not None:
        r = max(r, 0.02 * m.size)
    return [c[0] - r, c[0] + r, c[1] - r, c[1] + r], place


def panel_map(ax, q: D.Query, m: D.DemoMap | None, outc: str, cov_max: int = 60, title=None):
    win, place = _window(q, m, outc)
    bg, ext = _bg_window(m, win)
    if bg is not None:
        ax.imshow(bg, extent=ext, interpolation='bilinear', zorder=0)
    if m is not None:
        tr = m.extra.get('trajectory')
        if tr is not None:
            ax.plot(tr[:, 0], tr[:, 1], '-', color='#c8c8c8', lw=1.5, zorder=1)
        inside = (m.x[:, 0] >= win[0]) & (m.x[:, 0] <= win[1]) & (m.x[:, 1] >= win[2]) & (m.x[:, 1] <= win[3])
        ax.plot(m.x[inside, 0], m.x[inside, 1], 'o', ms=4, mfc=MPL['map'], mec='white', mew=0.5, ls='none', zorder=5)
    matched = q.matched
    pt = q.truth.apply(q.q_x) if q.truth is not None else None
    pe = q.est.apply(q.q_x) if q.accepted and q.est is not None else None
    if pt is not None:
        ax.plot(pt[:, 0], pt[:, 1], 'o', ms=8, mfc='none', mec=MPL['truth'], mew=1.4, ls='none', zorder=8)
    if pe is not None:
        if m is not None and len(q.matches):
            a, b = pe[q.matches[:, 0]], m.x[q.matches[:, 1]]
            for (x0, y0), (x1, y1) in zip(a[:, :2], b[:, :2]):
                ax.plot([x0, x1], [y0, y1], '-', color=MPL['matched'], lw=1.2, zorder=9)
        if q.q_cov is not None:
            sub = D.cov_subset(q.q_cov, cov_max, 0.15 * (win[1] - win[0]) / max(q.est.s, 1e-9),
                               np.argsort(np.linalg.norm(q.q_x, axis=1)))
            cq = q.est.cov(np.asarray(q.q_cov, float)[sub])
            for x, c in zip(pe[sub], cq):
                ax.add_patch(Polygon(D.ellipse_polygon(x, c), closed=True, fill=False, ec=MPL['estimate'], lw=0.9,
                                     alpha=0.8, zorder=7))
        ax.plot(pe[matched, 0], pe[matched, 1], 'o', ms=7, mfc=MPL['matched'], mec='white', mew=0.8, ls='none', zorder=10)
        ax.plot(pe[~matched, 0], pe[~matched, 1], 'X', ms=8, mfc=MPL['unmatched'], mec='white', mew=0.8, ls='none',
                zorder=10)
    L = 0.12 * (win[1] - win[0])
    if q.truth is not None:
        _arrow(ax, q.truth, L, MPL['truth'], lw=6.0, ms=15)
    if q.accepted and q.est is not None:
        _arrow(ax, q.est, L, MPL['estimate'], z=42)
    bp = q.extra.get('best_pose')
    if not q.accepted and bp is not None:          # the rejected best group: dashed, hollow
        pb = bp.apply(q.q_x)
        ax.plot(pb[:, 0], pb[:, 1], 'o', ms=6, mfc='none', mec=MPL['estimate'], mew=1.2, ls='none', zorder=8)
        f = bp.forward[:2] / max(np.linalg.norm(bp.forward[:2]), 1e-12) * L
        ax.annotate('', xy=bp.t[:2] + f, xytext=bp.t[:2], zorder=41,
                    arrowprops=dict(arrowstyle='-|>,head_width=0.5,head_length=0.9', color=MPL['estimate'], lw=2.5,
                                    ls='--', shrinkA=0, shrinkB=0))
        ax.text(bp.t[0], bp.t[1], ' best group\n (rejected)', fontsize=10, color='#8a5a00', va='top', zorder=42,
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.8))
    ax.set_xlim(win[0], win[1])
    ax.set_ylim(win[2], win[3])
    _scale_bar(ax, win)
    where = 'at the estimate (wrong place)' if outc == 'wrong' else ('at the truth' if q.truth is not None else '')
    if place is not None and place is q.extra.get('best_pose'):
        dist = float(np.linalg.norm(place.t[:2] - q.truth.t[:2])) if q.truth is not None else float('nan')
        where = f'at the rejected best group ({dist:.0f} m from the truth)'
    ax.set_title(title or f'map {where}', loc='left')
    _plain(ax)


def panel_votes(ax, q: D.Query, m: D.DemoMap | None, zoom_cells=6.0, inset=True, title=None):
    if m is not None:
        e = m.extent()
        ax.plot(m.x[:, 0], m.x[:, 1], '.', ms=1.5, color='#d0d0d0', zorder=1)
        tr = m.extra.get('trajectory')
        if tr is not None:
            ax.plot(tr[:, 0], tr[:, 1], '-', color='#dddddd', lw=1.0, zorder=1)
    if q.vote_t is None or not len(q.vote_t):
        ax.text(0.5, 0.5, 'no votes in the debug file', transform=ax.transAxes, ha='center', va='center')
        _plain(ax)
        return
    cell = D.default_cell(q, m)
    ans = q.answer_group()
    cen, w, grp = D.vote_bins(q, cell)
    order = np.argsort(w)
    cen, w, grp = cen[order], w[order], grp[order]
    wmax = max(w.max(), 1e-12)
    out = grp < 0
    ax.scatter(cen[out, 0], cen[out, 1], s=3 + 60 * w[out] / wmax, c=MPL['vote'], lw=0, zorder=2)
    gi = ~out
    cols = [group_mpl(g, ans) for g in grp[gi]]
    ax.scatter(cen[gi, 0], cen[gi, 1], s=6 + 60 * w[gi] / wmax, c=cols, lw=0, zorder=3)      # bins of group members
    gs = D.groups_of(q)
    if gs:                                         # one marker per group at its centre, size = its votes
        gw = max(g['weight'] for g in gs)
        for g in sorted(gs, key=lambda g: g['weight']):
            ax.scatter(*g['t'][:2], s=60 + 440 * g['weight'] / gw, c=group_mpl(g['id'], ans), edgecolors='white',
                       linewidths=1.0, zorder=4)
    if q.truth is not None:
        ax.plot(*q.truth.t[:2], 'o', ms=20, mfc='none', mec=MPL['truth'], mew=2.5, zorder=6)
    if q.accepted and q.est is not None:
        ax.plot(*q.est.t[:2], '*', ms=17, mfc=MPL['estimate'], mec='#333333', mew=0.8, zorder=7)
    if m is not None:
        ax.set_xlim(e[0], e[1])
        ax.set_ylim(e[2], e[3])
        lo, hi = np.percentile(q.vote_t[:, :2], 1, axis=0), np.percentile(q.vote_t[:, :2], 99, axis=0)
        span = float(max(hi - lo))
        if span < 0.35 * max(e[1] - e[0], e[3] - e[2]):      # votes inside a part of the map (tile search): zoom
            c = (lo + hi) / 2
            r = 0.65 * span + 4 * cell
            ax.set_xlim(c[0] - r, c[0] + r)
            ax.set_ylim(c[1] - r, c[1] + r)
            inset = False                                   # the panel is already zoomed on the search region
    H = int(q.extra.get('vote_total') or len(q.vote_t))
    a = next((g_ for g_ in gs if g_['id'] == ans), None)
    ax.set_title(title or (f"votes: {H:,} candidate poses, {len(gs)} group{'' if len(gs) == 1 else 's'}"
                           + (f"\nanswer group: {a['weight']:.0f} votes" if a is not None else '')), loc='left')
    _plain(ax)
    b = q.best_group()
    x0, x1 = ax.get_xlim()
    if inset and 2 * zoom_cells * cell > 0.4 * abs(x1 - x0):     # a zoom that would not magnify (small maps)
        inset = False
    if inset and b is not None:
        g = next(g_ for g_ in gs if g_['id'] == b)
        c = g['t'][:2]
        Z = zoom_cells * cell
        axi = ax.inset_axes(_inset_place(ax, cen[:, :2], w, [c] + [p.t[:2] for p in (q.truth, q.est) if p is not None]),
                            zorder=20)
        d = q.vote_t[:, :2] - c
        sel = np.abs(d).max(1) <= Z
        ww = q.vote_w[sel] / max(q.vote_w.max(), 1e-12)
        gg = q.vote_group[sel]
        cz = [group_mpl(k, ans) if k >= 0 else MPL['vote'] for k in gg]
        o = np.argsort(gg >= 0)
        axi.scatter(q.vote_t[sel, 0][o], q.vote_t[sel, 1][o], s=(4 + 30 * ww)[o], c=np.array(cz)[o], lw=0)
        if q.truth is not None:
            axi.plot(*q.truth.t[:2], 'o', ms=16, mfc='none', mec=MPL['truth'], mew=2.0, zorder=5)
        if q.accepted and q.est is not None:
            axi.plot(*q.est.t[:2], '*', ms=18, mfc='none', mec=MPL['estimate'], mew=1.8, zorder=6)
        axi.set_xlim(c[0] - Z, c[0] + Z)
        axi.set_ylim(c[1] - Z, c[1] + Z)
        axi.set_aspect('equal')
        axi.set_xticks([])
        axi.set_yticks([])
        axi.set_facecolor('#fbfbfb')
        for s in axi.spines.values():
            s.set_edgecolor('#333333')
        axi.text(0.03, 0.97, f'±{Z:.3g} m', transform=axi.transAxes, ha='left', va='top', fontsize=10)
        ax.indicate_inset_zoom(axi, edgecolor='#333333', alpha=0.9)


def _inset_place(ax, pts, w, keep, size=0.4):
    """The corner of the axes for an inset that hides the least vote weight and none of ``keep``."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    f = np.c_[(pts[:, 0] - x0) / (x1 - x0), (pts[:, 1] - y0) / (y1 - y0)]
    k = np.array([[(p[0] - x0) / (x1 - x0), (p[1] - y0) / (y1 - y0)] for p in keep])
    best, rect = None, None
    for cx, cy in ((0.58, 0.02), (0.02, 0.02), (0.58, 0.58), (0.02, 0.58)):
        def inside(a):
            return (a[:, 0] >= cx - 0.03) & (a[:, 0] <= cx + size + 0.03) & (a[:, 1] >= cy - 0.03) & (a[:, 1] <= cy + size + 0.03)
        cost = w[inside(f)].sum() + (1e12 if len(k) and inside(k).any() else 0)
        if best is None or cost < best:
            best, rect = cost, [cx, cy, size, size]
    return rect


def legend_handles(with_votes=True):
    h = [Line2D([], [], marker='o', ls='none', ms=7, mfc=MPL['map'], mec='white', label='map landmarks'),
         Line2D([], [], marker='o', ls='none', ms=9, mfc=MPL['matched'], mec='white', label='query, matched'),
         Line2D([], [], marker='X', ls='none', ms=10, mfc=MPL['unmatched'], mec='white', label='query, not matched'),
         Line2D([], [], marker='o', ls='none', ms=9, mfc='none', mec=MPL['truth'], mew=1.5, label='query at the truth'),
         Line2D([], [], color=MPL['estimate'], lw=3, marker='o', ms=8, label='estimate'),
         Line2D([], [], color=MPL['truth'], lw=3, marker='o', ms=8, label='ground truth')]
    if with_votes:
        h += [Line2D([], [], marker='o', ls='none', ms=13, mfc=MPL['estimate'], mec='white', label='votes: answer group'),
              Line2D([], [], marker='o', ls='none', ms=10, mfc=group_mpl(1, 0), mec='white', label='other groups'),
              Line2D([], [], marker='o', ls='none', ms=6, mfc=MPL['vote'], mec='none', label='other votes')]
    return h


def _status(q: D.Query, row, outc):
    parts = [OUTCOME_TEXT.get(outc, outc)]
    accepted = q.accepted
    if row is not None and outc in ('found', 'wrong'):
        te, re_ = row.get('te'), row.get('re')
        if te is not None and np.isfinite(float(te)):
            parts.append(f'error {float(te):.2f} m, {float(re_):.1f}°' if re_ is not None and np.isfinite(float(re_))
                         else f'error {float(te):.2f} m')
        te_i = row.get('te_icp')
        if te_i is not None and np.isfinite(float(te_i)):
            parts.append(f'after ICP {float(te_i):.2f} m')
    elif row is None and accepted and q.est is not None and q.truth is not None:
        te, re_ = D.pose_error(q.est, q.truth)
        parts.append(f'error {te:.2f} m, {re_:.1f}° (from the debug poses)')
    if accepted and q.est is not None and (abs(q.est.s - 1) > 1e-6 or (q.truth is not None and abs(q.truth.s - 1) > 1e-6)):
        parts.append(f'scale {q.est.s:.3f}' + (f' (true {q.truth.s:.3f})' if q.truth is not None else ''))
    line = q.extra.get('accept_line')
    line = f', line {float(line):.0f}' if line is not None and np.isfinite(float(line)) and float(line) > 0 else ''
    parts.append(f'{q.count} of {q.n} landmarks matched{line}' if accepted else
                 f'best group: {q.count} of {q.n} matched{line or " (below the acceptance line)"}')
    t_idle = D.idle_time(row)
    if t_idle is not None:
        parts.append(f'{t_idle:.1f} ms')
    return ' · '.join(x for x in parts if x)


def _short_status(q: D.Query, row, outc):
    s = OUTCOME_TEXT.get(outc, outc)
    if row is not None and outc in ('found', 'wrong') and row.get('te') is not None and np.isfinite(float(row['te'])):
        s += f", error {float(row['te']):.2f} m"
    line = q.extra.get('accept_line')
    line = f', line {float(line):.0f}' if line is not None and np.isfinite(float(line)) and float(line) > 0 else ''
    return s + (f', {q.count}/{q.n} matched' if q.accepted else f', best group {q.count} matched{line}')


def panel_vote_zoom(ax, q: D.Query, m: D.DemoMap | None, zoom_cells=6.0, max_votes=2500, title=None):
    """The votes near the best group, each drawn as a short arrow (position and heading of its pose)."""
    gs = D.groups_of(q)
    b = q.best_group()
    if b is None or q.vote_t is None:
        ax.text(0.5, 0.5, 'no groups', transform=ax.transAxes, ha='center', va='center')
        _plain(ax)
        return
    cell = D.default_cell(q, m)
    ans = q.answer_group()
    c = next(g_ for g_ in gs if g_['id'] == b)['t'][:2]
    Z = zoom_cells * cell
    d = q.vote_t[:, :2] - c
    sel = np.flatnonzero(np.abs(d).max(1) <= Z)
    if len(sel) > max_votes:                      # keep every group member, thin the others
        grp_sel = sel[q.vote_group[sel] >= 0]
        oth = sel[q.vote_group[sel] < 0]
        oth = np.random.default_rng(0).choice(oth, max(0, max_votes - len(grp_sel)), replace=False) if len(oth) else oth
        sel = np.r_[oth, grp_sel]
    sel = sel[np.argsort(q.vote_group[sel] >= 0, kind='stable')]
    cols = [group_mpl(k, ans) if k >= 0 else MPL['vote'] for k in q.vote_group[sel]]
    if q.vote_yaw is not None:
        L = 0.9 * cell
        ax.quiver(q.vote_t[sel, 0], q.vote_t[sel, 1], np.cos(q.vote_yaw[sel]) * L, np.sin(q.vote_yaw[sel]) * L,
                  color=cols, angles='xy', scale_units='xy', scale=1, width=0.004, headwidth=3.5, headlength=4,
                  zorder=3)
    else:
        ax.scatter(q.vote_t[sel, 0], q.vote_t[sel, 1], s=12, c=cols, lw=0, zorder=3)
    # poses as hollow markers with a thin heading line, below nothing: the votes stay visible
    for pose, col, mk, ms in ((q.truth, MPL['truth'], 'o', 22), (q.est if q.accepted else None, MPL['estimate'], '*', 24)):
        if pose is None:
            continue
        f = pose.forward[:2] / max(np.linalg.norm(pose.forward[:2]), 1e-12) * 3 * cell
        ax.plot([pose.t[0], pose.t[0] + f[0]], [pose.t[1], pose.t[1] + f[1]], '-', color=col, lw=2.0, zorder=5)
        ax.plot(*pose.t[:2], mk, ms=ms, mfc='none', mec=col, mew=2.2, zorder=6)
    for k in range(-int(zoom_cells), int(zoom_cells) + 1):     # the vote bins (one grid)
        x0 = (math.floor(c[0] / cell) + k) * cell
        y0 = (math.floor(c[1] / cell) + k) * cell
        ax.axvline(x0, color='#eeeeee', lw=0.8, zorder=0)
        ax.axhline(y0, color='#eeeeee', lw=0.8, zorder=0)
    ax.set_xlim(c[0] - Z, c[0] + Z)
    ax.set_ylim(c[1] - Z, c[1] + Z)
    _scale_bar(ax, [c[0] - Z, c[0] + Z, c[1] - Z, c[1] + Z])
    ax.set_title(title or 'votes near the best group (arrow = heading)', loc='left')
    _plain(ax)


def panel_groups(ax, q: D.Query, title=None):
    """Per group: landmarks that land on map landmarks (count) and votes; the acceptance line."""
    gs = D.groups_of(q)
    if not gs:
        ax.text(0.5, 0.5, 'no groups', transform=ax.transAxes, ha='center', va='center')
        ax.axis('off')
        return
    ans = q.answer_group()
    has_count = all('count' in g for g in gs)
    gs = sorted(gs, key=lambda g: -(g['count'] if has_count else g['weight']))[:8]
    y = np.arange(len(gs))[::-1]
    val = np.array([g['count'] if has_count else g['weight'] for g in gs], float)
    ax.barh(y, val, color=[group_mpl(g['id'], ans) for g in gs], height=0.7, edgecolor='white', lw=1.5)
    for yy, g, v in zip(y, gs, val):
        ax.text(v + 0.01 * val.max(), yy, f"{g['weight']:.0f} votes" + (f", {g['count']} on map" if has_count else ''),
                va='center', fontsize=11, color=MPL['text'], zorder=5,
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=1.0))
    ax.set_yticks(y)
    ax.set_yticklabels(['answer' if g['id'] == ans else f"group {k + 1}" for k, g in enumerate(gs)])
    line = q.extra.get('accept_line')
    if line is not None and has_count and np.isfinite(float(line)) and float(line) > 0:
        ax.axvline(float(line), color='#333333', ls='--', lw=1.5, zorder=2.5)
        ax.text(float(line), len(gs) - 0.45, f' accept from {float(line):.0f}', ha='left', va='bottom', fontsize=11)
    ax.set_xlim(0, max(val.max(), float(line) if line is not None else 0) * 1.45)
    ax.set_ylim(-0.6, len(gs) - 0.1)
    ax.set_xlabel('query landmarks on map landmarks (count)' if has_count else 'votes')
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title(title or ('groups: one fit, one count each' if has_count else 'groups: votes'), loc='left')


def votes_figure(q: D.Query, m: D.DemoMap | None, row: dict | None, out: Path, demo: str = ''):
    """The method in three panels: every candidate votes for a pose; the votes pile up at one pose;
    each group gets one fit and one count, the answer must pass the acceptance line."""
    outc = D.outcome(row, q)
    fig = plt.figure(figsize=(21, 7.6))
    gsp = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.9], wspace=0.12, left=0.02, right=0.98, top=0.84, bottom=0.12)
    panel_votes(fig.add_subplot(gsp[0]), q, m, inset=False, title='1 · every candidate votes for a pose')
    panel_vote_zoom(fig.add_subplot(gsp[1]), q, m, title='2 · the votes pile up near one pose')
    panel_groups(fig.add_subplot(gsp[2]), q, title='3 · each group: one fit, one count')
    fig.text(0.01, 0.955, f'{demo} · query {q.name} · votes', fontsize=18, fontweight='bold',
             va='center')
    fig.text(0.01, 0.91, _status(q, row, outc), fontsize=15, va='center', color=OUTCOME_COLOUR.get(outc, '#333333'))
    fig.legend(handles=legend_handles()[4:], loc='lower center', ncol=5, frameon=False, fontsize=12,
               bbox_to_anchor=(0.5, 0.0))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def query_figure(q: D.Query, m: D.DemoMap | None, row: dict | None, out: Path, demo: str = ''):
    outc = D.outcome(row, q)
    fig = plt.figure(figsize=(21, 7.6))
    gsp = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1], wspace=0.04, left=0.01, right=0.99, top=0.86, bottom=0.1)
    panel_sensor(fig.add_subplot(gsp[0]), q)
    panel_map(fig.add_subplot(gsp[1]), q, m, outc)
    panel_votes(fig.add_subplot(gsp[2]), q, m)
    title = demo
    fig.text(0.01, 0.955, f'{title} · query {q.name}', fontsize=18, fontweight='bold', va='center')
    fig.text(0.01, 0.91, _status(q, row, outc), fontsize=15, va='center', color=OUTCOME_COLOUR.get(outc, '#333333'),
             fontweight='bold' if outc == 'wrong' else 'normal')
    fig.legend(handles=legend_handles(), loc='lower center', ncol=9, frameon=False, fontsize=12,
               bbox_to_anchor=(0.5, 0.0), handletextpad=0.3, columnspacing=1.2)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


# ---- summary --------------------------------------------------------------------------------------------
def _counts(df: pd.DataFrame, icp=False):
    f, w = ('found_icp', 'wrong_icp') if icp else ('found', 'wrong')
    inm = df[df['in_map']] if 'in_map' in df else df
    out = df[~df['in_map']] if 'in_map' in df else df.iloc[:0]
    return dict(n=len(inm), found=int(inm[f].sum()), wrong=int(inm[w].sum()),
                none=int(len(inm) - inm[f].sum() - inm[w].sum()), n_out=len(out),
                out_answered=int(out['answered'].sum()) if len(out) else 0)


def summary_figure(demo_dir: Path, out: Path, baseline: str | None = None, demo: str = '', variants=None,
                   subtitle: str = ''):
    files = sorted((demo_dir / 'results').glob('*.csv'))
    # one variant per name; files of one part each (<variant>__tune.csv, <variant>__report.csv) are joined
    stems = list(dict.fromkeys(f.stem[:-len(sfx)] if (sfx := next((x for x in ('__tune', '__report') if f.stem.endswith(x)),
                                                                   '')) else f.stem for f in files))
    if variants:
        stems = [v for v in variants if v in stems]
    tabs = {v: D.load_results(demo_dir, v) for v in stems}
    tabs = {k: v for k, v in tabs.items() if v is not None and 'found' in v}
    if not tabs:
        return None
    if baseline is None:
        cand = [k for k in tabs if any(s in k.lower() for s in ('feature', 'baseline', 'bevplace', 'netvlad', 'feat_only',
                                                                 'treeloc'))]
        baseline = cand[0] if cand else None
    names = [k for k in tabs if k != baseline] + ([baseline] if baseline in tabs else [])
    parts = sorted({p for t in tabs.values() for p in (t['part'].unique() if 'part' in t else ['all'])},
                   key=lambda p: {'tune': 0, 'report': 1}.get(p, 2))
    rows = []      # (label, counts) per bar, per part
    for nm in names:
        t = tabs[nm]
        for icp in ([False, True] if 'found_icp' in t else [False]):
            lab = nm + (' (baseline)' if nm == baseline else '') + (
                (' · after ICP' if icp else ' · before ICP') if 'found_icp' in t else '')
            rows.append((lab, nm, icp))
    fig, axes = plt.subplots(1, len(parts) + 1, figsize=(8.5 * len(parts) + 5.5, max(5.0, 2.4 + 0.62 * len(rows))),
                             gridspec_kw=dict(width_ratios=[1.5] * len(parts) + [0.8]), squeeze=False)
    axes = axes[0]
    for ax, part in zip(axes, parts):
        y = np.arange(len(rows))[::-1]
        for yy, (lab, nm, icp) in zip(y, rows):
            t = tabs[nm]
            t = t[t['part'] == part] if 'part' in t else t
            c = _counts(t, icp)
            if not c['n']:
                continue
            left = 0
            for key, col in (('found', MPL['found']), ('wrong', MPL['wrong']), ('none', MPL['none'])):
                v = 100 * c[key] / c['n']
                ax.barh(yy, v, left=left, color=col, height=0.72, edgecolor='white', linewidth=1.5)
                left += v
            ax.text(102, yy, f"{c['found']}/{c['n']} found, {c['wrong']} wrong"
                    + (f"\nnot in map: {c['out_answered']}/{c['n_out']} answered" if c['n_out'] else ''),
                    va='center', fontsize=11, color=MPL['text'])
        ax.set_yticks(y)
        ax.set_yticklabels([r[0] for r in rows] if ax is axes[0] else [''] * len(rows))
        ax.set_xlim(0, 205)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.spines['bottom'].set_bounds(0, 100)
        ax.set_xlabel('share of in-map queries (%)', x=100 / 205 / 2)
        ax.set_title(f'part: {part}', loc='left')
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_axisbelow(True)
        for v in (25, 50, 75, 100):
            ax.axvline(v, color='#e5e5e5', lw=0.8, zorder=0)
    # cumulative translation error of the answers to in-map queries (first part with data)
    ax = axes[-1]
    tmax = max([np.nanmax(t['te']) for t in tabs.values() if t['te'].notna().any()] or [1.0]) * 2
    shown = names if variants else ([v for v in names if v != baseline][:4] + ([baseline] if baseline in tabs else []))
    palette = [MPL['estimate'], MPL['matched'], '#CC79A7', '#56B4E9', '#7A4FB5', '#A6761D']
    for k, nm in enumerate(shown):
        t = tabs[nm]
        t = t[t['in_map'] & t['answered']] if 'in_map' in t else t[t['answered']]
        n_all = int(tabs[nm]['in_map'].sum()) if 'in_map' in tabs[nm] else len(tabs[nm])
        te = np.sort(t['te'].dropna().to_numpy())
        if not len(te) or not n_all:
            continue
        col = MPL['truth'] if nm == baseline else palette[k % len(palette)]
        ax.step(np.r_[te, tmax], 100 * np.r_[np.arange(1, len(te) + 1), len(te)] / n_all, where='post', lw=2.2,
                color=col, ls='--' if nm == baseline else '-', label=nm)
    ax.set_xscale('log')
    ax.set_xlabel('translation error (m, before ICP)' if any('found_icp' in t for t in tabs.values())
                  else 'translation error (m)')
    ax.set_ylabel('in-map queries (%)')
    ax.set_ylim(0, 100)
    ax.set_title('cumulative error', loc='left')
    ax.grid(color='#e5e5e5', lw=0.8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, loc='center right', fontsize=10)
    hs = [Line2D([], [], color=MPL['found'], lw=8, label='found'), Line2D([], [], color=MPL['wrong'], lw=8, label='wrong'),
          Line2D([], [], color=MPL['none'], lw=8, label='no answer')]
    fig.legend(handles=hs, loc='upper right', ncol=3, frameon=False)
    fig.suptitle(f'{demo}: results' + (f' · {subtitle}' if subtitle else ''), x=0.01, ha='left',
                 fontsize=17, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


# ---- comparison with the baselines -------------------------------------------------------------------------
def compare_table_from_results(demo_dir: Path, variants: list[str], labels: dict | None = None, part: str | None = None,
                               icp: bool = False, group: str | None = None) -> pd.DataFrame:
    """Rows (group, method, n, found, wrong, n_out, out_answered) from the result files of the variants, for one
    part (default: report if present, else all rows); with ``icp`` a second group after the common ICP."""
    rows = []
    for v in variants:
        t = D.load_results(demo_dir, v)
        if t is None or 'found' not in t:
            continue
        p_ = part or ('report' if 'part' in t and (t['part'] == 'report').any() else None)
        tt = t[t['part'] == p_] if p_ and 'part' in t else t
        g = group or (f'part: {p_}' if p_ else 'all queries')
        for after in ([False, True] if icp and 'found_icp' in tt else [False]):
            c = _counts(tt, after)
            rows.append(dict(group=g + (' · after ICP' if after else (' · before ICP' if icp else '')),
                             method=(labels or {}).get(v, v), n=c['n'], found=c['found'], wrong=c['wrong'],
                             n_out=c['n_out'], out_answered=c['out_answered']))
    return pd.DataFrame(rows)


def compare_table_by_groups(demo_dir: Path, variants: list[str], labels: dict, groups: list[tuple]) -> pd.DataFrame:
    """Rows (group, method, n, found, wrong, n_out, out_answered) per group (label, part or None, query prefix
    or None). In-map queries: ``category == 'in_map'`` when the results have a category column (other
    categories, such as cross-session pairs, are left out), else ``in_map``; not-in-map queries likewise."""
    rows = []
    for grp in groups:
        label, part, prefix = grp[:3]
        category = grp[3] if len(grp) > 3 else 'in_map'
        for v in variants:
            t = D.load_results(demo_dir, v)
            if t is None or 'found' not in t:
                continue
            if part is not None and 'part' in t:
                t = t[t['part'] == part]
            if prefix is not None:
                t = t[t['query'].astype(str).str.startswith(prefix)]
            if 'category' in t:
                inm = t[t['category'] == category]
                out_ = t[t['category'] == 'not_in_map'] if category == 'in_map' else t.iloc[:0]
            else:
                inm, out_ = t[t['in_map']], t[~t['in_map']]
            if not len(inm):
                continue
            rows.append(dict(group=label, method=labels.get(v, v), n=len(inm), found=int(inm['found'].sum()),
                             wrong=int(inm['wrong'].sum()), n_out=len(out_), out_answered=int(out_['answered'].sum())))
    return pd.DataFrame(rows)


def comparison_figure(table: pd.DataFrame, out: Path, title: str, ylabel='share of in-map queries (%)',
                      found_label='found', note: str = '', widths: list[float] | None = None):
    """Found and wrong side by side per method, one panel per group, counts as labels. With six or more
    methods the bars are horizontal (method names once, on the left)."""
    import textwrap
    groups = list(dict.fromkeys(table['group']))
    k = max(table.groupby('group').size())
    if k >= 6:
        return _comparison_horizontal(table, out, title, ylabel, found_label, note, groups, k)
    wr = widths or [1.0] * len(groups)
    fig, axes = plt.subplots(1, len(groups), figsize=(max(5.5, 1.5 * k + 1.5) * sum(wr), 6.8), squeeze=False,
                             gridspec_kw=dict(width_ratios=wr))
    w = 0.38
    for ax, g in zip(axes[0], groups):
        t = table[table['group'] == g].reset_index(drop=True)
        x = np.arange(len(t))
        den = np.maximum(t['n'].to_numpy(float), 1)
        f, wr = 100 * t['found'] / den, 100 * t['wrong'] / den
        ax.bar(x - w / 2, f, w, color=MPL['found'], label=found_label, edgecolor='white', linewidth=1.5)
        ax.bar(x + w / 2, wr, w, color=MPL['wrong'], label='wrong', edgecolor='white', linewidth=1.5)
        for i, r in t.iterrows():
            ax.text(x[i] - w / 2, f[i] + 1.5, f"{r['found']}/{r['n']}", ha='center', va='bottom', fontsize=11.5)
            ax.text(x[i] + w / 2, wr[i] + 1.5, f"{r['wrong']}", ha='center', va='bottom', fontsize=11.5,
                    color=MPL['wrong'] if r['wrong'] else MPL['text'], fontweight='bold' if r['wrong'] else 'normal')
            if r.get('n_out'):
                ax.text(x[i], -0.2, f"not in map:\n{r['out_answered']}/{r['n_out']} answered", ha='center', va='top',
                        fontsize=10, color='#555555', transform=ax.get_xaxis_transform())
        ax.set_xticks(x)
        ax.set_xticklabels([textwrap.fill(str(m), 19) for m in t['method']], fontsize=11)
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel(ylabel if ax is axes[0, 0] else '')
        ax.set_title(g, loc='left')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#e5e5e5', lw=0.8)
        ax.set_axisbelow(True)
    axes[0, 0].legend(frameon=False, loc='upper right', ncol=2)
    fig.suptitle(title, x=0.01, ha='left', fontsize=16, fontweight='bold')
    if note:
        note = textwrap.fill(note, int(fig.get_figwidth() * 12))
        fig.text(0.01, 0.005, note, fontsize=10.5, color='#555555', va='bottom')
    fig.tight_layout(rect=(0, 0.04 + 0.03 * note.count('\n') + (0.03 if note else 0), 1, 0.93))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def _comparison_horizontal(table, out, title, xlabel, found_label, note, groups, k):
    import textwrap
    methods = list(dict.fromkeys(table['method']))
    fig, axes = plt.subplots(1, len(groups), figsize=(5.6 * len(groups) + 3.2, 0.62 * k + 2.6), squeeze=False,
                             sharey=True)
    h = 0.38
    y0 = np.arange(len(methods))[::-1]
    for ax, g in zip(axes[0], groups):
        t = table[table['group'] == g].set_index('method').reindex(methods)
        den = np.maximum(t['n'].to_numpy(float), 1)
        f, wr = 100 * t['found'] / den, 100 * t['wrong'] / den
        ax.barh(y0 + h / 2, f, h, color=MPL['found'], label=found_label, edgecolor='white', linewidth=1)
        ax.barh(y0 - h / 2, wr, h, color=MPL['wrong'], label='wrong', edgecolor='white', linewidth=1)
        for yi, (mth, r), fi, wi in zip(y0, t.iterrows(), f, wr):
            if np.isnan(fi):
                continue
            ax.text(fi + 1.2, yi + h / 2, f"{int(r['found'])}/{int(r['n'])}", va='center', fontsize=10.5)
            lab = f"{int(r['wrong'])} wrong"
            if r.get('n_out'):
                lab += f" · not in map {int(r['out_answered'])}/{int(r['n_out'])}"
            ax.text(wi + 1.2, yi - h / 2, lab, va='center', fontsize=9.5,
                    color=MPL['wrong'] if r['wrong'] else '#555555', fontweight='bold' if r['wrong'] else 'normal')
        ax.set_xlim(0, 130)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel(xlabel)
        ax.set_title(g, loc='left')
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines['bottom'].set_bounds(0, 100)
        for v in (25, 50, 75, 100):
            ax.axvline(v, color='#e5e5e5', lw=0.8, zorder=0)
    axes[0, 0].set_yticks(y0)
    axes[0, 0].set_yticklabels([textwrap.fill(m, 26) for m in methods], fontsize=11.5)
    axes[0, 0].legend(frameon=False, loc='lower right', fontsize=10.5)
    fig.suptitle(title, x=0.01, ha='left', fontsize=16, fontweight='bold')
    if note:
        note = textwrap.fill(note, int(fig.get_figwidth() * 12))
        fig.text(0.01, 0.005, note, fontsize=10.5, color='#555555', va='bottom')
    fig.tight_layout(rect=(0, 0.03 + 0.035 * (note.count('\n') + 1) if note else 0, 1, 0.92))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def coverage_figure(demo_dir: Path, variant: str, maps: dict, out: Path, title: str, part: str = 'report',
                    note: str = ''):
    """Where on the map the method works: the true position of every in-map query of a part, coloured by
    accepted (correct), best group correct but rejected, best group wrong (columns found, best_found, true_x,
    true_y, map). One panel per map, over its background image."""
    t = D.load_results(demo_dir, variant)
    t = t[(t['part'] == part) & t['in_map']] if 'part' in t else t[t['in_map']]
    t = t.assign(best_found=t['best_found'].astype(str).str.lower().isin(['true', '1', '1.0']))
    cats = [('accepted, correct', MPL['found'], 'o', 40, lambda r: r['found']),
            ('best group correct, rejected', '#56B4E9', 'o', 22, lambda r: ~r['found'] & r['best_found']),
            ('best group wrong', MPL['wrong'], 'x', 16, lambda r: ~r['found'] & ~r['best_found'])]
    keys = [k for k in maps if (t['map'].astype(str) == str(k)).any()]
    fig, axes = plt.subplots(1, len(keys), figsize=(9.5 * len(keys), 6.6), squeeze=False)
    for ax, k in zip(axes[0], keys):
        m = D.load_map(demo_dir / maps[k])
        e = m.extent()
        img = _bg(str(m.bg_image)) if m.bg_image is not None else None
        if img is not None:
            ax.imshow(img[::4, ::4], extent=list(e), alpha=0.55, zorder=0)
        tk = t[t['map'].astype(str) == str(k)]
        for lab, col, mk, sz, sel in cats:
            r = tk[sel(tk)]
            ax.scatter(r['true_x'], r['true_y'], s=sz, c=col, marker=mk, linewidths=1.2 if mk == 'x' else 0.6,
                       edgecolors='white' if mk == 'o' else None, zorder=3 if lab.startswith('accepted') else 2,
                       label=f'{lab}: {len(r)}')
        ax.set_xlim(e[0], e[1])
        ax.set_ylim(e[2], e[3])
        _scale_bar(ax, list(e))
        ax.set_title(f'floor {k}: {len(tk)} queries ({part} part)', loc='left')
        ax.legend(loc='upper right', frameon=True, framealpha=0.9, fontsize=11)
        _plain(ax)
    fig.suptitle(title, x=0.01, ha='left', fontsize=16, fontweight='bold')
    if note:
        import textwrap
        fig.text(0.01, 0.01, textwrap.fill(note, int(fig.get_figwidth() * 12)), fontsize=10.5, color='#555555',
                 va='bottom')
    fig.tight_layout(rect=(0, 0.07 if note else 0, 1, 0.94))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


METHOD_COLOURS = ['#E69F00', '#F3C877', '#56B4E9', '#7A4FB5', '#A6761D', '#CC79A7']   # ours first (orange shades)


def grouped_found_figure(table: pd.DataFrame, out: Path, title: str, note: str = '', ylabel='found (%)',
                         set_labels: dict | None = None):
    """Per set (x) one bar per method: found in percent, wrong answers as numbers above the bars; per method
    the not-in-map queries answered in the legend. ``table``: set, method, n, found, wrong[, n_out, out_answered]."""
    import textwrap
    sets = list(dict.fromkeys(table['set']))
    methods = list(dict.fromkeys(table['method']))
    w = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(max(9, 1.6 * len(sets) * len(methods) * 0.6 + 4), 6.2))
    for k, mth in enumerate(methods):
        t = table[table['method'] == mth].set_index('set').reindex(sets)
        x = np.arange(len(sets)) + (k - (len(methods) - 1) / 2) * w
        f = 100 * t['found'] / t['n'].clip(lower=1)
        lab = mth
        if 'n_out' in t and t['n_out'].notna().any() and float(t['n_out'].fillna(0).sum()) > 0:
            lab += f" (not in map: {int(t['out_answered'].fillna(0).sum())}/{int(t['n_out'].fillna(0).sum())} answered)"
        ax.bar(x, f, w * 0.92, color=METHOD_COLOURS[k % len(METHOD_COLOURS)], label=lab, edgecolor='white', lw=1)
        for xi, fi, wi in zip(x, f, t['wrong']):
            if np.isnan(fi):
                continue
            val = f'{fi:.1f}' if fi < 99.95 else '100'
            wrong = int(wi) if wi == wi and wi > 0 else 0
            ax.text(xi, fi + 0.8, val + (f'  ({wrong} wrong)' if wrong else ''), ha='center', va='bottom',
                    fontsize=9.5, rotation=90, color=MPL['wrong'] if wrong else MPL['text'],
                    fontweight='bold' if wrong else 'normal')
    ax.set_xticks(np.arange(len(sets)))
    ax.set_xticklabels([f'{st}\n{(set_labels or {}).get(st, "")}'.rstrip() for st in sets], fontsize=12)
    ax.set_ylim(0, 135)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.spines['left'].set_bounds(0, 100)
    ax.set_ylabel(ylabel)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#e5e5e5', lw=0.8)
    ax.set_axisbelow(True)
    two_lines = bool(set_labels)
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.2 if two_lines else -0.09), ncol=2,
              fontsize=11)
    if two_lines:
        fig.set_figheight(fig.get_figheight() + 0.8)
    fig.suptitle(title, x=0.01, ha='left', fontsize=16, fontweight='bold')
    if note:
        fig.text(0.01, 0.01, textwrap.fill(note, int(fig.get_figwidth() * 12)), fontsize=10.5, color='#555555',
                 va='bottom')
    fig.tight_layout(rect=(0, 0.06 if note else 0, 1, 0.94))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def share_lines_figure(series: dict, out: Path, title: str, n_total: int, note: str = '',
                       xlabel='share of query objects kept (%)'):
    """Found queries against a varied share (one line per method, counts at the points).
    ``series``: method -> list of (share %, found)."""
    import textwrap
    fig, ax = plt.subplots(figsize=(10, 6.2))
    for k, (mth, pts) in enumerate(series.items()):
        pts = sorted(pts, reverse=True)
        x = [p_[0] for p_ in pts]
        y = [100 * p_[1] / n_total for p_ in pts]
        col = METHOD_COLOURS[[0, 3, 2, 4][k % 4]] if k else METHOD_COLOURS[0]
        ax.plot(x, y, '-o', color=col, lw=2.5, ms=9, label=mth, mec='white', mew=1.2)
        dy = -20 if k == 0 else 9              # the first line's labels below its points (lines meet at 100 %)
        for xi, yi, (_, fo) in zip(x, y, pts):
            ax.annotate(f'{fo}', (xi, yi), textcoords='offset points', xytext=(0, dy), ha='center', fontsize=11,
                        color=col, fontweight='bold')
    ax.set_xlim(105, 25)                        # fewer objects to the right
    ax.set_xticks([100, 50, 30])
    ax.set_ylim(0, 105)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f'found (% of {n_total} in-map queries)')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(color='#e5e5e5', lw=0.8)
    ax.legend(frameon=False, loc='lower left', fontsize=12)
    fig.suptitle(title, x=0.01, ha='left', fontsize=16, fontweight='bold')
    if note:
        fig.text(0.01, 0.01, textwrap.fill(note, int(fig.get_figwidth() * 12)), fontsize=10.5, color='#555555',
                 va='bottom')
    fig.tight_layout(rect=(0, 0.08 if note else 0, 1, 0.94))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


# ---- overview for a slide --------------------------------------------------------------------------------
def _margin(q: D.Query) -> float:
    line = q.extra.get('accept_line')
    return q.count - float(line) if line is not None else q.count / max(q.n, 1)


def _pick_example(demo_dir: Path, variant: str, name: str | None, pick: str = 'success', prefer: list | None = None):
    """``success``: the found query with the most matches. ``hard``: a wrong answer, else an in-map query
    without answer, else the found query with the smallest margin over the acceptance line."""
    files, df = D.select_queries(demo_dir, variant, 'all', 0, [name] if name else None)
    rows = D.rows_of(df)
    if not files:
        raise SystemExit(f'no debug files in {demo_dir}/debug/{variant}')
    if name is not None:
        q = D.load_query(files[0])
        return q, rows.get(q.name), df
    qs = [D.load_query(f) for f in files]
    out = {q.name: D.outcome(rows.get(q.name), q) for q in qs}
    found = [q for q in qs if out[q.name] == 'found']
    if prefer and pick != 'hard':     # examples from the named runs if there are any
        found = [q for q in found if any(p_ in q.name for p_ in prefer)] or found
    if pick == 'hard':
        for c in ('wrong', 'missed'):
            hit = [q for q in qs if out[q.name] == c]
            if hit:
                q = max(hit, key=lambda q: q.n)
                break
        else:
            q = min(found or qs, key=_margin)
    else:
        if not found:                 # no accepted correct answer: the tile says so (no rejected query as example)
            acc = [q for q in qs if q.accepted]
            return None, ('no accepted query' if not acc else 'no correct accepted query'), df
        q = max(found, key=lambda q: q.count)
    return q, rows.get(q.name), df


def overview_figure(demos: list[tuple], out: Path, pick: str = 'success'):
    """One column per demo: sensor, map, votes of one query (``pick`` = success | hard). ``demos`` holds
    (name, folder, variant, query or None[, results variant for the computed line])."""
    n = len(demos)
    fig = plt.figure(figsize=(5.6 * n, 15.5))
    gsp = fig.add_gridspec(3, n, height_ratios=[0.8, 1, 1], hspace=0.16, wspace=0.05, left=0.01, right=0.99, top=0.835,
                           bottom=0.07 if n >= 3 else 0.09)
    import textwrap
    for k, item in enumerate(demos):
        demo, ddir, variant, qname = item[:4]
        stats_variant = item[4] if len(item) > 4 else None
        prefer = item[5] if len(item) > 5 else None
        q, row, df = _pick_example(ddir, variant, qname, pick, prefer)
        if stats_variant:             # the computed line from another result file (the examples are a pick)
            df = D.load_results(ddir, stats_variant)
            variant_label = stats_variant
        else:
            variant_label = variant
        fig.text((k + 0.5) / n, 0.99, textwrap.fill(D.demo_title(ddir, demo, variant=variant), 34), ha='center', va='top',
                 fontsize=17, fontweight='bold', linespacing=1.1)
        if q is None:                 # nothing to show: say why instead of showing a failure as the example
            ax = fig.add_subplot(gsp[:, k])
            ax.text(0.5, 0.55, f'{row}\nin the debug files of\n{variant}', ha='center', va='center', fontsize=15,
                    color='#555555', transform=ax.transAxes)
            ax.axis('off')
            line = 'example: none'
        else:
            m = D.map_of_query(q, ddir)
            if m is None:
                mp = D.find_map(ddir, variant)
                m = D.load_map(mp) if mp is not None else None
            outc = D.outcome(row, q)
            panel_sensor(fig.add_subplot(gsp[0, k]), q, title='sensor')
            panel_map(fig.add_subplot(gsp[1, k]), q, m, outc, title='map: pose and matches')
            panel_votes(fig.add_subplot(gsp[2, k]), q, m, title='votes over the map')
            line = ('hard case: ' if pick == 'hard' else 'example: ') + _short_status(q, row, outc)
        headline = D.demo_info(ddir, variant).get('headline')
        if headline:                  # checked numbers written by the lead session replace the computed line
            line = (headline if isinstance(headline, str) else '\n'.join(headline)) + '\n' + line
        elif df is not None and 'found' in df:
            rep = 'part' in df and (df['part'] == 'report').any()
            c = _counts(df[df['part'] == 'report'] if rep else df)
            line = (f"{variant_label} · {'report part' if rep else 'all queries'}: {100 * c['found'] / max(c['n'], 1):.0f} % found, "
                    f"{c['wrong']} wrong (n = {c['n']})\n" + line)
        line = '\n'.join(textwrap.fill(x, 46) for x in line.split('\n'))
        fig.text((k + 0.5) / n, 0.89, line, ha='center', va='center', fontsize=12.5, color='#333333', linespacing=1.4)
    fig.legend(handles=legend_handles(), loc='lower center', ncol=9 if n >= 4 else 3, frameon=False,
               fontsize=13)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


# ---- command line ------------------------------------------------------------------------------------------
def main(argv=None):
    import sys
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == 'overview':
        ap = argparse.ArgumentParser(description='one slide figure, one example per demo')
        ap.add_argument('--demo', nargs='+', required=True, help='name=demo_dir:variant[:query]')
        ap.add_argument('--out', type=Path, required=True)
        ap.add_argument('--pick', choices=['success', 'hard'], default='success')
        a = ap.parse_args(argv[1:])
        demos = []
        for s in a.demo:
            name, rest = s.split('=', 1)
            parts = rest.split(':')
            demos.append((name, Path(parts[0]), parts[1], parts[2] if len(parts) > 2 else None))
        print(overview_figure(demos, a.out, a.pick))
        return
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('demo_dir', type=Path)
    ap.add_argument('--variant', required=True)
    ap.add_argument('--baseline', help='feature-only baseline variant (default: a variant named feature/baseline/...)')
    ap.add_argument('--demo', help='demo name for titles (default: folder name)')
    ap.add_argument('--only', choices=['all', 'failures', 'successes'], default='all')
    ap.add_argument('--max', type=int, default=0)
    ap.add_argument('--queries', nargs='*')
    ap.add_argument('--variants', nargs='*', help='result files in the summary (default: all)')
    ap.add_argument('--no-queries', action='store_true', help='only the summary figure')
    ap.add_argument('--no-summary', action='store_true', help='no summary figure')
    a = ap.parse_args(argv)
    demo = D.demo_title(a.demo_dir, a.demo or a.demo_dir.name, variant=a.variant)
    out = a.demo_dir / 'figures'
    s = None if a.no_summary else summary_figure(a.demo_dir, out / 'summary.png', a.baseline, demo, a.variants)
    if s:
        print(s)
    if a.no_queries:
        return
    files, df = D.select_queries(a.demo_dir, a.variant, a.only, a.max, a.queries)
    rows = D.rows_of(df)
    mp = D.find_map(a.demo_dir, a.variant)
    maps = {}
    for f in files:
        q = D.load_query(f)
        m = D.map_of_query(q, a.demo_dir, maps)       # the map in or named by the debug file, else the demo's map
        if m is None and mp is not None:
            m = maps.setdefault(str(mp), D.load_map(mp))
        print(query_figure(q, m, rows.get(q.name), out / f'query_{a.variant}_{q.name}.png', demo), flush=True)
        if q.vote_t is not None and len(q.vote_t):
            print(votes_figure(q, m, rows.get(q.name), out / f'votes_{a.variant}_{q.name}.png', demo), flush=True)


if __name__ == '__main__':
    main()
