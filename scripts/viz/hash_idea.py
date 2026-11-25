"""Plain figures that explain the hash idea on a small 2D example (one heading, axis labels, a legend; no other text).

The scene is generated (fixed seed): map landmarks in a square, a query that sees the landmarks within a range of an
unknown pose, with position noise, missing landmarks and extra ones. The steps are those of the engine in their
simplest form: triples of an anchor and its nearest neighbours, the descriptor of ``core/triples.py`` (longest side
L, position of the third point along and across it), a radius lookup in the descriptor space, a rigid fit per
candidate, votes for a pose, and the count of query landmarks that land on map landmarks.

    env -u PYTHONPATH uv run python scripts/viz/hash_idea.py

Output: data/work/demos/_viz/hash_idea/hash_<n>_<name>.png
"""
from __future__ import annotations

import math
import os
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Patch
from scipy.spatial import cKDTree

from ellipse_recog.core.triples import canonical_2d

ROOT = Path(os.environ.get('WORK_ROOT', 'data/work')) / 'demos' / '_viz' / 'hash_idea'
GREY, BLUE, ORANGE, GREEN, RED, BLACK = '#8c8c8c', '#0072B2', '#E69F00', '#009E73', '#D55E00', '#222222'

SIDE, N_MAP, MIN_DIST = 400.0, 700, 6.0       # map square (m), landmarks, smallest distance between two
RANGE, NOISE, MISS, EXTRA = 45.0, 0.25, 0.25, 0.15
TAKE, TOL = 8, 1.0                            # neighbours per anchor, lookup radius in the descriptor space (m)
CELL, ANG = 3.0, math.radians(10.0)           # vote bin
COUNT_R = 1.0


def rot(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def scene(seed=4):
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < N_MAP:
        p = rng.uniform(0, SIDE, 2)
        if not pts or np.min(np.linalg.norm(np.array(pts) - p, axis=1)) > MIN_DIST:
            pts.append(p)
    m = np.array(pts)
    t, head = np.array([255.0, 150.0]), math.radians(125.0)
    seen = np.flatnonzero(np.linalg.norm(m - t, axis=1) < RANGE)
    seen = seen[rng.random(len(seen)) > MISS]
    q = (m[seen] - t) @ rot(head) + rng.normal(0, NOISE, (len(seen), 2))      # sensor frame: R^T (m - t)
    n_extra = int(round(EXTRA * len(seen)))
    r, a = RANGE * np.sqrt(rng.random(n_extra)), rng.uniform(0, 2 * math.pi, n_extra)
    q = np.vstack([q, np.c_[r * np.cos(a), r * np.sin(a)]])
    src = np.r_[seen, -np.ones(n_extra, int)]
    return m, q, src, t, head


def triples(x):
    """Triples (anchor, two of its TAKE nearest neighbours): index rows (T, 3), canonical descriptor and order."""
    _, nb = cKDTree(x).query(x, TAKE + 1)
    idx = np.array([(a, nb[a, i], nb[a, j]) for a in range(len(x)) for i, j in combinations(range(1, TAKE + 1), 2)])
    idx = idx[np.unique(np.sort(idx, 1), axis=0, return_index=True)[1]]      # a triple of several anchors counts once
    h, order, ok = canonical_2d(x[idx])
    return np.take_along_axis(idx, order, 1)[ok], h[ok], nb


def fit(src, dst):
    """Rigid fit dst = R src + t of point sets (..., 3, 2): heading and translation."""
    cs, cd = src.mean(-2, keepdims=True), dst.mean(-2, keepdims=True)
    a, b = src - cs, dst - cd
    head = np.arctan2((a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]).sum(-1), (a * b).sum((-1, -2)))
    c, s = np.cos(head), np.sin(head)
    R = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)
    t = cd[..., 0, :] - np.einsum('...ij,...j->...i', R, cs[..., 0, :])
    res = np.linalg.norm(np.einsum('...ij,...kj->...ki', R, src) + t[..., None, :] - dst, axis=-1).max(-1)
    return head, t, res


def plain(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_aspect('equal')


def below(ax, ncol=2, y=-0.13, **kw):
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, y), ncol=ncol, fontsize=8, frameon=False, **kw)


def save(fig, name):
    ROOT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(ROOT / name, dpi=150)
    plt.close(fig)
    print('wrote', ROOT / name)


def tri(ax, p, colour, lw=1.8, label=None, ls='-', z=5):
    ax.plot(*np.vstack([p, p[:1]]).T, ls, color=colour, lw=lw, label=label, zorder=z)


def main():
    m, q, src, t_true, head_true = scene()
    qi, qh, qnb = triples(q)
    mi, mh, _ = triples(m)
    tree = cKDTree(mh)
    hits = tree.query_ball_point(qh, TOL)
    cq = np.repeat(np.arange(len(qi)), [len(h) for h in hits])
    cm = np.concatenate([np.asarray(h, int) for h in hits])
    head, t, res = fit(q[qi[cq]], m[mi[cm]])
    true_c = (src[qi[cq]] == mi[cm]).all(1)                       # evaluation only: the same three landmarks
    print(f'{len(m)} map landmarks, {len(q)} query landmarks, {len(mi)} map triples, {len(qi)} query triples, '
          f'{len(cq)} candidates, {int(true_c.sum())} true')

    # the example triple: a query triple with one true candidate and a few chance candidates
    n_true = np.bincount(cq[true_c], minlength=len(qi))
    n_all = np.bincount(cq, minlength=len(qi))
    span = qh[:, 0]
    good = np.flatnonzero((n_true == 1) & (n_all >= 4) & (n_all <= 7) & (span > 20) & (np.abs(qh[:, 2]) > 6))
    e = good[np.argmax(span[good])]
    anchor = next(a for a in qi[e] if set(qi[e]) <= set(qnb[a]))
    ce = np.flatnonzero(cq == e)

    # 1. the scene
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.6), gridspec_kw=dict(width_ratios=[1, 1.25]))
    a1.scatter(*q.T, s=22, c=BLUE, label=f'query landmarks ({len(q)})')
    a1.plot(0, 0, marker=(3, 0, -90), ms=13, c=ORANGE, ls='none', label='sensor')
    plain(a1, 'sensor frame: forward (m)', 'left (m)')
    below(a1)
    a2.scatter(*m.T, s=7, c=GREY, label=f'map landmarks ({len(m)})')
    a2.add_patch(Circle(t_true, RANGE, fill=False, ec=BLUE, ls='--', lw=1.5, label='place of the query (unknown)'))
    plain(a2, 'map frame: east (m)', 'north (m)')
    below(a2)
    fig.suptitle('A query and the map: two sets of landmarks')
    save(fig, 'hash_1_scene.png')

    # 2. triples of one anchor
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    ax.scatter(*q.T, s=22, c=GREY, label='query landmarks')
    nb = qnb[anchor, 1:]
    first = True
    for i, j in combinations(nb, 2):
        tri(ax, q[[anchor, i, j]], '#9ecae1', lw=0.5, z=1, label='its 28 triples' if first else None)
        first = False
    ax.scatter(*q[nb].T, s=60, facecolors='none', edgecolors=BLUE, lw=1.5, label='8 nearest neighbours', zorder=6)
    ax.scatter(*q[anchor], s=110, c=ORANGE, marker='*', label='anchor', zorder=7)
    tri(ax, q[qi[e]], RED, lw=2.2, label='one triple', z=6)
    plain(ax, 'forward (m)', 'left (m)')
    below(ax)
    fig.suptitle('Triples: an anchor landmark with two of its nearest neighbours')
    save(fig, 'hash_2_triples.png')

    # 3. the descriptor: the triple in the frame of its longest side, the map triples of the lookup next to it
    def frame_of(p):
        a, b, c = p
        u = (b - a) / np.linalg.norm(b - a)
        v = np.array([-u[1], u[0]])
        return np.array([[0, 0], [(b - a) @ u, 0], [(c - a) @ u, (c - a) @ v]])
    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    for k, c in enumerate(ce):
        f = frame_of(m[mi[cm[c]]])
        tri(ax, f, GREY, lw=1.0, z=2, label='map triples within the tolerance' if k == 0 else None)
        ax.scatter(*f.T, s=14, c=GREY, zorder=3)
    f = frame_of(q[qi[e]])
    tri(ax, f, RED, lw=2.2, label='query triple', z=5)
    ax.scatter(*f.T, s=40, c=RED, zorder=6)
    for p, name in zip(f, 'ABC'):
        ax.annotate(name, p, xytext=(6, 7), textcoords='offset points', fontsize=12)
    L, al, ac = qh[e]
    ax.plot([], [], ' ', label=f'hash = (L, along, across) = ({L:.1f}, {al:.1f}, {ac:.1f}) m')
    plain(ax, 'along the longest side AB (m)', 'across (m)')
    ax.margins(0.08, 0.2)
    below(ax, ncol=3, y=-0.2)
    fig.suptitle('Hash of a triple: the longest side and the place of the third point')
    save(fig, 'hash_3_descriptor.png')

    # 4. the lookup in the descriptor space (the slice of map triples with L near the query's L)
    fig, ax = plt.subplots(figsize=(7.4, 6.0))
    sl = np.abs(mh[:, 0] - L) < TOL
    ax.scatter(mh[sl, 1], mh[sl, 2], s=6, c=GREY, label=f'map triples with L within {TOL:g} m of the query triple')
    ax.scatter(mh[cm[ce], 1], mh[cm[ce], 2], s=42, facecolors='none', edgecolors=BLUE, lw=1.5,
               label=f'candidates ({len(ce)})')
    ax.add_patch(Circle((al, ac), TOL, fill=False, ec=RED, lw=1.5, label=f'tolerance ({TOL:g} m)'))
    ax.scatter(al, ac, s=30, c=RED, marker='x', label='query triple', zorder=6)
    plain(ax, 'third point along AB (m)', 'third point across AB (m)')
    ax.set_xlim(al - 12, al + 6)
    ax.set_ylim(ac - 8, ac + 8)
    below(ax)
    fig.suptitle('Lookup: map triples with the same hash within a tolerance')
    save(fig, 'hash_4_lookup.png')

    # 5. the candidates of the example triple in the map; each gives a pose by a fit
    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    ax.scatter(*m.T, s=7, c=GREY, label='map landmarks')
    seen_t = seen_c = False
    for c in ce:
        col = GREEN if true_c[c] else RED
        lab = None
        if true_c[c] and not seen_t:
            lab, seen_t = 'candidate at the true place', True
        if not true_c[c] and not seen_c:
            lab, seen_c = 'candidates by chance', True
        tri(ax, m[mi[cm[c]]], col, lw=2.0, label=lab)
        ax.annotate('', t[c] + 28 * np.array([math.cos(head[c]), math.sin(head[c])]), t[c],
                    arrowprops=dict(arrowstyle='->', color=col, lw=2.0, mutation_scale=16))
        ax.plot(*t[c], 'o', ms=6, c=col)
    ax.plot([], [], marker=r'$\rightarrow$', ms=12, c=BLACK, ls='none', label='sensor pose of a candidate (fit)')
    plain(ax, 'east (m)', 'north (m)')
    below(ax)
    fig.suptitle('Candidates of one query triple: each one gives a pose')
    save(fig, 'hash_5_candidates.png')

    # 6. the votes of all candidates
    ok = res < 1.5 * TOL
    key = np.c_[np.floor(t[ok] / CELL), np.floor((head[ok] % (2 * math.pi)) / ANG)].astype(int)
    bins, inv, votes = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    best = []                                                     # best bins first; a neighbour of a chosen bin is skipped
    for b in np.argsort(-votes):
        d = np.abs(bins[best] - bins[b]) if best else np.empty((0, 3), int)
        d[:, 2] = np.minimum(d[:, 2], int(round(2 * math.pi / ANG)) - d[:, 2])
        if not (d <= 1).all(1).any():
            best.append(b)
        if len(best) == 25:
            break
    best = np.array(best)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5.6), gridspec_kw=dict(width_ratios=[1.15, 1]))
    in_best = np.isin(inv, np.flatnonzero((np.abs(bins[:, :2] - bins[best[0], :2]) <= 1).all(1)))
    a1.scatter(*t[ok][~in_best].T, s=5, c=GREY, label=f'votes ({int(ok.sum())} candidates)')
    a1.scatter(*t[ok][in_best].T, s=14, c=ORANGE, label='votes in and next to the best bin', zorder=4)
    a1.scatter(*t_true, s=160, facecolors='none', edgecolors=BLUE, lw=1.8, label='true place', zorder=5)
    a1.set_xlim(0, SIDE)
    a1.set_ylim(0, SIDE)
    plain(a1, 'voted position: east (m)', 'north (m)')
    below(a1)
    top = votes[best]
    a2.bar(np.arange(1, len(top) + 1), top, color=[ORANGE] + [GREY] * (len(top) - 1))
    a2.set_xlabel(f'vote bin, sorted ({CELL:g} m, {math.degrees(ANG):g} deg)')
    a2.set_ylabel('votes')
    below(a2, handles=[Patch(color=ORANGE, label='best bin'), Patch(color=GREY, label='other bins')])
    fig.suptitle('Vote: the poses of all candidates are counted in bins')
    save(fig, 'hash_6_votes.png')

    # 7. verification: the pose of each of the best bins is fitted and the query landmarks on map landmarks counted
    mtree = cKDTree(m)
    counts, poses = [], []
    for b in best[:8]:
        sel = np.flatnonzero(ok)[inv == b]
        h_b, t_b, _ = fit(q[qi[cq[sel]]].reshape(1, -1, 2), m[mi[cm[sel]]].reshape(1, -1, 2))
        p = q @ rot(h_b[0]).T + t_b[0]
        d, _ = mtree.query(p)
        counts.append(int((d < COUNT_R).sum()))
        poses.append((h_b[0], t_b[0], d < COUNT_R))
    h_a, t_a, hit = poses[0]
    p = q @ rot(h_a).T + t_a
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5.6), gridspec_kw=dict(width_ratios=[1.15, 1]))
    near = np.linalg.norm(m - t_a, axis=1) < RANGE * 1.25
    a1.scatter(*m[near].T, s=30, c=GREY, label='map landmarks')
    a1.scatter(*p[hit].T, s=70, facecolors='none', edgecolors=GREEN, lw=1.6, label=f'query landmarks on a map landmark ({int(hit.sum())})')
    a1.scatter(*p[~hit].T, s=40, c=RED, marker='x', label=f'query landmarks without one ({int((~hit).sum())})')
    a1.plot(*t_a, marker=(3, 0, math.degrees(h_a) - 90), ms=13, c=ORANGE, ls='none', label='answered pose')
    plain(a1, 'east (m)', 'north (m)')
    below(a1)
    a2.bar(np.arange(1, 9), counts, color=[ORANGE] + [GREY] * 7)
    a2.set_xlabel('vote bin, sorted by votes')
    a2.set_ylabel(f'query landmarks on map landmarks (of {len(q)})')
    below(a2, handles=[Patch(color=ORANGE, label='best bin'), Patch(color=GREY, label='other bins')])
    fig.suptitle('Verification: count of the query landmarks that land on map landmarks')
    save(fig, 'hash_7_count.png')
    err = np.linalg.norm(t_a - t_true)
    print(f'answer: {err:.2f} m, {math.degrees(abs((h_a - head_true + math.pi) % (2 * math.pi) - math.pi)):.2f} deg '
          f'from the truth; counts of the best bins {counts}')


if __name__ == '__main__':
    main()
