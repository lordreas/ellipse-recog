"""Synthetic demo folders in the format of the agent rules, for the player and the figures.

``make_demo(out_dir, dim)`` writes ``map_syn.npz`` (2D: with a drawn plan as background image),
``results/{ours,feature_only}.csv``, ``summary.json`` files and ``debug/ours/<query>.npz`` with every
field of the debug format: found, wrong, missed and not-in-map queries, votes with groups and weights,
a sensor image per query with the landmark pixels. Only for development and tests of ``viz``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def _rot2(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def _rot3(yaw, pitch=0.0, roll=0.0):
    from scipy.spatial.transform import Rotation
    return Rotation.from_euler('zyx', [yaw, pitch, roll]).as_matrix()


def _map2d(rng):
    """Corners and wall points of random buildings in a 240 x 160 m area; a drawn plan as background."""
    import cv2
    W, H, k = 240.0, 160.0, 5.0
    img = np.full((int(H * k), int(W * k), 3), 246, np.uint8)
    pts, kind = [], []
    for _ in range(46):
        w, h = rng.uniform(8, 26, 2)
        x0, y0 = rng.uniform(4, W - w - 4), rng.uniform(4, H - h - 4)
        c = np.array([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]])
        px = np.c_[c[:, 0] * k, (H - c[:, 1]) * k].astype(np.int32)
        cv2.fillPoly(img, [px], (214, 210, 200))
        cv2.polylines(img, [px], True, (90, 90, 90), 2, cv2.LINE_AA)
        pts += list(c)
        kind += [0] * 4
        for a, b in zip(c, np.roll(c, -1, 0)):
            for f in rng.uniform(0.2, 0.8, rng.integers(0, 3)):
                pts.append(a + f * (b - a))
                kind.append(1)
    return np.array(pts), np.array(kind), img, np.array([0, W, 0, H])


def _map3d(rng):
    """Landmarks on the walls, floor, ceiling and boxes of a 20 x 12 x 4 m room."""
    n = 900
    side = rng.integers(0, 6, n)
    u, v = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    x = np.zeros((n, 3))
    x[side == 0] = np.c_[u * 20, np.zeros(n), v * 4][side == 0]
    x[side == 1] = np.c_[u * 20, np.full(n, 12), v * 4][side == 1]
    x[side == 2] = np.c_[np.zeros(n), u * 12, v * 4][side == 2]
    x[side == 3] = np.c_[np.full(n, 20), u * 12, v * 4][side == 3]
    x[side == 4] = np.c_[u * 20, v * 12, np.zeros(n)][side == 4]
    x[side == 5] = np.c_[u * 20, v * 12, np.full(n, 4)][side == 5]
    boxes = rng.uniform([2, 2, 0], [18, 10, 0], (8, 3))
    extra = np.concatenate([b + rng.uniform([-0.6, -0.6, 0], [0.6, 0.6, 1.5], (40, 3)) for b in boxes])
    return np.concatenate([x, extra]), np.r_[side, np.full(len(extra), 6)]


def _covs(rng, n, d, scale):
    A = rng.normal(0, 1, (n, d, d)) * scale
    return np.einsum('nij,nkj->nik', A, A) + np.eye(d) * (0.3 * scale) ** 2


def _votes(rng, truth_t, truth_yaw, false_t, extent, d, cell, H=4000):
    """Scattered votes over the map, a dense cluster at the truth (if any) and smaller false clusters."""
    lo = np.array([extent[0], extent[2]] + ([0.0] if d == 3 else []))
    hi = np.array([extent[1], extent[3]] + ([4.0] if d == 3 else []))
    t = [rng.uniform(lo, hi, (H, d))]
    yaw = [rng.uniform(-np.pi, np.pi, H)]
    w = [rng.gamma(1.5, 1.0, H)]
    for c, y, m, sd in ([(truth_t, truth_yaw, 500, 0.5)] if truth_t is not None else []) + \
                       [(f, rng.uniform(-np.pi, np.pi), 90, 0.8) for f in false_t]:
        t.append(c + rng.normal(0, sd, (m, d)))
        yaw.append(y + rng.normal(0, math.radians(2), m))
        w.append(rng.gamma(3.0, 1.0, m))
    t, yaw, w = np.concatenate(t), np.concatenate(yaw), np.concatenate(w)
    # groups as the engine forms them: the largest (x, y, heading) bins, 8 at most
    key = np.c_[np.floor(t[:, :2] / cell), np.floor((yaw + np.pi) / math.radians(10))].astype(int)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    tot = np.bincount(inv, w)
    group = -np.ones(len(t), int)
    for g, b in enumerate(np.argsort(-tot)[:8]):
        group[inv == b] = g
    return t, w, group, (yaw + np.pi) % (2 * np.pi) - np.pi


def _panorama(rng, q, path, vis_range=32.0):
    """A panorama 1024 x 256 with a vertical bar per landmark; centre column = query x axis."""
    import cv2
    Wp, Hp = 1024, 256
    img = np.zeros((Hp, Wp, 3), np.uint8)
    img[:Hp // 2] = np.linspace(200, 150, Hp // 2)[:, None, None].astype(np.uint8) * np.array([0.8, 0.9, 1.0])
    img[Hp // 2:] = np.linspace(120, 90, Hp - Hp // 2)[:, None, None].astype(np.uint8)
    r = np.linalg.norm(q, axis=1)
    bearing = np.arctan2(q[:, 1], q[:, 0])
    u = (0.5 - bearing / (2 * np.pi)) * Wp
    v = Hp / 2 - 900 / (r + 12)
    uv = np.c_[u, v]
    uv[r > vis_range] = np.nan
    for (a, b), rr_ in zip(uv, r):
        if np.isfinite(a):
            top = int(Hp / 2 - 1600 / (rr_ + 12))
            cv2.line(img, (int(a), top), (int(a), Hp // 2 + 20), (70, 60, 50), max(1, int(40 / (rr_ + 4))))
    cv2.imwrite(str(path), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    return uv


def _pinhole(rng, q, path):
    """A 752 x 480 camera image looking along the query x axis, a blob per landmark."""
    import cv2
    Wc, Hc, f = 752, 480, 380.0
    img = (np.linspace(90, 170, Wc)[None, :, None] * np.ones((Hc, 1, 3))).astype(np.uint8)
    pc = np.c_[-q[:, 1], -q[:, 2], q[:, 0]]           # camera: z forward = query x, x right = -y, y down = -z
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = np.c_[f * pc[:, 0] / pc[:, 2] + Wc / 2, f * pc[:, 1] / pc[:, 2] + Hc / 2]
    vis = (pc[:, 2] > 0.3) & (uv[:, 0] >= 0) & (uv[:, 0] < Wc) & (uv[:, 1] >= 0) & (uv[:, 1] < Hc)
    uv[~vis] = np.nan
    for (a, b), z in zip(uv, pc[:, 2]):
        if np.isfinite(a):
            cv2.circle(img, (int(a), int(b)), max(2, int(30 / (z + 1))), (40, 40, 40), -1, cv2.LINE_AA)
    cv2.imwrite(str(path), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    return uv


def make_demo(out: Path, dim: int = 2, n_debug: int = 8, n_results: int = 60, seed: int = 0) -> Path:
    import cv2
    rng = np.random.default_rng(seed + dim)
    out = Path(out)
    (out / 'results').mkdir(parents=True, exist_ok=True)
    (out / 'debug' / 'ours').mkdir(parents=True, exist_ok=True)
    (out / 'images').mkdir(exist_ok=True)
    if dim == 2:
        X, kind, plan, ext = _map2d(rng)
        cv2.imwrite(str(out / 'plan.png'), plan[..., ::-1])
        cov = _covs(rng, len(X), 2, 0.15)
        np.savez(out / 'map_syn.npz', x=X, cov=cov, kind=kind, bg_image='plan.png', bg_extent=ext)
        radius, noise, cell = 30.0, 0.2, 3.0
    else:
        X, kind = _map3d(rng)
        cov = _covs(rng, len(X), 3, 0.05)
        np.savez(out / 'map_syn.npz', x=X, cov=cov, kind=kind)
        ext = np.array([0, 20, 0, 12])
        radius, noise, cell = 7.0, 0.05, 1.0
    plan_kinds = ['found'] * 4 + ['wrong', 'missed', 'absent', 'found']
    for i in range(n_debug):
        how = plan_kinds[i % len(plan_kinds)]
        name = f'q{i:03d}'
        if dim == 2:
            p = rng.uniform([40, 30], [200, 130])
            yaw = rng.uniform(-np.pi, np.pi)
            R, t = _rot2(yaw), p
            s = 1.0 if i % 3 else 1.15
        else:
            p = rng.uniform([4, 3, 1.2], [16, 9, 1.8])
            yaw = rng.uniform(-np.pi, np.pi)
            R, t = _rot3(yaw, rng.normal(0, 0.03), rng.normal(0, 0.03)), p
            s = 1.0
        near = np.flatnonzero(np.linalg.norm(X[:, :2] - p[:2], axis=1) < radius)
        if how == 'absent':                          # landmarks of another place: not in the map
            q = rng.uniform(-radius, radius, (70, dim)) * ([1, 1] if dim == 2 else [1, 1, 0.2])
            src = -np.ones(len(q), int)
        else:
            keep = near[rng.uniform(0, 1, len(near)) > 0.3]
            q = (X[keep] - t) @ R / s + rng.normal(0, noise, (len(keep), dim)) / s
            clutter = rng.uniform(-radius, radius, (max(3, len(keep) // 6), dim)) / s
            if dim == 3:
                clutter[:, 2] = rng.uniform(-1.5, 2.5, len(clutter))
            q = np.concatenate([q, clutter])
            src = np.r_[keep, -np.ones(len(clutter), int)]
        q_cov = _covs(rng, len(q), dim, 0.12 if dim == 2 else 0.04)
        truth = None if how == 'absent' else (R, t, s)
        false_t = [rng.uniform([ext[0], ext[2]] + ([0.5] if dim == 3 else []), [ext[1], ext[3]] + ([3.5] if dim == 3 else []))
                   for _ in range(2)]
        vt, vw, vg, vy = _votes(rng, None if how in ('absent', 'missed', 'wrong') else t, yaw, false_t, ext, dim, cell)
        if how == 'missed':                          # the true cluster too small: no answer
            more = t + rng.normal(0, 0.6, (40, dim))
            vt = np.concatenate([vt, more])
            vw = np.r_[vw, rng.gamma(1.5, 1.0, 40)]
            vg = np.r_[vg, np.full(40, 3)]
            vy = np.r_[vy, yaw + rng.normal(0, 0.03, 40)]
        if how in ('found',):
            Re = R @ (_rot2(rng.normal(0, 0.01)) if dim == 2 else _rot3(rng.normal(0, 0.01)))
            est = (Re, t + rng.normal(0, 0.15, dim), s * (1 + rng.normal(0, 0.005)))
            ok = src >= 0
            pm = est[2] * q @ est[0].T + est[1]
            close = ok & (np.linalg.norm(pm - X[np.maximum(src, 0)], axis=1) < 1.0)
            matches = np.c_[np.flatnonzero(close), src[close]]
            accepted = True
        elif how == 'wrong':
            g0 = vg == 0
            ft = vt[g0].mean(0)
            fy = float(np.arctan2(np.sin(vy[g0]).mean(), np.cos(vy[g0]).mean()))
            est = (_rot2(fy) if dim == 2 else _rot3(fy), ft, 1.0)
            pm = q @ est[0].T + est[1]
            from scipy.spatial import cKDTree
            d_, j = cKDTree(X).query(pm)
            close = d_ < 1.0
            matches = np.c_[np.flatnonzero(close), j[close]]
            accepted = True
        else:
            est, matches, accepted = None, np.zeros((0, 2), int), False
        img = out / 'images' / f'{name}.jpg'
        uv = _panorama(rng, q * s, img) if dim == 2 else _pinhole(rng, q, img)
        rec = dict(q_x=q, q_cov=q_cov, accepted=accepted, matches=matches, vote_t=vt, vote_w=vw, vote_group=vg,
                   vote_yaw=vy, count=len(matches), n=len(q), image=f'images/{name}.jpg', landmark_uv=uv,
                   vote_cell=cell, text=f'synthetic {how}: n={len(q)} count={len(matches)} votes={len(vt)}')
        if est is not None:
            rec.update(est_R=est[0], est_t=est[1], est_s=est[2])
        if truth is not None:
            rec.update(true_R=truth[0], true_t=truth[1], true_s=truth[2])
        np.savez(out / 'debug' / 'ours' / f'{name}.npz', **rec)
    # results: the debug queries first, then more rows
    for variant, p_found, p_wrong in (('ours', 0.85, 0.0), ('feature_only', 0.6, 0.12)):
        rows = []
        for i in range(n_results):
            how = plan_kinds[i % len(plan_kinds)] if (variant == 'ours' and i < n_debug) else None
            in_map = (how != 'absent') if how else rng.uniform() > 0.15
            u = rng.uniform()
            if how:
                found, wrong = how == 'found', how == 'wrong'
            else:
                found = in_map and u < p_found
                wrong = (not found) and u < p_found + p_wrong
            answered = found or wrong
            te = rng.gamma(2, 0.08) if found else (rng.uniform(20, 150) if wrong else np.nan)
            rows.append(dict(query=f'q{i:03d}', part='tune' if i % 2 else 'report', in_map=in_map, answered=answered,
                             found=found, wrong=wrong, te=te, re=rng.gamma(2, 0.4) if found else np.nan,
                             n=int(rng.integers(30, 200)), count=int(rng.integers(5, 80)), score=float(rng.normal(5, 3)),
                             time_ms=float(rng.gamma(3, 1.0 if variant == 'ours' else 8.0))))
        df = pd.DataFrame(rows)
        df.to_csv(out / 'results' / f'{variant}.csv', index=False)
        summ = {part: dict(found=int(g.found.sum()), wrong=int(g.wrong.sum()), n=len(g),
                           not_in_map_answered=int((g.answered & ~g.in_map).sum()))
                for part, g in df.groupby('part')}
        (out / 'results' / 'summary.json').write_text(json.dumps(summ, indent=1))
    return out
