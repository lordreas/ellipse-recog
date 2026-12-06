"""Landmark attributes of the tuple-selectivity study (task 2 of docs/tuple_selectivity.md), from the points of one
levelled scan around each landmark. Study code: no method uses it.

Per landmark (sensor frame of the scan; angles in rad):
- ``band``: corners: 0 if the landmark is in the low band (z - ground < 2 m), else 1; objects: -1;
- ``top``: highest point above the local ground within 0.6 m horizontally (objects and corners);
- corner arms (corners only): the occupied 0.15 m pixels of the corner's band at 0.3-1.2 m from the corner, as an
  angle histogram (10 deg bins, smoothed); the two strongest peaks at least 40 deg apart (the second at least 0.35 of
  the first) are the arms. ``beta`` = direction of the bisector of the two arms, ``omega`` = opening angle (0-pi),
  ``convex`` = 1 if the sensor lies outside the opening (a convex corner seen from outside), ``arms_ok``;
- object axis (all landmarks): 0.15 m pixels of the points above 0.3 m within 1.0 m: ``axis`` = major direction
  (mod pi), ``elong`` = sqrt(l1 / l2);
- shape code (32 bits): two layers (0.3-2 m and 2-6 m above the ground) x 2 rings (0.4-1.5, 1.5-3.0 m) x 8 sectors;
  a bit is set if at least 2 distinct 0.15 m pixels fall in its cell. The code depends on a rotation ``phi`` of the
  offsets: query codes at ``BANKS`` rotations (10 deg steps; the candidate's heading picks one), map codes in the map
  frame (phi = keyframe yaw); ``code_own``: corners with arms, offsets turned into the corner's own frame (-beta).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ellipse_recog.landmarks.topview_corners import ground_at, ground_grid

PIX = 0.15
BANKS = 36
BAND_SPLIT = 2.0
BANDS = ((0.5, 2.0), (2.0, 5.0))


def _pix(d):
    """Unique 0.15 m pixels of offsets d (n, 2) -> pixel centres (m, 2)."""
    if not len(d):
        return d
    ij = np.unique(np.floor(d / PIX).astype(np.int64), axis=0)
    return (ij + 0.5) * PIX


def _arms(dpix):
    """Arms of a corner from the pixel centres of its band (offsets from the corner)."""
    r = np.hypot(dpix[:, 0], dpix[:, 1])
    sel = (r >= 0.3) & (r <= 1.2)
    if sel.sum() < 4:
        return None
    a = np.arctan2(dpix[sel, 1], dpix[sel, 0])
    nb = 36
    hist = np.bincount(((a + np.pi) / (2 * np.pi) * nb).astype(int) % nb, minlength=nb).astype(float)
    sm = (np.roll(hist, 1) + 2 * hist + np.roll(hist, -1)) / 4
    i1 = int(np.argmax(sm))
    m = sm.copy()
    for k in range(-4, 5):
        m[(i1 + k) % nb] = -1
    i2 = int(np.argmax(m))
    if m[i2] < 0.35 * sm[i1] or sm[i1] < 1.5:
        return None
    out = []
    for i in (i1, i2):
        c = -np.pi + (i + 0.5) * 2 * np.pi / nb
        dd = np.angle(np.exp(1j * (a - c)))
        w = np.abs(dd) <= np.radians(15)
        out.append(c + float(np.angle(np.exp(1j * dd[w]).mean())) if w.any() else c)
    u1, u2 = np.exp(1j * out[0]), np.exp(1j * out[1])
    omega = float(np.abs(np.angle(u2 / u1)))
    beta = float(np.angle(u1 + u2))
    return beta, omega


_W = (np.uint64(1) << np.arange(32, dtype=np.uint64))


def _codes(d, h, phis):
    """32-bit shape codes of offsets d (n, 2), heights h (n,) turned by each angle of ``phis`` (k,) -> (k,) uint32."""
    phis = np.atleast_1d(np.asarray(phis, np.float64))
    k = len(phis)
    if not len(d):
        return np.zeros(k, np.uint32)
    c, s = np.cos(phis)[:, None], np.sin(phis)[:, None]
    ex = c * d[None, :, 0] - s * d[None, :, 1]
    ey = s * d[None, :, 0] + c * d[None, :, 1]
    r = np.hypot(d[:, 0], d[:, 1])[None, :].repeat(k, 0)
    sec = (((np.arctan2(ey, ex) + np.pi) / (2 * np.pi) * 8).astype(np.int64)) % 8
    ring = np.where(r < 0.4, -1, np.where(r < 1.5, 0, np.where(r < 3.0, 1, -1)))
    layer = np.where(h < 2.0, 0, 1)[None, :].repeat(k, 0)
    ok = ring >= 0
    if not ok.any():
        return np.zeros(k, np.uint32)
    bank = np.arange(k)[:, None].repeat(len(d), 1)
    cell = bank * 32 + (layer * 2 + ring) * 8 + sec
    px = np.floor(ex / PIX).astype(np.int64) + (1 << 19)
    py = np.floor(ey / PIX).astype(np.int64) + (1 << 19)
    key = np.unique((cell[ok] << 40) | (px[ok] << 20) | py[ok])
    cnt = np.bincount(key >> 40, minlength=32 * k).reshape(k, 32)
    return ((cnt >= 2).astype(np.uint64) * _W).sum(1).astype(np.uint32)


def _code(d, h, phi):
    return int(_codes(d, h, [phi])[0])


def scan_attrs(p: np.ndarray, x: np.ndarray, tag: np.ndarray, phi=None, banks: bool = False) -> dict:
    """Attributes of the landmarks x (n, 3) with tags (n,) of the levelled scan p (sensor at the origin).
    ``phi``: rotation of the map-frame code (keyframe yaw); ``banks``: also the query codes at BANKS rotations."""
    p = np.asarray(p, np.float64)
    x = np.asarray(x, np.float64)
    n = len(x)
    out = dict(band=np.full(n, -1, np.int8), top=np.full(n, np.nan, np.float32),
               beta=np.full(n, np.nan, np.float32), omega=np.full(n, np.nan, np.float32),
               convex=np.full(n, -1, np.int8), axis=np.full(n, np.nan, np.float32),
               elong=np.full(n, np.nan, np.float32), code=np.zeros(n, np.uint32), code_own=np.zeros(n, np.uint32))
    if banks:
        out['code_banks'] = np.zeros((n, BANKS), np.uint32)
    if not n or len(p) < 10:
        return out
    g, go = ground_grid(p, 2.0)
    hp = p[:, 2] - ground_at(g, go, 2.0, p[:, :2])
    keep = np.isfinite(hp) & (hp > 0.3) & (hp < 6.0)
    q, hq = p[keep], hp[keep]
    tree = cKDTree(q[:, :2])
    gx = ground_at(g, go, 2.0, x[:, :2])
    nbs = tree.query_ball_point(x[:, :2], 3.0)
    for i in range(n):
        idx = np.asarray(nbs[i], int)
        d = q[idx, :2] - x[i, :2]
        h = hq[idx]
        r = np.hypot(d[:, 0], d[:, 1]) if len(d) else np.zeros(0)
        near = r <= 0.6
        if near.any():
            out['top'][i] = h[near].max()
        if tag[i] == 1 and np.isfinite(gx[i]):
            b = 0 if x[i, 2] - gx[i] < BAND_SPLIT else 1
            out['band'][i] = b
            lo, hi = BANDS[b]
            arms = _arms(_pix(d[(h >= lo) & (h < hi)]))
            if arms is not None:
                beta, omega = arms
                out['beta'][i], out['omega'][i] = beta, omega
                s = -x[i, :2]
                out['convex'][i] = int(s[0] * np.cos(beta) + s[1] * np.sin(beta) < 0)
                out['code_own'][i] = _code(d, h, -beta)
        pa = _pix(d[r <= 1.0])
        if len(pa) >= 5:
            c = np.cov((pa - pa.mean(0)).T)
            w, v = np.linalg.eigh(c)
            out['elong'][i] = np.sqrt(w[1] / max(w[0], 1e-4))
            out['axis'][i] = np.arctan2(v[1, 1], v[0, 1]) % np.pi
        if phi is not None:
            out['code'][i] = _code(d, h, phi)
        if banks:
            out['code_banks'][i] = _codes(d, h, 2 * np.pi * np.arange(BANKS) / BANKS)
    return out


def merge_obs(att: dict, yaw: np.ndarray, owner: np.ndarray, n: int) -> dict:
    """Map landmark attributes from per-observation attributes (sensor frame of each keyframe; ``yaw`` per
    observation) and the observation owners (-1 = dropped). Directions are turned into the map frame."""
    ok = owner >= 0
    o = owner[ok]
    A = {k: v[ok] for k, v in att.items()}
    yw = yaw[ok]
    out = {}
    order = np.argsort(o, kind='stable')
    o_s = o[order]
    starts = np.r_[0, np.flatnonzero(np.diff(o_s)) + 1]
    ids = o_s[starts]
    nobs = np.diff(np.r_[starts, len(o_s)])

    def per(fn, arr):
        res = []
        a = arr[order]
        for s, c in zip(starts, nobs):
            res.append(fn(a[s:s + c]))
        full = np.full(n, np.nan, np.float64)
        full[ids] = res
        return full

    out['top'] = per(lambda v: np.nanmedian(v) if np.isfinite(v).any() else np.nan, A['top'])
    out['band'] = per(lambda v: np.bincount(v[v >= 0]).argmax() if (v >= 0).any() else -1, A['band'].astype(int))
    bw = A['beta'] + yw
    zb = np.where(np.isfinite(bw), np.exp(1j * np.nan_to_num(bw)), 0)
    sz = per(lambda v: v.sum(), zb.real) + 1j * per(lambda v: v.sum(), zb.imag)
    cnt = per(lambda v: np.isfinite(v).sum(), bw)
    out['beta'] = np.where(cnt > 0, np.angle(sz), np.nan)
    out['beta_R'] = np.where(cnt > 0, np.abs(sz) / np.maximum(cnt, 1), np.nan)
    out['beta_n'] = cnt
    out['omega'] = per(lambda v: np.nanmedian(v) if np.isfinite(v).any() else np.nan, A['omega'])
    out['convex'] = per(lambda v: (v[v >= 0].mean() >= 0.5) if (v >= 0).any() else -1, A['convex'].astype(int))
    aw = A['axis'] + yw
    za = np.where(np.isfinite(aw), np.exp(2j * np.nan_to_num(aw)), 0)
    sa = per(lambda v: v.sum(), za.real) + 1j * per(lambda v: v.sum(), za.imag)
    ca = per(lambda v: np.isfinite(v).sum(), aw)
    out['axis'] = np.where(ca > 0, (np.angle(sa) / 2) % np.pi, np.nan)
    out['elong'] = per(lambda v: np.nanmedian(v) if np.isfinite(v).any() else np.nan, A['elong'])

    def maj(v):
        v = v[v > 0]
        if not len(v):
            return 0.0
        bits = ((v[:, None].astype(np.uint64) >> np.arange(32, dtype=np.uint64)) & np.uint64(1)).mean(0)
        return float(((bits >= 0.5).astype(np.uint64) * _W).sum())

    out['code'] = np.nan_to_num(per(maj, A['code'])).astype(np.uint64).astype(np.uint32)
    out['code_own'] = np.nan_to_num(per(maj, A['code_own'])).astype(np.uint64).astype(np.uint32)
    out['nobs'] = np.zeros(n, int)
    out['nobs'][ids] = nobs
    return out


def popcount(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.uint64)
    c = np.zeros(v.shape, np.int64)
    for b in range(32):
        c += ((v >> np.uint64(b)) & np.uint64(1)).astype(np.int64)
    return c
