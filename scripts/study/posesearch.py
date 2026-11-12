"""Camera landmark study, Task A: how well one image verifies a pose. Exhaustive pose search (upper bound).

Diagnosis on the validation split with ground truth (map-side poses and the query's true pose are read
here, never by a method). For every query image, a score S(pose) counts camera landmarks that agree with
the map at that pose; the score is evaluated at the true pose and on a grid of poses over the map.

Directions are measured exactly by a camera, ranges only roughly; so most scores test direction with
the range as a loose gate. All geometry is relative to the camera centre, in the LiDAR axes (z up).

Scores (``CONFIGS``):
- S1: object landmarks (``sem_obj``, optionally with ``vlines_static``) against the LiDAR object map M2
  (68,699 objects of ``ours``): a map object within +-g of the landmark's azimuth and its range within
  +-gamma of the landmark's range.
- S2: corners (``corners_struct``, ``corners_static``) against the M1 corner map (corners of the map
  images with LiDAR depth, only around the validation region): azimuth and elevation within +-0.5 deg,
  range within +-25%.
- S3: corners against M2 objects as vertical cylinders (radius = half the major horizontal extent,
  height = vertical extent around the centroid), same gates widened by the cylinder.
- S4: reference, the present rule: 3D distance below 0.8 m (exact for a pair of points: the yaw interval
  in which the horizontal distance is below sqrt(0.8^2 - dz^2)).
Each score is min(landmarks that agree with some map object, map objects that agree with some landmark),
an upper bound of a one-to-one matching.

Pose grid: the map drive's trajectory (ground truth of the map frames) resampled every ``step`` metres,
lateral offsets 0 and +-3 m, yaw over the full circle in bins of ``BIN_DEG`` (a continuous yaw
search; the yaw of a pose is its bin). Roll, pitch and height come from the nearest map frame (the
nominal mount), never from the query. A pose within 10 m and 20 deg of the truth is not wrong.
Truth score: the best score within 2 m (positions on a 0.5 m grid) and 5 deg of the true pose. The ten
best wrong peaks (after merging within 5 m and 10 deg) get the same local search, so that they are
compared on equal terms; the remaining wrong poses keep their grid score.

Usage: ``env -u PYTHONPATH uv run python scripts/study/posesearch.py run [--configs ...] [--sets ...]``
then ``... posesearch.py table``. Output: ``camlm/posesearch/<config>.csv`` (one row per query) and
``camlm/results/posesearch.csv``.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camlm  # noqa: E402

OUT = camlm.ROOT / 'posesearch'
BIN_DEG = 0.25
NB = int(round(360 / BIN_DEG))
MAX_R = 60.0                         # landmark range limit (horizontal, from the camera)
NBR_R = 90.0                         # map objects considered around a position
LATERAL = (-3.0, 0.0, 3.0)
TRUTH_R, TRUTH_YAW = 2.0, 5.0        # local search radius (m) and half-window (deg)
WRONG_R, WRONG_YAW = 10.0, 20.0
MERGE_R, MERGE_YAW = 5.0, 10.0
TOPK_REFINE = 10
DEV = 'cuda'

# name: (landmark variants, map, kind, az gate deg, range gate (relative), elevation gate deg, source, grid step m)
CONFIGS = {}
for src in ('monoraw', 'lidar'):
    sfx = '' if src == 'monoraw' else '_lidar'
    gates = [(1.0, 0.25)] if src == 'lidar' else [(g, r) for g in (0.5, 1.0, 2.0) for r in (0.15, 0.25, 0.40)]
    for g, r in gates:
        CONFIGS[f'S1_obj_az{g}_r{int(r * 100)}{sfx}'] = (('sem_obj',), 'M2', 'point', g, r, None, src, 2.0)
        CONFIGS[f'S1_objvl_az{g}_r{int(r * 100)}{sfx}'] = (('sem_obj', 'vlines_static'), 'M2', 'point', g, r, None, src, 2.0)
    CONFIGS[f'S2_struct{sfx}'] = (('corners_struct',), 'M1_struct', 'point', 0.5, 0.25, 0.5, src, 1.0)
    CONFIGS[f'S2_static{sfx}'] = (('corners_static',), 'M1_static', 'point', 0.5, 0.25, 0.5, src, 1.0)
    CONFIGS[f'S3_struct{sfx}'] = (('corners_struct',), 'M2', 'cylinder', 0.5, 0.25, 0.5, src, 2.0)
CONFIGS['S4_obj'] = (('sem_obj',), 'M2', 'dist', None, None, None, 'monoraw', 2.0)
CONFIGS['S4_struct'] = (('corners_struct',), 'M1_struct', 'dist', None, None, None, 'monoraw', 1.0)
# S1 + S2 on the M1 region (both scores on the same poses)
CONFIGS['S1_obj_M1region'] = (('sem_obj',), 'M2', 'point', 1.0, 0.25, None, 'monoraw', 1.0)
CONFIGS['S1_obj_M1region_lidar'] = (('sem_obj',), 'M2', 'point', 1.0, 0.25, None, 'lidar', 1.0)
# Exact depth (LiDAR) with the 3D distance rule and a tight radius. The grid is too coarse for a 0.5-0.8 m
# radius, so these are searched coarse to fine (``FINE``): the grid is scored with a 2 m radius, the best
# 200 merged wrong peaks are refined with the tight radius on a 0.25 m grid within 1.5 m (yaw +-5 deg).
for rad in (0.5, 0.8):
    CONFIGS[f'S5_struct_M1_r{rad}'] = (('corners_struct',), 'M1_struct', 'dist', None, rad, None, 'lidar', 1.0)
    CONFIGS[f'S5_static_M1_r{rad}'] = (('corners_static',), 'M1_static', 'dist', None, rad, None, 'lidar', 1.0)
    CONFIGS[f'S5_struct_M2_r{rad}'] = (('corners_struct',), 'M2', 'dist', None, rad, None, 'lidar', 2.0)
    CONFIGS[f'S5_obj_M2_r{rad}'] = (('sem_obj',), 'M2', 'dist', None, rad, None, 'lidar', 2.0)
    CONFIGS[f'S5_objvl_M2_r{rad}'] = (('sem_obj', 'vlines_static'), 'M2', 'dist', None, rad, None, 'lidar', 2.0)
for b in (0.3, 0.12):
    CONFIGS[f'S5_struct_M1_r0.8_stereo{b}'] = (('corners_struct',), 'M1_struct', 'dist', None, 0.8, None, f'stereo{b}', 1.0)
FINE = {k for k in CONFIGS if k.startswith('S5_')}
FINE_COARSE_R, FINE_TOP, FINE_R, FINE_STEP = 2.0, 200, 1.5, 0.25
REGION_M1 = {'S1_obj_M1region', 'S1_obj_M1region_lidar'}
SUMS = {'S1+S2': ('S1_obj_M1region', 'S2_struct'), 'S1+S2_lidar': ('S1_obj_M1region_lidar', 'S2_struct_lidar')}


# ---- map drive trajectory and grid -----------------------------------------------------------------
def route():
    """All map frames of the outbound map split: LiDAR position and rotation (ground truth of the map drive)."""
    p = OUT / 'route.npz'
    if p.exists():
        z = np.load(p)
        return z['t'], z['R']
    from ellipse_recog.boreas import splits as splits_mod
    from ellipse_recog.boreas.sequence import Sequence
    m = splits_mod.load_map('outbound')
    seq = Sequence(m['sequence'].iloc[0], require_complete=False)
    T = np.stack([seq.gt_T_map_lidar(int(s)) for s in m['lidar_stamp']])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(p, t=T[:, :3, 3], R=T[:, :3, :3])
    return T[:, :3, 3], T[:, :3, :3]


def grid(step, keep_near=None, keep_r=20.0):
    """Grid positions along the trajectory: LiDAR position, rotation (nearest map frame), heading, along index."""
    t, R = route()
    seg = np.linalg.norm(np.diff(t[:, :2], axis=0), axis=1)
    pts, rot, tan = [], [], []
    for i, L in enumerate(seg):
        if L > 20 or L < 1e-6:                       # a gap in the trajectory (removed return leg): not crossed
            continue
        n = max(int(math.ceil(L / step)), 1)
        f = np.arange(n) / n
        pts.append(t[i] + f[:, None] * (t[i + 1] - t[i]))
        rot.append(np.where((f < 0.5)[:, None, None], R[i], R[i + 1]))
        d = (t[i + 1] - t[i])[:2] / L
        tan.append(np.tile(d, (n, 1)))
    P, Rk, Tg = np.concatenate(pts), np.concatenate(rot), np.concatenate(tan)
    seglen = np.concatenate([np.full(len(x), L / len(x)) for x, L in zip(pts, [l for l in seg if 1e-6 <= l <= 20])])
    if keep_near is not None:
        d, _ = cKDTree(keep_near[:, :2]).query(P[:, :2])
        P, Rk, Tg, seglen = P[d < keep_r], Rk[d < keep_r], Tg[d < keep_r], seglen[d < keep_r]
    normal = np.c_[-Tg[:, 1], Tg[:, 0], np.zeros(len(Tg))]
    pos, rots, along = [], [], []
    for lat in LATERAL:
        pos.append(P + lat * normal)
        rots.append(Rk)
        along.append(np.arange(len(P)))
    return np.concatenate(pos), np.concatenate(rots), np.concatenate(along), len(P), float(seglen.sum())


def heading(R):
    return np.arctan2(R[..., 1, 0], R[..., 0, 0])


# ---- maps --------------------------------------------------------------------------------------------
_MAPS = {}


def map_objects(name):
    """Map objects: xyz (map frame), cylinder radius, half height."""
    if name in _MAPS:
        return _MAPS[name]
    import redetect as R
    if name == 'M2':
        m2 = R.m2_map()
        out = dict(xyz=m2['xyz'], rad=np.clip(m2['major'] / 2, 0.05, 2.0), hh=np.clip(m2['ez'] / 2, 0.1, 3.0))
    else:
        v = {'M1_struct': 'corners_struct', 'M1_static': 'corners_static'}[name]
        D = R.Data()
        t, fsel = R.VARIANTS[v]
        xyz, _ = R.merged_map(D, t, fsel(D.lm(t)), 'lidar', 'median')
        out = dict(xyz=xyz, rad=np.zeros(len(xyz)), hh=np.zeros(len(xyz)))
    _MAPS[name] = out
    return out


def neighbours(cc, xyz, r=NBR_R):
    tree = cKDTree(xyz[:, :2])
    lists = tree.query_ball_point(cc[:, :2], r)
    n = max(len(x) for x in lists)
    idx = np.full((len(cc), n), -1, np.int64)
    for i, x in enumerate(lists):
        idx[i, :len(x)] = x
    return idx


# ---- landmarks of one query ----------------------------------------------------------------------------
class Queries:
    def __init__(self):
        import redetect as R
        self.D = R.Data()
        self.df = self.D.df
        self.lms = {}

    def landmarks(self, variants, src, frame, est='median'):
        """Camera-centred landmark coordinates (LiDAR axes) of one image: azimuth, range, elevation, z."""
        import redetect as R
        from camera_landmarks import ESTIMATORS, SOURCES
        Q = []
        for v in variants:
            t, fsel = R.VARIANTS[v]
            if t not in self.lms:
                z = self.D.lm(t)
                self.lms[t] = (z, {})
            z, sels = self.lms[t]
            if v not in sels:
                sels[v] = np.flatnonzero(fsel(z))
            rows = sels[v]
            rows = rows[z['frame'][rows] == frame]
            p = z['pos'][rows, SOURCES.index('lidar' if src.startswith('stereo') else src), ESTIMATORS.index(est)].astype(np.float64)
            p = p[np.isfinite(p).all(1)]
            Q.append(p)
        p = np.concatenate(Q) if Q else np.zeros((0, 3))
        K, T = camlm.Loader().calib(self.df.iloc[frame])
        q = p + T[:3, :3].T @ T[:3, 3]                     # LiDAR frame -> camera-centred, LiDAR axes
        if src.startswith('stereo'):                       # stereo depth error model on top of the LiDAR depth
            b = float(src[len('stereo'):])
            zc = (q @ T[:3, :3].T)[:, 2]                   # camera depth
            sigma = zc ** 2 * 0.2 / (1440.0 * b)           # 0.2 px disparity noise, f = 1440 px, baseline b
            zn = zc + np.random.default_rng(int(frame)).normal(0.0, 1.0, len(zc)) * sigma
            q = q * (np.maximum(zn, 0.5) / zc)[:, None]
        r = np.hypot(q[:, 0], q[:, 1])
        q = q[(r > 2.0) & (r < MAX_R)]
        r = np.hypot(q[:, 0], q[:, 1])
        return np.c_[np.arctan2(q[:, 1], q[:, 0]), r, np.arctan2(q[:, 2], r), q[:, 2]]


# ---- scoring -----------------------------------------------------------------------------------------------
def union_counts(group, pos, lo, hi, Pc):
    """Number of distinct groups covering each yaw bin, per pose: (Pc, NB) int32.

    group: (K,) group id of each interval (a landmark or a map object at one pose), pos: (K,) its pose,
    [lo, hi]: bin interval with lo in [0, NB) and hi < lo + NB. Wrapping intervals are split at NB;
    intervals of one group are merged (sort, segmented running maximum), so a group counts once."""
    import torch
    wrap = hi >= NB
    if wrap.any():
        group = torch.cat([group, group[wrap]])
        pos = torch.cat([pos, pos[wrap]])
        lo2 = torch.zeros_like(hi[wrap])
        hi2 = hi[wrap] - NB
        hi = torch.cat([torch.where(wrap, torch.full_like(hi, NB - 1), hi), hi2])
        lo = torch.cat([lo, lo2])
    S = 2 * NB
    order = torch.argsort(group * S + lo)
    g, l, h, ps = group[order], lo[order], hi[order], pos[order]
    run = torch.cummax(g * S + h, 0).values                # running max of hi within a group (groups sorted)
    prev = torch.cat([run.new_full((1,), -1), run[:-1]])
    first = torch.ones_like(g, dtype=torch.bool)
    first[1:] = g[1:] != g[:-1]
    start = first | (g * S + l > prev + 1)
    seg = torch.cumsum(start.long(), 0) - 1
    nseg = int(seg[-1]) + 1
    seg_hi = torch.full((nseg,), -1, dtype=torch.long, device=g.device).scatter_reduce(0, seg, run - g * S, 'amax')
    seg_lo, seg_pos = l[start], ps[start]
    d = torch.zeros((Pc, NB + 1), dtype=torch.int32, device=g.device)
    one = torch.ones_like(seg_lo, dtype=torch.int32)
    d.index_put_((seg_pos, seg_lo), one, accumulate=True)
    d.index_put_((seg_pos, seg_hi + 1), -one, accumulate=True)
    return d.cumsum(1)[:, :NB]


def score_poses(L, pos, rot, nbr, mp, cfg, c_cam, cell_budget=1.2e7, pair_budget=6e6):
    """Scores (P, NB) for poses (LiDAR position, rotation) over all yaw bins. L: (n, 4) landmarks
    (azimuth, range, elevation, z; camera-centred). Score = min(landmarks covered, objects covered)."""
    import torch
    kind, gaz, grng, gel = cfg[2:6]
    rad3 = grng if (kind == 'dist' and grng) else 0.8          # 3D radius of the distance rule
    P = len(pos)
    out = torch.zeros((P, NB), dtype=torch.int16, device=DEV)
    n = len(L)
    if n == 0 or nbr.shape[1] == 0:
        return out
    Lt = torch.as_tensor(L, dtype=torch.float32, device=DEV)
    a, r, e, zq = Lt[:, 0], Lt[:, 1], Lt[:, 2], Lt[:, 3]
    xyz = torch.as_tensor(mp['xyz'], dtype=torch.float32, device=DEV)
    rad = torch.as_tensor(mp['rad'], dtype=torch.float32, device=DEV)
    hh = torch.as_tensor(mp['hh'], dtype=torch.float32, device=DEV)
    binw = math.radians(BIN_DEG)
    M = nbr.shape[1]
    pb = max(1, int(cell_budget // (n * max(int(np.median((nbr >= 0).sum(1))), 1))))
    s = 0
    while s < P:
        Pc = min(pb, P - s)
        width = int((nbr[s:s + Pc] >= 0).sum(1).max())       # rows hold their neighbours first, then -1
        if width == 0:
            s += Pc
            continue
        idx = torch.as_tensor(nbr[s:s + Pc, :width], device=DEV)
        valid = idx >= 0
        ii = idx.clamp(min=0)
        Rt = torch.as_tensor(rot[s:s + Pc], dtype=torch.float32, device=DEV)
        cc = torch.as_tensor(pos[s:s + Pc] + np.einsum('pij,j->pi', rot[s:s + Pc], c_cam), dtype=torch.float32, device=DEV)
        loc = torch.einsum('pmi,pij->pmj', xyz[ii] - cc[:, None, :], Rt)        # R^T (m - cc)
        rho = torch.hypot(loc[..., 0], loc[..., 1])
        alpha = torch.atan2(loc[..., 1], loc[..., 0])
        zm = loc[..., 2]
        R_ = rho[:, None, :]
        rr = r[None, :, None]
        if kind == 'dist':
            dz = (zm[:, None, :] - zq[None, :, None]).abs()
            dh = (rad3 ** 2 - dz ** 2).clamp(min=0).sqrt()
            ok = valid[:, None, :] & (dz < rad3) & ((R_ - rr).abs() < dh)
        else:
            ok = valid[:, None, :] & ((R_ - rr).abs() <= grng * rr)
            if kind == 'cylinder':
                g = math.radians(gel)
                ee = e[None, :, None]
                ok &= (ee >= torch.atan2(zm - hh[ii], rho)[:, None, :] - g) & (ee <= torch.atan2(zm + hh[ii], rho)[:, None, :] + g)
            elif gel is not None:
                ok &= (torch.atan2(zm, rho)[:, None, :] - e[None, :, None]).abs() <= math.radians(gel)
        npairs = int(ok.sum())
        if npairs > pair_budget and Pc > 1:                  # too many pairs for one pass: halve the chunk
            pb = max(1, Pc // 2)
            continue
        if npairs:
            p_, i_, j_ = torch.nonzero(ok, as_tuple=True)
            delta = alpha[p_, j_] - a[i_]                      # yaw at which landmark i points at object j
            if kind == 'dist':
                rp, Rj = r[i_], rho[p_, j_]
                dz = (zm[p_, j_] - zq[i_]).abs()
                dh2 = rad3 ** 2 - dz ** 2
                half = torch.acos(((rp ** 2 + Rj ** 2 - dh2) / (2 * rp * Rj.clamp(min=1e-3))).clamp(-1, 1))
            else:
                half = torch.full_like(delta, math.radians(gaz))
                if kind == 'cylinder':
                    half = half + torch.atan(rad[ii[p_, j_]] / rho[p_, j_].clamp(min=0.5))
            # bins whose centre yaw (b + 0.5) * binw lies within delta +- half
            lo = torch.ceil((delta - half) / binw - 0.5).long()
            hi = torch.floor((delta + half) / binw - 0.5).long()
            keep = hi >= lo
            p_, i_, j_, lo, hi = p_[keep], i_[keep], j_[keep], lo[keep], hi[keep]
            hi = torch.minimum(hi, lo + NB - 1)
            lo_m = lo % NB
            hi_m = hi - lo + lo_m
            if not len(lo):
                s += Pc
                continue
            sL = union_counts(p_ * n + i_, p_, lo_m, hi_m, Pc)
            sM = union_counts(p_ * M + j_, p_, lo_m, hi_m, Pc)
            out[s:s + Pc] = torch.minimum(sL, sM).to(torch.int16)
        s += Pc
        pb = max(pb, 1)
    return out


def local_poses(center_xy, R0, z0, radius=TRUTH_R, step=0.5):
    g = np.arange(-radius, radius + 1e-9, step)
    xx, yy = np.meshgrid(g, g)
    keep = np.hypot(xx, yy) <= radius + 1e-9
    off = np.c_[xx[keep], yy[keep]]
    pos = np.c_[center_xy[None, :] + off, np.full(len(off), z0)]
    return pos, np.repeat(R0[None], len(off), 0)


def yaw_window(scores, yaw_bin, half_deg):
    """Max over the yaw bins within +-half_deg of yaw_bin (per pose row)."""
    k = int(round(half_deg / BIN_DEG))
    cols = (yaw_bin + np.arange(-k, k + 1)) % NB
    return scores[:, cols].max(1)


# ---- one query ------------------------------------------------------------------------------------------------
def evaluate(scores, gpos, grot, true_xy, true_head, refine, max_peaks=150):
    """Wrong peaks (merged within MERGE_R and MERGE_YAW) by decreasing score, the best TOPK_REFINE of
    them refined by the same local search as the truth. Returns peak scores and the best wrong grid score."""
    cand, cs = merged_peaks(scores, gpos, grot, true_xy, true_head, max_peaks)
    if not len(cand):
        return np.zeros(0), 0
    vals = cs.astype(float)
    grid_max = float(vals[0])
    for k_ in range(min(TOPK_REFINE, len(cand))):
        vals[k_] = max(vals[k_], refine(*cand[k_]))
    return vals, grid_max


def merged_peaks(scores, gpos, grot, true_xy, true_head, max_peaks):
    """Wrong poses only; per pose the yaw bins that are maxima within +-MERGE_YAW/2, then greedy merging
    within MERGE_R and MERGE_YAW. Returns (pose index, yaw bin) pairs and their scores, best first."""
    import torch
    head0 = heading(grot)
    dist = np.linalg.norm(gpos[:, :2] - true_xy[None], axis=1)
    yaws = np.radians((np.arange(NB) + 0.5) * BIN_DEG)
    st = torch.as_tensor(scores.astype(np.float32))
    near = torch.as_tensor(dist <= WRONG_R)
    dyaw = np.degrees(np.abs((head0[:, None] + yaws[None] - true_head + np.pi) % (2 * np.pi) - np.pi))
    st[near[:, None] & torch.as_tensor(dyaw <= WRONG_YAW)] = -1          # not wrong: within 10 m and 20 deg
    k = int(round(MERGE_YAW / 2 / BIN_DEG))
    pooled = torch.nn.functional.max_pool1d(torch.cat([st[:, -k:], st, st[:, :k]], 1)[:, None], 2 * k + 1, 1)[:, 0]
    cand = torch.nonzero((st == pooled) & (st > 0), as_tuple=False).numpy()
    if not len(cand):
        return np.zeros((0, 2), int), np.zeros(0)
    cs = st[cand[:, 0], cand[:, 1]].numpy()
    order = np.argsort(-cs, kind='stable')[:50000]
    cand, cs = cand[order], cs[order]
    ch = head0[cand[:, 0]] + yaws[cand[:, 1]]
    cxy = gpos[cand[:, 0], :2]
    pk_xy, pk_h, peaks = np.zeros((0, 2)), np.zeros(0), []
    for c in range(len(cand)):
        if len(peaks):
            close = (np.linalg.norm(pk_xy - cxy[c], axis=1) < MERGE_R) & \
                    (np.abs((pk_h - ch[c] + np.pi) % (2 * np.pi) - np.pi) < math.radians(MERGE_YAW))
            if close.any():
                continue
        peaks.append(c)
        pk_xy = np.vstack([pk_xy, cxy[c]])
        pk_h = np.r_[pk_h, ch[c]]
        if len(peaks) >= max_peaks:
            break
    return cand[peaks], cs[peaks]


def fine_query(L, cfg, gpos, grot, nbr, mp, c_cam, true_xy, true_head, gi):
    """Coarse-to-fine search for a tight 3D radius: grid scored with FINE_COARSE_R, the FINE_TOP best merged
    wrong peaks and the truth refined with the tight radius on a FINE_STEP grid (yaw +-TRUTH_YAW)."""
    coarse = cfg[:4] + (FINE_COARSE_R,) + cfg[5:]
    sc = score_poses(L, gpos, grot, nbr, mp, coarse, c_cam).cpu().numpy().astype(np.int32)
    cand, cs = merged_peaks(sc, gpos, grot, true_xy, true_head, FINE_TOP)
    tree = cKDTree(mp['xyz'][:, :2])

    def local_scores(centers_xy, R_list, z_list, radius, bins, step=0.5, second=True):
        """Best score near each centre: a 0.5 m grid within ``radius``, then a FINE_STEP grid within 0.5 m
        of the best position of the first level; yaw within +-TRUTH_YAW of the centre's bin."""
        P_, R_, nb_, owner = [], [], [], []
        for k, (cxy, Rk, zk) in enumerate(zip(centers_xy, R_list, z_list)):
            lp, lr = local_poses(cxy, Rk, zk, radius, step)
            row = np.asarray(tree.query_ball_point((cxy + (Rk @ c_cam)[:2]), NBR_R + radius), np.int64)
            P_.append(lp)
            R_.append(lr)
            nb_.append(np.broadcast_to(row, (len(lp), len(row))))
            owner.append(np.full(len(lp), k))
        width = max(x.shape[1] for x in nb_)
        nbr_ = np.full((sum(len(x) for x in P_), max(width, 1)), -1, np.int64)
        r0 = 0
        for x in nb_:
            nbr_[r0:r0 + len(x), :x.shape[1]] = x
            r0 += len(x)
        allp = np.concatenate(P_)
        S = score_poses(L, allp, np.concatenate(R_), nbr_, mp, cfg, c_cam).cpu().numpy()
        owner = np.concatenate(owner)
        best, where = [], []
        for k, b in enumerate(bins):
            w = yaw_window(S[owner == k], b, TRUTH_YAW)
            best.append(w.max())
            where.append(allp[owner == k][int(np.argmax(w)), :2])
        best = np.array(best)
        if second:
            best = np.maximum(best, local_scores(np.array(where), R_list, z_list, 0.5, bins, FINE_STEP, False))
        return best

    R0 = grot[gi]
    tbin = int(math.floor(math.degrees((true_head - heading(R0)) % (2 * np.pi)) / BIN_DEG)) % NB
    truth = int(local_scores([true_xy], [R0], [gpos[gi, 2]], TRUTH_R, [tbin])[0])
    vals = np.zeros(0)
    for b0 in range(0, len(cand), 25):
        c = cand[b0:b0 + 25]
        vals = np.r_[vals, local_scores(gpos[c[:, 0], :2], grot[c[:, 0]], gpos[c[:, 0], 2], FINE_R, c[:, 1])]
    return truth, vals, float(cs[0]) if len(cs) else 0.0


def spec(name):
    return [CONFIGS[c] for c in SUMS[name]] if name in SUMS else [CONFIGS[name]]


def run(configs, sets, limit=0, caps=(), gpu_gb=3.5):
    import torch
    torch.cuda.set_per_process_memory_fraction(min(1.0, gpu_gb * 1e9 / torch.cuda.get_device_properties(0).total_memory))
    OUT.mkdir(parents=True, exist_ok=True)
    Q = Queries()
    df = Q.df
    qrows = [i for i in np.flatnonzero(df['role'].values == 'query') if df['set'].values[i] in sets]
    for cap in caps:                            # thin a set evenly, e.g. 'C=44'
        name_, n_ = cap.split('=')
        c = [i for i in qrows if df['set'].values[i] == name_]
        keep = set(c[::max(1, int(math.ceil(len(c) / int(n_))))])
        qrows = [i for i in qrows if df['set'].values[i] != name_ or i in keep]
    if limit:
        qrows = qrows[::max(1, len(qrows) // limit)]
    T_all = camlm.poses(df)
    _, T_cl = camlm.Loader().calib(df.iloc[0])
    c_cam = -T_cl[:3, :3].T @ T_cl[:3, 3]                  # camera centre in the LiDAR frame
    mapframes = df[df['role'] == 'map'][['x', 'y', 'z']].values
    for name in configs:
        comps = spec(name)
        region = any(c[1].startswith('M1') for c in comps) or name in REGION_M1
        step = min(c[7] for c in comps)
        gpos, grot, along, nalong, length = grid(step, mapframes if region else None)
        cc = gpos + np.einsum('pij,j->pi', grot, c_cam)
        maps = [map_objects(c[1]) for c in comps]
        nbrs = [neighbours(cc, mp['xyz']) for mp in maps]
        print(f'{name}: {len(gpos)} grid poses ({length / 1000:.2f} km of trajectory, {nalong} positions x '
              f'{len(LATERAL)} lateral) x {NB} yaw bins; maps {[len(m["xyz"]) for m in maps]} objects', flush=True)
        path = OUT / f'{name}.csv'
        done = set(pd.read_csv(path)['frame']) if path.exists() else set()
        rows = []
        t0 = time.time()

        def total(Ls, P, R, nb_list):
            out = None
            for L, mp, nb, cfg in zip(Ls, maps, nb_list, comps):
                sc_ = score_poses(L, P, R, nb, mp, cfg, c_cam)
                out = sc_ if out is None else out + sc_
            return out.cpu().numpy().astype(np.int32)

        for qi, f in enumerate(qrows):
            if f in done:
                continue
            Ls = [Q.landmarks(c[0], c[6], f) for c in comps]
            T = T_all[f]
            true_xy, true_head = T[:2, 3], heading(T[:3, :3])
            if name in FINE:
                gi = int(np.argmin(np.linalg.norm(gpos[:, :2] - true_xy[None], axis=1)))
                truth, vals, grid_max = fine_query(Ls[0], comps[0], gpos, grot, nbrs[0], maps[0], c_cam, true_xy,
                                                   true_head, gi)
                rows.append(dict(frame=f, set=df['set'].values[f], group=Q.D.group[f], n=len(Ls[0]), truth=truth,
                                 truth_exact=-1, near_grid_m=float(np.linalg.norm(gpos[gi, :2] - true_xy)),
                                 wrong_max=float(vals.max()) if len(vals) else 0.0, wrong_max_grid=grid_max,
                                 rank=1 + int((vals > truth).sum()), ties=int((vals == truth).sum()), peaks=len(vals),
                                 top_peaks=' '.join(str(int(v)) for v in np.sort(vals)[::-1][:12])))
                if len(rows) % 20 == 0:
                    print(f'  {name} {qi + 1}/{len(qrows)} n={rows[-1]["n"]} truth={truth} wrong={rows[-1]["wrong_max"]:.0f} '
                          f'rank={rows[-1]["rank"]} {time.time() - t0:.0f} s', flush=True)
                    old = [pd.read_csv(path)] if path.exists() else []
                    pd.concat(old + [pd.DataFrame(rows)]).to_csv(path, index=False)
                    done |= {r['frame'] for r in rows}
                    rows = []
                continue
            # truth: local search around the true position, with the rotation (nominal mount) of the nearest grid pose
            gi = int(np.argmin(np.linalg.norm(gpos[:, :2] - true_xy[None], axis=1)))
            near = float(np.linalg.norm(gpos[gi, :2] - true_xy))
            R0 = grot[gi]
            tbin = int(math.floor(math.degrees((true_head - heading(R0)) % (2 * np.pi)) / BIN_DEG)) % NB
            lp, lr = local_poses(true_xy, R0, gpos[gi, 2])
            lcc = lp + np.einsum('pij,j->pi', lr, c_cam)
            ts = total(Ls, lp, lr, [neighbours(lcc, mp['xyz']) for mp in maps])
            truth = int(yaw_window(ts, tbin, TRUTH_YAW).max())
            truth_exact = int(ts[np.argmin(np.linalg.norm(lp[:, :2] - true_xy, axis=1)), tbin])
            sc = total(Ls, gpos, grot, nbrs)

            def refine(pi, bi):
                rp, rr_ = local_poses(gpos[pi, :2], grot[pi], gpos[pi, 2])
                rcc = rp + np.einsum('pij,j->pi', rr_, c_cam)
                rs = total(Ls, rp, rr_, [neighbours(rcc, mp['xyz']) for mp in maps])
                return int(yaw_window(rs, bi, TRUTH_YAW).max())

            vals, grid_max = evaluate(sc, gpos, grot, true_xy, true_head, refine)
            wmax = float(vals.max()) if len(vals) else 0.0
            rows.append(dict(frame=f, set=df['set'].values[f], group=Q.D.group[f], n=int(sum(len(L) for L in Ls)),
                             truth=truth, truth_exact=truth_exact, near_grid_m=near, wrong_max=wmax,
                             wrong_max_grid=grid_max, rank=1 + int((vals > truth).sum()), ties=int((vals == truth).sum()),
                             peaks=len(vals), top_peaks=' '.join(str(int(v)) for v in np.sort(vals)[::-1][:12])))
            if len(rows) % 20 == 0:
                print(f'  {name} {qi + 1}/{len(qrows)} n={rows[-1]["n"]} truth={truth} wrong={wmax:.0f} '
                      f'rank={rows[-1]["rank"]} {time.time() - t0:.0f} s', flush=True)
                old = [pd.read_csv(path)] if path.exists() else []
                pd.concat(old + [pd.DataFrame(rows)]).to_csv(path, index=False)
                done |= {r['frame'] for r in rows}
                rows = []
        old = [pd.read_csv(path)] if path.exists() else []
        if rows:
            pd.concat(old + [pd.DataFrame(rows)]).to_csv(path, index=False)
        print(f'{name}: done in {time.time() - t0:.0f} s', flush=True)


def summarise(g, sc='truth', wm='wrong_max'):
    """Per group. Ties count against the truth; a query without landmarks (truth 0) never succeeds.
    The rank is 1 + the number of merged wrong peaks scoring at least as high as the truth (at most 150
    peaks are kept, so ranks above 100 are only known to be > 100 when 100 peaks beat the truth)."""
    t, w = g[sc].values.astype(float), g[wm].values.astype(float)
    rank = (g['rank'] + g['ties']).values
    valid = t > 0
    return dict(images=len(g), no_landmarks=float(np.mean(~valid)), n_med=float(g['n'].median()),
                truth_med=float(np.median(t)), wrong_max_med=float(np.median(w)),
                rank1=float(np.mean(valid & (t > w))), win_margin=float(np.mean(valid & (t >= 1.2 * w) & (t - w >= 3))),
                top10=float(np.mean(valid & (rank <= 10))), top100=float(np.mean(valid & (rank <= 100))))


def table():
    rows = []
    groups = {'same (A, C)': ['A', 'C'], 'opposite (B, D)': ['B', 'D'], 'A': ['A'], 'C': ['C'], 'B': ['B'], 'D': ['D'],
              'B2': ['B2']}
    for p in sorted(OUT.glob('S*.csv')):
        d = pd.read_csv(p)
        for gname, sets in groups.items():
            g = d[d['set'].isin(sets)]
            if len(g):
                rows.append(dict(score=p.stem, group=gname, **summarise(g)))
        for sub in sorted(d['group'].unique()):
            if ':' in sub:
                rows.append(dict(score=p.stem, group=sub, **summarise(d[d['group'] == sub])))
    res = pd.DataFrame(rows)
    res.to_csv(camlm.ROOT / 'results' / 'posesearch.csv', index=False, float_format='%.3f')
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['run', 'table'])
    ap.add_argument('--configs', nargs='*', default=None)
    ap.add_argument('--sets', nargs='*', default=['A', 'B', 'B2', 'C', 'D'])
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--cap', nargs='*', default=['A=35', 'C=44'], help='thin sets evenly: SET=N')
    ap.add_argument('--gpu-gb', type=float, default=3.5)
    a = ap.parse_args(argv)
    if a.cmd == 'run':
        run(a.configs or list(CONFIGS), a.sets, a.limit, a.cap, a.gpu_gb)
    else:
        print(table().to_string())


if __name__ == '__main__':
    main()
