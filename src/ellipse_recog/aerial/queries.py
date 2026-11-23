"""Query landmark sets of the aerial demo from the drone front-end cache (no ground truth inside).

A detector variant turns the cached per-frame detections into points in the query frame (metres at the assumed
height, x right, y up, origin at the nadir point). A strip query joins several processed frames with the
image-to-image motion (similarities between levelled images) into the frame of its middle image.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

from .camera import pixels_to_query
from .landmarks import radius_nms
from .segments import FEATURES

WORK = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
CACHE = f'{WORK}/demos/aerial/cache/drone'
FI = {k: i for i, k in enumerate(FEATURES)}


@lru_cache(maxsize=4096)
def _load(frame: int, cache: str = CACHE):
    z = np.load(f'{cache}/{frame:06d}.npz')
    return {k: z[k] for k in z.files}


def cached_frames(cache: str = CACHE) -> np.ndarray:
    return np.array(sorted(int(f[:6]) for f in os.listdir(cache) if f[:6].isdigit()))


def clip_prob(frame: int, cache: str = CACHE):
    p = f'{cache}_clip/{frame:06d}.npz'
    if not os.path.exists(p):
        return None
    return np.load(p)['prob']


def select_segments(seg: np.ndarray, gsd: float, rule: dict, prob: np.ndarray | None = None) -> np.ndarray:
    """Boolean mask of the segments kept by ``rule`` (keys: min_area, max_area in m2 at the assumed height,
    min_rect, max_exg, min_exg, max_border, min_solidity, max_elong; with the CLIP probabilities ``prob``:
    min_p_roof, min_p_tree)."""
    a = seg[:, FI['area_px']] * gsd * gsd
    keep = (a >= rule.get('min_area', 0)) & (a <= rule.get('max_area', np.inf))
    keep &= seg[:, FI['rect']] >= rule.get('min_rect', 0)
    keep &= seg[:, FI['solidity']] >= rule.get('min_solidity', 0)
    keep &= seg[:, FI['elong']] <= rule.get('max_elong', np.inf)
    keep &= seg[:, FI['exg']] <= rule.get('max_exg', np.inf)
    keep &= seg[:, FI['exg']] >= rule.get('min_exg', -np.inf)
    keep &= seg[:, FI['border']] <= rule.get('max_border', 1.0)
    if 'clip_argmax' in rule:                        # CLIP class (argmax over the prompts) in the given list
        if prob is None:
            raise FileNotFoundError('the rule needs the CLIP probabilities (scripts/aerial/clip_segments.py)')
        keep &= np.isin(prob.argmax(1), rule['clip_argmax'])
    for k, c in (('min_p_roof', 0), ('min_p_tree', 1)):
        if k in rule:
            if prob is None:
                raise FileNotFoundError('the rule needs the CLIP probabilities (scripts/aerial/clip_segments.py)')
            keep &= prob[:, c] >= rule[k]
    return keep


DET = f'{WORK}/demos/aerial/cache/det'


def _variants():
    import tomllib
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    return tomllib.load(open(f'{repo}/configs/aerial/variants.toml', 'rb'))


def det_select(z, variant: dict) -> np.ndarray:
    """Rows of a detector file kept by the variant (``kinds``: list of kinds; ``min_size``: metres)."""
    keep = np.ones(len(z['score']), bool)
    if 'kinds' in variant:
        keep &= np.isin(z['kind'], variant['kinds'])
    if 'min_size' in variant:
        keep &= z['size'] >= variant['min_size']
    if 'top_frac' in variant:                        # the strongest share (files are sorted by score after NMS)
        idx = np.flatnonzero(keep)
        keep[:] = False
        keep[idx[:int(round(len(idx) * float(variant['top_frac'])))]] = True
    return keep


def frame_points(frame: int, variant: dict, cache: str = CACHE):
    """(points (N, 2) in metres of the query frame, score (N,), kind (N,)) of one processed frame."""
    if variant['type'] == 'det':                     # classical detectors (part 3): cache/det/drone/<det>/
        z = np.load(f"{DET}/drone/{variant['det']}/{frame:06d}.npz")
        k = det_select(z, variant)
        return z['q'][k], z['score'][k], z['kind'][k]
    if variant['type'] == 'union':                   # several landmark types joined
        V = _variants()
        parts = [frame_points(frame, V[n], cache) for n in variant['parts']]
        return (np.concatenate([p[0] for p in parts]).reshape(-1, 2), np.concatenate([p[1] for p in parts]),
                np.concatenate([np.full(len(p[0]), j) for j, p in enumerate(parts)]).astype(int))
    d = _load(frame, cache)
    return dict_points(d, variant, clip_prob(frame, cache) if variant['type'] in ('segments', 'corners') else None)


def frame_dirs(frame: int, variant: dict) -> np.ndarray:
    """Directions (``dir1``, radians in the query frame, NaN = none) of the points of ``frame_points`` (det
    variants; option of 2026-11-23)."""
    if variant['type'] == 'union':                   # the parts in order (as frame_points)
        V = _variants()
        return np.concatenate([frame_dirs(frame, V[n]) for n in variant['parts']])
    if variant['type'] != 'det':
        raise ValueError('directions need a det or union variant')
    z = np.load(f"{DET}/drone/{variant['det']}/{frame:06d}.npz")
    return z['dir1'][det_select(z, variant)]


def dict_points(d: dict, variant: dict, prob=None):
    """The points of one cached detection dictionary (segments, corners, keypoints), in its query frame."""
    kind_rule = variant.get('kinds')
    if variant['type'] == 'segments':
        seg, g = d['seg'], float(d['gsd'])
        if not len(seg):
            return np.zeros((0, 2)), np.zeros(0), np.zeros(0, int)
        keep = select_segments(seg, g, variant.get('rule', {}), prob)
        seg = seg[keep]
        q = pixels_to_query(seg[:, [FI['cx'], FI['cy']]], d['nadir'], g)
        sc = seg[:, FI['score']]
        kind = np.full(len(q), -1)
        if kind_rule:
            kind = segment_kind(seg, g, kind_rule)
        if variant.get('nms_by') == 'area':          # larger segment first (whole roof before its parts)
            sc = seg[:, FI['area_px']] * g * g
        if variant.get('nms_m'):
            k = radius_nms(q, sc, variant['nms_m'])
            q, sc, kind = q[k], sc[k], kind[k]
        return q, sc, kind
    if variant['type'] == 'corners':                 # outline vertices of the selected segments
        seg, g = d['seg'], float(d['gsd'])
        cor = d['corners'] if 'corners' in d else np.zeros((0, 3))
        if not len(seg) or not len(cor):
            return np.zeros((0, 2)), np.zeros(0), np.zeros(0, int)
        rows = np.flatnonzero(select_segments(seg, g, variant.get('rule', {}), prob))
        if variant.get('seg_nms_m'):                 # one segment per object first (larger first)
            cq = pixels_to_query(seg[rows][:, [FI['cx'], FI['cy']]], d['nadir'], g)
            rows = rows[radius_nms(cq, seg[rows, FI['area_px']], variant['seg_nms_m'])]
        sel = np.isin(cor[:, 0].astype(int), rows)
        b = variant.get('border_m', 3.0) / g         # vertices on the image edge are cuts, not corners
        h, w = d['shape']
        sel &= (cor[:, 1] > b) & (cor[:, 1] < w - 1 - b) & (cor[:, 2] > b) & (cor[:, 2] < h - 1 - b)
        q = pixels_to_query(cor[sel, 1:], d['nadir'], g)
        sc = seg[cor[sel, 0].astype(int), FI['area_px']]
        k = radius_nms(q, sc, variant.get('nms_m', 1.5))
        return q[k], sc[k], np.full(len(k), -1)
    if variant['type'] == 'keypoints':
        g = float(variant['gsd'])
        kp = d[f"kp_{variant['method']}_{g}"]
        nad = d[f'kp_nadir_{g}']
        if not len(kp):
            return np.zeros((0, 2)), np.zeros(0), np.zeros(0, int)
        q = pixels_to_query(kp[:, :2], nad, g)
        sc = kp[:, 2]
        k = radius_nms(q, sc, variant.get('nms_m', 4.0))
        q, sc = q[k], sc[k]
        lo, hi = q.min(0), q.max(0)
        area_km2 = float(np.prod(hi - lo)) / 1e6
        cap = max(4, int(round(variant.get('density', 4000) * area_km2)))
        return q[:cap], sc[:cap], np.full(min(cap, len(q)), -1)
    raise ValueError(variant['type'])


def segment_kind(seg, gsd, rule) -> np.ndarray:
    """0 = roof-like (rectangular, not green), 1 = vegetation (green), -1 other."""
    kind = np.full(len(seg), -1)
    green = seg[:, FI['exg']] > rule.get('green_exg', 15)
    roof = (~green) & (seg[:, FI['rect']] >= rule.get('roof_rect', 0.75))
    kind[roof] = 0
    kind[green] = 1
    return kind


def motion_table(cache: str = CACHE):
    z = np.load(f'{cache}/motion.npz')
    return {(int(i), int(j)): (A, int(n)) for i, j, A, n in zip(z['i'], z['j'], z['A'], z['n'])}


def chain_to(frames: list[int], ref: int, motion: dict, gsd: float):
    """Similarity (2x3, pixel units of the levelled images) from each frame to the reference frame, by chaining
    consecutive motions. None for a frame whose chain has a gap."""
    out = {ref: np.array([[1.0, 0, 0], [0, 1.0, 0]])}
    k0 = frames.index(ref)

    def inv(A):
        M = np.vstack([A, [0, 0, 1]])
        return np.linalg.inv(M)[:2]

    def comp(A, B):                                   # A after B
        return (np.vstack([A, [0, 0, 1]]) @ np.vstack([B, [0, 0, 1]]))[:2]
    for direction in (1, -1):
        cur = out[ref]
        for k in range(k0 + direction, len(frames) if direction > 0 else -1, direction):
            a, b = (frames[k - 1], frames[k]) if direction > 0 else (frames[k], frames[k + 1])
            A, n = motion.get((a, b), (None, 0))
            if A is None or not np.isfinite(A).all() or n < 15:
                break
            # A maps pixels of a to pixels of b
            step = inv(A) if direction > 0 else A          # pixels of frames[k] -> pixels of its neighbour
            cur = comp(cur, step)
            out[frames[k]] = cur
    return out


def strip_points(frames: list[int], ref: int, variant: dict, motion: dict, merge_m: float | None = None,
                 cache: str = CACHE, with_dir: bool = False):
    """Landmarks of several frames in the query frame of ``ref`` (duplicates within ``merge_m`` merged).
    ``with_dir`` (det variants): also the directions, turned into the frame of ``ref`` (last element)."""
    merge_m = variant.get('merge_m', 3.0) if merge_m is None else merge_m
    d0 = _load(ref, cache)
    g = float(d0['gsd'])
    nad = d0['nadir']
    T = chain_to(frames, ref, motion, g)
    P, S, K, src, DIR = [], [], [], [], []
    for f in frames:
        if f not in T:
            continue
        q, sc, kind = frame_points(f, variant, cache)
        if not len(q):
            continue
        df = _load(f, cache)
        if variant['type'] == 'keypoints':
            gk = float(variant['gsd'])
            px = q / gk * np.array([1, -1]) + df[f'kp_nadir_{gk}']
            px = px * (gk / g) + (df['nadir'] - df[f'kp_nadir_{gk}'] * (gk / g))   # into the segment image grid
        else:
            px = q / g * np.array([1, -1]) + df['nadir']
        A = T[f]
        pr = px @ A[:, :2].T + A[:, 2]
        P.append(pixels_to_query(pr, nad, g))
        S.append(sc)
        K.append(kind)
        src.append(np.full(len(q), f))
        if with_dir:                                 # pixel rows point down: the turn in the query frame is -angle
            DIR.append(np.mod(frame_dirs(f, variant) - np.arctan2(A[1, 0], A[0, 0]), np.pi))
    if not P:
        return (np.zeros((0, 2)), np.zeros(0), np.zeros(0, int), 0) + ((np.zeros(0),) if with_dir else ())
    P, S, K, src = np.concatenate(P), np.concatenate(S), np.concatenate(K), np.concatenate(src)
    DIR = np.concatenate(DIR) if with_dir else None
    # merge repeated detections: greedy clusters by score, mean position
    from scipy.spatial import cKDTree
    order = np.argsort(-S)
    tree = cKDTree(P)
    used = np.zeros(len(P), bool)
    out_p, out_s, out_k, out_d = [], [], [], []
    for i in order:
        if used[i]:
            continue
        nb = [j for j in tree.query_ball_point(P[i], merge_m) if not used[j]]
        used[nb] = True
        out_p.append(P[nb].mean(0))
        out_s.append(S[i] * np.sqrt(len(nb)))
        out_k.append(K[i])
        if with_dir:                                 # the direction of the strongest member
            out_d.append(DIR[i])
    if with_dir:
        return np.array(out_p), np.array(out_s), np.array(out_k), len(T), np.array(out_d)
    return np.array(out_p), np.array(out_s), np.array(out_k), len(T)


def strip_points_oracle(frames: list[int], ref: int, variant: dict, F, M, merge_m: float | None = None,
                        with_dir: bool = False):
    """ORACLE diagnosis (night 2026-11-23; never a method): the strip of ``strip_points`` joined with the TRUE
    relative poses of its images (truth similarities with the assumed 80 m) instead of the image motion; the same
    merge of repeated detections (greedy by score, mean position, the direction of the strongest member)."""
    merge_m = variant.get('merge_m', 3.0) if merge_m is None else merge_m
    Rr, tr, sr = F.true_similarity(int(ref), M, 80.0)
    hr = np.arctan2(Rr[1, 0], Rr[0, 0])
    P, S, K, DIR = [], [], [], []
    for f in frames:
        q, sc, kind = frame_points(int(f), variant)
        if not len(q):
            continue
        Rf, tf, sf = F.true_similarity(int(f), M, 80.0)
        pm = sf * q @ Rf.T + tf                      # map frame
        P.append(((pm - tr) @ Rr) / sr)               # into the query frame of ref
        S.append(sc)
        K.append(kind)
        if with_dir:
            DIR.append(np.mod(frame_dirs(int(f), variant) + np.arctan2(Rf[1, 0], Rf[0, 0]) - hr, np.pi))
    if not P:
        return (np.zeros((0, 2)), np.zeros(0), np.zeros(0, int), 0) + ((np.zeros(0),) if with_dir else ())
    P, S, K = np.concatenate(P), np.concatenate(S), np.concatenate(K)
    DIR = np.concatenate(DIR) if with_dir else None
    from scipy.spatial import cKDTree
    order = np.argsort(-S)
    tree = cKDTree(P)
    used = np.zeros(len(P), bool)
    out_p, out_s, out_k, out_d = [], [], [], []
    for i in order:
        if used[i]:
            continue
        nb = [j for j in tree.query_ball_point(P[i], merge_m) if not used[j]]
        used[nb] = True
        out_p.append(P[nb].mean(0))
        out_s.append(S[i] * np.sqrt(len(nb)))
        out_k.append(K[i])
        if with_dir:
            out_d.append(DIR[i])
    res = (np.array(out_p), np.array(out_s), np.array(out_k), len(frames))
    return res + ((np.array(out_d),) if with_dir else ())
