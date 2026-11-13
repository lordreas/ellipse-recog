"""Object front-end of the EuRoC demo, step 2 (item V7): objects of a time window from the SAM segments.

Input: the segments of ``objects_extract.py`` (3D centre in cam0 from stereo, CLIP vector) and the final OKVIS
trajectory of the same run (the pose of every frame; the 'final' query version of ``sets.py`` uses the same
trajectory for the landmarks). No ground truth.

Objects of a window (t_end - T, t_end]:
1. segments of the frames in the window that pass the filters: centre with depth, not touching the image border,
   at least ``min_depth_px`` pixels with depth and ``min_depth_frac`` of the segment, extent <= ``max_extent``,
   range <= ``max_range``;
2. centres moved into the world frame W of the run (``T_WS(t) T_SC0``);
3. segments are linked if their centres are within ``link_d`` and their CLIP cosine is at least ``link_cos``;
   an object is a connected component (union-find);
4. object = median of the member centres, the unit mean of the member CLIP vectors, number of frames; objects
   seen in fewer than ``min_frames`` frames are dropped.

Query: the objects of the window in the body frame S at t_end (final trajectory), isotropic covariance
``sigma``. Map: the objects of every map window (ends at keyframes, ``view_stride`` s apart), merged across
windows by the same link rule (median of the merged centres); the views are the objects of each window.

Used by ``sets.build_map`` / ``sets.build_query`` when the [sets] table has ``frontend = 'objects'``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import euroc as E  # noqa: E402
from ellipse_recog.core.types import LandmarkSet  # noqa: E402

SEG = E.WORK / 'objects'
DEFAULTS = dict(min_depth_px=50, min_depth_frac=0.5, max_extent=2.0, max_range=6.0, link_d=0.2, link_cos=0.8,
                min_frames=1, sigma=0.1, view_stride=1.0, min_area=0)


def opt(sd: dict, key: str):
    return type(DEFAULTS[key])(sd.get('obj_' + key, DEFAULTS[key]))


class Segments:
    """The segments of one run with world positions."""

    def __init__(self, seq: str, ex: dict, sd: dict):
        z = np.load(SEG / f'{seq}.npz')
        self.t = z['t_ns']
        ptr = z['ptr']
        frame = np.repeat(np.arange(len(self.t)), np.diff(ptr))
        x_c = z['x_c']
        ok = np.isfinite(x_c).all(1) & ~z['border'].astype(bool)
        ok &= (z['n_depth'] >= opt(sd, 'min_depth_px')) & (z['frac_depth'] >= opt(sd, 'min_depth_frac'))
        ok &= np.nan_to_num(z['extent'], nan=1e9) <= opt(sd, 'max_extent')
        ok &= np.linalg.norm(np.nan_to_num(x_c, nan=1e9), axis=1) <= opt(sd, 'max_range')
        ok &= z['area'] >= opt(sd, 'min_area')
        idx = np.flatnonzero(ok)
        self.frame_t = self.t[frame[idx]]
        cam = E.camera(seq, 0)
        T_WS = E.interp_poses(ex['traj_t'], ex['traj_T'], self.frame_t)
        T_WC = T_WS @ cam['T_SC']
        self.xW = np.einsum('nij,nj->ni', T_WC[:, :3, :3], x_c[idx]) + T_WC[:, :3, 3]
        good = np.isfinite(self.xW).all(1)
        self.frame_t, self.xW = self.frame_t[good], self.xW[good]
        self.clip = z['clip'][idx][good].astype(np.float32)
        self.extent = z['extent'][idx][good]
        self.n_all = int(len(x_c))

    def window(self, t0: int, t1: int, sd: dict):
        """Objects of the frames in (t0, t1]: centres (K, 3) in W, CLIP (K, 512), frames per object (K,)."""
        sel = np.flatnonzero((self.frame_t > t0) & (self.frame_t <= t1))
        return cluster(self.xW[sel], self.clip[sel], self.frame_t[sel], sd)


def _components(n: int, pairs: np.ndarray) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if len(pairs) == 0:
        return np.arange(n)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(g, directed=False)[1]


def cluster(x: np.ndarray, f: np.ndarray, frames: np.ndarray, sd: dict, weight: np.ndarray | None = None):
    """Connected components of the link rule; returns centres, unit mean CLIP, number of distinct frames."""
    if len(x) == 0:
        return np.zeros((0, 3)), np.zeros((0, f.shape[1] if f.ndim == 2 else 512), np.float32), np.zeros(0, int)
    pairs = cKDTree(x).query_pairs(opt(sd, 'link_d'), output_type='ndarray')
    if len(pairs):
        cos = (f[pairs[:, 0]] * f[pairs[:, 1]]).sum(1)
        pairs = pairs[cos >= opt(sd, 'link_cos')]
    lab = _components(len(x), pairs)
    order = np.argsort(lab, kind='stable')
    lab_s = lab[order]
    starts = np.flatnonzero(np.r_[True, lab_s[1:] != lab_s[:-1]])
    ends = np.r_[starts[1:], len(lab_s)]
    C, F, N = [], [], []
    for a, b in zip(starts, ends):
        m = order[a:b]
        C.append(np.median(x[m], 0))
        v = f[m].mean(0) if weight is None else (f[m] * weight[m, None]).sum(0) / weight[m].sum()
        F.append(v / max(np.linalg.norm(v), 1e-9))
        N.append(len(np.unique(frames[m])) if weight is None else int(weight[m].sum()))
    C, F, N = np.asarray(C), np.asarray(F, np.float32), np.asarray(N)
    keep = N >= opt(sd, 'min_frames')
    return C[keep], F[keep], N[keep]


_SEG: dict[tuple, Segments] = {}
FILTERS = ('min_depth_px', 'min_depth_frac', 'max_extent', 'max_range', 'min_area')


def segments(seq, sd: dict) -> Segments:
    key = (seq.seq,) + tuple(opt(sd, k) for k in FILTERS)
    if key not in _SEG:
        _SEG[key] = Segments(seq.seq, seq.ex, sd)
    return _SEG[key]


def build_map(seq, sd: dict) -> LandmarkSet:
    """Map objects of a run: the objects of every window, merged across windows."""
    S = segments(seq, sd)
    T = float(sd.get('T', 3.0))
    xs, fs, ns, owner = [], [], [], []
    for k, t in enumerate(seq.window_ends(T, opt(sd, 'view_stride'), 'final')):
        c, f, n = S.window(int(t - T * 1e9), int(t), sd)
        if len(c) >= 4:
            xs.append(c), fs.append(f), ns.append(n), owner.append(np.full(len(c), k))
    if not xs:
        return LandmarkSet(x=np.zeros((0, 3)), cov=np.zeros((0, 3, 3)), views=[])
    x, f, n, owner = np.concatenate(xs), np.concatenate(fs), np.concatenate(ns), np.concatenate(owner)
    # merge the window objects: same link rule, any number of windows
    pairs = cKDTree(x).query_pairs(opt(sd, 'link_d'), output_type='ndarray')
    if len(pairs):
        pairs = pairs[(f[pairs[:, 0]] * f[pairs[:, 1]]).sum(1) >= opt(sd, 'link_cos')]
    lab = _components(len(x), pairs)
    uniq, lab = np.unique(lab, return_inverse=True)
    M = len(uniq)
    order = np.argsort(lab, kind='stable')
    bounds = np.r_[0, np.cumsum(np.bincount(lab, minlength=M))]
    X = np.stack([np.median(x[order[bounds[o]:bounds[o + 1]]], 0) for o in range(M)])
    F = np.zeros((M, f.shape[1]), np.float32)
    np.add.at(F, lab, f)
    F /= np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-9)
    views = [np.unique(lab[owner == k]) for k in np.unique(owner)]
    sg = opt(sd, 'sigma')
    return LandmarkSet(x=X, cov=np.broadcast_to(sg ** 2 * np.eye(3), (M, 3, 3)).copy(), kind=None, views=views,
                       meta=dict(seq=seq.seq, frontend='objects', clip=F, n_windows=np.bincount(lab, minlength=M),
                                 rows=np.arange(M)), feat=F)


def build_query(seq, t_end: int, sd: dict, map_seq=None):
    """Query objects of the window ending at t_end, in the body frame S at t_end (a ``sets.Query``)."""
    from sets import Query, room_link
    S = segments(seq, sd)
    T = float(sd.get('T', 3.0))
    c, f, n = S.window(int(t_end - T * 1e9), int(t_end), sd)
    T_WS = seq.est_pose(int(t_end), 'final')
    if len(c) == 0 or not np.isfinite(T_WS).all():
        return None
    x = E.apply(E.inv(T_WS), c)
    sg = opt(sd, 'sigma')
    true_T = None
    T_GaGb = room_link(map_seq, seq) if map_seq is not None else None
    if T_GaGb is not None:
        T_GS = seq.true_pose(int(t_end))
        if not np.isfinite(T_GS).all():
            return None
        true_T = map_seq.T_WG @ T_GaGb @ T_GS @ seq.fit['T_off']
    s = LandmarkSet(x=x, cov=np.broadcast_to(sg ** 2 * np.eye(3), (len(x), 3, 3)).copy(),
                    meta=dict(seq=seq.seq, t_end=int(t_end), T=T, version='final', source='objects', clip=f,
                              n_frames=n, frontend='objects', min_obs=None), feat=f)
    rows = np.arange(len(x))
    return Query(f'{seq.seq}@{int(t_end)}', seq.seq, int(t_end), s, rows, n, n, np.full(len(x), np.nan), T_WS,
                 true_T)


# ---- sensor view for the figures and the viewer ---------------------------------------------------------------
_LAB: dict[str, dict] = {}


def sensor_view(seq: str, t_end: int, x_body: np.ndarray, out_dir: Path | None = None):
    """The SAM segments of the last labelled frame of the window, drawn over the rectified left image, and the
    pixels of the objects ``x_body`` (body frame at t_end) in that image (NaN behind the camera). Returns the
    path of the written PNG and the pixels (N, 2). Uses the final trajectory, as the object sets."""
    import cv2
    if seq not in _LAB:
        z = np.load(SEG / f'{seq}_labels.npz')
        _LAB[seq] = dict(labels=z['labels'], t=z['t_ns'], R1=z['R1'], P1=z['P1'], ex=E.load_export(seq, 'okvis'))
    L = _LAB[seq]
    k = max(int(np.searchsorted(L['t'], t_end, side='right')) - 1, 0)
    lab, R1, P1, t_k = L['labels'][k], L['R1'], L['P1'], int(L['t'][k])
    cam = E.camera(seq, 0)
    m0 = cv2.initUndistortRectifyMap(cam['K'], cam['dist'], R1, P1, tuple(cam['size']), cv2.CV_32FC1)
    img = cv2.remap(cv2.imread(str(E.DATA / seq / 'mav0' / 'cam0' / 'data' / f'{t_k}.png'), 0), *m0, cv2.INTER_LINEAR)
    col = np.random.default_rng(3).integers(70, 230, (256, 3)).astype(np.float32)
    grey = np.repeat(img[..., None], 3, 2).astype(np.float32)
    over = np.where(lab[..., None] > 0, 0.6 * grey + 0.4 * col[lab], grey)
    edge = cv2.morphologyEx(lab, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0     # segment outlines
    over[edge] = 0.3 * over[edge] + 0.7 * 255
    ex = L['ex']
    T_WS = E.interp_poses(ex['traj_t'], ex['traj_T'], np.array([int(t_end), t_k]))
    xc = E.apply(E.inv(T_WS[1] @ cam['T_SC']) @ T_WS[0], np.asarray(x_body, float)) @ R1.T
    front = xc[:, 2] > 0.1
    uv = np.full((len(xc), 2), np.nan)
    uv[front] = xc[front, :2] / xc[front, 2:3] * P1[0, 0] + P1[:2, 2]
    out_dir = out_dir or (E.WORK / 'objects' / 'views')
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f'{seq}@{int(t_end)}.png'
    cv2.imwrite(str(path), cv2.cvtColor(over.astype(np.uint8), cv2.COLOR_RGB2BGR))
    return path, uv
