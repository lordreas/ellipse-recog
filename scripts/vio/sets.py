"""Step 3 (item V2): landmark sets of the EuRoC demo, as ``LandmarkSet`` of ``core/types.py`` (3D).

Map of sequence a: its final landmarks in the OKVIS world frame Wa with covariance; a landmark is kept if it
has at least ``map_min_obs`` observations over the whole run. ``views``: per keyframe k the kept landmarks
observed in the keyframes of the window [t_k - map_T, t_k] (with at least ``view_min_obs`` observations
there); views closer than ``view_stride`` s to the previous view are skipped.

Query from sequence b: a window [t_end - T, t_end] that ends at a keyframe of b; the landmarks observed in the
window with at least ``min_obs`` observations inside the window, expressed in the body frame S at t_end.
- version 'final': final landmark positions and the final trajectory of b (not causal);
- version 'causal': the snapshot taken at t_end (positions and pose as estimated at that time).
Landmarks with a largest standard deviation above ``max_sd`` (0.5 m) are dropped in map and query (points
near infinity). Covariances are rotated into the body frame. The query never sees ground truth; the truth is returned
separately: T_Wa_S = T_WaG @ T_GS_b(t_end) @ T_off_b (``p_map = R p_query + t``), with T_off_b the constant offset
of b's estimated body frame to its ground-truth body frame (``frames.fit_world``).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import euroc as E  # noqa: E402
from frames import fit_world  # noqa: E402
from ellipse_recog.core.types import LandmarkSet  # noqa: E402


def thin(x: np.ndarray, score: np.ndarray, radius: float) -> np.ndarray:
    """Indices kept by non-maximum suppression: a landmark stays if no landmark with a higher score (ties: lower
    index) lies within ``radius``. Same rule on map and query (front-end landmark selection)."""
    if radius <= 0 or len(x) == 0:
        return np.arange(len(x))
    from scipy.spatial import cKDTree
    order = np.lexsort((np.arange(len(x)), -score))
    tree = cKDTree(x)
    taken = np.zeros(len(x), bool)
    keep = []
    for i in order:
        if taken[i]:
            continue
        keep.append(i)
        taken[tree.query_ball_point(x[i], radius)] = True
    return np.sort(np.array(keep, dtype=int))


_ROOMS: dict[str, np.ndarray | None] = {}


def room_link(a: 'Seq', b: 'Seq') -> np.ndarray | None:
    """T_GaGb between the ground-truth frames of two sequences: identity in one recording group, the V1-V2
    room alignment (``rooms.py``) between V1 and V2, None between different places."""
    if E.room(a.seq) == E.room(b.seq):
        return np.eye(4)
    if E.place(a.seq) != E.place(b.seq):
        return None
    if a.source not in _ROOMS:
        from rooms import room_transform
        _ROOMS[a.source] = room_transform(a.source)
    T12 = _ROOMS[a.source]
    if T12 is None:
        return None
    return T12 if E.room(a.seq) == 'V1' else E.inv(T12)


@dataclass
class Query:
    name: str
    seq: str
    t_end: int
    set: LandmarkSet
    lm_rows: np.ndarray          # rows into the export's landmark arrays
    n_win: np.ndarray            # observations inside the window per landmark
    n_tot: np.ndarray            # observations over the whole run per landmark
    quality: np.ndarray
    T_WS: np.ndarray             # pose of the query frame in its own world (estimate, used to build the set)
    true_T: np.ndarray | None    # (4, 4) query frame -> map frame, None if the map is another room


class Seq:
    """One sequence: export, ground-truth fit, keyframe times."""

    def __init__(self, seq: str, source: str = 'auto'):
        self.seq = seq
        self.ex = E.load_export(seq, source)
        self.source = self.ex['source']
        self.fit = fit_world(self.ex, seq)
        self.T_WG = self.fit['T_WG']
        self.gt_t, self.gt_T = E.load_gt(seq)
        self.n_tot = E.obs_count(self.ex)
        self.sd = E.largest_sd(self.ex['lm_cov'])
        ex = self.ex                                   # distance landmark - observing frame, per observation
        pos = E.interp_poses(ex['traj_t'], ex['traj_T'], ex['obs_t'])[:, :3, 3]
        self.obs_range = np.linalg.norm(ex['lm_x'][ex['obs_lm']] - pos, axis=1)
        order = np.argsort(self.ex['state_t'])
        self.kf_t = self.ex['state_t'][order]

    def median_range(self, rows: np.ndarray, t0: float | None = None, t1: float | None = None) -> np.ndarray:
        """Median distance to the frames that observed each landmark (rows), optionally only frames in [t0, t1]."""
        ex = self.ex
        sel = np.isfinite(self.obs_range)
        if t0 is not None:
            sel &= (ex['obs_t'] > t0) & (ex['obs_t'] <= t1)
        import pandas as pd
        g = pd.Series(self.obs_range[sel]).groupby(ex['obs_lm'][sel]).median()
        out = np.full(len(rows), np.nan)
        ok = rows >= 0
        out[ok] = g.reindex(rows[ok]).to_numpy()
        return out

    def has_truth(self, t_ns: int) -> bool:
        """Ground truth exists at t (the query list of every method: window ends with ground truth)."""
        return bool(np.isfinite(self.true_pose(int(t_ns))).all())

    def true_pose(self, t_ns: int) -> np.ndarray:
        """T_GS at t (ground truth, interpolated)."""
        return E.interp_poses(self.gt_t, self.gt_T, np.array([t_ns]))[0]

    def est_pose(self, t_ns: int, version: str = 'final') -> np.ndarray:
        if version == 'causal' and 'snap_t' in self.ex:
            k = int(np.searchsorted(self.ex['snap_t'], t_ns))
            assert self.ex['snap_t'][k] == t_ns
            return self.ex['snap_T'][k]
        return E.interp_poses(self.ex['traj_t'], self.ex['traj_T'], np.array([t_ns]))[0]

    # ------------------------------------------------------------------ map
    def map_set(self, map_min_obs: int = 3, map_T: float = 3.0, view_min_obs: int = 2,
                view_stride: float = 0.0, max_sd: float = 0.5, thin_radius: float = 0.0,
                max_range: float = 0.0) -> LandmarkSet:
        ex = self.ex
        keep = (self.n_tot >= map_min_obs) & (self.sd <= max_sd)
        rows = np.flatnonzero(keep)
        if thin_radius > 0:
            rows = rows[thin(ex['lm_x'][rows], self.n_tot[rows].astype(float), thin_radius)]
            keep = np.zeros(len(keep), bool)
            keep[rows] = True
        new = -np.ones(len(keep), int)
        new[rows] = np.arange(len(rows))
        views, last = [], -np.inf
        for t in self.kf_t:
            if (t - last) / 1e9 < view_stride:
                continue
            sel = (ex['obs_t'] > t - map_T * 1e9) & (ex['obs_t'] <= t)
            c = np.bincount(ex['obs_lm'][sel], minlength=len(keep))
            sel_v = (c >= view_min_obs) & keep
            if max_range > 0:      # landmarks within max_range of the view's (final) keyframe position
                p = E.interp_poses(ex['traj_t'], ex['traj_T'], np.array([t]))[0, :3, 3]
                sel_v &= np.linalg.norm(ex['lm_x'] - p, axis=1) <= max_range
            v = new[sel_v]
            if len(v) >= 4:
                views.append(np.sort(v))
                last = t
        return LandmarkSet(x=ex['lm_x'][rows], cov=ex['lm_cov'][rows], kind=None, views=views,
                           meta=dict(seq=self.seq, rows=rows, n_tot=self.n_tot[rows], quality=ex['lm_q'][rows],
                                     source=self.source, map_min_obs=map_min_obs, map_T=map_T,
                                     view_min_obs=view_min_obs))

    def window_map(self, T: float = 3.0, min_obs: int = 3, view_stride: float = 1.0, max_sd: float = 0.3,
                   max_range: float = 0.0, min_quality: float = 0.0, thin_radius: float = 0.0) -> LandmarkSet:
        """Map whose views are built exactly like 'final' queries: a window of T seconds ending at a keyframe
        (ends at least ``view_stride`` s apart), the same filters (observations in the window, largest sd, range
        from the keyframe pose, OKVIS quality, minimum spacing by quality). Map landmarks = union of the views."""
        views_rows = []
        for t in self.window_ends(T, view_stride, 'final'):
            q = self.query(int(t), T, min_obs, 'final', max_sd=max_sd, thin_radius=thin_radius,
                           max_range=max_range, min_quality=min_quality)
            if q is not None and len(q.lm_rows) >= 4:
                views_rows.append(q.lm_rows)
        rows = np.unique(np.concatenate(views_rows)) if views_rows else np.zeros(0, int)
        new = -np.ones(len(self.ex['lm_id']), int)
        new[rows] = np.arange(len(rows))
        views = [np.sort(new[v]) for v in views_rows]
        ex = self.ex
        return LandmarkSet(x=ex['lm_x'][rows], cov=ex['lm_cov'][rows], kind=None, views=views,
                           meta=dict(seq=self.seq, rows=rows, n_tot=self.n_tot[rows], quality=ex['lm_q'][rows],
                                     source=self.source, mode='window', T=T, min_obs=min_obs, view_stride=view_stride,
                                     max_range=max_range, min_quality=min_quality, thin=thin_radius))

    # ------------------------------------------------------------------ queries
    def window_ends(self, T: float, stride: float = 1.0, version: str = 'final') -> np.ndarray:
        """Window ends: keyframes of the final graph ('final') or causal snapshot times ('causal')."""
        kf = self.ex['snap_t'] if version == 'causal' else self.kf_t
        t0 = kf[0] + T * 1e9
        out, last = [], -np.inf
        for t in kf:
            if t >= t0 and (t - last) / 1e9 >= stride:
                out.append(t)
                last = t
        return np.array(out, dtype=np.int64)

    def query(self, t_end: int, T: float, min_obs: int, version: str = 'final',
              map_seq: 'Seq | None' = None, min_landmarks: int = 0, max_sd: float = 0.5,
              thin_radius: float = 0.0, min_track: int = 0, max_range: float = 0.0,
              min_quality: float = 0.0, causal_cov: str = 'snapshot', min_kf: int = 0) -> Query | None:
        ex = self.ex
        sel = (ex['obs_t'] > t_end - T * 1e9) & (ex['obs_t'] <= t_end)
        c = np.bincount(ex['obs_lm'][sel], minlength=len(ex['lm_id']))
        rows = np.flatnonzero(c >= min_obs)
        if version == 'causal':
            # snapshot at t_end: landmarks last seen inside the window whose track (frames that observed it up to
            # t_end, keyframes or not) has at least min_obs frames; positions and pose as estimated at t_end
            if 'snap_t' not in ex:
                raise ValueError('no causal snapshots in this export')
            k = int(np.searchsorted(ex['snap_t'], t_end))
            if k >= len(ex['snap_t']) or ex['snap_t'][k] != t_end:
                return None
            j = np.arange(ex['snap_ptr'][k], ex['snap_ptr'][k + 1])
            track = ex['snap_n_frames'][j] if 'snap_n_frames' in ex else np.full(len(j), 10 ** 6)
            j = j[(ex['snap_last_obs_t'][j] > t_end - T * 1e9) & (track >= max(min_obs, min_track))]
            if min_kf > 0 and 'snap_n_keyframes' in ex:   # causal: keyframes that observed it up to t_end
                j = j[ex['snap_n_keyframes'][j] >= min_kf]
            fr = ex['snap_lm'][j]
            if causal_cov == 'none':
                # strictly causal: no covariance (radius rows do not need one; a 2 cm placeholder is passed), no
                # final-map membership, no sd filter; everything below comes from the snapshot at t_end
                cW = np.broadcast_to(0.02 ** 2 * np.eye(3), (len(j), 3, 3)).copy()
            elif 'snap_cov' in ex:   # covariance at t_end from the keyframe observations up to t_end
                good = np.isfinite(ex['snap_cov'][j]).all((1, 2))
                j, fr = j[good], fr[good]
                cW = ex['snap_cov'][j]
            else:   # no causal covariance yet: final covariance, so only landmarks of the final map
                j, fr = j[fr >= 0], fr[fr >= 0]
                cW = ex['lm_cov'][fr]
            xW = ex['snap_x'][j]
            ok = (E.largest_sd(cW) <= max_sd if len(j) else np.zeros(0, bool)) if causal_cov != 'none' else \
                np.ones(len(j), bool)
            j, fr, xW, cW = j[ok], fr[ok], xW[ok], cW[ok]
            qual = ex['snap_quality'][j]
            ok = qual >= min_quality
            j, fr, xW, cW, qual = j[ok], fr[ok], xW[ok], cW[ok], qual[ok]
            rows = fr
            c = np.zeros(len(ex['lm_id']) + 1, int)
            c[np.where(fr >= 0, fr, -1)] = (ex['snap_n_frames'][j] if 'snap_n_frames' in ex else 0)
            T_WS = ex['snap_T'][k]
        else:
            rows = rows[(self.sd[rows] <= max_sd) & (self.n_tot[rows] >= min_track)   # min_track: NOT causal
                        & (ex['lm_q'][rows] >= min_quality)]
            xW, cW = ex['lm_x'][rows], ex['lm_cov'][rows]
            qual = ex['lm_q'][rows]
            T_WS = self.est_pose(t_end, 'final')
        if max_range > 0 and len(rows):
            k = np.linalg.norm(xW - T_WS[:3, 3], axis=1) <= max_range
            rows, xW, cW, qual = rows[k], xW[k], cW[k], qual[k]
        if thin_radius > 0 and len(rows):        # minimum spacing, best OKVIS quality kept (same rule as map views)
            k = thin(xW, qual.astype(float), thin_radius)
            rows, xW, cW, qual = rows[k], xW[k], cW[k], qual[k]
        if len(rows) < max(min_landmarks, 1) or not np.isfinite(T_WS).all():
            return None
        T_SW = E.inv(T_WS)
        x = E.apply(T_SW, xW)
        R = T_SW[:3, :3]
        cov = R @ cW @ R.T
        true_T = None
        T_GaGb = room_link(map_seq, self) if map_seq is not None else None
        if T_GaGb is not None:
            T_GS = self.true_pose(t_end)
            if not np.isfinite(T_GS).all():
                return None
            true_T = map_seq.T_WG @ T_GaGb @ T_GS @ self.fit['T_off']
        name = f'{self.seq}@{t_end}'
        s = LandmarkSet(x=x, cov=cov, meta=dict(seq=self.seq, t_end=int(t_end), T=T, min_obs=min_obs,
                                                version=version, source=self.source))
        return Query(name, self.seq, int(t_end), s, rows, c[rows], np.where(rows >= 0, self.n_tot[rows], 0),
                     np.where(rows >= 0, ex['lm_q'][rows], np.nan), T_WS, true_T)


def build_map(seq: Seq, sd: dict) -> LandmarkSet:
    """The map of a sequence from the [sets] table of a config (run_engine, probe, baselines)."""
    if sd.get('frontend', 'okvis') == 'objects':          # SAM + CLIP objects (objects.py, item V7)
        import objects
        return objects.build_map(seq, sd)
    T = float(sd.get('T', 3.0))
    if sd.get('map_mode', 'all') == 'window':
        return seq.window_map(T, int(sd.get('min_obs', 3)), float(sd.get('view_stride', T / 3)),
                              float(sd.get('max_sd', 0.3)), float(sd.get('max_range', 0.0)),
                              float(sd.get('min_quality', 0.0)), float(sd.get('thin', 0.0)))
    return seq.map_set(int(sd.get('map_min_obs', 3)), float(sd.get('map_T', T)), int(sd.get('view_min_obs', 2)),
                       max_sd=float(sd.get('max_sd', 0.3)), thin_radius=float(sd.get('thin', 0.0)),
                       max_range=float(sd.get('max_range', 0.0)))


def query_ends(seq: Seq, sd: dict, version: str | None = None) -> np.ndarray:
    """The query list of a sequence for every method: window ends (keyframes, at least ``stride`` s apart, the
    first after T s) that have ground truth."""
    ends = seq.window_ends(float(sd.get('T', 3.0)), float(sd.get('stride', 3.0)), version or sd.get('version', 'final'))
    return np.array([t for t in ends if seq.has_truth(t)], dtype=np.int64)


def build_query(seq: Seq, t_end: int, sd: dict, map_seq: Seq | None = None, version: str | None = None) -> Query | None:
    """One query window from the [sets] table of a config; ``true_T`` maps the body frame at t_end into the map
    world of ``map_seq`` (None for another place)."""
    if sd.get('frontend', 'okvis') == 'objects':
        import objects
        return objects.build_query(seq, t_end, sd, map_seq)
    return seq.query(int(t_end), float(sd.get('T', 3.0)), int(sd.get('min_obs', 3)),
                     version or sd.get('version', 'final'), map_seq=map_seq, max_sd=float(sd.get('max_sd', 0.3)),
                     thin_radius=float(sd.get('thin', 0.0)), min_track=int(sd.get('min_track', 0)),
                     max_range=float(sd.get('max_range', 0.0)), min_quality=float(sd.get('min_quality', 0.0)),
                     causal_cov=sd.get('causal_cov', 'snapshot'), min_kf=int(sd.get('min_kf', 0)))
