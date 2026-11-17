"""Query submaps and map windows (see the package text for the conventions)."""
from __future__ import annotations

import hashlib
import json
import os
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from ..api import Frame, MapFrame
from ..boreas.sequence import Sequence
from ..landmarks.base import Landmarks
from ..landmarks.map import LandmarkMap, merge
from .motion import rate_transform

FORMS = ('points', 'objects')
BREAK_M = 20.0              # map side: a step between consecutive keyframes above this starts a new segment


@dataclass(frozen=True)
class SubmapSpec:
    """One submap rule. Every value is a length in metres or a count, so it transfers to other speeds."""
    length: float = 20.0          # metres travelled before the query (query) / window length (map)
    spacing: float = 0.0          # least distance between two scans of the submap (0: every scan)
    form: str = 'points'          # 'points' (form i) | 'objects' (form ii)
    merge_radius: float = 0.6     # form objects: merge radius of the scan objects (that of landmarks/map.py)
    min_obs: int = 2              # form objects: scans of the submap that must see an object
    motion: str = 'oracle'        # 'oracle' (pose file) | 'odometry'

    def __post_init__(self):
        if self.form not in FORMS:
            raise ValueError(f'form must be one of {FORMS}')

    def key(self) -> str:
        d = {k: float(v) if k in ('length', 'spacing', 'merge_radius') else v for k, v in asdict(self).items()}
        return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:10]

    def name(self) -> str:
        f = 'pts' if self.form == 'points' else f'obj{self.min_obs}'
        return f'L{self.length:g}-s{self.spacing:g}-{f}-{self.motion}'


def select_scans(travelled: np.ndarray, iq: int, length: float, spacing: float,
                 available: Callable[[int], bool] | None = None) -> np.ndarray:
    """Indices (ascending, the query ``iq`` last) of the scans within ``length`` metres before the query, each
    at least ``spacing`` metres from the next one taken. Scans that are not ``available`` are skipped."""
    out = [iq]
    last = travelled[iq]
    i = iq - 1
    while i >= 0 and travelled[iq] - travelled[i] <= length:
        if np.isfinite(travelled[i]) and last - travelled[i] >= spacing and (available is None or available(i)):
            out.append(i)
            last = travelled[i]
        i -= 1
    return np.asarray(out[::-1], np.int64)


def deskew_torch(xyz, t, rate, dev):
    """``boreas.sequence.deskew`` to the sweep middle (``tref = 0``) on the GPU (float64, same formula)."""
    import torch
    p = torch.as_tensor(np.asarray(xyz), device=dev, dtype=torch.float64)
    dt = torch.as_tensor(np.asarray(t), device=dev, dtype=torch.float64)[:, None]
    v = torch.as_tensor(np.asarray(rate[:3], float), device=dev)
    w = np.asarray(rate[3:], float)
    wn = float(np.linalg.norm(w))
    if wn < 1e-12:
        return p + dt * v
    a = torch.as_tensor(w / wn, device=dev)
    th = dt * wn
    c, s = torch.cos(th), torch.sin(th)
    axp = torch.cross(a.expand_as(p), p, dim=1)
    rot = p * c + axp * s + (p @ a)[:, None] * a[None] * (1 - c)
    small = th.abs() < 1e-6
    one = torch.ones_like(th)
    f1 = torch.where(small, th / 2, (1 - c) / torch.where(small, one, th))
    f2 = torch.where(small, th ** 2 / 6, (th - s) / torch.where(small, one, th))
    axv = torch.cross(a, v, dim=0)
    trans = dt * (v[None] + f1 * axv[None] + f2 * torch.cross(a, axv, dim=0)[None])
    return rot + trans


def frame_of(points: np.ndarray, uid: str = 'submap') -> Frame:
    """A LiDAR-only ``Frame`` for the object extractor (no image, no ring order needed by the extractor)."""
    n = len(points)
    return Frame(uid, np.ascontiguousarray(points, dtype=np.float32), np.zeros(n, np.float32), np.zeros(n, np.uint8),
                 np.zeros((0, 0, 3), np.uint8), np.eye(3), np.eye(4))


def _object_stats(size, saliency) -> dict:
    """Median extent (m) and median voxels per object (saliency = log of the voxel count)."""
    if not len(size):
        return dict(size_med=float('nan'), vox_med=float('nan'))
    return dict(size_med=float(np.median(size)), vox_med=float(np.median(np.exp(saliency))))


class ScanObjectCache:
    """Objects of single scans de-skewed to their sweep middle with a motion source's rate (form ii).
    One ``npz`` per (motion label, sequence, stamp) under ``root``; an in-process dictionary in front."""

    def __init__(self, root: Path, extractor):
        self.dir = Path(root) / extractor.config_hash()
        self.dir.mkdir(parents=True, exist_ok=True)
        cfg = self.dir / 'config.json'
        if not cfg.exists():
            cfg.write_text(json.dumps(extractor.config(), indent=1, default=str))
        self.mem: dict = {}

    def path(self, label: str, seq: str, stamp: int) -> Path:
        return self.dir / label / seq / f'{int(stamp)}.npz'

    def get(self, label, seq, stamp):
        k = (label, seq, int(stamp))
        if k in self.mem:
            return self.mem[k]
        p = self.path(label, seq, stamp)
        if p.exists():
            try:
                lm = Landmarks.load(p)
                self.mem[k] = lm
                return lm
            except (OSError, ValueError, KeyError):
                p.unlink(missing_ok=True)
        return None

    def put(self, label, seq, stamp, lm: Landmarks) -> None:
        self.mem[(label, seq, int(stamp))] = lm
        if len(self.mem) > 20000:
            self.mem.clear()
        lm.save(self.path(label, seq, stamp))


class QuerySubmap:
    """Objects of the query submap of one query scan, in the query frame.

    ``extractor``: an object extractor (``landmarks.objects_gpu.ObjectsGPU`` with the frozen values; the
    same objects as the processor version). ``motion_of(seq)`` returns the motion source of a sequence.
    """

    def __init__(self, spec: SubmapSpec, extractor, motion_of: Callable[[Sequence], object],
                 scan_cache: ScanObjectCache | None = None, available: Callable | None = None):
        self.spec, self.extractor, self.motion_of = spec, extractor, motion_of
        self.scan_cache = scan_cache
        self.available = available            # (seq, index) -> scan on disk; None: every scan
        import torch
        self.dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def scans(self, seq: Sequence, lidar_stamp: int):
        """Motion source, scan indices and the transform of every scan (sweep middle) into the query frame."""
        iq = seq.lidar_index(int(lidar_stamp))
        motion = self.motion_of(seq).window(iq, self.spec.length)
        avail = None if self.available is None else (lambda i: self.available(seq, i))
        idx = select_scans(motion.travelled, iq, self.spec.length, self.spec.spacing, avail)
        j = seq.pairing[iq]
        if j < 0:
            raise KeyError(f'{seq.name}: query scan {lidar_stamp} has no paired image')
        tref = (int(seq.camera.stamps[j]) - int(lidar_stamp)) * 1e-6
        E = rate_transform(motion.rate(iq), -tref)            # query scan: sweep middle -> reference time
        Tq_inv = np.linalg.inv(motion.pose(iq))
        M = np.stack([E @ Tq_inv @ motion.pose(int(i)) for i in idx])
        return motion, idx, M

    def scan_points(self, seq: Sequence, motion, i: int):
        """Points of scan ``i`` de-skewed to its sweep middle with the motion source's rate (torch, GPU)."""
        raw = seq.load_scan_raw(int(seq.lidar.stamps[i]))
        return deskew_torch(raw[:, :3], raw[:, 5], motion.rate(int(i)), self.dev)

    def build(self, seq: Sequence, lidar_stamp: int) -> tuple[np.ndarray, dict]:
        """Query objects (N, 3) in the query frame and a few numbers about the submap."""
        import torch
        sp = self.spec
        motion, idx, M = self.scans(seq, lidar_stamp)
        info = dict(scans=len(idx), span_m=float(motion.travelled[idx[-1]] - motion.travelled[idx[0]]))
        Mt = torch.as_tensor(M, device=self.dev)
        if sp.form == 'points':
            parts = []
            for k, i in enumerate(idx):
                p = self.scan_points(seq, motion, i)
                parts.append(p @ Mt[k, :3, :3].T + Mt[k, :3, 3])
            P = torch.cat(parts).float().cpu().numpy()
            info['points'] = len(P)
            lm = self.extractor.extract(frame_of(P))
            info['raw_objects'] = len(lm)
            info.update(_object_stats(lm.size, lm.saliency))
            return lm.xyz.astype(np.float64), info
        xs, sal, size, kf = [], [], [], []
        for k, i in enumerate(idx):
            stamp = int(seq.lidar.stamps[i])
            lm = self.scan_cache.get(motion.label, seq.name, stamp) if self.scan_cache else None
            if lm is None:
                p = self.scan_points(seq, motion, i).float().cpu().numpy()
                lm = self.extractor.extract(frame_of(p))
                if self.scan_cache:
                    self.scan_cache.put(motion.label, seq.name, stamp, lm)
            if not len(lm):
                continue
            xs.append(lm.xyz.astype(np.float64) @ M[k, :3, :3].T + M[k, :3, 3])
            sal.append(lm.saliency)
            size.append(lm.size)
            kf.append(np.full(len(lm), k))
        info['raw_objects'] = int(sum(map(len, xs)))
        if not xs:
            return np.zeros((0, 3)), info
        x, sal_m, size_m, nkf, _, _ = merge(np.concatenate(xs), np.concatenate(sal), np.concatenate(size), {},
                                            np.concatenate(kf), sp.merge_radius, min(sp.min_obs, len(idx)))
        info.update(_object_stats(size_m, sal_m))
        info['scans_per_object_med'] = float(np.median(nkf)) if len(nkf) else 0.0
        return x, info


class MapWindows:
    """Map of submap windows (form ``points``): keyframes over ``length`` metres, one window every
    ``length / 2`` metres, points accumulated in the frame of the keyframe nearest the window centre, objects
    extracted once per window, then merged over windows (``merge_radius``, seen in ``min_obs`` windows).
    Views of the engine: one per window. Ground-truth map poses (map builder)."""

    def __init__(self, spec: SubmapSpec, extractor, merge_radius: float = 0.6, min_obs: int = 2):
        if spec.form != 'points':
            raise ValueError('MapWindows builds form points; form objects is window_views() on the scan map')
        self.spec, self.extractor = spec, extractor
        self.merge_radius, self.min_obs = merge_radius, min_obs
        import torch
        self.dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def build(self, frames: Iterable[MapFrame], log=print) -> tuple[LandmarkMap, dict]:
        import torch
        L, half = self.spec.length, self.spec.length / 2
        buf: deque = deque()                  # (s, T, points float32) of the current segment
        obs = dict(x=[], sal=[], size=[], geom=[], win=[])
        refs = []
        stats = dict(windows=0, keyframes=0, used=0, objects_per_window=[], points_per_window=[],
                     keyframes_per_window=[])
        s_prev, p_prev, w0, last_used = None, None, 0.0, -np.inf

        def window(members):
            c = w0 + half
            ref = min(members, key=lambda b: abs(b[0] - c))
            Tinv = np.linalg.inv(ref[1])
            parts = []
            for _, T_k, pts in members:
                M = torch.as_tensor(Tinv @ T_k, device=self.dev, dtype=torch.float32)
                parts.append(torch.as_tensor(pts, device=self.dev) @ M[:3, :3].T + M[:3, 3])
            P = torch.cat(parts).cpu().numpy()
            lm = self.extractor.extract(frame_of(P))
            k = len(refs)
            refs.append(ref[1])
            stats['objects_per_window'].append(len(lm))
            stats['points_per_window'].append(len(P))
            stats['keyframes_per_window'].append(len(members))
            if len(lm):
                obs['x'].append(lm.xyz.astype(np.float64) @ ref[1][:3, :3].T + ref[1][:3, 3])
                obs['sal'].append(lm.saliency)
                obs['size'].append(lm.size)
                obs['geom'].append(lm.features['geom'])
                obs['win'].append(np.full(len(lm), k))

        def flush(final: bool) -> None:
            """Process every window [w0, w0 + L] whose keyframes are all in the buffer (at the end of a
            segment: also the last, shorter one)."""
            nonlocal w0
            while buf:
                complete = buf[-1][0] > w0 + L
                if not complete and not final:
                    return
                members = [b for b in buf if w0 <= b[0] <= w0 + L]
                if members:
                    window(members)
                if not complete:              # final: this window reached the end of the segment
                    buf.clear()
                    return
                w0 += half
                while buf and buf[0][0] < w0:
                    buf.popleft()

        for mf in frames:
            T = mf.T_map_lidar
            p = T[:2, 3]
            stats['keyframes'] += 1
            if s_prev is None:
                s = 0.0
            else:
                step = float(np.linalg.norm(p - p_prev))
                if step > BREAK_M:            # a new segment: finish the windows of the old one
                    flush(True)
                    s, w0, last_used = 0.0, 0.0, -np.inf
                else:
                    s = s_prev + step
            s_prev, p_prev = s, p
            if s - last_used < self.spec.spacing:
                continue
            last_used = s
            stats['used'] += 1
            buf.append((s, T, np.ascontiguousarray(mf.frame.points, np.float32)))
            flush(False)
            if stats['keyframes'] % 500 == 0:
                log(f'  map windows: {stats["keyframes"]} keyframes, {len(refs)} windows')
        flush(True)
        stats['windows'] = len(refs)
        if not obs['x']:
            raise RuntimeError('no objects in any map window')
        win = np.concatenate(obs['win'])
        xyz, sal, size, nkf, feats, owner = merge(np.concatenate(obs['x']), np.concatenate(obs['sal']),
                                                  np.concatenate(obs['size']),
                                                  {'geom': np.concatenate(obs['geom'])}, win,
                                                  self.merge_radius, self.min_obs)
        lm = LandmarkMap(xyz, sal, size, nkf, feats, np.stack(refs), 'objects', win.astype(np.int32),
                         owner.astype(np.int32))
        ow = np.asarray(stats.pop('objects_per_window'))
        pw = np.asarray(stats.pop('points_per_window'))
        kw = np.asarray(stats.pop('keyframes_per_window'))
        stats.update(observations=int(len(win)), map_objects=int(len(xyz)),
                     objects_per_window_median=float(np.median(ow)), points_per_window_median=float(np.median(pw)),
                     keyframes_per_window_median=float(np.median(kw)))
        return lm, stats


def window_views(lm: LandmarkMap, length: float, min_obs: int = 1) -> tuple[list[np.ndarray], np.ndarray]:
    """Form ``objects`` on the map side: the merged objects of the scan map, one view per window of
    ``length`` metres of keyframes (half overlap): the objects seen by at least ``min_obs`` keyframes of the
    window. Returns the views and the reference pose of every window (keyframe nearest the centre)."""
    T = lm.keyframes
    p = T[:, :2, 3]
    step = np.r_[0.0, np.linalg.norm(np.diff(p, axis=0), axis=1)]
    seg = np.cumsum(step > BREAK_M)
    s = np.cumsum(np.where(step > BREAK_M, 0.0, step))
    ok = lm.obs_owner >= 0
    kf, owner = lm.obs_kf[ok], lm.obs_owner[ok]
    views, refs = [], []
    half = length / 2
    for g in np.unique(seg):
        ids = np.flatnonzero(seg == g)
        ss = s[ids] - s[ids[0]]
        w = 0.0
        while True:
            m = ids[(ss >= w) & (ss <= w + length)]
            if len(m):
                sel = np.isin(kf, m)
                o, c = np.unique(owner[sel], return_counts=True)
                # count keyframes, not observations: an object is seen once per keyframe at most
                if min_obs > 1:
                    pairs = np.unique(np.c_[owner[sel], kf[sel]], axis=0)
                    o, c = np.unique(pairs[:, 0], return_counts=True)
                views.append(o[c >= min_obs])
                refs.append(T[m[np.argmin(np.abs(ss[np.isin(ids, m)] - (w + half)))]])
            if w + length >= ss[-1]:
                break
            w += half
    return views, np.stack(refs)
