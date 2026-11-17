"""LiDAR odometry for query submaps without ground truth (scan to local map, ``small_gicp`` VGICP).

KISS-ICP was not added as a dependency: four agents share one environment tonight and a change of
``pyproject.toml`` / ``uv.lock`` would re-sync it under them. This is the same recipe with the libraries that are
installed (the odometry example of ``small_gicp``, plus the de-skew of KISS-ICP):

- the odometry runs **backwards in time from the query scan** (pose of the query scan = identity), so it needs
  no start position and stops by its own travelled distance; it never reads the pose file;
- every scan is de-skewed to its sweep middle with the odometry's own constant-velocity estimate (the relative
  pose to the neighbouring scan towards the query divided by the stamp difference); the query scan takes the
  velocity of its first registration and the first pair is registered twice;
- registration: every ``stride``-th point (3) of the scan, downsampled to ``voxel`` (0.5 m), VGICP against a
  Gaussian voxel map (``map_voxel`` 1 m) of the scans already registered, initial guess from constant velocity.

The window is the query's submap length plus a margin (``margin`` m), at least ``span`` (50 m); a scan that is not
on disk (freeway: only the downloaded scans) ends the window. The result is cached per query scan under
``cache_root``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..boreas.sequence import Sequence, deskew
from .motion import rate_transform


def log_se3(T: np.ndarray) -> np.ndarray:
    """[rho, phi] with exp([rho, phi]) = T (the twist of ``boreas.sequence.deskew`` for unit time)."""
    from scipy.spatial.transform import Rotation
    R, t = T[:3, :3], T[:3, 3]
    phi = Rotation.from_matrix(R).as_rotvec()
    th = float(np.linalg.norm(phi))
    if th < 1e-9:
        return np.r_[t, phi]
    a = phi / th
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    V = np.eye(3) + (1 - np.cos(th)) / th * K + (th - np.sin(th)) / th * K @ K
    return np.r_[np.linalg.solve(V, t), phi]


class WindowOdometry:
    """Poses (sweep middle, in the frame of the query scan's sweep middle) and body rates of the scans of one
    query window, from the ICP odometry alone."""

    label = 'odometry'

    def __init__(self, stamps: np.ndarray, poses: dict, rates: dict):
        self.stamps = stamps
        self._T, self._r = poses, rates
        n = len(stamps)
        self.travelled = np.full(n, np.nan)
        idx = sorted(poses)
        if idx:
            P = np.stack([poses[i][:2, 3] for i in idx])
            s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            self.travelled[idx] = s

    def window(self, iq: int, length: float):
        return self

    def pose(self, i: int) -> np.ndarray:
        return self._T[int(i)]

    def rate(self, i: int) -> np.ndarray:
        return self._r[int(i)]


class OdometryMotion:
    """Motion source of one sequence: :meth:`window` runs the backward odometry for one query scan."""

    label = 'odometry'

    def __init__(self, seq: Sequence, cache_root: Path | None = None, margin: float = 10.0, voxel: float = 0.5,
                 map_voxel: float = 1.0, max_corr: float = 2.0, threads: int = 4, max_scans: int = 400,
                 stride: int = 3, span: float = 50.0):
        self.seq = seq
        self.span = span                              # least window length (m), so that one cached run serves
                                                      # every submap length up to span - margin
        self.stamps = seq.lidar.stamps
        self.margin, self.voxel, self.map_voxel, self.max_corr = margin, voxel, map_voxel, max_corr
        self.threads, self.max_scans, self.stride = threads, max_scans, stride
        self.cache = None if cache_root is None else Path(cache_root) / seq.name
        self.stats: dict = {}

    def _raw(self, i: int) -> np.ndarray:
        raw = self.seq.load_scan_raw(int(self.stamps[i]))
        raw = raw[::self.stride]                      # registration only; the submap uses every point
        r = np.linalg.norm(raw[:, :2], axis=1)
        return raw[(r > 2.5) & (r < 100.0)]

    def _points(self, i: int, rate: np.ndarray) -> np.ndarray:
        raw = self._raw(i)
        return deskew(raw[:, :3], raw[:, 5], rate, 0.0)

    def _first_pair(self, sg, iq: int) -> np.ndarray:
        """Pose of the scan before the query scan without any prediction. Hypotheses of the motion between the
        two scans: none, and 1.5, 3 and 4.5 m in 8 horizontal directions (a car moves up to 3.5 m between two
        scans; the mounting of the sensor about the vertical is not assumed). For each, both scans are de-skewed
        with the velocity of the hypothesis (at 30 m/s a sweep spans 3 m, and scans de-skewed with zero velocity
        align best at the wrong shift on a freeway) and registered coarsely from it; the result with the most
        inliers among those that agree with their hypothesis within 1 m (else among all) is refined."""
        dt = (int(self.stamps[iq]) - int(self.stamps[iq - 1])) * 1e-6
        raw_q = self._raw(iq)
        raw_s = self._raw(iq - 1)
        vox = 2 * self.voxel
        starts = [np.zeros(2)] + [r * np.array([np.cos(a), np.sin(a)]) for r in (1.5, 3.0, 4.5)
                                  for a in np.arange(8) * np.pi / 4]
        found = []
        for d in starts:
            rate = np.r_[-d / dt, 0.0, 0.0, 0.0, 0.0]      # the previous scan lies at d: the car moves by -d
            tg = sg.GaussianVoxelMap(2 * vox)
            tg.insert(sg.preprocess_points(deskew(raw_q[:, :3], raw_q[:, 5], rate, 0.0), vox,
                                           num_threads=self.threads)[0])
            src = sg.preprocess_points(deskew(raw_s[:, :3], raw_s[:, 5], rate, 0.0), vox, num_threads=self.threads)[0]
            T0 = np.eye(4)
            T0[:2, 3] = d
            r = sg.align(tg, src, T0, max_correspondence_distance=3.0 * self.max_corr, num_threads=self.threads,
                         max_iterations=50)
            T = np.asarray(r.T_target_source)
            found.append((float(np.linalg.norm(T[:2, 3] - d)) <= 1.0, r.num_inliers, T, rate))
        agree = [f for f in found if f[0]] or found
        _, _, T1, rate = max(agree, key=lambda f: f[1])
        tg = sg.GaussianVoxelMap(2 * self.voxel)
        tg.insert(sg.preprocess_points(deskew(raw_q[:, :3], raw_q[:, 5], rate, 0.0), self.voxel,
                                       num_threads=self.threads)[0])
        src = sg.preprocess_points(deskew(raw_s[:, :3], raw_s[:, 5], rate, 0.0), self.voxel, num_threads=self.threads)[0]
        r = sg.align(tg, src, T1, max_correspondence_distance=1.5 * self.max_corr, num_threads=self.threads,
                     max_iterations=50)
        return np.asarray(r.T_target_source)

    def window(self, iq: int, length: float) -> WindowOdometry:
        path = None
        need = max(length + self.margin, self.span)
        if self.cache is not None:
            path = self.cache / f'{int(self.stamps[iq])}-{need:g}.npz'
            if path.exists():
                z = np.load(path)
                idx = z['idx']
                return WindowOdometry(self.stamps, {int(i): T for i, T in zip(idx, z['T'])},
                                      {int(i): r for i, r in zip(idx, z['rate'])})
        poses, rates = self.run(iq, need)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            idx = np.array(sorted(poses))
            tmp = path.with_name(path.stem + '.tmp.npz')
            np.savez(tmp, idx=idx, T=np.stack([poses[i] for i in idx]), rate=np.stack([rates[i] for i in idx]))
            tmp.replace(path)
        return WindowOdometry(self.stamps, poses, rates)

    def run(self, iq: int, length: float) -> tuple[dict, dict]:
        import small_gicp as sg
        stamps = self.stamps
        seq = self.seq

        def on_disk(i):
            return 0 <= i < len(stamps) and seq.scan_path(int(stamps[i])).exists()

        def prep(p):
            return sg.preprocess_points(p, self.voxel, num_threads=self.threads)[0]

        zero = np.zeros(6)
        poses, rates = {iq: np.eye(4)}, {iq: zero}
        if not on_disk(iq - 1):
            return poses, rates

        def register(target, src, T0):
            r = sg.align(target, src, T0, max_correspondence_distance=self.max_corr, num_threads=self.threads,
                         max_iterations=30)
            return np.asarray(r.T_target_source)

        def step_rate(i_from, i_to, T_from, T_to):
            """Body rate of scan ``i_from`` from its relative pose to scan ``i_to`` (forward in time)."""
            D = np.linalg.inv(T_from) @ T_to
            dt = (int(stamps[i_to]) - int(stamps[i_from])) * 1e-6
            return log_se3(D) / dt

        # bootstrap: the query scan needs a velocity for its own de-skew; the first pair is registered three
        # times, each time with the de-skew of the previous velocity estimate
        # times, each time with the de-skew of the previous velocity estimate. The first registration has no
        # prediction (a fast car moves 2-3 m between scans): :meth:`_first_pair`.
        rq, T1 = zero, np.eye(4)
        for it in range(3):
            if it == 0:
                T1 = self._first_pair(sg, iq)
            target = sg.GaussianVoxelMap(self.map_voxel)
            target.insert(prep(self._points(iq, rq)))
            src = prep(self._points(iq - 1, rq))
            T1 = register(target, src, T1)
            rq = step_rate(iq - 1, iq, T1, np.eye(4))
        rates[iq] = rq
        poses[iq - 1], rates[iq - 1] = T1, rq
        target.insert(src, T1)
        s, last = float(np.linalg.norm(T1[:2, 3])), T1
        i = iq - 2
        while on_disk(i) and len(poses) < self.max_scans:
            rate = rates[i + 1]                       # constant velocity
            dt = (int(stamps[i + 1]) - int(stamps[i])) * 1e-6
            T0 = poses[i + 1] @ np.linalg.inv(rate_transform(rate, dt))
            src = prep(self._points(i, rate))
            T = register(target, src, T0)
            poses[i], rates[i] = T, step_rate(i, i + 1, T, poses[i + 1])
            target.insert(src, T)
            s += float(np.linalg.norm(T[:2, 3] - last[:2, 3]))
            last = T
            if s > length:
                break
            i -= 1
        return poses, rates
