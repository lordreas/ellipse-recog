"""The front part of Commerge (Kim et al., arXiv 2606.25386) as a single-scan place recogniser, and its helpers.

Pipeline per query scan (docs/lidar_commerge.md, task C2):
1. SOLiD descriptor of the scan (the released C++ core, `solid-descriptor` 2.1.0; R-SOLiD 40 + A-SOLiD 60 values).
2. Retrieval: cosine similarity of the R-SOLiD against every map keyframe (brute force, as Commerge's server does
   for its affinity matrix); best map keyframe = top 1.
3. Registration of the query scan against that map keyframe scan: KISS-Matcher (coarse, global, no initial guess),
   then small_gicp GICP (fine), with the calls and values of Commerge's `merge.register` (voxel 0.5 m, GICP
   correspondence distance 2 m; points closer than 3 m dropped, as Commerge's submaps).
4. Pose = T_map_keyframe @ T_keyframe_query. Answer accepted if the SOLiD similarity and the KISS-Matcher inlier
   count pass their thresholds (chosen on Glen Shields validation, `cm_thresholds.py`).

The method functions here see scan points and map data only. Ground truth is read by the map builder
(`cm_map.py`, keyframe poses) and the evaluator (`cm_eval.py`), never by `localize`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DATA = Path('/home/leonard/git/ellipse-recog/data')
WORK = DATA / 'work' / 'demos' / 'commerge'
BOREAS = DATA / 'boreas'

# SOLiD values per sensor: the field of view from the data sheet (measured on one scan for Boreas: elevation
# -25..+15 deg), num_height = about the number of rings (SOLiD's configuration guide); everything else is the
# released default (KITTI / Ouster profiles: 60 angle bins, 40 range bins, 3-80 m, voxel 0.4 m).
SOLID_PROFILES = {
    'boreas': dict(fov_up=15.0, fov_down=-25.0, num_angle=60, num_range=40, num_height=128,
                   min_range=3.0, max_range=80.0, voxel_size=0.4),
    # Livox Mid-70: circular field of view of 70.4 deg (+-35.2 deg), one non-repetitive line; num_height as the
    # released Livox profile (livox_mid360.yaml: 32).
    'mid70': dict(fov_up=35.2, fov_down=-35.2, num_angle=60, num_range=40, num_height=32,
                  min_range=1.0, max_range=80.0, voxel_size=0.4),
    # Wild-Places Venman clouds (levelled submaps of a spinning VLP-16): elevation 1st-99th percentile of one cloud
    # -25..+46 deg, horizontal range 99th percentile 32 m; max_range 40 m so the range bins cover the cloud.
    'venman': dict(fov_up=46.0, fov_down=-26.0, num_angle=60, num_range=40, num_height=32,
                   min_range=1.0, max_range=40.0, voxel_size=0.4),
}
# Commerge `merge.register` values (voxel 0.5 m for KISS-Matcher and GICP, GICP correspondence distance 2 m) and
# the submap's minimum range (3 m).
REG = dict(voxel=0.5, max_corr=2.0, min_range=3.0, threads=4)
# SOLiD's own size statement: 448 bytes per descriptor (Commerge paper, Table 6 / 10).
SOLID_BYTES = 448


def solid_extractor(profile: str):
    import solid
    cfg = solid.Config()
    for k, v in SOLID_PROFILES[profile].items():
        setattr(cfg, k, v)
    return solid.Extractor(cfg)


def describe(ext, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """R-SOLiD (40), A-SOLiD (60) and the time in s."""
    t = time.perf_counter()
    d = ext.extract(np.ascontiguousarray(xyz[:, :3], dtype=np.float32))
    return np.asarray(d.rsolid, np.float32), np.asarray(d.asolid, np.float32), time.perf_counter() - t


def normalise_rows(a: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(a, axis=1, keepdims=True)
    return np.divide(a, n, out=np.zeros_like(a), where=n > 0)


def voxel_count(xyz: np.ndarray, leaf: float) -> int:
    keys = np.floor(xyz[:, :3] / leaf).astype(np.int64)
    return int(len(np.unique(keys, axis=0)))


def drop_near(xyz: np.ndarray, r: float) -> np.ndarray:
    return xyz[np.linalg.norm(xyz[:, :3], axis=1) > r]


@dataclass
class RegResult:
    ok: bool
    inliers: int
    T_kiss: np.ndarray            # T_keyframe_query from KISS-Matcher (identity if failed)
    T_gicp: np.ndarray            # after GICP (= T_kiss if GICP did not converge)
    gicp_ok: bool
    gicp_err: float               # GICP error / inliers (Commerge's "fitness")
    t_kiss: float
    t_gicp: float
    extra: dict = field(default_factory=dict)


def register(query_xyz: np.ndarray, map_xyz: np.ndarray, voxel: float = REG['voxel'],
             max_corr: float = REG['max_corr'], threads: int = REG['threads']) -> RegResult:
    """T_map_keyframe <- query: KISS-Matcher then GICP, as Commerge's `merge.register` (source = query, target = the
    map keyframe). Returns both transforms and the times."""
    import kiss_matcher as km
    import small_gicp
    src = np.ascontiguousarray(query_xyz[:, :3], dtype=np.float32)
    tgt = np.ascontiguousarray(map_xyz[:, :3], dtype=np.float32)
    t = time.perf_counter()
    matcher = km.KISSMatcher(km.KISSMatcherConfig(voxel))
    sol = matcher.estimate(src, tgt)
    inliers = int(matcher.get_num_final_inliers())
    t_kiss = time.perf_counter() - t
    T0 = np.eye(4)
    if not sol.valid:
        return RegResult(False, inliers, T0, T0, False, float('nan'), t_kiss, 0.0)
    T0[:3, :3] = np.asarray(sol.rotation)
    T0[:3, 3] = np.asarray(sol.translation).ravel()
    t = time.perf_counter()
    res = small_gicp.align(tgt.astype(np.float64), src.astype(np.float64), T0, registration_type='GICP',
                           downsampling_resolution=voxel, max_correspondence_distance=max_corr,
                           num_threads=threads)
    t_gicp = time.perf_counter() - t
    T = np.asarray(res.T_target_source) if res.converged else T0
    err = float(res.error / max(res.num_inliers, 1)) if res.converged else float('nan')
    return RegResult(True, inliers, T0, T, bool(res.converged), err, t_kiss, t_gicp,
                     {'gicp_inliers': int(res.num_inliers)})


def pose_error(T_est: np.ndarray, T_gt: np.ndarray) -> tuple[float, float]:
    te = float(np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3]))
    R = T_est[:3, :3].T @ T_gt[:3, :3]
    re = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    return te, re


def classify(answered: bool, te: float, re: float) -> str:
    """Our labels: found (2 m, 5 deg), near (other answers within 15 m), wrong (beyond 15 m), none."""
    if not answered:
        return 'none'
    if te <= 2.0 and re <= 5.0:
        return 'found'
    return 'near' if te <= 15.0 else 'wrong'
