"""DigiForests ground scans: reading, levelling from the scan's own ground, generic objects (Boreas extractor).

A scan is a PCD in the LiDAR frame; ``poses.txt`` gives the SLAM pose per scan (map building, evaluation and
diagnosis only). The front-end sees one scan: it levels the scan from its own ground points (no pose, no
labels) and runs the generic object extractor of the Boreas pipeline (``landmarks/objects.py``) on it.

Levelling: lowest point per 1 m cell within 20 m, a plane fit by RANSAC (0.15 m), then the rotation that turns
the plane normal onto +z (yaw unchanged). ``p_lev = L @ p_lidar``.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pcd import read_pcd  # noqa: E402

DATA = REPO / 'data' / 'datasets' / 'digiforests'


def level_transform(p: np.ndarray, cell: float = 1.0, max_range: float = 20.0, tol: float = 0.15,
                    iters: int = 200, seed: int = 0) -> tuple[np.ndarray, dict]:
    """Rotation (4x4) that makes the scan's ground plane horizontal; from the scan only."""
    r = np.linalg.norm(p[:, :2], axis=1)
    q = p[(r > 1.0) & (r < max_range)]
    if len(q) < 100:
        return np.eye(4), dict(ok=False)
    key = np.floor(q[:, :2] / cell).astype(np.int64)
    key -= key.min(0)
    lin = key[:, 0] * (key[:, 1].max() + 1) + key[:, 1]
    order = np.lexsort((q[:, 2], lin))
    first = order[np.r_[True, lin[order][1:] != lin[order][:-1]]]
    g = q[first]                                       # lowest point per cell
    rng = np.random.default_rng(seed)
    best, best_in = None, 0
    for _ in range(iters):
        s = g[rng.choice(len(g), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if abs(n[2]) < 0.7:                            # the ground is within ~45 deg of the sensor's xy plane
            continue
        inl = np.abs((g - s[0]) @ n) < tol
        if inl.sum() > best_in:
            best, best_in = inl, int(inl.sum())
    if best is None:
        return np.eye(4), dict(ok=False)
    c = g[best].mean(0)
    _, _, vt = np.linalg.svd(g[best] - c)
    n = vt[2] if vt[2, 2] > 0 else -vt[2]
    R = Rotation.align_vectors([[0, 0, 1]], [n])[0].as_matrix()
    L = np.eye(4)
    L[:3, :3] = R
    tilt = float(np.degrees(np.arccos(np.clip(n[2], -1, 1))))
    return L, dict(ok=True, tilt_deg=tilt, inliers=best_in, cells=len(g), height=float(-(c @ n)))


@dataclass
class Scan:
    path: Path
    stamp: float


def read_poses(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """poses.txt: counter, sec, nsec, x, y, z, qx, qy, qz, qw (CSV, header optional). Returns stamps, T (K,4,4)."""
    rows = []
    for line in path.read_text().splitlines():
        v = line.replace(',', ' ').split()
        if not v:
            continue
        try:
            rows.append([float(a) for a in v])
        except ValueError:
            continue
    a = np.asarray(rows)
    stamps = a[:, 1] + a[:, 2] * 1e-9
    T = np.tile(np.eye(4), (len(a), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(a[:, 6:10]).as_matrix()
    T[:, :3, 3] = a[:, 3:6]
    return stamps, T


def load_xyz(path: Path) -> np.ndarray:
    d = read_pcd(path)
    p = np.c_[d['x'], d['y'], d['z']].astype(np.float64)
    return p[np.isfinite(p).all(1)]


def read_labels(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """SemanticKITTI-style uint32: semantic label (bits 0-7), fine semantics (8-15), instance (16-31)."""
    w = np.fromfile(path, np.uint32)
    return (w & 0xFF).astype(np.int32), (w >> 16).astype(np.int32)


def extract_objects(p_lev: np.ndarray, params: dict | None = None):
    """Generic objects of the Boreas pipeline on a levelled scan; returns positions (N, 3) and the extractor."""
    from ellipse_recog.api import Frame
    from ellipse_recog.landmarks.objects import Objects
    ex = Objects(**(params or {}))
    f = Frame(uid='', points=p_lev.astype(np.float32), intensity=np.zeros(len(p_lev), np.float32),
              ring=np.zeros(len(p_lev), np.uint8), image=np.zeros((1, 1, 3), np.uint8), K=np.eye(3),
              T_cam_lidar=np.eye(4))
    lm = ex.extract(f)
    return np.asarray(lm.xyz, np.float64), lm


def axis_level(p_lev: np.ndarray, min_height: float = 0.5, max_height: float = 3.0, max_footprint: float = 1.2,
               min_extent_z: float = 1.5, max_range: float = 30.0, voxel: float = 0.1, min_ratio: float = 10.0):
    """Second levelling from the scan only: the mean axis of thin, elongated, nearly vertical clusters (poles,
    trunks; clusters of the generic extractor with the "trunks" parameter values), in the ground-levelled frame.
    Each cluster's axis = major eigenvector of its points (largest / second eigenvalue >= ``min_ratio``); the
    mean direction is found as in TreeLoc++ (principal eigenvector of the scatter of the unit axes). Returns the
    small rotation (4x4) that turns this direction onto +z, and the number of axes used."""
    from ellipse_recog.landmarks.lidar_corners import voxel_downsample
    from ellipse_recog.landmarks.objects import cluster, height_above_ground
    r = np.linalg.norm(p_lev[:, :2], axis=1)
    p = p_lev[(r > 2.5) & (r < max_range)]
    h = height_above_ground(p)
    p = p[(h > min_height) & (h < max_height)]
    if len(p) < 50:
        return np.eye(4), 0
    v = voxel_downsample(p, voxel)
    lab = cluster(v)
    order = np.argsort(lab, kind='stable')
    ls = lab[order]
    starts = np.flatnonzero(np.r_[True, ls[1:] != ls[:-1]])
    ends = np.r_[starts[1:], len(ls)]
    axes = []
    for s, e in zip(starts, ends):
        if e - s < 15:
            continue
        c = v[order[s:e]]
        if np.ptp(c[:, 2]) < min_extent_z or np.ptp(c[:, 0]) > max_footprint or np.ptp(c[:, 1]) > max_footprint:
            continue
        w, U = np.linalg.eigh(np.cov(c.T))
        if w[2] < min_ratio * max(w[1], 1e-9):
            continue
        a = U[:, 2] * np.sign(U[2, 2])
        if a[2] < np.cos(np.radians(20)):           # only nearly vertical axes
            continue
        axes.append(a)
    if len(axes) < 5:
        return np.eye(4), len(axes)
    A = np.asarray(axes)
    w, U = np.linalg.eigh(A.T @ A)
    n = U[:, 2] * np.sign(U[2, 2])
    L2 = np.eye(4)
    L2[:3, :3] = Rotation.align_vectors([[0, 0, 1]], [n])[0].as_matrix()
    return L2, len(axes)
