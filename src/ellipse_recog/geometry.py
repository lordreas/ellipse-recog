"""SE(3) helpers shared by the data layer, methods and evaluator."""
from __future__ import annotations

import numpy as np


def inv(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    out = np.zeros_like(T)
    R = np.swapaxes(T[..., :3, :3], -1, -2)
    out[..., :3, :3] = R
    out[..., :3, 3] = -(R @ T[..., :3, 3, None])[..., 0]
    out[..., 3, 3] = 1
    return out


def transform(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.asarray(p)
    return p @ T[:3, :3].T.astype(p.dtype if p.dtype.kind == 'f' else np.float64) + T[:3, 3].astype(
        p.dtype if p.dtype.kind == 'f' else np.float64)


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def rotation_angle_deg(R: np.ndarray) -> np.ndarray:
    c = (np.trace(R, axis1=-2, axis2=-1) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def pose_errors(T_est: np.ndarray | None, T_gt: np.ndarray) -> tuple[float, float]:
    """Translation error (m) = position difference; rotation error (deg) = angle of R_est^T R_gt."""
    if T_est is None:
        return float('inf'), float('inf')
    te = float(np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3]))
    re = float(rotation_angle_deg(T_est[:3, :3].T @ T_gt[:3, :3]))
    return te, re


def yaw_of(T: np.ndarray) -> np.ndarray:
    """Heading of the sensor x axis in the map's xy plane (radians)."""
    return np.arctan2(T[..., 1, 0], T[..., 0, 0])


def angle_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs((np.asarray(a) - np.asarray(b) + np.pi) % (2 * np.pi) - np.pi)


def rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def kabsch(src: np.ndarray, dst: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Rigid T (4x4) minimising sum w |T src - dst|^2; reflection-safe."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    w = np.ones(len(src)) if w is None else np.asarray(w, float)
    ws = w.sum()
    cs, cd = (w[:, None] * src).sum(0) / ws, (w[:, None] * dst).sum(0) / ws
    H = ((src - cs) * w[:, None]).T @ (dst - cd)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return make_T(R, cd - R @ cs)
