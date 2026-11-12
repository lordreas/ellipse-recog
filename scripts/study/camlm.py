"""Shared helpers of the camera landmark study (step C1): frame list, paths, geometry, mask storage.

Everything is cached under ``WORK_ROOT/camlm``. The study uses ground truth (validation split only):
it is a diagnosis, not a method. Image work resolution = the resolution of the cached monocular
depth (Depth Anything 3 metric, 1008 x 840); full-resolution pixels are 2448 x 2048.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from ellipse_recog.boreas import paths as bp
from ellipse_recog.boreas import splits as splits_mod
from ellipse_recog.boreas.sequence import Sequence, frame_uid

ROOT = bp.work_root() / 'camlm'
DEPTH_TAG = 'da3metric-1008'
WORK_HW = (840, 1008)                  # depth-map resolution = mask resolution
FULL_HW = (2048, 2448)
QUERY_SETS = ('A', 'B', 'B2', 'C', 'D')
OPPOSITE = ('B', 'B2', 'D')
CONDITION = {bp.SNOW: 'snow', bp.RAIN: 'rain', bp.SUMMER: 'summer', bp.NIGHT: 'night',
             bp.MAP_SEQUENCE: 'map', bp.SAME_SEASON: 'same-season'}
MAP_MARGIN_M = 100.0                   # map frames within this distance of a validation query


def cache(stage: str, uid: str, ext: str = 'npz') -> Path:
    return ROOT / stage / uid[:2] / f'{uid}.{ext}'


def save_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp.npz')
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


# ---- frames ---------------------------------------------------------------------------------
def build_frames() -> pd.DataFrame:
    """Validation queries of A, B, B2, C, D and the map frames near them, with ground-truth poses."""
    q = splits_mod.load_queries('outbound')
    q = q[(q['split'] == 'validation') & q['set'].isin(QUERY_SETS)].copy()
    q['role'] = 'query'
    m = splits_mod.load_map('outbound')
    from scipy.spatial import cKDTree
    d, _ = cKDTree(q[['x', 'y']].values).query(m[['x', 'y']].values)
    m = m[d < MAP_MARGIN_M].copy()
    m['role'], m['set'] = 'map', 'map'
    df = pd.concat([m, q], ignore_index=True)[['role', 'set', 'sequence', 'lidar_stamp', 'camera_stamp', 'x', 'y', 'z', 'yaw', 's']]
    df['uid'] = [frame_uid(s, t) for s, t in zip(df['sequence'], df['lidar_stamp'])]
    df['condition'] = df['sequence'].map(CONDITION).fillna('other')
    seqs = {}
    T = []
    for s, t in zip(df['sequence'], df['lidar_stamp']):
        seq = seqs.setdefault(s, Sequence(s, require_complete=False))
        T.append(seq.gt_T_map_lidar(int(t)).ravel())
    T = np.asarray(T)
    for k in range(16):
        df[f'T{k}'] = T[:, k]
    return df


def frames() -> pd.DataFrame:
    p = ROOT / 'frames.csv'
    if not p.exists():
        ROOT.mkdir(parents=True, exist_ok=True)
        build_frames().to_csv(p, index=False)
    return pd.read_csv(p)


def poses(df: pd.DataFrame) -> np.ndarray:
    return df[[f'T{k}' for k in range(16)]].values.reshape(-1, 4, 4)


class Loader:
    """Frame records (scan, image) by row of the frame table; sequences opened once."""

    def __init__(self):
        self.seqs = {}

    def seq(self, name: str) -> Sequence:
        if name not in self.seqs:
            self.seqs[name] = Sequence(name, require_complete=False)
        return self.seqs[name]

    def record(self, row, with_image=True):
        return self.seq(row['sequence']).record(int(row['lidar_stamp']), with_image=with_image)

    def image(self, row) -> np.ndarray:
        return self.seq(row['sequence']).load_image(int(row['camera_stamp']))

    def calib(self, row):
        s = self.seq(row['sequence'])
        return s.K, s.T_cam_lidar


# ---- geometry -------------------------------------------------------------------------------
def work_K(K: np.ndarray) -> np.ndarray:
    sx, sy = WORK_HW[1] / FULL_HW[1], WORK_HW[0] / FULL_HW[0]
    Kd = K.copy()
    Kd[0] *= sx
    Kd[1] *= sy
    return Kd


def load_depth(uid: str):
    z = np.load(bp.work_root() / 'mono_depth' / DEPTH_TAG / uid[:2] / f'{uid}.npz')
    return z['depth'].astype(np.float32), (z['sky'] if 'sky' in z.files else np.zeros(WORK_HW, bool))


def rays(Kd: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Camera-frame rays (N, 3) with z = 1 for work-resolution pixel centres."""
    return np.c_[(u + 0.5 - Kd[0, 2]) / Kd[0, 0], (v + 0.5 - Kd[1, 2]) / Kd[1, 1], np.ones(len(u))]


def cam_to_q(pc: np.ndarray, T_cam_lidar: np.ndarray) -> np.ndarray:
    """Camera frame -> camera-centred frame with LiDAR axes (z up): q = R^T p_c."""
    return pc @ T_cam_lidar[:3, :3]


def q_to_lidar(q: np.ndarray, T_cam_lidar: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """q (camera-centred, LiDAR axes, model scale) -> LiDAR frame, scaled about the camera centre."""
    R, t = T_cam_lidar[:3, :3], T_cam_lidar[:3, 3]
    return scale * q - R.T @ t


def lidar_to_q(p: np.ndarray, T_cam_lidar: np.ndarray) -> np.ndarray:
    R, t = T_cam_lidar[:3, :3], T_cam_lidar[:3, 3]
    return p + R.T @ t


def to_map(p: np.ndarray, T: np.ndarray) -> np.ndarray:
    return p @ T[:3, :3].T + T[:3, 3]


# ---- masks: bounding box + packed bits of the crop ------------------------------------------
def pack_masks(masks: np.ndarray):
    """(M, H, W) bool -> boxes (M, 4) int32 [x0, y0, x1, y1) and one packed byte array with offsets."""
    boxes, chunks, offs = [], [], [0]
    for m in masks:
        ys, xs = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]
        if not len(ys):
            ys, xs = np.array([0]), np.array([0])
        b = [xs[0], ys[0], xs[-1] + 1, ys[-1] + 1]
        boxes.append(b)
        c = np.packbits(m[b[1]:b[3], b[0]:b[2]].ravel())
        chunks.append(c)
        offs.append(offs[-1] + len(c))
    return (np.asarray(boxes, np.int32).reshape(-1, 4), np.concatenate(chunks) if chunks else np.zeros(0, np.uint8),
            np.asarray(offs, np.int64))


def unpack_mask(boxes, bits, offs, i) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates (v, u) of mask i at work resolution."""
    x0, y0, x1, y1 = boxes[i]
    n = (x1 - x0) * (y1 - y0)
    m = np.unpackbits(bits[offs[i]:offs[i + 1]])[:n].reshape(y1 - y0, x1 - x0).astype(bool)
    v, u = np.nonzero(m)
    return v + y0, u + x0
