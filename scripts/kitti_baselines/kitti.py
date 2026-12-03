"""KITTI odometry for the stage-1 benchmark (docs/kitti_baselines.md): scans, poses, splits.

Poses: ``dataset/poses/XX.txt`` (KITTI ground truth, 00-10, left camera frame) or ``sequences/XX/poses.txt``
(SemanticKITTI); both 3 x 4 camera poses. The LiDAR pose in a z-up map frame (the LiDAR frame of scan 0):
T_map_lidar(i) = Tr^-1 @ P_i @ Tr, with Tr (Velodyne to camera) from ``calib.txt``. Ground truth is read by the map
builder and the evaluator only.

Split (map / query frames of one sequence): BEVPlace++ code (``kitti_dataset.py``: ``kitti_seq_split_points`` and
``evaluateResults``): map = frames [0, s), queries = frames [s + 200, end). s = 3000 (00), 3400 (02), 1000 (05),
600 (06), 1000 (08). Development sequences 07 and 09: our split by the same rule (section 2 of the report).
"""
from __future__ import annotations

import functools
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('KITTI_ROOT', '/media/leonard/T9/ellipse-recog/datasets/kitti_odometry/dataset'))
MAIN = Path(os.environ.get('MAIN_CHECKOUT', '/home/leonard/git/ellipse-recog'))
POSES = os.environ.get('KITTI_POSES', 'kitti')     # 'semantic': SemanticKITTI is the primary pose file (2026-12-03)
OUT = MAIN / 'data' / 'work' / 'demos' / 'kitti_baselines' / ('sem' if POSES == 'semantic' else '')
SPLIT = {'00': 3000, '02': 3400, '05': 1000, '06': 600, '08': 1000}     # BEVPlace++ code
GAP = 200                                                                 # queries start 200 frames after the map
TEST = ('00', '02', '05', '06', '08')
DEV = ('07', '09', '13', '15', '16', '18')         # 13-18: SemanticKITTI poses (no KITTI ground truth)
NEG = ('03', '04', '10')
CONTROL = {'00': '02', '02': '05', '05': '06', '06': '08', '08': '00',
           '07': '09', '09': '07', '13': '15', '15': '16', '16': '18', '18': '13'}
NEG_MAP = '13'                                                            # negatives are queried against this map


@functools.lru_cache(maxsize=None)
def tr(seq: str) -> np.ndarray:
    for ln in (ROOT / 'sequences' / seq / 'calib.txt').read_text().splitlines():
        if ln.startswith('Tr:'):
            T = np.eye(4)
            T[:3, :4] = np.array(ln.split()[1:], float).reshape(3, 4)
            return T
    raise KeyError('Tr')


def gt_source(seq: str) -> str:
    """The pose file of a sequence: KITTI ground truth for 00-10 (the source of the BEVPlace++ split), SemanticKITTI
    for 11-21 (the only poses there)."""
    return 'kitti' if int(seq) <= 10 and POSES == 'kitti' else 'semantic'


@functools.lru_cache(maxsize=None)
def poses(seq: str, source: str | None = None) -> np.ndarray:
    """T_map_lidar (N, 4, 4); source 'kitti' (poses/XX.txt) or 'semantic' (sequences/XX/poses.txt)."""
    source = source or gt_source(seq)
    f = ROOT / 'poses' / f'{seq}.txt' if source == 'kitti' else ROOT / 'sequences' / seq / 'poses.txt'
    a = np.loadtxt(f).reshape(-1, 3, 4)
    P = np.tile(np.eye(4), (len(a), 1, 1))
    P[:, :3, :4] = a
    T = tr(seq)
    return np.linalg.inv(T) @ P @ T


def n_frames(seq: str) -> int:
    return len((ROOT / 'sequences' / seq / 'times.txt').read_text().split())


def scan(seq: str, i: int) -> np.ndarray:
    """(N, 3) float32 points of scan i in the LiDAR frame (reflectance dropped)."""
    return np.fromfile(ROOT / 'sequences' / seq / 'velodyne' / f'{i:06d}.bin', np.float32).reshape(-1, 4)[:, :3]


@functools.lru_cache(maxsize=None)
def dev_split(seq: str) -> int:
    """Our split for a development sequence (rule of the report): r = the first frame with an earlier frame (more
    than 300 frames back) within 5 m (start of the later pass); map = [0, r - 200), queries = [r, end)."""
    p = poses(seq)[:, :3, 3]
    for i in range(len(p)):
        j = i - 300
        if j > 0 and (np.linalg.norm(p[:j] - p[i], axis=1) < 5.0).any():
            return i - GAP
    raise ValueError(f'{seq}: no revisit')


def split(seq: str) -> int:
    return SPLIT[seq] if seq in SPLIT else dev_split(seq)


def map_frames(seq: str) -> np.ndarray:
    return np.arange(split(seq))


def query_frames(seq: str, step: int = 1) -> np.ndarray:
    """Queries of a test or development sequence; negatives (03, 04, 10): every 5th frame of the whole sequence."""
    if seq in NEG:
        return np.arange(0, n_frames(seq), 5)
    return np.arange(split(seq) + GAP, n_frames(seq), step)


def keyframes_2m(seq: str) -> np.ndarray:
    """Map keyframes of our method: one per 2 m of travel inside the map range (the Boreas rule)."""
    p = poses(seq)[map_frames(seq), :3, 3]
    keep, acc = [0], 0.0
    for i in range(1, len(p)):
        acc += np.linalg.norm(p[i] - p[i - 1])
        if acc >= 2.0:
            keep.append(i)
            acc = 0.0
    return np.asarray(keep)


def positives(seq: str, q: np.ndarray, radius: float = 5.0, source: str | None = None) -> np.ndarray:
    """Distance of every query to its nearest map frame (evaluation only)."""
    P = poses(seq, source)[:, :3, 3]
    m = P[map_frames(seq)]
    from scipy.spatial import cKDTree
    return cKDTree(m).query(P[q])[0]


if __name__ == '__main__':
    for s in TEST + DEV:
        q = query_frames(s)
        d = positives(s, q)
        print(f'{s}: frames {n_frames(s)}, map 0-{split(s)} ({len(keyframes_2m(s))} keyframes at 2 m), queries '
              f'{split(s) + GAP}-{n_frames(s)} ({len(q)}), positives within 5 m {int((d < 5).sum())}, within 2 m '
              f'{int((d < 2).sum())}')
    for s in NEG:
        print(f'{s}: frames {n_frames(s)}, negative queries {len(query_frames(s))}')
