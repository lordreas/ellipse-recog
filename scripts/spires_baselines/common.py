"""Shared parts of the baseline benchmark on the Oxford Spires TLS task (docs/spires_baselines.md).

Same queries, map and poses as docs/spires_tls_bench.md (round 3, form B): the query lists of ``items.csv``, the
indoor labels of ``labels.csv``, the viewpoints of the 5 m grid (``vscan/<site>_grid5.npy``) and the 0.05 m TLS cloud
of each site. Ground truth (``truth.npz``) is read only by :mod:`evaluate`.

Paths: ``WORK_ROOT`` (default: the main checkout's ``data/work``) and ``SPIRES_ROOT``. Outputs go to
``WORK_ROOT/demos/spires_baselines/``.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MAIN = Path(os.environ.get('MAIN_CHECKOUT', '/home/leonard/git/ellipse-recog'))
os.environ.setdefault('WORK_ROOT', str(MAIN / 'data' / 'work'))
os.environ.setdefault('SPIRES_ROOT', str(MAIN / 'data' / 'datasets' / 'oxford_spires'))
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO / 'scripts' / 'spires'))
import tls_bench as B  # noqa: E402

BENCH = B.OUT                                       # WORK_ROOT/demos/spires_tls (inputs of the TLS bench)
BASE = B.work_root() / 'demos' / 'spires_baselines'
CACHE = BASE / 'cache'
RUNS = BASE / 'runs'
SITES = (B.CC, B.KC, B.OQ)
OTHER = {B.CC: B.KC, B.KC: B.OQ, B.OQ: B.CC}        # control: the map of another development site (as tls_e2e.py)
VS_RANGE = 60.0                                     # virtual scans as round 2 (tls_bench.py cmd_vmap)
QUERY_MIN_RANGE = 1.0                               # hand-held minimum range of the bench (operator), all methods
SUB_VOXEL = 0.05                                    # submap queries stored as 0.05 m voxel centroids


FAIR_SITE = 'bodleian-library'                     # fair test (2026-12-03): one opened site, run once


def queries(split: str) -> pd.DataFrame:
    """Query rows of a split (tune: 1,294; val: 928; fair: 333 of Bodleian Library 02) with the indoor label."""
    if split == 'fair':
        q = pd.read_csv(BENCH / 'fair' / 'items.csv')
        q = q[q['role'] == 'query'].copy()
        lab = pd.read_csv(BENCH / 'fair' / 'labels.csv').set_index('uid')
        q['env'] = lab.loc[q['uid'], 'env'].to_numpy()
        return q.reset_index(drop=True)
    d = B.items()
    q = d[(d['role'] == 'query') & (d['split'] == split)].copy()
    lab = pd.read_csv(BENCH / 'labels.csv').set_index('uid')
    q['env'] = lab.loc[q['uid'], 'env'].to_numpy()
    return q.reset_index(drop=True)


def ft_split() -> pd.DataFrame:
    """Fine-tuning split of the tuning queries (section 2.5 item 4): per tuning sequence, the queries of the first 70%
    in time order are 'train', the last 30% (a whole stretch of the walk) are 'hold' (model selection, threshold)."""
    q = queries('tune').sort_values(['sequence', 'stamp']).copy()
    rank = q.groupby('sequence').cumcount()
    n = q.groupby('sequence')['uid'].transform('size')
    q['part'] = np.where(rank < np.floor(0.7 * n), 'train', 'hold')
    return q.reset_index(drop=True)


def eyes(site: str) -> np.ndarray:
    """Viewpoints of the 5 m grid (K, 3), site frame."""
    return np.load(BENCH / 'vscan' / f'{site}_grid5.npy')


def view_poses(site: str) -> np.ndarray:
    """T_site_view (K, 4, 4): site axes (z up) at each viewpoint."""
    e = eyes(site)
    T = np.tile(np.eye(4), (len(e), 1, 1))
    T[:, :3, 3] = e
    return T


def map_views(site: str, cloud: str):
    """Points of every view of the map relative to its viewpoint (site axes): a list of (N_i, 3) float32 arrays
    (memory-mapped). ``cloud`` 'scan' = virtual scans, 'sub' = virtual 1 s submaps."""
    f = CACHE / 'vmap' / f'{site}_{cloud}'
    pts = np.load(f'{f}_points.npy', mmap_mode='r')
    off = np.load(f'{f}_offsets.npy')
    return [pts[off[i]:off[i + 1]] for i in range(len(off) - 1)]


def query_cloud(uid: str, cloud: str):
    """Points (N, 3) float32 in the scan frame and the levelling rotation R (IMU gravity; level = p @ R.T)."""
    z = np.load(CACHE / 'query' / cloud / f'{uid}.npz')
    return z['points'], z['R']


def level(p: np.ndarray, R: np.ndarray) -> np.ndarray:
    return np.asarray(p, np.float64) @ R.T


def unlevel(T_level: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Pose of the scan frame from the pose of the levelled frame (x_level = R x_scan): T_level @ [R 0; 0 1]."""
    L = np.eye(4)
    L[:3, :3] = R
    return np.asarray(T_level) @ L


def min_range(p: np.ndarray, r: float = QUERY_MIN_RANGE) -> np.ndarray:
    return p[np.linalg.norm(p, axis=1) > r]
