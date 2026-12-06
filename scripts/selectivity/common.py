"""Shared helpers of the tuple-selectivity study (docs/tuple_selectivity.md). Development data only.

Data sets (scripts/lidar_benchmarks/data.py): KITTI 13 (map = 2 m keyframes of frames [0, 900), queries = later frames
within 5 m of a map keyframe), NCLT (map 2012-01-15, queries 2012-05-26), MulRan (map Riverside01, queries
Riverside03). Ground truth is read only by the map builder and by the oracle labels of the study.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'scripts' / 'lidar_benchmarks'))
sys.path.insert(0, str(REPO / 'src'))
import data as Dm  # noqa: E402

MAIN = Path(os.environ.get('MAIN_CHECKOUT', '/home/leonard/git/ellipse-recog'))
OUT = MAIN / 'data' / 'work' / 'demos' / 'selectivity'
LB = MAIN / 'data' / 'work' / 'demos' / 'lidar_benchmarks'
MAPSIZE = MAIN / 'data' / 'work' / 'demos' / 'mapsize'

CAR_OBJECTS = dict(max_footprint=4.0, min_extent_z=0.25, min_points=6, max_range=100.0)
NCLT_OBJECTS = dict(max_footprint=4.0, min_extent_z=0.25, min_points=4, max_range=100.0, link_slope=0.04,
                    ground_cell=1.0)

# development sets: map sequence, query sequence, U extractor
SETS = {
    'kitti13': dict(data='kitti', mseq='13', qseq='13', split=1000, kind='frontend_cuda'),
    'nclt': dict(data='nclt', mseq='2012-01-15', qseq='2012-05-26', kind='objects_topview'),
    'mulran': dict(data='mulran', mseq='Riverside01', qseq='Riverside03', kind='frontend_cuda'),
    # Riverside01 -> 03: the stored ground truth of the two sessions does not align (docs/unified_method.md: only 113
    # queries within 5 m); the study uses Riverside03 alone: map = 2 m keyframes of the frames older than 90 s before
    # frame 5000, queries = frames 5000 and later (one per metre) with a map keyframe within 5 m
    'mulran03': dict(data='mulran', mseq='Riverside03', qseq='Riverside03', split=5000, kind='frontend_cuda'),
}


def extractor(name: str):
    from ellipse_recog.landmarks.base import make_extractor
    s = SETS[name]
    if s['kind'] == 'objects_topview':
        return make_extractor('objects_topview', objects=dict(NCLT_OBJECTS), topview={})
    return make_extractor('frontend_cuda', objects=dict(CAR_OBJECTS), topview={})


def ground_cell(name: str) -> float:
    return 1.0 if SETS[name]['data'] == 'nclt' else 2.0


def frame(uid, p):
    from ellipse_recog.api import Frame
    n = len(p)
    return Frame(uid, np.asarray(p, np.float32), np.zeros(n, np.float32), np.zeros(n, np.uint8),
                 np.zeros((1, 1, 3), np.uint8), np.eye(3), np.eye(4))


def map_frames(name: str) -> np.ndarray:
    """Frame indices of the map keyframes (the rule of xs.py / lc.py)."""
    s = SETS[name]
    D = Dm.dataset(s['data'])
    P = D.poses(s['mseq'])
    if name == 'kitti13':
        return Dm.keyframes(P, np.arange(s['split'] - 100), 2.0)
    if name == 'mulran03':
        t = D.times(s['mseq'])
        return Dm.keyframes(P, np.arange(int(np.searchsorted(t, t[s['split']] - 90.0, 'left'))), 2.0)
    return Dm.keyframes(P, np.arange(D.n(s['mseq'])), 2.0)


def query_frames(name: str, n: int, seed: int = 0) -> np.ndarray:
    """Development queries with a map keyframe within 5 m (true position; oracle selection), ``n`` evenly spaced."""
    from scipy.spatial import cKDTree
    s = SETS[name]
    D = Dm.dataset(s['data'])
    P = D.poses(s['qseq'])
    if name == 'kitti13':
        cand = np.arange(s['split'], D.n(s['qseq']))
    elif name == 'mulran03':
        cand = D.sampled(s['qseq'])
        cand = cand[cand >= s['split']]
    else:
        cand = D.sampled(s['qseq'])
    PM = D.poses(s['mseq'])
    kf = map_frames(name)
    d, _ = cKDTree(PM[kf, :2, 3]).query(P[cand, :2, 3])
    cand = cand[d < 5.0]
    if len(cand) > n:
        cand = cand[np.linspace(0, len(cand) - 1, n).round().astype(int)]
    return cand


def map_dir(name: str) -> Path:
    if name in ('kitti13', 'mulran03'):
        return OUT / 'maps' / f'ours_u_{name}' / 'map'
    if name == 'nclt':
        return LB / 'nclt_xs' / 'maps' / 'ours_u' / 'ours_u_2012-01-15' / 'map'
    return LB / 'mulran_xs' / 'maps' / 'ours_u' / 'ours_u_Riverside01' / 'map'


def engine_cache(wd: Path) -> Path:
    """The triple engine cache of a U map folder (ours_engine.engine_cache_path with the U configuration)."""
    import glob
    stem = f'{wd.parent.parent.name}-{wd.parent.name}' if wd.parent.parent.name != 'outbound' else wd.parent.name
    hits = glob.glob(str(wd.parent.parent.parent / 'demos' / 'boreas' / 'engine' / f'{wd.parent.name}-map-cfce6e24.npz'))
    if not hits:
        raise FileNotFoundError(f'no engine cache for {wd} ({stem})')
    return Path(hits[0])


def levelled_scan(name: str, seq: str, i: int) -> np.ndarray:
    return Dm.dataset(SETS[name]['data']).scan(seq, int(i))


def poses(name: str, seq: str) -> np.ndarray:
    return Dm.dataset(SETS[name]['data']).poses(seq)


def uid(name: str, seq: str, i: int) -> str:
    return Dm.dataset(SETS[name]['data']).uid(seq, int(i))
