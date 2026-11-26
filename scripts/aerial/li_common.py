"""Shared helpers of the literature studies (agent "litideas", docs/sat_litideas.md; tune part only).

Query corners, map corners, piece grid of the 2,460 km2 map, truth (evaluation only) and labels. Nothing here is
used by the engine.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ellipse_recog.aerial.data import OUT  # noqa: E402

RES = f'{OUT}/results'
FIG = f'{OUT}/fig/litideas'
CACHE = f'{OUT}/cache/litideas'
MAPFILE = f'{OUT}/cache/g2/countset_harris05_d12k_ow4_h24800.npz'
LIST = {0: 'pc-hyp1000-pc-tk2460-t12-g512-s0-ordnfa', 3: 'pc-hyp1000-pc-tk2460s-t12-g512-s3-ordnfa',
        '625': 'pc-hyp1000-pc-tk625-t12-g512-s0-ordnfa'}
RESCORED = {0: 'pc-hyp1000-g2-tk2460-t12-s0-rts', 3: 'pc-hyp1000-g2-tk2460s-t12-s3-rts'}
STATS = {0: 'tk2460-t12-s0-rts', 3: 'tk2460s-t12-s3-rts'}
FROZEN_THR = {0: 88.5740, 3: 72.2473}                 # results/ni-thresholds.json (tail rule 1e-3, all tune queries)
FOUND_M, FOUND_DEG, WRONG_M = 10.0, 5.0, 50.0
CENTRE = np.array([285.4, 234.6])                     # centre of the map boxes (pieces.box_of)
HALF_BIG = 24800.0
PIECE = 5000.0
FLIGHT_PIECES = (44, 45, 54, 55)                      # the not-in-map control leaves these out (docs/sat_pieces.md 7)


def piece_box(p: int, half: float = HALF_BIG, size: float = PIECE):
    """Core box (lo, hi) of piece ``p`` of the 5 km grid of the 2,460 km2 map (``pieces.PieceGrid``)."""
    lo, hi = CENTRE - half, CENTRE + half
    n = int(math.ceil((2 * half) / size - 1e-9))
    i, j = divmod(int(p), n)
    c0 = lo + np.array([i, j]) * size
    c1 = np.minimum(c0 + size, hi)
    c1 = np.where(np.array([i, j]) == n - 1, hi, c1)
    return c0, c1


def n_pieces(half: float = HALF_BIG, size: float = PIECE) -> int:
    n = int(math.ceil((2 * half) / size - 1e-9))
    return n * n


def tune_frames(strip: int = 0) -> np.ndarray:
    return np.load(f'{RES}/{LIST[strip]}.npz')['frame'].astype(int)


def load_queries(frames, strip: int = 0):
    """Count corners of each query (no truth): (points in metres at the rangefinder scale, directions, strength).
    The same sets as ``g2_check.py`` (the dense count variant d_harris05_d12k_ow4_z19)."""
    from g2_check import load_queries as _lq
    return _lq(frames, strip)


def load_map():
    """Dense map corner set: positions (float64), directions (float32, radians modulo 90 deg), strength."""
    z = np.load(MAPFILE)
    return z['x'], z['d'], z['s']


# ------------------------------------------------------------------------------------- truth (evaluation only)
def truth(strip: int = 0):
    """ORACLE / evaluation: true translation (Q, 2) and heading (Q,) of the tune queries (the queries.npz of the
    engine runs that g2_eval.py reads)."""
    from g2_eval import TRUTH
    q = np.load(TRUTH[strip])
    fr = tune_frames(strip)
    assert np.array_equal(q['frame'][:len(fr)], fr)
    return q['t'][:len(fr)].astype(np.float64), np.arctan2(q['R'][:len(fr), 1, 0], q['R'][:len(fr), 0, 0])


def ang_deg(a, b):
    return np.degrees(np.abs((np.asarray(a) - b + np.pi) % (2 * np.pi) - np.pi))


def labels(t, h, tt, th):
    """te (m), re (deg) of poses (.., 2), (..) against one true pose."""
    te = np.hypot(*(np.asarray(t)[..., :2] - tt).reshape(-1, 2).T).reshape(np.shape(h))
    return te, ang_deg(h, th)


def is_true(te, re):
    return (te <= FOUND_M) & (re <= FOUND_DEG)
