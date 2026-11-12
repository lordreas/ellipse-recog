"""Shared loading for the prob_* studies (Boreas validation split only).

The method ``ours_vote`` (configs/boreas/vote.toml) gives the map tuples, map objects, query tuple rule and
spatial values; queries, cached objects and ground truth are loaded as in ``scripts/bench/vote_first.py``.
Ground truth is used only to score and to calibrate (map side and validation), never in a decision.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts' / 'bench'))
import vote_first as VF                                  # noqa: E402

from ellipse_recog.landmarks.base import Landmarks      # noqa: E402

OUT = REPO / 'data/work/demos/prob'
SETS = ['A', 'B', 'B2', 'C', 'D', 'E']
IN_MAP = ['A', 'B', 'B2', 'C', 'D']


def load_method(name='ours_vote', vote=None, extra=None):
    return VF.load_method(REPO / 'configs/boreas/vote.toml', name, vote or {}, {}, extra or {})


def load_queries(sets=SETS, limit=0):
    ref = VF.load_refs(sets)
    if limit:
        import pandas as pd
        ref = pd.concat([g.iloc[np.linspace(0, len(g) - 1, min(limit, len(g))).astype(int)] for _, g in ref.groupby('set')])
    return ref.reset_index(drop=True)


def query_objects(m, uid):
    p = m.extract.path(uid)
    if not p.exists():
        return None
    return Landmarks.load(p).xyz.astype(np.float64)


def sigma_model():
    """(a, b) of sigma(range) = sqrt(a^2 + (b range)^2) and the per-map-object sigma (M,)."""
    js = json.loads((OUT / 'sigma_range.json').read_text())
    z = np.load(OUT / 'boreas_map_sigma.npz')
    return js['a'], js['b'], z['sigma']


def load_state():
    return VF.load_state()
