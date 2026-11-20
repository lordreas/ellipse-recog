"""Distractor maps for the aerial demo: COST AND CHANCE ANSWERS ONLY (not recall on real surroundings).

The satellite landmarks of the flight area stay where they are (the real part, cell 0). Copies fill a grid of cells
around it (cell = the flight box plus a 200 m gap) until the map reaches the target area. Each copy is the real
part mirrored (y -> -y about its centre), with a fixed random 80% of the landmarks, every landmark moved by Gaussian
noise of 0.05 m, turned by its own yaw about its centre (fixed seed 20261120): the recipe of the cross-dataset
distractor test (docs/cross_dataset.md section 5). A rotation cannot map the scene onto its mirror image, so a query
has no true match in a copy; an answer in a copy is a chance answer.

The map tuples of each copy are built on the copy alone (cells are 200 m apart, wider than any tuple span), so the
union's tuples are the per-copy tuples with index offsets.
"""
from __future__ import annotations

import math

import numpy as np

SEED = 20261120
GAP = 200.0


def layout(box: dict, km2: float):
    """Cell centres (K, 2) in ENU (cell 0 = the real part) for a map of about ``km2``."""
    w, h = box['e1'] - box['e0'] + GAP, box['n1'] - box['n0'] + GAP
    c0 = np.array([0.5 * (box['e0'] + box['e1']), 0.5 * (box['n0'] + box['n1'])])
    n = max(1, int(round(km2 * 1e6 / (w * h))))
    out = [c0]
    r = 1
    while len(out) < n:                               # rings of cells around the real part
        ring = [(i, j) for i in range(-r, r + 1) for j in range(-r, r + 1) if max(abs(i), abs(j)) == r]
        for i, j in ring:
            if len(out) >= n:
                break
            out.append(c0 + np.array([i * w, j * h]))
        r += 1
    return np.array(out), (w, h)


def copies(x: np.ndarray, box: dict, km2: float, keep: float = 0.8, noise: float = 0.05):
    """Union map: (points (M, d), part id (M,), cell centres, cell size). Part 0 = the real landmarks unchanged."""
    centres, wh = layout(box, km2)
    rng = np.random.default_rng(SEED)
    c0 = centres[0]
    d = x.shape[1]
    X, P = [x], [np.zeros(len(x), np.int64)]
    for k in range(1, len(centres)):
        sel = rng.random(len(x)) < keep
        p = x[sel, :2] - c0
        p = p * np.array([1.0, -1.0])                 # mirror
        a = rng.uniform(0, 2 * math.pi)
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        p = p @ R.T + centres[k] + rng.normal(0, noise, p.shape)
        if d == 3:
            p = np.c_[p, x[sel, 2]]
        X.append(p)
        P.append(np.full(len(p), k, np.int64))
    return np.concatenate(X), np.concatenate(P), centres, wh


def union_tuples(xu: np.ndarray, part: np.ndarray, cfg):
    """Map tuples and descriptors of the union, built per part (no tuple spans two parts)."""
    from ..core.tuples import map_tuples
    T, H = [], []
    starts = np.r_[0, np.flatnonzero(np.diff(part)) + 1]
    ends = np.r_[starts[1:], len(part)]
    for a, b in zip(starts, ends):
        t, h = map_tuples(xu[a:b], None, cfg)
        T.append(t + a)
        H.append(h)
    return np.concatenate(T), np.concatenate(H)


def part_of(pos: np.ndarray, centres: np.ndarray, wh) -> int:
    """Cell of a map position (-1 outside every cell)."""
    d = np.abs(np.asarray(pos)[:2] - centres)
    inside = (d[:, 0] <= wh[0] / 2) & (d[:, 1] <= wh[1] / 2)
    return int(np.argmax(inside)) if inside.any() else -1
