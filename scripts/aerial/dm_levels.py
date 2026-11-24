"""Hash levels ("hash of hashes") for the dims study (brief "dims", part B; docs/sat_dims.md). Statistics only.

A level-1 object is a triple of corners in its canonical order (A, B, C): centroid, shape (L, along, across) and
orientation (the angle of AB, full circle). Level-2 tuples are pairs (or triples) of neighbouring objects; their
numbers are the points of the members in the frame of the first member (``dm_lib.frame_numbers``):
  2 objects that share one corner: 5 corners, 7 independent numbers (9 listed, one point twice);
  2 separate objects: 6 corners, 9 numbers;
  3 objects (an object and two of its neighbours): 7 to 9 corners, up to 15 numbers.
Level 3: pairs of neighbouring level-2 tuples (counted only).

Object rules:
  sparse: each corner with its 2 nearest corners (one triple per corner, duplicates removed), span 10-150 m;
  dense:  each corner with every 2 of its 4 nearest (6 per corner), span 10-150 m.
Neighbour rule: the K nearest objects by centroid within R (sparse K = 3, dense K = 6; R = 60 m), sharing at most one
corner with the object. A pair is ordered by |AB| (the larger first); a query also tries the other order when the two
are within 2 x slack, and the orderings of each member that the slack rule allows.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.spatial import cKDTree

import dm_lib as D

RULES = {'sparse': dict(take=2, K=3), 'dense': dict(take=4, K=6)}
R_NB = 60.0


def objects(x: np.ndarray, rule: str, anchors=None):
    """Objects (n, 3) in canonical order (rows of x)."""
    T = D.tuples_k(x, 3, anchors=anchors, take=RULES[rule]['take'])
    if not len(T):
        return T
    return np.take_along_axis(T, D.canonical_order(x[T]), 1)


def pairs(x: np.ndarray, O: np.ndarray, rule: str, form: int, first=None):
    """Level-2 pairs (i, j) of object rows: j among the K nearest of i by centroid within R_NB, sharing exactly one
    corner (form 5) or none (form 6); unordered, unique. ``first``: only pairs with an object in this mask."""
    if len(O) < 2:
        return np.zeros((0, 2), np.int64)
    K = RULES[rule]['K']
    c = x[O].mean(1)
    kk = min(6 * K + 1, len(O))
    d, nb = cKDTree(c).query(c, k=kk)
    d, nb = d[:, 1:], nb[:, 1:]
    nbc = np.where(np.isfinite(d), nb, 0)
    sh = (O[:, None, :, None] == O[nbc][:, :, None, :]).sum((2, 3))          # shared corners (n, kk - 1)
    ok = (d <= R_NB) & (sh == (6 - form))
    ok &= np.cumsum(ok, 1) <= K                                           # the K nearest of the form
    i = np.repeat(np.arange(len(O)), kk - 1).reshape(len(O), kk - 1)[ok]
    j = nb[ok]
    P = np.unique(np.sort(np.column_stack([i, j]), 1), axis=0)
    if first is not None and len(P):
        P = P[first[P[:, 0]] | first[P[:, 1]]]
    return P


def triples_of_objects(x, O, rule):
    """3 objects: an object and two of its K nearest (any sharing of at most one corner each), unique sets."""
    if len(O) < 3:
        return np.zeros((0, 3), np.int64)
    K = RULES[rule]['K']
    c = x[O].mean(1)
    kk = min(K + 1, len(O))
    d, nb = cKDTree(c).query(c, k=kk)
    out = []
    for a, b in itertools.combinations(range(1, kk), 2):
        ok = (d[:, a] <= R_NB) & (d[:, b] <= R_NB)
        out.append(np.column_stack([np.arange(len(O)), nb[:, a], nb[:, b]])[ok])
    S = np.unique(np.sort(np.concatenate(out), 1), axis=0)
    return S


def order_pair(x, O, P):
    """Canonical member order of pairs: the object with the larger |AB| first."""
    L = np.linalg.norm(x[O[:, 1]] - x[O[:, 0]], axis=1)
    sw = L[P[:, 1]] > L[P[:, 0]]
    P = P.copy()
    P[sw] = P[sw][:, ::-1]
    return P


def order_set(x, O, S):
    L = np.linalg.norm(x[O[:, 1]] - x[O[:, 0]], axis=1)
    o = np.argsort(-L[S], axis=1, kind='stable')
    return np.take_along_axis(S, o, 1)


def map_level(x, rule: str, form: int, anchors_mask=None):
    """Map level-2 tuples as point rows (n, 6) (form 5 or 6) or (n, 9) (form 3: three objects), canonical order."""
    O = objects(x, rule)
    if form in (5, 6):
        P = pairs(x, O, rule, form)
        if not len(P):
            return np.zeros((0, 6), np.int64)
        P = order_pair(x, O, P)
        T = np.concatenate([O[P[:, 0]], O[P[:, 1]]], 1)
    else:
        S = triples_of_objects(x, O, rule)
        if not len(S):
            return np.zeros((0, 9), np.int64)
        S = order_set(x, O, S)
        T = np.concatenate([O[S[:, 0]], O[S[:, 1]], O[S[:, 2]]], 1)
    if anchors_mask is not None:
        T = T[anchors_mask[T[:, 0]]]
    return T


def query_level(x, rule: str, form: int, slack: float):
    """Query level-2 tuples (n, 6 or 9) in canonical order, and the orderings to try: (tuple index, ordered rows)."""
    O = objects(x, rule)
    if form in (5, 6):
        P = pairs(x, O, rule, form)
        if not len(P):
            return np.zeros((0, 6), np.int64), np.zeros(0, np.int64), np.zeros((0, 6), np.int64)
        P = order_pair(x, O, P)
        groups = [P[:, 0], P[:, 1]]
    else:
        S = triples_of_objects(x, O, rule)
        if not len(S):
            return np.zeros((0, 9), np.int64), np.zeros(0, np.int64), np.zeros((0, 9), np.int64)
        S = order_set(x, O, S)
        groups = [S[:, 0], S[:, 1], S[:, 2]]
    T = np.concatenate([O[g] for g in groups], 1)
    # member orderings (slack rule of the triples) and the member order when the |AB| are within 2 x slack
    ti_o, perm_o = D.query_orderings(x[O], slack)
    alt = {}
    for t, p in zip(ti_o.tolist(), perm_o):
        alt.setdefault(t, []).append(O[t][p])
    L = np.linalg.norm(x[O[:, 1]] - x[O[:, 0]], axis=1)
    rows, idx = [], []
    for n in range(len(T)):
        mem = [int(g[n]) for g in groups]
        orders = [mem]
        if len(mem) == 2 and abs(L[mem[0]] - L[mem[1]]) <= 2 * slack:
            orders.append(mem[::-1])
        for om in orders:
            for combo in itertools.product(*[alt.get(m, [O[m]]) for m in om]):
                rows.append(np.concatenate(combo))
                idx.append(n)
    return T, np.asarray(idx, np.int64), np.asarray(rows, np.int64).reshape(-1, T.shape[1])
