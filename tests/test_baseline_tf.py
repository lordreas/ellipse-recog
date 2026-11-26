"""Checks of the Terlizzi-Fathian baseline (aerial/baseline_tf.py)."""
import math

import numpy as np
import pytest

from ellipse_recog.aerial import baseline_tf as TF
from ellipse_recog.aerial import pieces as PC


def _sorted_rows(t):
    return {tuple(r) for r in np.sort(t, 1).tolist()}


def test_tiled_delaunay_equals_global():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 3000, (30000, 2))
    grid = PC.PieceGrid(np.array([0.0, 0.0]), np.array([3000.0, 3000.0]), 1000.0)
    tri, info = TF.tiled_delaunay(x, grid, 300.0, log=lambda s: None)
    full = TF.delaunay(x)
    cc, r = TF.circumcircle(x[full])
    full = full[r < 300.0]
    assert _sorted_rows(tri) == _sorted_rows(full)
    nbr, bad = TF.adjacency(tri, len(x))
    assert bad == 0
    # neighbour relation is symmetric and shares an edge
    T = np.flatnonzero((nbr >= 0).all(1))[:200]
    for t in T:
        for k in range(3):
            n = nbr[t, k]
            assert t in nbr[n]
            e = set(tri[t].tolist()) - {tri[t, k]}
            assert e <= set(tri[n].tolist())


def test_star_descriptor_invariant_and_pose():
    rng = np.random.default_rng(1)
    q = rng.uniform(-60, 60, (70, 2))
    th, s, t = 0.7, 1.0, np.array([1234.0, -567.0])
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    m = s * q @ R.T + t
    a, b = TF.query_stars(q), TF.query_stars(m)
    assert len(a['tid']) == len(b['tid']) > 10
    ka = {tuple(sorted(r)): i for i, r in enumerate(a['cv'].tolist())}
    torch = pytest.importorskip('torch')
    for i, r in enumerate(b['cv'].tolist()):
        j = ka[tuple(sorted(r))]
        assert np.allclose(a['desc'][j], b['desc'][i], atol=1e-3)
        qv = torch.as_tensor(q[a['cv'][j]][None], dtype=torch.float64)
        mv = torch.as_tensor(m[b['cv'][i]][None], dtype=torch.float64)
        p, h, sc = TF.poses(torch, qv, torch.tensor([a['desc'][j, 3]], dtype=torch.float64), mv,
                            torch.tensor([b['desc'][i, 3]], dtype=torch.float64))
        assert np.allclose(p[0].numpy(), t, atol=1e-3)
        assert abs(float(h[0]) - th) < 1e-4 and abs(float(sc[0]) - s) < 1e-4


def test_top_per_query():
    torch = pytest.importorskip('torch')
    qi = torch.tensor([0, 0, 0, 1, 1, 2])
    mi = torch.tensor([5, 6, 7, 8, 9, 10])
    sc = torch.tensor([0.1, 0.9, 0.5, 0.3, 0.4, 0.2])
    a, b, c = TF.top_per_query(torch, qi, mi, sc, 2)
    got = sorted(zip(a.tolist(), b.tolist()))
    assert got == [(0, 6), (0, 7), (1, 8), (1, 9), (2, 10)]


def test_mnn_jaccard():
    Q = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
    R = np.array([[0.5, 0.0], [10.2, 0.0], [50.0, 0.0], [60.0, 0.0]])
    J, M = TF.mnn_jaccard(Q, R, 2.0)
    assert M == 2 and abs(J - 2 / (3 + 4 - 2)) < 1e-12
