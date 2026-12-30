"""Landmark-map decision rules (``core/lmrules.py``, ``gpu/lmrule_kernels.py``) against the offline k-d tree form."""
import numpy as np
import pytest
from scipy.spatial import cKDTree

from ellipse_recog.core import lmrules as LR

cp = pytest.importorskip('cupy')
try:
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip('no GPU', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('no GPU', allow_module_level=True)

from ellipse_recog.gpu.lmrule_kernels import LmGrid  # noqa: E402


def offline(xm, mtag, x, qtag, P, gate=1.5, rho=3.0):
    """The offline assignment (tls_llr._assign, _pose_data) per pose."""
    out = []
    for M in P:
        q = x @ M[:, :3].T + M[:, 3]
        d3, d2 = np.full(len(q), np.inf), np.full(len(q), np.inf)
        n3, n2 = np.zeros(len(q), int), np.zeros(len(q), int)
        for t in np.unique(qtag):
            m, mm = qtag == t, mtag == t
            for dim, dd, nn in ((3, d3, n3), (2, d2, n2)):
                tree = cKDTree(xm[mm][:, :dim])
                d, j = tree.query(q[m][:, :dim], distance_upper_bound=gate)
                o = np.full(len(d), np.inf)
                idx = np.flatnonzero(np.isfinite(d))
                order = idx[np.argsort(d[idx], kind='stable')]
                _, first = np.unique(j[order], return_index=True)
                o[order[first]] = d[order[first]]
                dd[m] = o
                nn[m] = tree.query_ball_point(q[m][:, :dim], rho, return_length=True)
        out.append(dict(d3=d3, d2=d2, n3=n3, n2=n2))
    return out


def test_assignment_as_kdtree():
    rng = np.random.default_rng(3)
    xm = rng.uniform([-40, -40, 0], [40, 40, 6], (3000, 3))
    mtag = rng.integers(0, 2, len(xm)).astype(np.int8)
    x = xm[rng.choice(len(xm), 300, replace=False)] + rng.normal(0, 0.3, (300, 3))
    qtag = rng.integers(0, 2, 300)
    P = LR.poses(np.stack([np.eye(3)] * 2), np.array([[0.0, 0, 0], [1.0, -2.0, 0.1]]), moved=True)
    g = LmGrid(xm, mtag, 1.5, 3.0)
    got = g.assign(P, x, qtag)
    ref = offline(xm, mtag, x, qtag, P)
    for k, r in enumerate(ref):
        np.testing.assert_allclose(got['d3'][k], r['d3'], rtol=0, atol=1e-12)
        np.testing.assert_allclose(got['d2'][k], r['d2'], rtol=0, atol=1e-12)
        assert np.array_equal(got['n3'][k], r['n3']) and np.array_equal(got['n2'][k], r['n2'])
    # option lm_counts: the test-2 counts on the GPU, and the same decision
    c = g.assign(P, x, qtag, two_d=False, count_radius=0.3)['c3']
    assert np.array_equal(c, [np.count_nonzero(r['d3'] <= 0.3) for r in ref])
    # c3_obj (third test F): the same count over the query objects (tag 0) only, from the same assignment
    co = g.assign(P, x, qtag, two_d=False, count_radius=0.3)['c3_obj']
    assert np.array_equal(co, [np.count_nonzero((r['d3'] <= 0.3) & (qtag == 0)) for r in ref])
    assert (co <= c).all() and (co < c).any()
    data_k = [{k: v[p] for k, v in got.items()} for p in range(len(P))]
    np.testing.assert_allclose(LR.object_excess(dict(c3_obj=co), qtag, 1, 0.3), LR.object_excess(data_k, qtag, 1, 0.3))
    o = LR.parse(dict(theta=-1e9, margin=-1e9))
    t = np.array([[0.0, 0, 0], [1.0, -2.0, 0.1]])
    data = [{k: v[p] for k, v in got.items()} for p in range(len(P))]
    a = LR.decide(o, t, data, qtag, 0.0)
    b = LR.decide(o, t, dict(c3=c), qtag, 0.0)
    assert a[0] == b[0] and a[1] == b[1] and a[2] == b[2]


def test_rules():
    o = LR.parse({})
    assert o['rule'] == 'test2' and o['theta'] == 18.8
    t = np.array([[0.0, 0, 0], [20.0, 0, 0]])
    hit = dict(d3=np.r_[np.full(30, 0.1), np.full(10, 2.0)], d2=np.zeros(40), n3=np.ones(40, int), n2=np.ones(40, int))
    miss = dict(d3=np.full(40, np.inf), d2=np.zeros(40), n3=np.ones(40, int), n2=np.ones(40, int))
    data = [hit] + [miss] * 8 + [miss] * 9
    i, M, _ = LR.decide(o, t, data, np.zeros(40, int), 0.0)
    assert i == 0 and M == 30.0
    o2 = LR.parse(dict(rule='llr', types=['objects'], stats={'objects': dict(sigma=0.3, p_d=0.5)}))
    i, M, _ = LR.decide(o2, t, [hit, miss], np.zeros(40, int), np.log(100.0))
    assert i == 0 and M > np.log(1e4)
    with pytest.raises(ValueError):
        LR.parse(dict(rule='other'))


def test_reach_is_the_count_radius():
    """No assignment gate of its own: the counts of test 2 with the search limited to the count radius equal those of
    any larger search (1.5 m was the gate before 2026-12-30)."""
    rng = np.random.default_rng(5)
    xm = rng.uniform([-40, -40, 0], [40, 40, 6], (4000, 3))
    mtag = rng.integers(0, 2, len(xm)).astype(np.int8)
    x = xm[rng.choice(len(xm), 400, replace=False)] + rng.normal(0, 0.25, (400, 3))
    x = np.r_[x, x[:100] + rng.normal(0, 0.1, (100, 3))]        # competitors for the same map landmark
    qtag = rng.integers(0, 2, len(x))
    P = LR.poses(np.stack([np.eye(3)] * 3), np.array([[0.0, 0, 0], [0.2, -0.1, 0.05], [6.0, 1.0, 0]]), moved=True)
    o = LR.parse({})
    assert 'gate' not in o and LR.reach(o) == o['radius'] == 0.3
    ref = None
    for r in (LR.reach(o), 0.5, 1.5, 2.9):
        got = LmGrid(xm, mtag, r, 3.0).assign(P, x, qtag, two_d=False, count_radius=0.3)
        got = (got['c3'], got['c3_obj'])
        ref = got if ref is None else ref
        assert np.array_equal(got[0], ref[0]) and np.array_equal(got[1], ref[1])
    assert ref[0].max() > 50
    with pytest.raises(ValueError):
        LR.parse(dict(gate=1.5))
    o2 = LR.parse(dict(rule='llr', types=['objects'], stats={'objects': dict(sigma=0.3, p_d=0.5)}))
    assert abs(LR.reach(o2) - 0.9) < 1e-12
