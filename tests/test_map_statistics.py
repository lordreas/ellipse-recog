"""The decision from the map (core/map_statistics.py): tail model, level, statistics per view."""
import numpy as np

from ellipse_recog.core import map_statistics as M


def test_level_is_where_the_tail_reaches_eps():
    rng = np.random.default_rng(3)
    for n in (25, 200, 3000):
        t = M.tail_model(rng.gamma(4.0, 3.0, n))
        x = M.level(t)
        assert x > t['u']
        np.testing.assert_allclose(M.tail_p(x, t), M.EPS, rtol=1e-9)
        S, G, ans = M.decide(np.array([x - 1e-6, x + 1e-6]), np.array([x + 1e-6, x + 1e-6]), t, t)
        assert ans.tolist() == [False, True]


def test_tail_below_u_is_the_empirical_share():
    t = M.tail_model(np.arange(100.0))
    assert M.tail_p(-1.0, t) == 1.0 and M.tail_p(np.nan, t) == 1.0
    np.testing.assert_allclose(M.tail_p(50.0, t), 51 / 101)


def test_view_statistics_drops_the_own_place():
    # one view at the origin: hypotheses at 0 m (own place), 40 m and 80 m; the pick is the best beyond 30 m
    z = dict(view=np.array([0]), pos=np.zeros((1, 3)), kf=np.zeros((1, 3)),
             score=np.array([[9.0, 5.0, 3.0]]), t=np.array([[[0.0, 0, 0], [40.0, 0, 0], [80.0, 0, 0]]]))
    r = M.view_statistics(z)
    assert r['best'].tolist() == [5.0] and r['lead'].tolist() == [2.0] and r['self'].tolist() == [9.0]
