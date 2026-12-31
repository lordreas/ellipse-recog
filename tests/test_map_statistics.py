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


def test_fisher_formula():
    # two tests at p1 = 1e-2 and p2 = 1e-3: q = 1e-5, p = q (1 - ln q)
    q = 1e-5
    np.testing.assert_allclose(M.fisher(2.0, 3.0), -np.log10(q * (1 - np.log(q))), rtol=1e-12)
    # one test alone at p (the other uninformative, p = 1): F < -log10 p (the product carries a penalty)
    assert M.fisher(3.0, 0.0) < 3.0
    np.testing.assert_allclose(M.fisher(0.0, 0.0), 0.0, atol=1e-12)


def test_view_statistics_object_count_of_the_pick():
    z = dict(view=np.array([0]), pos=np.zeros((1, 3)), kf=np.zeros((1, 3)),
             score=np.array([[9.0, 5.0, 3.0]]), t=np.array([[[0.0, 0, 0], [40.0, 0, 0], [80.0, 0, 0]]]),
             obj=np.array([[4.0, 1.5, 2.0]]))
    assert M.view_statistics(z)['obj'].tolist() == [1.5]


def test_third_test_refuses_a_corner_only_fit():
    # S and G pass (3.0 and above), but almost no objects agree: Fc < 3 -> refused; with objects: answered
    rng = np.random.default_rng(5)
    v = dict(best=rng.gamma(4.0, 3.0, 3000), obj=rng.gamma(2.0, 1.0, 3000))
    t = M.tail_model(v['best'])
    to = M.object_tail(v)
    s = M.level(t, 10 ** -3.2)
    S, G, O, F, Fc, ans = M.decide_f(np.array([s, s]), np.array([s, s]), np.array([0.0, M.level(to, 1e-3)]), t, t,
                                     to)
    assert (S >= 3).all() and (G >= 3).all()
    assert Fc[0] < 3 and not ans[0]
    assert Fc[1] >= 3 and ans[1]
    assert M.decide(np.array([s]), np.array([s]), t, t)[2].tolist() == [True]    # the two-test rule answers


def test_no_silent_refusal_without_an_object_count():
    # a query that passes S and G without an object count, or a map without object statistics, raises
    rng = np.random.default_rng(6)
    v = dict(best=rng.gamma(4.0, 3.0, 3000), obj=rng.gamma(2.0, 1.0, 3000))
    t = M.tail_model(v['best'])
    to = M.object_tail(v)
    s = M.level(t, 10 ** -3.2)
    import pytest
    with pytest.raises(ValueError):
        M.decide_f(np.array([s]), np.array([s]), np.array([np.nan]), t, t, to)
    with pytest.raises(ValueError):
        M.tail_model(np.full(10, np.nan))
    with pytest.raises(ValueError):
        M.decide_f(np.array([s]), np.array([s]), np.array([1.0]), t, t, None)
    # a refused query (fails S) may lack the object count
    assert M.decide_f(np.array([0.0]), np.array([0.0]), np.array([np.nan]), t, t, to)[5].tolist() == [False]


def test_tail_without_floor_and_guard_without_exceedance():
    # removal of 2026-12-31: no floor of the tail scale (a mean excess below 0.25 stays), no special case m = 0:
    # views with no value above the quantile give no tail (NoTail) and the map then gives no answer
    t = M.tail_model(np.r_[np.zeros(95), np.full(5, 0.1)] + np.arange(100) * 1e-6)
    assert 0 < t['sigma'] < 0.25 and t['m'] >= 1
    import pytest
    with pytest.raises(M.NoTail):
        M.tail_model(np.ones(30))
    st = M.MapStatistics(np.ones(30), np.ones(30), np.ones(30))
    assert st.tb is None
    r = st.decide(50.0, 50.0, 50.0)
    assert not r['answer'] and r['reason'] == 'few views'
    assert M.MIN_VIEWS == 1          # the single-scan minimum is a guard (one view), no tuned value
