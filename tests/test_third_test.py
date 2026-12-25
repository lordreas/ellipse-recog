"""Third test F (docs/map_null.md section 17): tests that fail for the mutants of the review
(docs/proof/design_changes_review.md finding 11) and for the object count of the engine (lmrules.object_excess)."""
import numpy as np
import pytest

from ellipse_recog.core import lmrules as LR
from ellipse_recog.core import map_statistics as M


def tails():
    rng = np.random.default_rng(11)
    tb = M.tail_model(rng.gamma(4.0, 3.0, 3000))       # count
    tl = M.tail_model(rng.gamma(2.0, 3.0, 3000))       # lead: another distribution, so S and G differ
    to = M.tail_model(rng.gamma(2.0, 1.0, 3000))       # object count
    return tb, tl, to


def test_level_is_fixed():
    assert M.LEVEL_F == 3.7


def test_f_combines_the_count_and_the_object_evidence():
    tb, tl, to = tails()
    s, g, o = M.level(tb, 10 ** -3.5), M.level(tl, 10 ** -6.0), M.level(to, 10 ** -1.0)
    S, G, O, F, ans = M.decide_f(np.array([s]), np.array([g]), np.array([o]), tb, tl, to)
    np.testing.assert_allclose(F, M.fisher(S, O), rtol=1e-12)          # not fisher(G, O), not fisher(S, G, O)
    assert abs(M.fisher(G, O)[0] - F[0]) > 0.5


def test_answer_needs_s_and_g_as_well_as_f():
    tb, tl, to = tails()
    o = np.array([M.level(to, 1e-8)])                                     # very strong object evidence
    # S below 3 with F above the level: refused
    S, G, O, F, ans = M.decide_f(np.array([M.level(tb, 10 ** -2.5)]), np.array([M.level(tl, 1e-5)]), o, tb, tl, to)
    assert S[0] < 3 and F[0] >= M.LEVEL_F and not ans[0]
    # G below 3 with S and F above: refused
    S, G, O, F, ans = M.decide_f(np.array([M.level(tb, 1e-5)]), np.array([M.level(tl, 10 ** -2.5)]), o, tb, tl, to)
    assert S[0] >= 3 and G[0] < 3 and F[0] >= M.LEVEL_F and not ans[0]


def test_decision_at_the_level():
    tb, tl, to = tails()
    s, g = M.level(tb, 10 ** -3.2), M.level(tl, 1e-5)
    S = -np.log10(M.tail_p(s, tb))
    # object evidence so that F is just below / just above 3.7 (also kills LEVEL_F 3.0 and 4.5)
    from scipy.optimize import brentq
    for target, want in ((3.65, False), (3.75, True), (4.3, True)):
        Ot = brentq(lambda x: M.fisher(S, x) - target, 0.0, 20.0)
        o = M.level(to, 10 ** -Ot)
        F, ans = M.decide_f(np.array([s]), np.array([g]), np.array([o]), tb, tl, to)[3:]
        np.testing.assert_allclose(F, target, atol=1e-6)
        assert bool(ans[0]) is want
    o = M.level(to, 10 ** -brentq(lambda x: M.fisher(S, x) - 3.3, 0.0, 20.0))
    assert not M.decide_f(np.array([s]), np.array([g]), np.array([o]), tb, tl, to)[4][0]


def test_object_count_is_the_one_of_the_pick_not_of_the_first_candidate():
    # view at the origin; candidates at 0 m (own place), 40 m, 80 m; the pick (best beyond 30 m) is the one at 80 m
    z = dict(view=np.array([0]), pos=np.zeros((1, 3)), kf=np.zeros((1, 3)),
             score=np.array([[9.0, 3.0, 5.0]]), t=np.array([[[0.0, 0, 0], [40.0, 0, 0], [80.0, 0, 0]]]),
             obj=np.array([[4.0, 1.5, 2.0]]))
    assert M.view_statistics(z)['obj'].tolist() == [2.0]
    assert M.pick_value([1.5, 2.0, 0.5], 1) == 2.0 and np.isnan(M.pick_value(None, 1))


def test_object_excess_counts_objects_only_minus_the_moved_copies():
    # one candidate, pose 0 and two moved copies; query landmarks: 3 objects (tag 0), 2 corners (tag 1)
    ty = np.array([0, 0, 0, 1, 1])
    d = [dict(d3=np.array([0.1, 0.2, 0.5, 0.1, 0.1])),     # 2 objects within 0.3 m (and 2 corners)
         dict(d3=np.array([0.1, np.inf, np.inf, 0.1, 0.1])),   # copy: 1 object
         dict(d3=np.array([np.inf, np.inf, np.inf, 0.1, 0.1]))]  # copy: 0 objects
    np.testing.assert_allclose(LR.object_excess(d, ty, 1, 0.3), [2 - 0.5])
    np.testing.assert_allclose(LR.object_excess(dict(c3_obj=[2, 1, 0]), ty, 1, 0.3), [1.5])
    with pytest.raises(KeyError):
        LR.object_excess(dict(c3=[4, 3, 2]), ty, 1, 0.3)
