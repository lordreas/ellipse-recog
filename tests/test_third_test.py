"""Third test (docs/map_null.md section 17; calibrated from 2026-12-29: Fc >= 3): tests that fail for the mutants
of the review (docs/proof/design_changes_review.md finding 11) and for the object count of the engine (lmrules.object_excess)."""
import numpy as np
import pytest

from ellipse_recog.core import lmrules as LR
from ellipse_recog.core import map_statistics as M


def views(n=3000, seed=11):
    rng = np.random.default_rng(seed)
    best = rng.gamma(4.0, 3.0, n)                       # count at the views' wrong picks
    obj = 0.3 * best + rng.gamma(2.0, 1.0, n)           # object count, correlated with the count (as on car maps)
    return dict(best=best, lead=rng.gamma(2.0, 3.0, n), obj=obj)


def tails():
    v = views()
    tb = M.tail_model(v['best'])                        # count
    tl = M.tail_model(v['lead'])                        # lead: another distribution, so S and G differ
    to = M.object_tail(v)                               # object count, with the tail of F over the views ('f')
    return tb, tl, to


def test_no_hand_set_level():
    # the hand-set level 3.7 of 2026-12-24 is not part of the decision any more (user decision 2026-12-29)
    assert not hasattr(M, 'LEVEL_F')


def test_f_tail_is_the_tail_model_of_f_over_the_views():
    v = views()
    tb, to = M.tail_model(v['best']), M.tail_model(v['obj'])
    fv = M.fisher(-np.log10(M.tail_p(v['best'], tb)), -np.log10(M.tail_p(v['obj'], to)))
    tf = M.f_tail(v)
    ref = M.tail_model(fv)
    for k in ('u', 'sigma', 'm'):
        assert tf[k] == ref[k]
    np.testing.assert_array_equal(tf['smp'], ref['smp'])
    assert M.object_tail(v)['f']['u'] == ref['u']
    # views without a finite pair: no tail of F; views without the count: object_tail gives no 'f'
    assert M.f_tail(dict(best=np.full(5, np.nan), obj=np.ones(5))) is None
    assert M.object_tail(dict(obj=v['obj']))['f'] is None


def test_f_combines_the_count_and_the_object_evidence():
    tb, tl, to = tails()
    s, g, o = M.level(tb, 10 ** -3.5), M.level(tl, 10 ** -6.0), M.level(to, 10 ** -1.0)
    S, G, O, F, Fc, ans = M.decide_f(np.array([s]), np.array([g]), np.array([o]), tb, tl, to)
    np.testing.assert_allclose(F, M.fisher(S, O), rtol=1e-12)          # not fisher(G, O), not fisher(S, G, O)
    assert abs(M.fisher(G, O)[0] - F[0]) > 0.5
    np.testing.assert_allclose(Fc, -np.log10(M.tail_p(F, to['f'])), rtol=1e-12)


def test_answer_needs_s_and_g_as_well_as_fc():
    tb, tl, to = tails()
    o = np.array([M.level(to, 1e-8)])                                     # very strong object evidence
    # S below 3 with Fc above 3: refused
    S, G, O, F, Fc, ans = M.decide_f(np.array([M.level(tb, 10 ** -2.5)]), np.array([M.level(tl, 1e-5)]), o, tb, tl, to)
    assert S[0] < 3 and Fc[0] >= 3 and not ans[0]
    # G below 3 with S and Fc above: refused
    S, G, O, F, Fc, ans = M.decide_f(np.array([M.level(tb, 1e-5)]), np.array([M.level(tl, 10 ** -2.5)]), o, tb, tl, to)
    assert S[0] >= 3 and G[0] < 3 and Fc[0] >= 3 and not ans[0]


def test_decision_at_the_calibrated_level():
    tb, tl, to = tails()
    lf = float(M.level(to['f']))                     # the F value at which P_F reaches eps: the map's level of F
    assert abs(lf - 3.7) > 0.05                      # differs from the old hand-set level
    s, g = M.level(tb, 10 ** -3.2), M.level(tl, 1e-5)
    S = -np.log10(M.tail_p(s, tb))
    from scipy.optimize import brentq
    for target, want in ((lf - 0.05, False), (lf + 0.05, True), (lf + 1.0, True)):
        Ot = brentq(lambda x: M.fisher(S, x) - target, 0.0, 20.0)
        o = M.level(to, 10 ** -Ot)
        F, Fc, ans = M.decide_f(np.array([s]), np.array([g]), np.array([o]), tb, tl, to)[3:]
        np.testing.assert_allclose(F, target, atol=1e-6)
        assert bool(Fc[0] >= 3) is want and bool(ans[0]) is want
        np.testing.assert_allclose(M.row_score(S, -np.log10(M.tail_p(g, tl)), Fc), min(S, Fc[0]), rtol=1e-12)
    # eps is one value for all three tests
    o = M.level(to, 10 ** -brentq(lambda x: M.fisher(S, x) - (lf + 0.05), 0.0, 20.0))
    assert not M.decide_f(np.array([s]), np.array([g]), np.array([o]), tb, tl, to, eps=1e-4)[5][0]


def test_tail_f_argument_and_missing_f_tail():
    tb, tl, to = tails()
    s, g, o = M.level(tb, 1e-5), M.level(tl, 1e-5), M.level(to, 1e-5)
    old = M.tail_model(views()['obj'])                     # object tail of a caller that did not fit F
    with pytest.raises(ValueError):
        M.decide_f(np.array([s]), np.array([g]), np.array([o]), tb, tl, old)
    r = M.decide_f(np.array([s]), np.array([g]), np.array([o]), tb, tl, old, tail_f=to['f'])
    q = M.decide_f(np.array([s]), np.array([g]), np.array([o]), tb, tl, to)
    for a, b in zip(r, q):
        np.testing.assert_array_equal(a, b)


def test_forest_every_landmark_an_object():
    # o_view = b on every view and o = s: same rule, F_v = fisher(S_v, S_v)
    v = views()
    v = dict(best=v['best'], lead=v['lead'], obj=v['best'].copy())
    tb, tl, to = M.tail_model(v['best']), M.tail_model(v['lead']), M.object_tail(v)
    S = -np.log10(M.tail_p(v['best'], tb))
    ref = M.tail_model(M.fisher(S, S))
    assert to['f']['u'] == ref['u'] and to['f']['m'] == ref['m']
    s = np.array([M.level(tb, 10 ** -4)])
    Sq, G, O, F, Fc, ans = M.decide_f(s, np.array([M.level(tl, 1e-5)]), s, tb, tl, to)
    np.testing.assert_allclose(O, Sq) and np.testing.assert_allclose(F, M.fisher(Sq, Sq))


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
