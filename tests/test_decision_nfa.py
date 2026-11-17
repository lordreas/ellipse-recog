"""Decision without a line (core/decision.py): bound, ratio rule, chance table."""
import math

import numpy as np
from scipy.stats import binom

from ellipse_recog.core import decision as D


def test_log10_nfa_equals_scipy():
    for k, n, p, H in [(5, 60, 0.03, 1000), (40, 300, 0.05, 400_000), (110, 300, 0.03, 400_000)]:
        ref = math.log10(H) + binom.logsf(k - 1, n, p) / math.log(10)
        assert abs(D.log10_nfa(k, n, p, H) - ref) < 1e-6 * max(1.0, abs(ref))
    # deep tail (the fast function gives 0): dominated by the first term of the sum
    k, n, p = 300, 500, 0.02
    first = (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * math.log(p) + (n - k) * math.log1p(-p)) / math.log(10)
    assert first <= D.log10_nfa(k, n, p, 1) < first + 0.1
    assert D.log10_nfa(0, 50, 0.03, 100) == 2.0


def test_decide_nfa_rules():
    t = np.array([[0.0, 0, 0], [1.0, 0, 0], [50.0, 0, 0]])
    votes = np.array([9.0, 5, 3])
    # clear winner: 40 of 100 landmarks, a fragment of the same place close by, 5 matches elsewhere
    best, score, det = D.decide_nfa(np.array([40, 30, 5]), votes, t, 100, 10_000, 0.03)
    assert best == 0 and score > 0 and det['count_far'] == 5 and det['ratio_ok'] and det['bound_ok']
    # a second place with nearly as many matches: the ratio rule refuses
    best, _, det = D.decide_nfa(np.array([40, 30, 20]), votes, t, 100, 10_000, 0.03)
    assert best is None and not det['ratio_ok'] and det['bound_ok']
    # few matches and no second group: the bound refuses
    best, _, det = D.decide_nfa(np.array([4]), votes[:1], t[:1], 28, 400_000, 0.03)
    assert best is None and det['ratio_ok'] and not det['bound_ok']
    assert D.decide_nfa(np.array([5]), votes[:1], t[:1], 28, 1, 0.02)[0] == 0          # one candidate pose only
    assert D.decide_nfa(np.array([5]), votes[:1], t[:1], 28, 1, 0.02, min_tests=22_003)[0] is None
    assert D.decide_nfa(np.zeros(0), np.zeros(0), np.zeros((0, 3)), 10, 0, 0.03)[0] is None


def test_local_term():
    """The local term: one test per shifted pose with its measured rate (freeway case of 2026-11-17)."""
    assert D.NFA_SHIFTS.shape == (32, 2)
    r = np.linalg.norm(D.NFA_SHIFTS, axis=1)
    assert r.min() > D.NFA_DEFAULTS['nfa_dist'] and r.max() < 20.0
    t = np.array([[0.0, 0, 0], [50.0, 0, 0]])
    cnt, votes = np.array([49, 15]), np.array([13.0, 18.0])
    # the case: 49 of 178 objects, table p = 0.1065, 2.0 million candidates: the bound of the table holds
    assert D.decide_nfa(cnt, votes, t, 178, 1_999_739, 0.1065, min_tests=22_003)[0] == 0
    # a band of objects: the shifted poses count as much as the answer; the local term refuses
    band = np.r_[np.full(8, 46), np.full(24, 20)]
    best, _, det = D.decide_nfa(cnt, votes, t, 178, 1_999_739, 0.1065, min_tests=22_003, shift_counts=band)
    assert best is None and det['ratio_ok'] and not det['bound_ok'] and det['shift_max'] == 46
    assert det['log10_local'] > -1
    # shifted poses at the chance rate of the table: the decision stays
    best, _, det = D.decide_nfa(cnt, votes, t, 178, 1_999_739, 0.1065, min_tests=22_003,
                                shift_counts=np.full(32, 19))
    assert best == 0 and det['log10_local'] < -6
    # the term equals the sum of the binomial tails
    from scipy.stats import binom
    c = np.array([10, 20, 30])
    want = sum(binom.sf(48, 178, ci / 178) for ci in c)
    assert abs(10 ** D.log10_local(49, 178, c) - want) < 1e-9 * want
    assert D.log10_local(49, 178, np.zeros(0)) == -np.inf


def test_chance_table():
    rng = np.random.default_rng(1)
    x = np.c_[rng.uniform(0, 400, 4000), rng.uniform(0, 80, 4000), rng.uniform(0, 3, 4000)]
    tab = D.chance_table(x, 0.8, workers=1)
    # uniform density: p is about density * volume of the match ball (boundary cells are lower)
    rho = 4000 / (400 * 80 * 3)
    expect = rho * 4 / 3 * math.pi * 0.8 ** 3
    inner = D.chance_at(tab, [200.0, 40.0, 1.0])
    assert 0.3 * expect < inner < 1.5 * expect
    assert D.chance_at(tab, [5000.0, 5000.0, 0.0]) == tab['default']
    assert np.array_equal(tab['p'], D.chance_table(x, 0.8, workers=1)['p'])          # fixed seed


def test_engine_local_term_on_a_synthetic_scene():
    """The engine with the decision without a line and the local term: a query of the scene is found (its
    shifted poses count at the chance rate), a query from elsewhere is refused, and the stats hold the term."""
    import pytest
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('needs the GPU')
    from test_engine import _query, _scene
    from ellipse_recog.core.engine import Engine
    from ellipse_recog.core.types import EngineConfig, LandmarkSet
    x = _scene(3)
    cfg = EngineConfig(vote_dof='gravity', decision='nfa', extra=dict(tuple='triple_gravity', regroup=1.5))
    eng = Engine(LandmarkSet(x), cfg)
    loc = Engine(eng.map, EngineConfig(vote_dof='gravity', decision='nfa',
                                       extra=dict(tuple='triple_gravity', regroup=1.5, nfa_local=True)),
                 tuples=eng.map_tuples, hashes=eng.map_hashes)
    q, R, t = _query(x, np.array([300.0, 300.0, 0.0]), seed=22, tilt=0.0)
    a, b = eng.localize(LandmarkSet(q)), loc.localize(LandmarkSet(q))
    assert a.accepted and b.accepted and np.linalg.norm(b.t - t) < 0.3 and np.allclose(a.t, b.t)
    assert 'log10_local' not in a.stats and b.stats['shift_max'] < b.count / 3
    assert b.stats['log10_nfa'] >= a.stats['log10_nfa'] - 1e-9          # the term can only raise the bound
    other = _scene(3, seed=9)
    q2, _, _ = _query(other, np.array([300.0, 300.0, 0.0]), seed=23, tilt=0.0)
    assert not loc.localize(LandmarkSet(q2)).accepted
