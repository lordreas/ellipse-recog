"""Seed of the stop list ``cap_random`` (docs/corners_check.md): absent or 0 is the frozen draw; another seed is
another fixed draw with the same limit K and the same number of removed tuples."""
import numpy as np
import pytest

from ellipse_recog.core.tuples import cell_occupancy, select_map_tuples, stable_random, tag_weighted_keys


def _map(seed=0, T=20000):
    rng = np.random.default_rng(seed)
    tuples = np.sort(rng.choice(5000, (T, 4)), axis=1)
    tuples = tuples[np.all(np.diff(tuples, axis=1) > 0, axis=1)]
    n = len(tuples)
    h = np.c_[rng.uniform(4, 40, n), rng.uniform(-20, 20, n), rng.uniform(-20, 20, n), rng.normal(0, 1, (n, 3))]
    crowd = rng.random(n) < 0.3
    h[crowd] = np.c_[rng.uniform(4, 6, crowd.sum()), rng.uniform(1, 3, crowd.sum()), rng.uniform(0, 1, crowd.sum()),
                     rng.normal(0, 0.1, (crowd.sum(), 3))]
    return tuples, h


def _frozen_stable_random(tuples):
    """The number of the frozen code (before the seed): splitmix64 of the sorted ids, start value 0."""
    t = np.sort(np.asarray(tuples, np.int64), axis=1).astype(np.uint64)
    z = np.zeros(len(t), np.uint64)
    with np.errstate(over='ignore'):
        for j in range(t.shape[1]):
            z = (z ^ t[:, j]) * np.uint64(0x9E3779B97F4A7C15)
            z ^= z >> np.uint64(31)
            z *= np.uint64(0xBF58476D1CE4E5B9)
            z ^= z >> np.uint64(27)
    return z


def test_seed_zero_is_the_frozen_draw():
    tuples, h = _map()
    z = _frozen_stable_random(tuples)
    assert np.array_equal(stable_random(tuples), z)
    assert np.array_equal(stable_random(tuples, 0), z)
    r0, i0 = select_map_tuples(tuples, h, dict(rule='cap_random', drop=0.1), 0.8)
    r1, i1 = select_map_tuples(tuples, h, dict(rule='cap_random', drop=0.1, seed=0), 0.8)
    assert np.array_equal(r0, r1) and i0 == i1 and 'seed' not in i0
    tagged = np.zeros(len(tuples), bool)
    tagged[::7] = True
    assert np.array_equal(tag_weighted_keys(tuples, tagged, 2.0), tag_weighted_keys(tuples, tagged, 2.0, 0))


def test_other_seed_is_another_draw_with_the_same_limit():
    tuples, h = _map(1)
    r0, i0 = select_map_tuples(tuples, h, dict(rule='cap_random', drop=0.1), 0.8)
    r1, i1 = select_map_tuples(tuples, h, dict(rule='cap_random', drop=0.1, seed=1), 0.8)
    r2, _ = select_map_tuples(tuples, h, dict(rule='cap_random', drop=0.1, seed=2), 0.8)
    assert i1['limit'] == i0['limit'] and i1['removed'] == i0['removed'] and i1['seed'] == 1
    inv, n = cell_occupancy(h, 1.6)
    for r in (r0, r1, r2):
        assert np.array_equal(np.bincount(inv[r], minlength=len(n)), np.minimum(n, i0['limit']))
    assert not np.array_equal(r0, r1) and not np.array_equal(r1, r2)
    # the same seed is the same draw; the numbers of two seeds are not correlated
    again, _ = select_map_tuples(tuples, h, dict(rule='cap_random', drop=0.1, seed=1), 0.8)
    assert np.array_equal(r1, again)
    u0 = (stable_random(tuples) >> np.uint64(11)).astype(np.float64)
    u1 = (stable_random(tuples, 1) >> np.uint64(11)).astype(np.float64)
    assert abs(np.corrcoef(u0, u1)[0, 1]) < 0.05


def test_seed_only_for_cap_random():
    tuples, h = _map(2)
    with pytest.raises(ValueError):
        select_map_tuples(tuples, h, dict(rule='cap_span', drop=0.1, seed=1), 0.8)
