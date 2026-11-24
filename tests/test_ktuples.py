"""k-point tuples of the piece engine (aerial/ktuples.py, brief "tuples"): host-side rules."""
import math

import numpy as np
import pytest

from ellipse_recog.aerial import ktuples as KT


class _Cfg:
    take = 8
    neighborhood_radius = 80.0
    min_span = 10.0
    max_span = 150.0
    query_cap = 1024
    hash_radius = 2.5
    order_slack = 0.6


def _points(n=300, seed=0, side=400.0):
    return np.random.default_rng(seed).uniform(0, side, (n, 2))


@pytest.mark.parametrize('k', [3, 4, 5])
def test_canonical_is_one_of_the_orderings(k):
    x = _points(80)
    sets = KT.tuple_sets(x, np.arange(len(x)), k, 8, 80.0, 10.0, 150.0)
    P = x[sets]
    order = KT.canonical(P)
    ti, perm = KT.orderings(P, 0.6)
    have = {(int(t), tuple(int(v) for v in p)) for t, p in zip(ti, perm)}
    for t in range(len(P)):
        assert (t, tuple(int(v) for v in order[t])) in have
    # with slack 0 and points in general position the canonical ordering is the only one
    ti0, perm0 = KT.orderings(P, 0.0)
    assert len(ti0) == len(P) and np.array_equal(perm0, order[ti0])


def test_triples_equal_the_engine_numbers():
    from ellipse_recog.core.triples import canonical_2d
    x = _points(60, seed=1)
    sets = KT.tuple_sets(x, np.arange(len(x)), 3, 8, 80.0, 10.0, 150.0)
    P = x[sets]
    h_ref, order_ref, valid = canonical_2d(P)
    order = KT.canonical(P)
    assert np.array_equal(order[valid], order_ref[valid])
    geo, _ = KT.geo_numbers(np.take_along_axis(P, order[:, :, None], 1), False)
    assert np.allclose(geo[valid], h_ref[valid])


def test_numbers_do_not_depend_on_the_pose():
    rng = np.random.default_rng(2)
    P = rng.uniform(0, 50, (20, 4, 2))
    th = rng.uniform(0, math.pi / 2, (20, 4))
    a = 0.7
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    P2 = P @ R.T + np.array([100.0, -40.0])
    th2 = th + a
    for spec in ('k4-rel0123', 'k4-diff123', 'k4f-rel0123'):
        f = KT.parse_form(spec)
        g1, _ = KT.geo_numbers(P, f.free)
        g2, _ = KT.geo_numbers(P2, f.free)
        assert np.allclose(g1, g2)
        d1, d2 = KT.dir_numbers(th, P, f), KT.dir_numbers(th2, P2, f)
        dd = np.remainder(d1 - d2, KT.PERIOD)
        assert np.allclose(np.minimum(dd, KT.PERIOD - dd), 0, atol=1e-9)
    gs, _ = KT.geo_numbers(P * 1.7, True)
    assert np.allclose(gs, KT.geo_numbers(P, True)[0])


def test_parse_form_numbers():
    assert KT.parse_form('k2-rel01-key').numbers == 3
    assert KT.parse_form('k3').numbers == 3
    assert KT.parse_form('k3-diff1').numbers == 4
    assert KT.parse_form('k3-diff12').numbers == 5
    assert KT.parse_form('k3-fit').numbers == 6
    assert KT.parse_form('k4').numbers == 5
    assert KT.parse_form('k4-drop4').numbers == 4
    assert KT.parse_form('k4f').numbers == 4
    assert KT.parse_form('k4-rel0123').numbers == 9
    assert KT.parse_form('k5').numbers == 7
    assert KT.parse_form('k3f-rel012').numbers == 5
    with pytest.raises(ValueError):
        KT.parse_form('k2f')


def test_pairs_both_orderings_and_wrap_probes():
    x = _points(200, seed=3)
    mdir = np.random.default_rng(4).uniform(0, math.pi / 2, len(x))
    f = KT.parse_form('k2-rel01-key')
    ms = KT.map_side(x, mdir, f, _Cfg())
    T = ms['T']
    half = len(T) // 2
    assert np.array_equal(T[half:], T[:half, ::-1])
    assert np.allclose(ms['dn'][half:], ms['dn'][:half, ::-1], atol=1e-6)
    # a query equal to a part of the map finds its own pairs within the tolerance (the wrap probes included)
    q = KT.query_side(x[:40], mdir[:40], f, _Cfg())
    tol = math.radians(f.dtol)
    near = (q['dn'] <= tol) | (q['dn'] >= KT.PERIOD - tol)
    assert len(q['key']) == int((1 + near.astype(int)).prod(1).sum())


def test_query_side_orderings_cover_the_map_tuple():
    x = _points(120, seed=5)
    f = KT.parse_form('k4')
    ms = KT.map_side(x, None, f, _Cfg())
    q = KT.query_side(x + np.random.default_rng(6).normal(0, 0.05, x.shape), None, f, _Cfg())
    mk = {tuple(t) for t in ms['T'].tolist()}
    qk = {tuple(t) for t in q['idx'].tolist()}
    sets_q = {tuple(sorted(t)) for t in q['idx'].tolist()}
    # every query set that the map also holds appears in the map's canonical order among the query orderings
    hit = [t for t in mk if tuple(sorted(t)) in sets_q]
    assert hit and all(t in qk for t in hit)


def test_similarity_2d():
    rng = np.random.default_rng(0)
    q = rng.normal(0, 20, (5, 30, 2))
    s = np.array([0.5, 1, 1.3, 2, 0.8])
    th = np.array([0.1, -2, 3, 1, 0.5])
    R = np.stack([np.stack([np.cos(th), -np.sin(th)], -1), np.stack([np.sin(th), np.cos(th)], -1)], -2)
    t = rng.normal(0, 100, (5, 2))
    m = s[:, None, None] * np.einsum('gij,gnj->gni', R, q) + t[:, None]
    w = np.ones((5, 30))
    w[0, 10:] = 0
    m[0, 10:] = 1e6                                   # outside the weights: no effect
    s2, th2, t2, ok = KT.similarity_2d(q, m, w)
    assert ok.all() and np.allclose(s2, s) and np.allclose(t2, t)
    assert np.allclose(np.remainder(th2 - th + np.pi, 2 * np.pi) - np.pi, 0)
