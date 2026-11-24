"""Hash levels (core/levels.py): the triple rule equals the engine's wide_pool; objects and level-2 triples."""
import numpy as np

from ellipse_recog.core import levels as LV


def _wide_pool(x, take, radius, lo, hi):
    from types import SimpleNamespace
    from ellipse_recog.methods.ours import wide_pool
    from ellipse_recog.tuplehash.descriptors import Descriptor
    cfg = SimpleNamespace(neighborhood_radius=radius, min_span=lo, max_span=hi)
    return wide_pool(x, Descriptor('frame', 3, 3), cfg, take)


def test_anchor_triples_is_wide_pool():
    rng = np.random.default_rng(1)
    x = np.c_[rng.uniform(0, 300, (800, 2)), np.zeros(800)]
    a = LV.anchor_triples(x, 8, 80.0, 10.0, 150.0)
    b = _wide_pool(x, 8, 80.0, 10.0, 150.0)
    assert np.array_equal(a, b)


def test_compact_objects_subset_and_bounded():
    rng = np.random.default_rng(2)
    x = np.c_[rng.uniform(0, 300, (600, 2)), np.zeros(600)]
    pool = {tuple(t) for t in LV.anchor_triples(x, 8, 80.0, 10.0, 150.0).tolist()}
    for per in (1, 2, 3):
        o = LV.anchor_triples(x, 8, 80.0, 10.0, 150.0, per_anchor=per)
        assert len(o) <= per * len(x)
        assert {tuple(t) for t in o.tolist()} <= pool


def test_min_dist_neighbours():
    rng = np.random.default_rng(3)
    c = np.c_[rng.uniform(0, 200, (500, 2)), np.zeros(500)]
    T = LV.anchor_triples(c, 8, 100.0, 10.0, 150.0, min_dist=10.0)
    # every triple has an anchor whose two partners lie at 10 m or more from it
    d = np.linalg.norm(c[T][:, :, None] - c[T][:, None], axis=-1)
    assert (d.max((1, 2)) >= 10.0).all() and (d.max((1, 2)) <= 150.0).all()


def test_attributes_invariant():
    rng = np.random.default_rng(4)
    x = np.c_[rng.uniform(0, 100, (50, 2)), np.zeros(50)]
    objs = LV.anchor_triples(x, 8, 80.0, 10.0, 150.0, per_anchor=2)
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    y = x @ R.T + np.array([5.0, -3.0, 0.0])
    a, b = LV.attributes(x, objs), LV.attributes(y, objs)
    assert np.allclose(a['shape'], b['shape'])
    assert np.allclose(LV.wrap(a['orient'] + th - b['orient'], np.pi), 0, atol=1e-9)
    assert np.allclose(a['centroid'] @ R.T + np.array([5.0, -3.0, 0.0]), b['centroid'])


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def test_level_backend_finds_the_pose():
    """Level-2 triples and level-2 pairs on a synthetic 3D map: a query cut from the map, turned and shifted, gives
    a group at the true pose with the level-1 count."""
    import pytest
    if not _cuda():
        pytest.skip('needs CUDA')
    from ellipse_recog.core.tuples import map_tuples
    from ellipse_recog.core.types import EngineConfig
    from ellipse_recog.gpu.backend_tri import TripleBackend
    rng = np.random.default_rng(0)
    xm = np.c_[rng.uniform(0, 300, (3000, 2)), rng.uniform(0, 5, 3000)]
    cfg = EngineConfig(take=8, vote_dof='gravity', decision='nfa',
                       extra=dict(tuple='triple_gravity', regroup=1.5, max_candidates=4000000, nfa_local=True))
    tu, hs = map_tuples(xm, None, cfg)
    be1 = TripleBackend(xm, tu, hs, cfg, lookup=dict(kind='inplace', fmt='none'))
    c = np.array([150.0, 150.0])
    sel = np.linalg.norm(xm[:, :2] - c, axis=1) < 50
    th = 0.5
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    q = (xm[sel] - np.r_[c, 0]) @ R + rng.normal(0, 0.03, (int(sel.sum()), 3))
    for lv in (dict(rule='compact2'), dict(rule='compact2', form='pairs', take=16, min_dist=3.0)):
        lb = LV.LevelBackend(xm, cfg, lv)
        r = lb.run(q, be1.objects)
        assert r['groups'] > 0
        top = int(np.argmax(r['count']))
        assert np.linalg.norm(r['t'][top][:2] - c) < 0.5
        assert abs(np.arctan2(r['R'][top][1, 0], r['R'][top][0, 0]) - th) < 0.02
        assert r['count'][top] >= 0.9 * len(q)


def test_level_triples_descriptor():
    rng = np.random.default_rng(5)
    c = np.c_[rng.uniform(0, 300, (300, 2)), np.zeros(300)]
    t2, h2 = LV.level_triples(c, 8, 100.0, 10.0, 150.0)
    from ellipse_recog.core.triples import _descriptor
    h, _ = _descriptor(c[t2], np)
    assert np.allclose(h, h2, atol=1e-4)
