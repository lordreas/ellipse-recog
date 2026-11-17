"""Map tuple selection (scale plan S4): stop list per lookup cell, and the cache names of ``ours_engine``."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest


def _map(seed=0, T=20000):
    rng = np.random.default_rng(seed)
    tuples = np.sort(rng.choice(5000, (T, 3)), axis=1)
    tuples = tuples[(tuples[:, 0] != tuples[:, 1]) & (tuples[:, 1] != tuples[:, 2])]
    # crowded part: short level triples in few cells; the rest spread out
    n = len(tuples)
    h = np.c_[rng.uniform(4, 40, n), rng.uniform(-20, 20, n), rng.uniform(-20, 20, n), rng.normal(0, 1, (n, 2))]
    crowd = rng.random(n) < 0.3
    h[crowd] = np.c_[rng.uniform(4, 6, crowd.sum()), rng.uniform(1, 3, crowd.sum()), rng.uniform(0, 1, crowd.sum()),
                     rng.normal(0, 0.1, (crowd.sum(), 2))]
    return tuples, h


@pytest.mark.parametrize('rule', ['cap_span', 'cap_random', 'drop_cells'])
@pytest.mark.parametrize('drop', [0.05, 0.1, 0.3])
def test_selection_removes_at_most_the_share_and_targets_crowded_cells(rule, drop):
    from ellipse_recog.core.tuples import cell_occupancy, select_map_tuples
    tuples, h = _map()
    rows, info = select_map_tuples(tuples, h, dict(rule=rule, drop=drop), 0.8)
    assert np.all(np.diff(rows) > 0)
    removed = len(tuples) - len(rows)
    assert removed <= drop * len(tuples) and info['removed'] == removed
    assert removed >= 0.5 * drop * len(tuples)              # the limit is the smallest that fits the budget
    inv, n = cell_occupancy(h, 1.6)
    kept_n = np.bincount(inv[rows], minlength=len(n))
    if rule == 'drop_cells':                                 # whole cells go, the largest ones
        assert np.all((kept_n == 0) | (kept_n == n))
        assert n[kept_n == 0].min() > n[kept_n > 0].max()
    else:                                                    # at most K per cell
        assert kept_n.max() <= info['limit']
        assert np.all(kept_n == np.minimum(n, info['limit']))
    again, _ = select_map_tuples(tuples, h, dict(rule=rule, drop=drop), 0.8)
    assert np.array_equal(rows, again)


def test_cap_span_keeps_the_longest_and_random_is_order_free():
    from ellipse_recog.core.tuples import cell_occupancy, select_map_tuples, stable_random
    tuples, h = _map(1)
    rows, info = select_map_tuples(tuples, h, dict(rule='cap_span', drop=0.2), 0.8)
    inv, n = cell_occupancy(h, 1.6)
    keep = np.zeros(len(tuples), bool)
    keep[rows] = True
    for c in np.flatnonzero(n > info['limit'])[:20]:
        sel = inv == c
        assert h[sel & keep, 0].min() >= h[sel & ~keep, 0].max()
    # the pseudo-random choice depends on the object ids only, not on the row order or the id order in a row
    perm = np.random.default_rng(2).permutation(len(tuples))
    z = stable_random(tuples)
    assert np.array_equal(z[perm], stable_random(tuples[perm][:, ::-1]))
    r1, _ = select_map_tuples(tuples, h, dict(rule='cap_random', drop=0.2), 0.8)
    r2, _ = select_map_tuples(tuples[perm], h[perm], dict(rule='cap_random', drop=0.2), 0.8)
    assert set(map(tuple, tuples[r1])) == set(map(tuple, tuples[perm][r2]))


def test_frozen_cache_name_unchanged_and_selection_has_its_own(tmp_path):
    from ellipse_recog.core.engine import config_from_dict, map_key
    from ellipse_recog.methods.ours_engine import engine_cache_path
    cfg = config_from_dict(dict(take=8, vote_dof='gravity', extra=dict(tuple='triple_gravity', regroup=1.5)))
    wd = tmp_path / 'maps' / 'freeway' / 'ours-681279b46ff1'
    old = hashlib.sha1(json.dumps(map_key(cfg), sort_keys=True).encode()).hexdigest()[:8]
    assert engine_cache_path(wd, cfg) == tmp_path / 'demos' / 'boreas' / 'engine' / f'freeway-ours-681279b46ff1-{old}.npz'
    assert old == '97af4139'                                 # the stored freeway and Glen Shields triple caches
    sel = engine_cache_path(wd, cfg, dict(rule='cap_span', drop=0.1))
    assert sel != engine_cache_path(wd, cfg) and sel != engine_cache_path(wd, cfg, dict(rule='cap_span', drop=0.2))
    assert engine_cache_path(wd, cfg, dict(drop=0.1, rule='cap_span')) == sel


def test_ours_engine_parameters_unchanged_without_selection():
    from ellipse_recog.api import make_method
    m = make_method('ours_engine', dict(landmarks='objects', engine=dict(take=8)))
    assert 'map_select' not in m.params
    m2 = make_method('ours_engine', dict(landmarks='objects', engine=dict(take=8),
                                         map_select=dict(rule='drop_cells', drop=0.1)))
    assert m2.params['map_select'] == dict(rule='drop_cells', drop=0.1)
    assert m.map_key() == m2.map_key()                       # same landmark map folder
    with pytest.raises(ValueError):
        make_method('ours_engine', dict(landmarks='objects', map_select=dict(rule='nope', drop=0.1)))


def test_selected_engine_reads_the_full_cache(tmp_path):
    """build_engine with a selection takes the tuples of the cache without selection and keeps a subset."""
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('the engine needs a GPU')
    from ellipse_recog.core.engine import Engine, config_from_dict
    from ellipse_recog.core.types import LandmarkSet
    from ellipse_recog.landmarks.map import LandmarkMap
    from ellipse_recog.methods.ours_engine import boreas_views, build_engine, engine_cache_path
    rng = np.random.default_rng(3)
    K, per = 30, 25
    xyz = np.c_[rng.uniform(0, 120, (400, 2)), rng.uniform(0, 3, 400)]
    obs_kf, obs_owner = [], []
    for k in range(K):                                       # each keyframe sees the objects near its position
        ids = np.flatnonzero(np.abs(xyz[:, 0] - 4 * k) < 20)[:per * 3]
        obs_kf.append(np.full(len(ids), k))
        obs_owner.append(ids)
    lm = LandmarkMap(xyz, np.ones(400), np.ones(400), np.full(400, 3), {}, np.tile(np.eye(4), (K, 1, 1)), 'objects',
                     np.concatenate(obs_kf).astype(np.int32), np.concatenate(obs_owner).astype(np.int32))
    wd = tmp_path / 'maps' / 'outbound' / 'ours-test'
    wd.mkdir(parents=True)
    lm.save(wd / 'landmarks.npz')
    cfg = config_from_dict(dict(take=8, vote_dof='gravity', extra=dict(tuple='triple_gravity', regroup=1.5)))
    full = Engine(LandmarkSet(xyz, views=boreas_views(LandmarkMap.load(wd / 'landmarks.npz'))), cfg)
    full.save(engine_cache_path(wd, cfg))
    spec = dict(rule='cap_random', drop=0.2)
    e = build_engine(wd, cfg, spec, log=lambda *a: None)
    assert engine_cache_path(wd, cfg, spec).exists()
    assert 0 < len(e.map_tuples) < len(full.map_tuples)
    s_full = set(map(tuple, full.map_tuples))
    assert all(tuple(t) in s_full for t in e.map_tuples)
    e2 = build_engine(wd, cfg, spec)                         # from its own cache
    assert np.array_equal(e2.map_tuples, e.map_tuples)


def test_view_count_matches_the_map_rule():
    """map_tuple_views counts the views that form each map tuple; every map tuple is formed at least once."""
    from ellipse_recog.core.engine import config_from_dict
    from ellipse_recog.core.tuples import map_tuple_views, map_tuples, select_map_tuples
    rng = np.random.default_rng(5)
    x = np.c_[rng.uniform(0, 60, (150, 2)), rng.uniform(0, 3, 150)]
    views = [np.flatnonzero(np.abs(x[:, 0] - c) < 15) for c in range(0, 60, 4)]
    cfg = config_from_dict(dict(take=8, vote_dof='gravity', extra=dict(tuple='triple_gravity')))
    t, h = map_tuples(x, views, cfg)
    nv = map_tuple_views(x, views, cfg, t)
    assert nv.min() >= 1 and nv.max() > 1
    one = map_tuples(x, views[3:4], cfg)[0]
    s_one = set(map(tuple, np.sort(one, axis=1)))
    # a tuple formed in view 3 has a count of at least 1 there; brute force on a few tuples
    for i in np.flatnonzero(nv >= 2)[:10]:
        k = sum(tuple(np.sort(t[i])) in set(map(tuple, np.sort(map_tuples(x, [v], cfg)[0], axis=1))) for v in views)
        assert k == nv[i]
    assert any(tuple(np.sort(r)) in s_one for r in t)
    rows, info = select_map_tuples(t, h, dict(rule='min_views', views=2), 0.8, nv)
    assert np.array_equal(rows, np.flatnonzero(nv >= 2)) and info['removed'] == int((nv < 2).sum())


def test_cache_written_on_the_processor_holds_the_selection(tmp_path):
    """build_engine(gpu=False) writes the cache without GPU set-up: the selected tuples of the full cache."""
    from ellipse_recog.core.engine import config_from_dict
    from ellipse_recog.core.tuples import map_tuples, select_map_tuples
    from ellipse_recog.landmarks.map import LandmarkMap
    from ellipse_recog.methods.ours_engine import boreas_views, build_engine, engine_cache_path
    rng = np.random.default_rng(4)
    K = 30
    xyz = np.c_[rng.uniform(0, 120, (400, 2)), rng.uniform(0, 3, 400)]
    kf = [np.flatnonzero(np.abs(xyz[:, 0] - 4 * k) < 20) for k in range(K)]
    lm = LandmarkMap(xyz, np.ones(400), np.ones(400), np.full(400, 3), {}, np.tile(np.eye(4), (K, 1, 1)), 'objects',
                     np.concatenate([np.full(len(v), k) for k, v in enumerate(kf)]).astype(np.int32),
                     np.concatenate(kf).astype(np.int32))
    wd = tmp_path / 'maps' / 'freeway' / 'ours-test'
    wd.mkdir(parents=True)
    lm.save(wd / 'landmarks.npz')
    cfg = config_from_dict(dict(take=8, vote_dof='gravity', extra=dict(tuple='triple_gravity', regroup=1.5)))
    spec = dict(rule='cap_random', drop=0.2)
    assert build_engine(wd, cfg, spec, gpu=False, log=lambda *a: None) is None
    assert build_engine(wd, cfg, None, gpu=False) is None
    t, h = map_tuples(xyz, boreas_views(LandmarkMap.load(wd / 'landmarks.npz')), cfg)
    rows, _ = select_map_tuples(t, h, spec, cfg.hash_radius)
    z = np.load(engine_cache_path(wd, cfg, spec))
    assert np.array_equal(z['tuples'], t[rows]) and np.array_equal(z['hashes'], h[rows])
    full = np.load(engine_cache_path(wd, cfg))
    assert np.array_equal(full['tuples'], t) and full['tuples'].dtype == np.int64
