"""Objects plus corners and the tag weight of the tuple selection (docs/spires_e2e.md).

- the combined landmark set drops a corner within the duplicate distance of an object and tags the rest;
- the map builder merges each tag on its own; the untagged part is the map of the untagged observations alone;
- the query cap with the tag weight: w = 1 (and a pool within the cap) keeps the first ``cap`` rows; a larger w keeps
  more tagged tuples; the GPU kernels give the rows of ``core.tuples.weighted_cap`` and, with w = 1, the pool of the
  path without the option;
- the stop list with the tag weight: same number of tuples removed, more tagged ones kept; without tagged tuples (or
  with w = 1 through the weighted keys) the same choice as without the weight.
"""
import numpy as np
import pytest

from ellipse_recog.core.tuples import select_map_tuples, stable_random, tag_weighted_keys, weighted_cap
from ellipse_recog.landmarks.base import Landmarks
from ellipse_recog.landmarks.map import merge, merge_tagged
from ellipse_recog.landmarks.objects_corners import combine


def _lm(x, kind, feat_width=None):
    x = np.asarray(x, np.float32).reshape(-1, 3)
    feats = {} if feat_width is None else {'geom': np.ones((len(x), feat_width), np.float32) / np.sqrt(feat_width)}
    return Landmarks(x, np.arange(len(x), dtype=np.float32), np.ones(len(x), np.float32), feats, kind)


def test_corners_merged_into_objects():
    obj = _lm([[0, 0, 0], [5, 0, 0]], 'objects', 7)
    cor = _lm([[0.3, 0, 0], [0.0, 3.0, 1.0], [5.0, 0.5, 0.0]], 'plane_corners')
    lm, dropped = combine(obj, cor, 0.4)
    assert dropped == 1                                       # the corner 0.3 m from an object
    assert len(lm) == 4 and list(lm.tag) == [0, 0, 1, 1]
    np.testing.assert_allclose(lm.xyz[2:], [[0, 3, 1], [5, 0.5, 0]])
    assert lm.features['geom'].shape == (4, 7) and np.isnan(lm.features['geom'][2:]).all()
    lm0, dropped0 = combine(obj, cor, 0.0)                    # dedup 0: plain concatenation
    assert dropped0 == 0 and len(lm0) == 5
    empty, _ = combine(obj, _lm(np.zeros((0, 3)), 'plane_corners'), 0.4)
    assert len(empty) == 2 and list(empty.tag) == [0, 0]


def test_merge_per_tag():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 20, (300, 3))
    kf = rng.integers(0, 10, 300)
    tag = (rng.random(300) < 0.2).astype(np.int8)
    sal, size = rng.random(300), rng.random(300)
    xyz, s, z, n, f, owner, t = merge_tagged(x, sal, size, {}, kf, tag, 0.6, 1)
    u = tag == 0
    x0, s0, z0, n0, _, o0 = merge(x[u], sal[u], size[u], {}, kf[u], 0.6, 1)
    k0 = len(x0)
    np.testing.assert_array_equal(xyz[:k0], x0)               # untagged part: the map of those observations alone
    np.testing.assert_array_equal(owner[u], o0)
    assert (t[:k0] == 0).all() and (t[k0:] == 1).all()
    assert (owner[~u] >= k0).all()                            # a corner never merges into an object
    assert len(xyz) == len(s) == len(z) == len(n) == len(t)


def test_weighted_cap():
    has = np.zeros(10, bool)
    has[[6, 9]] = True
    np.testing.assert_array_equal(weighted_cap(has, 4, 1.0), np.arange(4))
    np.testing.assert_array_equal(weighted_cap(has, 20, 4.0), np.arange(10))      # within the cap: all, in order
    # w = 2: rank 6 -> 3 (ties by rank: 3 before 6), rank 9 -> 4.5; the cap keeps ranks 0, 1, 2, 3
    np.testing.assert_array_equal(weighted_cap(has, 4, 2.0), [0, 1, 2, 3])
    np.testing.assert_array_equal(weighted_cap(has, 5, 2.0), [0, 1, 2, 3, 6])
    np.testing.assert_array_equal(weighted_cap(has, 4, 4.0), [0, 1, 2, 6])         # 6 -> 1.5, 9 -> 2.25
    np.testing.assert_array_equal(weighted_cap(has, 5, 4.0), [0, 1, 2, 6, 9])
    rng = np.random.default_rng(1)
    h = rng.random(5000) < 0.1
    k1, k4 = weighted_cap(h, 1000, 1.0), weighted_cap(h, 1000, 4.0)
    assert h[k4].sum() > h[k1].sum() and len(k4) == 1000 and (np.diff(k4) > 0).all()


def _map_tuples(n=4000, seed=2):
    rng = np.random.default_rng(seed)
    tuples = np.sort(rng.choice(500, (n, 4)), axis=1)
    hashes = np.c_[rng.normal(0, 0.4, (n, 3)), rng.normal(5, 3, (n, 3))]     # crowded cells near the origin
    return tuples, hashes


def test_stop_list_weight():
    tuples, hashes = _map_tuples()
    spec = dict(rule='cap_random', drop=0.2)
    rows, info = select_map_tuples(tuples, hashes, spec, 0.8)
    # no tagged tuple: the weighted draw is the draw without the weight
    rows0, _ = select_map_tuples(tuples, hashes, {**spec, 'weight': 3.0}, 0.8, tagged=np.zeros(len(tuples), bool))
    np.testing.assert_array_equal(rows, rows0)
    tagged = (tuples % 7 == 0).any(1)
    rows2, info2 = select_map_tuples(tuples, hashes, {**spec, 'weight': 2.0}, 0.8, tagged=tagged)
    assert info2['removed'] == info['removed'] and info2['limit'] == info['limit']
    assert tagged[rows2].sum() > tagged[rows].sum()
    # w = 1 through the weighted keys keeps the order of stable_random (the path without the weight)
    z = stable_random(tuples)
    k1 = tag_weighted_keys(tuples, tagged, 1.0)
    np.testing.assert_array_equal(np.lexsort((z, k1)), np.argsort(z, kind='stable'))
    with pytest.raises(ValueError):
        select_map_tuples(tuples, hashes, {**spec, 'weight': 2.0}, 0.8)           # flags missing
    with pytest.raises(ValueError):
        select_map_tuples(tuples, hashes, dict(rule='drop_cells', drop=0.2, weight=2.0), 0.8, tagged=tagged)


def test_gpu_query_cap():
    torch = pytest.importorskip('torch')
    pytest.importorskip('cupy')
    if not torch.cuda.is_available():
        pytest.skip('no CUDA device')
    from ellipse_recog.core.types import EngineConfig
    from ellipse_recog.gpu import kernels as K
    from ellipse_recog.gpu import kernels_tri as KT
    from ellipse_recog.tuplehash.index import SpatialConfig
    rng = np.random.default_rng(4)
    n = 400
    x_np = np.c_[rng.uniform(0, 80, n), rng.uniform(-30, 30, n), rng.uniform(0, 5, n)]
    x = torch.as_tensor(x_np, device='cuda')
    tag_np = rng.random(n) < 0.1
    tag = torch.as_tensor(tag_np, device='cuda')
    qcfg = SpatialConfig(noise=0.1, hash_radius=0.8, fit_radius=0.5, verification_radius=0.8,
                         neighborhood_radius=25.0, min_span=4.0, max_span=40.0)
    tcfg = EngineConfig(take=8, extra=dict(tuple='triple_gravity'))
    cap = 512
    for name, fn, cfg, take, width in (('quads', K.pool, qcfg, None, 10), ('triples', KT.pool, tcfg, 8, 28)):
        ref, nref = fn(x, cfg, cap, take)
        same, nsame = fn(x, cfg, cap, take, tag, 1.0)                 # w = 1: the path without the option
        m = int(nref[0])
        assert m > cap, name
        assert int(nsame[0]) == m and torch.equal(ref[:cap], same[:cap])
        full, _ = fn(x, cfg, width * n, take)                          # the whole ranked pool
        full = full[:m].cpu().numpy()
        has = tag_np[full].any(1)
        for w in (2.0, 4.0):
            got, ng = fn(x, cfg, cap, take, tag, w)
            assert int(ng[0]) == m
            np.testing.assert_array_equal(got.cpu().numpy(), full[weighted_cap(has, cap, w)], err_msg=name)
        assert has[weighted_cap(has, cap, 4.0)].sum() > has[:cap].sum()
