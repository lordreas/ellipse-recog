"""Memory work of the quads (docs/scale_quads.md): no stored descriptor (the lookup recomputes it from the four map
objects, with a float32 pre-test), cells of 2 x and 1 x radius, and the compact pipeline, against the stored float32
descriptor and the frozen pipeline on a synthetic map; same candidates at the cap, same results."""
import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('cupy')
if not torch.cuda.is_available():
    pytest.skip('no CUDA device', allow_module_level=True)

from types import SimpleNamespace  # noqa: E402

from ellipse_recog.core.tuples import map_tuples  # noqa: E402
from ellipse_recog.core.types import EngineConfig  # noqa: E402
from ellipse_recog.gpu import kernels as K  # noqa: E402
from ellipse_recog.gpu.backend import Backend  # noqa: E402
from ellipse_recog.gpu.lookup_inplace import InplaceGrid, _launch, _module  # noqa: E402
from ellipse_recog.methods.ours_vote import VOTE_DEFAULTS  # noqa: E402
from ellipse_recog.tuplehash.descriptors import Descriptor  # noqa: E402
from ellipse_recog.tuplehash.index import SpatialConfig  # noqa: E402

OFFSET = np.array([2345.678, -1234.567, 3.0])
CFG = SpatialConfig(noise=0.1, hash_radius=0.8, fit_radius=0.5, verification_radius=0.8, neighborhood_radius=25.0,
                    min_span=4.0, max_span=40.0)


@pytest.fixture(scope='module')
def scene():
    rng = np.random.default_rng(3)
    n = 1500
    xyz = np.c_[rng.uniform(0, 400, n), rng.uniform(-25, 25, n), rng.uniform(-2, 6, n)] + OFFSET
    views = [np.flatnonzero(np.abs(xyz[:, 0] - OFFSET[0] - c) < 40) for c in range(0, 420, 20)]
    tuples, hashes = map_tuples(xyz, views, EngineConfig())
    center = OFFSET + np.array([200.0, 0.0, 0.0])
    near = np.flatnonzero(np.linalg.norm(xyz[:, :2] - center[:2], axis=1) < 50)
    near = near[rng.random(len(near)) < 0.7]
    a = 0.7
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    t = center + np.array([0.3, -0.2, 0.4])
    q = (xyz[near] - t) @ R + rng.normal(0, 0.04, (len(near), 3))
    return dict(xyz=xyz, tuples=tuples, hashes=hashes, q=np.concatenate([q, rng.uniform(-50, 50, (30, 3))]))


def _backend(sc, fmt, sub):
    xm = torch.as_tensor(sc['xyz'], dtype=torch.float64, device='cuda').contiguous() if fmt == 'none' else None
    lk = InplaceGrid(sc['hashes'], CFG.hash_radius, tuples=sc['tuples'], xm=xm, sub=sub, fmt=fmt)
    index = SimpleNamespace(xy=sc['xyz'], descriptor=Descriptor('frame', 3, 4), tuples=None, hashes=None)
    return Backend(index, CFG, cap=1024, lookup=lk)


def test_quad_descriptor_bits(scene):
    """The kernel arithmetic of the recomputed quad descriptor gives the stored float64 descriptor bit by bit (numpy's
    operation order), and the map quad rows are in canonical order."""
    m, _ = _module(6, 0, 4)
    xm = torch.as_tensor(scene['xyz'], dtype=torch.float64, device='cuda').contiguous()
    tt = torch.as_tensor(scene['tuples'].astype(np.int32), device='cuda').contiguous()
    out = torch.empty((len(tt), 6), dtype=torch.float64, device='cuda')
    _launch(m.get_function('ip_quad_desc64'), (len(tt) + 255) // 256, 256, xm, tt, np.int64(len(tt)), out)
    np.testing.assert_array_equal(out.cpu().numpy().view(np.int64), scene['hashes'].view(np.int64))
    _, order, _ = Descriptor('frame', 3, 4).canonical(scene['xyz'][scene['tuples']])
    assert np.all(order == np.arange(4))


@pytest.mark.parametrize('sub', [False, True])
def test_none_same_candidates(scene, sub):
    """Without stored descriptors: the same candidates (in the same layout) and twin masks as with float32 storage,
    at caps inside a bucket; probes at the border of the radius (pre-test margins) included."""
    a, b = _backend(scene, 'f32', sub), _backend(scene, 'none', sub)
    x = a.upload(scene['q'])
    pool, ntup = a.pool(x)
    h, good = a.descriptors(x, pool, ntup)
    # extra probes: map descriptors moved by 0.795-0.805 (the radius is 0.8) in random directions
    rng = np.random.default_rng(1)
    rows = rng.choice(len(scene['hashes']), 3000)
    d = rng.normal(size=(len(rows), 6))
    d *= rng.uniform(0.795, 0.805, (len(rows), 1)) / np.linalg.norm(d, axis=1, keepdims=True)
    hb = torch.as_tensor(scene['hashes'][rows] + d, device='cuda')
    for hh, gg in ((h, good), (hb, torch.ones(len(hb), dtype=torch.uint8, device='cuda'))):
        _, n_all = a.lookup.candidates(hh, gg, None)
        assert n_all > 300
        for cap in (None, n_all // 3, n_all // 3 + 7):
            ca, na, ta = a.lookup.candidates(hh, gg, cap, nper=24, aux=True)
            cb, nb, tb = b.lookup.candidates(hh, gg, cap, nper=24, aux=True)
            assert na == nb == n_all
            ka, kb = ca.cpu().numpy(), cb.cpu().numpy()
            oa, ob = np.argsort(ka), np.argsort(kb)
            np.testing.assert_array_equal(ka[oa], kb[ob])
            np.testing.assert_array_equal(ta.cpu().numpy()[oa], tb.cpu().numpy()[ob])


@pytest.mark.parametrize('sub', [False, True])
@pytest.mark.parametrize('cap', [400_000, 300, 123])
def test_compact_same_result(scene, sub, cap):
    """The compact pipeline (8-byte candidates, sparse vote table, members from the keys, hash table of the pooled
    pairs) gives the result of run_vote with the stored descriptor at the same cap (0 = no cap)."""
    vote = {**VOTE_DEFAULTS, 'max_candidates': cap}
    ref, new = _backend(scene, 'f32', sub), _backend(scene, 'none', sub)
    q = scene['q']
    for j, qq in enumerate((q, q[::2], q[: len(q) // 2])):
        a, b = ref.run_vote(qq, vote), new.run_vote_compact(qq, vote)
        if j == 0 and cap < 400_000:
            assert a['candidates'] > cap                         # the cap cuts inside the candidates
        for k in ('candidates', 'fits', 'groups', 'tuples', 'probes'):
            assert a[k] == b[k], k
        assert a['groups'] > 0
        for k in ('votes', 'count', 'pairs'):
            np.testing.assert_array_equal(a[k], b[k])
        for k in ('R', 't', 'R_pool', 't_pool'):
            np.testing.assert_allclose(a[k], b[k], rtol=0, atol=1e-9)
        c = new.run_vote_compact(qq, vote, member_cap=1)       # member buffer too small: the query is repeated
        assert c.get('repeated') == 1
        np.testing.assert_array_equal(c['count'], b['count'])
        np.testing.assert_array_equal(c['votes'], b['votes'])
    if cap == 400_000:                                          # no cap: the same as a cap above all pairs
        b0 = new.run_vote_compact(q, {**vote, 'max_candidates': 0})
        np.testing.assert_array_equal(b0['votes'], new.run_vote_compact(q, vote)['votes'])


def test_compact_fit_bits(scene):
    """The fit of the compact kernels is the fit of fit_pairs (same compiled module and code): same R, t bit by bit."""
    be = _backend(scene, 'none', True)
    x = be.upload(scene['q'])
    pool, ntup = be.pool(x)
    h, good = be.descriptors(x, pool, ntup)
    cand, _ = be.lookup.candidates(h, good, None)
    Rt, _, cnt = K.fit_pairs(cand, pool, x, be.mtuples, be.xm, CFG.fit_radius)
    Rt2, ok = K.q2_fit_rt(cand, pool, x, be.tup, be.xm, CFG.fit_radius)
    np.testing.assert_array_equal(Rt.cpu().numpy().view(np.int64), Rt2.cpu().numpy().view(np.int64))
    np.testing.assert_array_equal(cnt.cpu().numpy(), ok.cpu().numpy())
    be.lookup.pack(np.random.default_rng(2).permutation(len(scene['xyz'])), limit=300)   # 8-byte quads, side table
    assert 0 < be.lookup.n_exceptions < len(scene['tuples'])
    Rt3, ok3 = K.q2_fit_rt(cand, pool, x, be.lookup.tup, be.xm, CFG.fit_radius)
    np.testing.assert_array_equal(Rt.cpu().numpy().view(np.int64), Rt3.cpu().numpy().view(np.int64))
    np.testing.assert_array_equal(cnt.cpu().numpy(), ok3.cpu().numpy())


def test_compact_twins_counted_once():
    """The distinct-pair rule with twins: a map of near-symmetric quads (two copies of each object a few mm apart) makes
    several orderings of a query quad hit the same map quad; votes and groups equal those of run_vote."""
    rng = np.random.default_rng(5)
    base = np.c_[rng.uniform(0, 200, 300), rng.uniform(-15, 15, 300), rng.uniform(-1, 4, 300)]
    sq = np.array([[0, 0, 0], [6, 0, 0], [6, 6, 0], [0, 6, 0.0]])             # squares: symmetric quads
    squares = np.concatenate([sq + np.array([20.0 * k, -10, 1]) for k in range(10)])
    xyz = np.concatenate([base, squares]) + OFFSET
    views = [np.flatnonzero(np.abs(xyz[:, 0] - OFFSET[0] - c) < 40) for c in range(0, 220, 20)]
    tuples, hashes = map_tuples(xyz, views, EngineConfig())
    sc = dict(xyz=xyz, tuples=tuples, hashes=hashes)
    ref, new = _backend(sc, 'f32', True), _backend(sc, 'none', True)
    vote = dict(VOTE_DEFAULTS)
    c = OFFSET + np.array([100.0, 0, 0])
    q = xyz[np.linalg.norm(xyz[:, :2] - c[:2], axis=1) < 45] - c
    x = new.upload(q)
    pool, ntup = new.pool(x)
    h, good = new.descriptors(x, pool, ntup)
    _, _, tw = new.lookup.candidates(h, good, None, nper=24, aux=True)
    assert int((tw != 0).sum()) > 0                            # twins exist
    a, b = ref.run_vote(q, vote), new.run_vote_compact(q, vote)
    assert a['groups'] == b['groups'] and a['fits'] == b['fits']
    for k in ('votes', 'count', 'pairs'):
        np.testing.assert_array_equal(a[k], b[k])
    np.testing.assert_allclose(a['t'], b['t'], rtol=0, atol=1e-9)


@pytest.mark.parametrize('fmt', ['f32', 'none'])
@pytest.mark.parametrize('sub', [False, True])
def test_cap_keeps_reference_pairs(scene, sub, fmt):
    """At a cap inside the pairs, the kept quad candidates are the first pairs of torch_ops.HashGrid.query (the
    engine's order: probe, cell offset, map row); with cells of 1 x radius the straddling bucket is sorted by the
    original row, recomputed from the four object indices (lexicographic map order)."""
    from ellipse_recog.gpu.torch_ops import HashGrid
    be = _backend(scene, 'f32', sub)
    x = be.upload(scene['q'])
    pool, ntup = be.pool(x)
    h, good = be.descriptors(x, pool, ntup)
    slot = torch.nonzero(good).squeeze(1)
    qrow, mrow = HashGrid(scene['hashes'], CFG.hash_radius).query(h[slot].float())
    ref = list(zip(slot[qrow].tolist(), mrow.tolist()))
    xm = torch.as_tensor(scene['xyz'], dtype=torch.float64, device='cuda').contiguous() if fmt == 'none' else None
    lk = InplaceGrid(scene['hashes'], CFG.hash_radius, tuples=scene['tuples'], xm=xm, sub=sub, fmt=fmt, keep_layout=True)
    assert lk.orig is None                                     # no stored row array (lexicographic, stable)
    for cap in (len(ref) // 4 + 3, len(ref) // 2 + 1, len(ref) - 5):
        cand, n_all = lk.candidates(h, good, cap)
        assert n_all == len(ref)
        got = set(zip((cand >> 32).tolist(), lk.layout[(cand & 0xffffffff).cpu().numpy()].tolist()))
        assert got == set(ref[:cap]) and len(cand) == cap


@pytest.mark.parametrize('sub', [False, True])
def test_packed_quads_same_result(scene, sub):
    """8-byte map quads (25-bit anchor and three 13-bit offsets in another object order, a side table for the rest)
    give the candidates, twin masks and results of the plain quads (compact pipeline, caps inside the candidates)."""
    n = len(scene['xyz'])
    ref = _backend(scene, 'none', sub)
    news = []
    for order, limit in ((np.argsort(scene['xyz'][:, 0], kind='stable'), 4095),     # objects along x
                         (np.random.default_rng(0).permutation(n), 300)):          # many quads in the side table
        xm = torch.as_tensor(scene['xyz'], dtype=torch.float64, device='cuda').contiguous()
        lk = InplaceGrid(scene['hashes'], CFG.hash_radius, tuples=scene['tuples'], xm=xm, sub=sub, fmt='none')
        lk.pack(order, limit=limit)
        assert lk.mtup is None and lk.pk.element_size() * lk.pk.numel() == 8 * len(scene['tuples'])
        index = SimpleNamespace(xy=scene['xyz'], descriptor=Descriptor('frame', 3, 4), tuples=None, hashes=None)
        news.append(Backend(index, CFG, cap=1024, lookup=lk))
    assert news[1].lookup.n_exceptions > 0
    with pytest.raises(ValueError):
        news[0].run_vote(scene['q'], dict(VOTE_DEFAULTS))
    x = ref.upload(scene['q'])
    pool, ntup = ref.pool(x)
    h, good = ref.descriptors(x, pool, ntup)
    _, n_all = ref.lookup.candidates(h, good, None)
    for cap in (400_000, n_all // 3 + 1):
        ca, _, ta = ref.lookup.candidates(h, good, cap, nper=24, aux=True)
        vote = {**VOTE_DEFAULTS, 'max_candidates': cap}
        a = ref.run_vote_compact(scene['q'], vote)
        for new in news:
            cb, _, tb = new.lookup.candidates(h, good, cap, nper=24, aux=True)
            np.testing.assert_array_equal(ca.cpu().numpy(), cb.cpu().numpy())
            np.testing.assert_array_equal(ta.cpu().numpy(), tb.cpu().numpy())
            b = new.run_vote_compact(scene['q'], vote)
            for k in ('candidates', 'fits', 'groups', 'members'):
                assert a[k] == b[k], k
            for k in ('votes', 'count', 'pairs'):
                np.testing.assert_array_equal(a[k], b[k])
            np.testing.assert_allclose(a['t'], b['t'], rtol=0, atol=1e-9)
