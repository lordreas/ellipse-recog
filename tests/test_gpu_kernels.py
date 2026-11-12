"""Custom CUDA kernels of the batch back-end against the processor code, stage by stage (synthetic map)."""
import math

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('cupy')
if not torch.cuda.is_available():
    pytest.skip('no CUDA device', allow_module_level=True)

from scipy.spatial import cKDTree  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from ellipse_recog.gpu import backend as B  # noqa: E402
from ellipse_recog.gpu import kernels as K  # noqa: E402
from ellipse_recog.methods.ours import _RecordingVerifier  # noqa: E402
from ellipse_recog.tuplehash.descriptors import Descriptor  # noqa: E402
from ellipse_recog.tuplehash.index import SpatialConfig, SpatialIndex, fit_rigid  # noqa: E402

CFG = SpatialConfig(noise=0.1, hash_radius=0.8, fit_radius=0.5, verification_radius=0.8, neighborhood_radius=25.0,
                    min_span=4.0, max_span=40.0, min_extra=4, min_fraction=0.15)
OFFSET = np.array([2345.678, -1234.567, 3.0])      # map coordinates of several kilometres


@pytest.fixture(scope='module')
def scene():
    rng = np.random.default_rng(7)
    n = 2500
    xyz = np.c_[rng.uniform(0, 500, n), rng.uniform(-30, 30, n), rng.uniform(-2, 6, n)] + OFFSET
    desc = Descriptor('frame', 3, 4)
    index = SpatialIndex.build(xyz, np.zeros((n, 1)), desc, CFG, 'geometry', record_bytes_per_point=4000)
    # query: map objects within 60 m of a point, in a sensor frame, with noise, 60% kept, plus clutter
    center = OFFSET + np.array([250.0, 0.0, 0.0])
    near = np.flatnonzero(np.linalg.norm(xyz[:, :2] - center[:2], axis=1) < 60)
    near = near[rng.random(len(near)) < 0.6]
    R = Rotation.from_euler('xyz', [0.02, -0.01, 1.1]).as_matrix()
    t = center + np.array([0.3, -0.2, 1.5])
    local = (xyz[near] - t) @ R + rng.normal(0, 0.05, (len(near), 3))     # x_map = R x + t
    clutter = rng.uniform(-60, 60, (40, 3)) * np.array([1, 1, 0.05])
    q = np.concatenate([local, clutter])
    return dict(index=index, desc=desc, q=q, R=R, t=t, backend=B.Backend(index, CFG, cap=1024))


def _pipeline(s):
    """Processor reference of stages 1-4."""
    index, desc, q = s['index'], s['desc'], s['q']
    pool = B.processor_pool(q, desc, CFG, 1024)
    h, slot = B.processor_descriptors(q, pool, desc, CFG.noise)
    keys = B.processor_pairs(index.tree, h, slot, CFG.hash_radius)
    qv, mv = B.processor_vertices(keys, pool, index.tuples)
    R, t, rms = B.processor_fit(q, index.xy, qv, mv)
    return pool, h, slot, keys, qv, mv, R, t, rms


def test_stages_match_processor_code(scene):
    be, q = scene['backend'], scene['q']
    pool, h, slot, keys, qv, mv, R, t, rms = _pipeline(scene)
    assert len(keys) > 100
    x = torch.as_tensor(q, device='cuda')
    # 1. tuples: same rows in the same order
    gpool, nt = be.pool(x)
    T = int(nt.item())
    assert T == len(pool) or (T > 1024 and len(pool) == 1024)
    np.testing.assert_array_equal(gpool[:len(pool)].cpu().numpy(), pool)
    # 2. orderings and descriptors
    gh, good = be.descriptors(x, gpool, nt)
    gslot = torch.nonzero(good).squeeze(1).cpu().numpy()
    np.testing.assert_array_equal(gslot, slot)
    np.testing.assert_allclose(gh.cpu().numpy()[gslot], h, rtol=0, atol=1e-11)
    # 3. lookup: identical pair set
    gkeys = be.pairs(gh, good)
    np.testing.assert_array_equal(gkeys.cpu().numpy(), keys)
    # 4. fits
    Rt, grms, count = be.fit(x, gpool, gkeys)
    Rt = Rt.cpu().numpy()
    assert np.abs(Rt[:, :9].reshape(-1, 3, 3) - R).max() < 1e-9
    assert np.abs(Rt[:, 9:] - t).max() < 1e-7
    np.testing.assert_array_equal(count.cpu().numpy() >= 0, rms <= CFG.fit_radius)
    # 5. counts, separate and fused kernels
    keep = rms <= CFG.fit_radius
    ref = B.processor_counts(scene['index'].map_tree, len(scene['index'].xy), q, R[keep], t[keep], qv[keep], mv[keep],
                             CFG.verification_radius)
    sep = be.counts(x, gpool, gkeys, torch.as_tensor(Rt, device='cuda'), count).cpu().numpy()
    np.testing.assert_array_equal(sep[keep], ref)
    _, _, fused = be.fit_count(x, gpool, gkeys)
    np.testing.assert_array_equal(fused.cpu().numpy()[keep], ref)
    assert ref.max() >= 20                                  # the true pose is among the candidates
    # 6. votes
    vk = K.vote_keys(torch.as_tensor(Rt, device='cuda'), count, 3.0, math.radians(10), 0.0).cpu().numpy()
    np.testing.assert_array_equal(vk[keep], B.processor_vote_keys(t[keep], R[keep]))


def test_lookup_interface(scene):
    """The built-in grid answers the exchangeable interface like ``cKDTree.query_ball_point``."""
    be = scene['backend']
    _, h, _, _, _, _, _, _, _ = _pipeline(scene)
    qrow, mrow = be.lookup.query(torch.as_tensor(h, device='cuda'))
    got = np.sort((qrow.cpu().numpy() << 32) | mrow.cpu().numpy())
    hits = scene['index'].tree.query_ball_point(h, CFG.hash_radius)
    want = np.sort(np.concatenate([(np.full(len(v), i, np.int64) << 32) | np.asarray(v, np.int64)
                                   for i, v in enumerate(hits)]))
    np.testing.assert_array_equal(got, want)


def test_run_and_decision(scene):
    """Whole back-end: best candidates by count, then the acceptance test of ``ours`` finds the true pose."""
    be, q = scene['backend'], scene['q']
    out = be.run(q, top=8)
    pool, h, slot, keys, qv, mv, R, t, rms = _pipeline(scene)
    keep = np.flatnonzero(rms <= CFG.fit_radius)
    ref = B.processor_counts(scene['index'].map_tree, len(scene['index'].xy), q, R[keep], t[keep], qv[keep], mv[keep],
                             CFG.verification_radius)
    order = keep[np.lexsort((keep, -ref))][:8]                         # count descending, canonical order
    np.testing.assert_array_equal(out.top_index, order)
    assert out.n_pairs == len(keys) and out.n_fits == len(keep) and out.n_probes == len(h)
    verifier = _RecordingVerifier(scene['index'], q, CFG, density=0.05, p_hit=0.6, refit=True, polish=6)
    pred, tried = B.decide_top_count(out, verifier, CFG, 8)
    assert pred is not None and tried >= 1
    assert np.linalg.norm(pred['translation'] - scene['t']) < 0.2
    # the PyTorch implementation ranks the same best candidate
    tor = B.Backend(scene['index'], CFG, cap=1024, impl='torch').run(q, top=8)
    assert tor.top_index[0] == out.top_index[0]


def test_fit_small_eigen_gap():
    """Four-point fits whose two largest eigenvalues of Horn's matrix are close (the adjugate alone is off by
    about 1e-6 there): agreement with ``fit_rigid`` after inverse iteration."""
    rng = np.random.default_rng(3)
    S = rng.normal(0, 8, (2000, 4, 3))
    mirror = np.diag([1.0, 1.0, -1.0])
    R0 = Rotation.random(2000, random_state=4).as_matrix()
    # near-reflections: the best proper rotation is poorly separated
    T = np.einsum('nij,nkj->nki', R0 @ mirror, S) + rng.normal(0, 0.3, (2000, 4, 3)) + OFFSET
    R, t, rms = fit_rigid(S, T)
    q = S.reshape(-1, 3)
    xm = T.reshape(-1, 3)
    n = len(S)
    pool = torch.as_tensor(np.arange(4 * n, dtype=np.int32).reshape(n, 4), device='cuda')
    keys = torch.as_tensor((np.arange(n, dtype=np.int64) * 24) << 32 | np.arange(n), device='cuda')   # ordering 0
    mt = torch.as_tensor(np.arange(4 * n, dtype=np.int32).reshape(n, 4), device='cuda')
    Rt, grms, _ = K.fit_pairs(keys, pool, torch.as_tensor(q, device='cuda'), mt, torch.as_tensor(xm, device='cuda'), 1e9)
    Rt = Rt.cpu().numpy()
    assert np.abs(Rt[:, :9].reshape(-1, 3, 3) - R).max() < 1e-9
    np.testing.assert_allclose(grms.cpu().numpy(), rms, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize('spec', ['grid_hash:cell=1', 'kdtree'])
def test_exchangeable_lookup(scene, spec):
    """A lookup of ``gpu/lookup_*.py`` in the pipeline (``make_lookup``, float64 filter): same pairs as the processor."""
    try:
        lookup = B.make_lookup(spec, scene['index'].hashes, CFG.hash_radius)
    except ImportError:
        pytest.skip('lookup module not present')
    _, _, _, keys, _, _, _, _, _ = _pipeline(scene)
    be = B.Backend(scene['index'], CFG, cap=1024, lookup=lookup)
    x = torch.as_tensor(scene['q'], device='cuda')
    pool, nt = be.pool(x)
    h, good = be.descriptors(x, pool, nt)
    np.testing.assert_array_equal(be.pairs(h, good).cpu().numpy(), keys)
    out = be.run(scene['q'], top=8)
    assert out.n_pairs == len(keys)


def test_wide_pool_rule(scene):
    """Query tuples of ``wide_pool`` (3 of the 5 nearest, squared-distance test): same tuples and order."""
    q = scene['q']
    want = B.processor_pool(q, scene['desc'], CFG, 1024, take=5)
    got, nt = B.Backend(scene['index'], CFG, cap=1024, take=5).pool(torch.as_tensor(q, device='cuda'))
    np.testing.assert_array_equal(got[:len(want)].cpu().numpy(), want)
    assert min(int(nt.item()), 1024) == len(want)


@pytest.mark.parametrize('reference_lookup,fused_votes,no_wait', [(False, True, True), (True, True, True),
                                                                    (False, True, False), (False, False, False)])
def test_vote_decision_matches_ours_vote(scene, reference_lookup, fused_votes, no_wait):
    """``Backend.run_vote`` against the torch reference ``ours_vote.VoteFirst``: same counters, groups, votes,
    pooled pairs, counts and decision; poses within 1e-9 (with the reference's lookup plugged in, or the
    built-in float64 grid)."""
    from ellipse_recog.methods.ours import _map_rule_pool
    from ellipse_recog.methods.ours_vote import VOTE_DEFAULTS, VoteFirst, decide
    index, q = scene['index'], scene['q']
    ref_engine = VoteFirst(index, CFG, **VOTE_DEFAULTS)
    ref = ref_engine.run(q, _map_rule_pool(1024, None)(q, None, scene['desc'], CFG, 'geometry'))
    lookup = ref_engine.grid if reference_lookup else None
    be = B.Backend(index, CFG, cap=1024, lookup=lookup, lookup_chunk=512)
    be.fused_votes, be.no_kept_wait = fused_votes, no_wait
    got = be.run_vote(q, VOTE_DEFAULTS)
    for k in ('tuples', 'probes', 'candidates', 'fits', 'groups'):
        assert got[k] == ref[k], k
    assert ref['groups'] > 0
    for k in ('votes', 'pairs', 'count'):
        np.testing.assert_array_equal(got[k], ref[k])
    np.testing.assert_allclose(got['R'], ref['R'], rtol=0, atol=1e-9)
    np.testing.assert_allclose(got['t'], ref['t'], rtol=0, atol=1e-9)
    np.testing.assert_allclose(got['R_pool'], ref['R_pool'], rtol=0, atol=1e-9)
    best, score = decide(got, VOTE_DEFAULTS)
    assert best is not None and best == decide(ref, VOTE_DEFAULTS)[0]
    assert np.linalg.norm(got['t'][best] - scene['t']) < 0.2
    sel = got['match_pose'] == best
    rs = ref['match_pose'] == best
    assert set(zip(got['match_q'][sel], got['match_m'][sel])) == set(zip(ref['match_q'][rs], ref['match_m'][rs]))


@pytest.mark.parametrize('spec', ['grid', 'grid_sorted:cell=1'])
def test_vote_cap_keeps_the_reference_order(scene, spec):
    """Above ``max_candidates`` the kept candidates are the first ones in the order of torch_ops.HashGrid.query,
    with the built-in grid and with another lookup (order keys recomputed)."""
    from ellipse_recog.methods.ours import _map_rule_pool
    from ellipse_recog.methods.ours_vote import VOTE_DEFAULTS, VoteFirst
    index, q = scene['index'], scene['q']
    vote = {**VOTE_DEFAULTS, 'max_candidates': 100}
    ref = VoteFirst(index, CFG, **vote).run(q, _map_rule_pool(1024, None)(q, None, scene['desc'], CFG, 'geometry'))
    got = B.Backend(index, CFG, cap=1024, lookup=B.make_lookup(spec, index.hashes, CFG.hash_radius)).run_vote(q, vote)
    assert got['candidates'] == ref['candidates'] > 100 and got['fits'] == ref['fits'] == 100
    for k in ('votes', 'pairs', 'count'):
        np.testing.assert_array_equal(got[k], ref[k])


def test_vote_without_any_fit_passing_the_gate(scene):
    """All candidates fail the residual gate: no groups, no answer (both vote paths)."""
    from dataclasses import replace
    from ellipse_recog.methods.ours_vote import VOTE_DEFAULTS, decide
    cfg = replace(CFG, fit_radius=1e-9)
    for no_wait in (True, False):
        be = B.Backend(scene['index'], cfg, cap=1024)
        be.no_kept_wait = no_wait
        got = be.run_vote(scene['q'], VOTE_DEFAULTS)
        assert got['candidates'] > 0 and got['fits'] == 0 and got['groups'] == 0
        assert decide(got, VOTE_DEFAULTS)[0] is None
