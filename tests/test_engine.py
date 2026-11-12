"""The shared matching engine (core/engine.py): stage equality with tuplehash and vote_ops, and synthetic
place recognition in 3D and 2D, with the vote spaces and the scale options."""
import math
from itertools import permutations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

torch = pytest.importorskip('torch')
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')

from ellipse_recog.core.types import EngineConfig, LandmarkSet  # noqa: E402


def _scene(dim=3, n=4000, size=600.0, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, size, (n, dim))
    if dim == 3:
        x[:, 2] = rng.uniform(0, 6, n)
    return x


def _query(x, center, radius=60.0, seed=1, yaw=None, tilt=0.0, scale=1.0, noise=0.05, keep=0.8, clutter=10):
    """Query landmarks around ``center`` in a query frame; returns the points and the true pose
    (p_map = s R p_query + t)."""
    rng = np.random.default_rng(seed)
    d = x.shape[1]
    sel = np.flatnonzero(np.linalg.norm(x[:, :2] - center[:2], axis=1) < radius)
    sel = sel[rng.random(len(sel)) < keep]
    p = x[sel] + rng.normal(0, noise, (len(sel), d))
    lo, hi = p.min(0), p.max(0)
    p = np.vstack([p, rng.uniform(lo, hi, (clutter, d))])
    a = rng.uniform(-np.pi, np.pi) if yaw is None else yaw
    if d == 3:
        R = Rotation.from_euler('zyx', [a, tilt, -tilt / 2]).as_matrix()
    else:
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    t = center.copy()
    q = (p - t) @ R / scale                                     # p = s R q + t
    return q, R, t


def _angle(A, B):
    d = A.shape[0]
    c = np.trace(A.T @ B)
    c = (c - 1) / 2 if d == 3 else c / 2
    return math.degrees(math.acos(np.clip(c, -1, 1)))


# ---- stages -------------------------------------------------------------------------------------------
def test_quad_variants_equal_tuplehash():
    from ellipse_recog.core.tuples import quad_variants
    from ellipse_recog.gpu.torch_ops import ORD
    from ellipse_recog.tuplehash.descriptors import Descriptor
    rng = np.random.default_rng(3)
    desc = Descriptor('astrometry', 2, 4)
    P = rng.uniform(0, 20, (50, 4, 2))
    P[:5, 1] = P[:5, 0] + [10, 0]                                # near-tied diagonals
    P[:5, 3] = P[:5, 2] + [0, 10.01]
    h, ab, ti, oi = quad_variants(torch.as_tensor(P, device='cuda'), 0.1)
    ords = ORD.cpu().numpy()
    for k in range(len(P)):
        ref_h, ref_o = desc.variants(P[k], 0.1)
        got = {tuple(ords[o]): (hh, a) for o, hh, a, tt in zip(oi.cpu().numpy(), h.cpu().numpy(), ab.cpu().numpy(),
                                                              ti.cpu().numpy()) if tt == k}
        assert set(got) == {tuple(o) for o in ref_o}
        for o, rh in zip(ref_o, ref_h):
            hh, a = got[tuple(o)]
            assert np.allclose(np.r_[a, hh], rh, atol=1e-9)


def test_reach_grid_equals_brute_force():
    from ellipse_recog.core.lookup import ReachGrid
    rng = np.random.default_rng(4)
    H = rng.normal(0, 1, (5000, 5))
    q = rng.normal(0, 1, (300, 5))
    r = rng.uniform(0.05, 0.9, 300)
    g = ReachGrid(H, 0.4)
    qr, mr = g.query(torch.as_tensor(q, device='cuda'), torch.as_tensor(r, device='cuda'))
    got = set(zip(qr.cpu().tolist(), mr.cpu().tolist()))
    d = np.linalg.norm(q[:, None].astype(np.float32) - H[None].astype(np.float32), axis=-1)
    ref = set(zip(*np.nonzero(d <= r[:, None].astype(np.float32))))
    ref = {(int(a), int(b)) for a, b in ref}
    assert len(got ^ ref) <= 2                                   # float32 ties at the radius only
    assert len(got) > 100


def test_generic_bins_equal_vote_ops_in_the_plane():
    from ellipse_recog.core.votes import bin_votes, select_bins
    from ellipse_recog.gpu import vote_ops as V
    rng = np.random.default_rng(5)
    H = 4000
    t = torch.as_tensor(np.r_[rng.uniform(-100, 100, (H - 300, 3)), rng.normal(20, 0.5, (300, 3))], device='cuda')
    yaw = torch.as_tensor(np.r_[rng.uniform(-np.pi, np.pi, H - 300), rng.normal(1.0, 0.03, 300)], device='cuda')
    pair = torch.as_tensor(rng.integers(0, 3000, H), device='cuda')
    step = math.radians(10)
    ref = [V.distinct_votes(t, yaw, pair, 3.0, step, s) for s in (0.0, 0.5)]
    gid_ref, v_ref = V.select_groups(ref, 8, 3.0, step)
    c = torch.stack([t[:, 0], t[:, 1], yaw], 1)
    mine = [bin_votes(c, [3.0, 3.0, step], [False, False, True], s, pair) for s in (0.0, 0.5)]
    gid, v = select_bins(mine, 8, [3.0, 3.0, step], [False, False, True])
    assert torch.equal(v, v_ref)
    # same member sets per group (bin ids may differ between equal-vote bins only)
    assert int(v[0]) >= 250
    assert torch.equal(gid == 0, gid_ref == 0)


def test_map_tuples_from_views_equal_keyframe_index():
    from ellipse_recog.core.tuples import descriptor, map_tuples, spatial_config
    from ellipse_recog.methods.ours import keyframe_index
    x = _scene(n=1500, size=300)
    rng = np.random.default_rng(6)
    views = [np.flatnonzero(np.linalg.norm(x[:, :2] - c, axis=1) < 60) for c in rng.uniform(0, 300, (12, 2))]

    class Rec:                                               # the fields keyframe_index reads
        xyz = x
        obs_kf = np.repeat(np.arange(len(views)), [len(v) for v in views])
        obs_owner = np.concatenate(views)

        def __len__(self):
            return len(x)

    cfg = EngineConfig()
    tup, h = map_tuples(x, views, cfg)
    ref = keyframe_index(Rec(), np.zeros((len(x), 1)), descriptor(cfg), spatial_config(cfg), 10 ** 9)
    assert np.array_equal(tup, ref.tuples) and np.allclose(h, ref.hashes)


# ---- synthetic place recognition ------------------------------------------------------------------------
@pytest.fixture(scope='module')
def scene3():
    from ellipse_recog.core.engine import Engine
    x = _scene(3)
    return x, Engine(LandmarkSet(x), EngineConfig(extra=dict(keep_votes=True)))


@pytest.mark.parametrize('dof', ['planar', 'gravity', 'full'])
def test_engine_3d_finds_the_pose(scene3, dof):
    from ellipse_recog.core.engine import Engine
    x, eng = scene3
    if dof != 'planar':
        eng = Engine(eng.map, EngineConfig(vote_dof=dof), tuples=eng.map_tuples, hashes=eng.map_hashes)
    q, R, t = _query(x, np.array([300.0, 300.0, 0.0]), tilt=0.05 if dof != 'gravity' else 0.0)
    res = eng.localize(LandmarkSet(q))
    assert res.accepted, res.stats
    assert _angle(res.R, R) < 0.5 and np.linalg.norm(res.t - t) < 0.3
    assert res.count >= 60 and len(res.matches) == res.count
    assert res.groups['count'][0] == res.count


def test_engine_full_needs_no_vertical(scene3):
    """A query frame turned by 90 degrees about a horizontal axis: 'full' still finds it."""
    from ellipse_recog.core.engine import Engine
    x, eng = scene3
    eng = Engine(eng.map, EngineConfig(vote_dof='full'), tuples=eng.map_tuples, hashes=eng.map_hashes)
    q, R, t = _query(x, np.array([250.0, 350.0, 0.0]), tilt=0.0, seed=2)
    Rx = Rotation.from_euler('x', 90, degrees=True).as_matrix()
    res = eng.localize(LandmarkSet(q @ Rx.T))                    # q' = Rx q, p = R Rx^T q' + t
    assert res.accepted
    assert _angle(res.R, R @ Rx.T) < 0.5 and np.linalg.norm(res.t - t) < 0.3


def test_engine_rejects_a_query_from_elsewhere(scene3):
    x, eng = scene3
    other = _scene(3, seed=9)
    q, _, _ = _query(other, np.array([300.0, 300.0, 0.0]), seed=3)
    res = eng.localize(LandmarkSet(q))
    assert not res.accepted and res.R is None


def test_engine_votes_and_groups_payload(scene3):
    x, eng = scene3
    q, R, t = _query(x, np.array([200.0, 200.0, 0.0]), seed=4)
    res = eng.localize(LandmarkSet(q))
    v = res.votes
    H = len(v['t'])
    assert H == res.stats['fits'] and v['R'].shape == (H, 3, 3) and v['group'].shape == (H,)
    assert (v['group'] == 0).sum() > 0
    assert np.linalg.norm(np.median(v['t'][v['group'] == 0], 0) - t) < 3.0
    assert len(res.groups['votes']) == res.stats['groups']


def test_engine_save_load_round_trip(scene3, tmp_path):
    from ellipse_recog.core.engine import Engine
    x, eng = scene3
    eng.save(tmp_path / 'e.npz')
    e2 = Engine.load(tmp_path / 'e.npz')
    assert np.array_equal(e2.map_tuples, eng.map_tuples)
    q, _, _ = _query(x, np.array([400.0, 200.0, 0.0]), seed=5)
    a, b = eng.localize(LandmarkSet(q)), e2.localize(LandmarkSet(q))
    assert a.accepted == b.accepted and np.allclose(a.t, b.t)
    with pytest.raises(ValueError):
        Engine.load(tmp_path / 'e.npz', EngineConfig(take=6))


def test_engine_2d_finds_the_pose():
    from ellipse_recog.core.engine import Engine
    x = _scene(2)
    eng = Engine(LandmarkSet(x), EngineConfig(dim=2, extra=dict(quad_unit=20.0)))
    q, R, t = _query(x, np.array([300.0, 300.0]), seed=6)
    res = eng.localize(LandmarkSet(q))
    assert res.accepted
    assert _angle(res.R, R) < 0.5 and np.linalg.norm(res.t - t) < 0.3
    other = _scene(2, seed=9)
    q2, _, _ = _query(other, np.array([300.0, 300.0]), seed=7)
    assert not eng.localize(LandmarkSet(q2)).accepted


@pytest.mark.parametrize('dim', [3, 2])
def test_engine_scale(dim):
    from ellipse_recog.core.engine import Engine
    x = _scene(dim)
    eng = Engine(LandmarkSet(x), EngineConfig(dim=dim, scale='normalised', vote_scale=True, hash_radius=0.4))
    c = np.array([300.0, 300.0, 0.0])[:dim]
    q, R, t = _query(x, c, seed=8, scale=1.15)
    res = eng.localize(LandmarkSet(q))
    assert res.accepted
    assert abs(res.s - 1.15) < 0.01 and _angle(res.R, R) < 0.5 and np.linalg.norm(res.t - t) < 0.3


def test_prob_hooks_raise_until_delivered(scene3):
    import importlib.util
    from ellipse_recog.core.engine import Engine
    x, eng = scene3
    if importlib.util.find_spec('ellipse_recog.core.uncertainty') is not None:
        pytest.skip('core/uncertainty.py exists')
    e = Engine(eng.map, EngineConfig(gate='covariance'), tuples=eng.map_tuples, hashes=eng.map_hashes)
    q, _, _ = _query(x, np.array([300.0, 300.0, 0.0]))
    with pytest.raises(NotImplementedError):
        e.localize(LandmarkSet(q))


def test_engine_prob_hooks_run(scene3):
    """Covariance gate, weighted votes and the likelihood decision (core/uncertainty.py, core/decision.py)."""
    import importlib.util
    from ellipse_recog.core.engine import Engine
    if importlib.util.find_spec('ellipse_recog.core.uncertainty') is None or \
            importlib.util.find_spec('ellipse_recog.core.decision') is None:
        pytest.skip('modules of the agent prob are not there')
    x, eng = scene3
    q, R, t = _query(x, np.array([300.0, 300.0, 0.0]), seed=11)
    for cfg in (EngineConfig(gate='covariance', extra=dict(reach_max=1.6)),
                EngineConfig(vote_weight='agreement'),
                EngineConfig(decision='likelihood')):
        e = Engine(eng.map, cfg, tuples=eng.map_tuples, hashes=eng.map_hashes)
        res = e.localize(LandmarkSet(q))
        assert res.accepted, (cfg, res.stats, res.score)
        assert _angle(res.R, R) < 0.5 and np.linalg.norm(res.t - t) < 0.3


def test_engine_regroup_keeps_the_answer(scene3):
    from ellipse_recog.core.engine import Engine
    x, eng = scene3
    q, R, t = _query(x, np.array([350.0, 250.0, 0.0]), seed=12, tilt=0.05)
    for dof in ('planar', 'full'):
        e = Engine(eng.map, EngineConfig(vote_dof=dof, extra=dict(regroup=3.0)), tuples=eng.map_tuples,
                   hashes=eng.map_hashes)
        res = e.localize(LandmarkSet(q))
        assert res.accepted and np.linalg.norm(res.t - t) < 0.3


@pytest.mark.parametrize('dim', [3, 2])
def test_engine_scale_term_looks_up_normalised_and_gates_metric(dim):
    import importlib.util
    from ellipse_recog.core.engine import Engine
    if importlib.util.find_spec('ellipse_recog.core.uncertainty') is None:
        pytest.skip('core/uncertainty.py is not there')
    x = _scene(dim)
    cov = np.broadcast_to(0.01 * np.eye(dim), (len(x), dim, dim)).copy()
    eng = Engine(LandmarkSet(x, cov=cov), EngineConfig(dim=dim, scale='term', gate='covariance',
                                                       extra=dict(reach_max=0.3)))
    q, R, t = _query(x, np.array([300.0, 300.0, 0.0])[:dim], seed=8, scale=1.1)
    res = eng.localize(LandmarkSet(q, scale_sigma=0.15))
    assert res.accepted and abs(res.s - 1.1) < 0.01 and np.linalg.norm(res.t - t) < 0.3


def test_sparse_object_grid_equals_dense():
    from ellipse_recog.core.lookup import SparseObjectGrid
    from ellipse_recog.gpu import vote_ops as V
    from ellipse_recog.gpu.torch_ops import ObjectGrid
    rng = np.random.default_rng(13)
    m = np.c_[rng.uniform(0, 300, (5000, 2)), np.zeros(5000)]
    q = torch.as_tensor(np.c_[rng.uniform(-50, 50, (200, 2)), np.zeros(200)], device='cuda')
    R = torch.eye(3, dtype=torch.float64, device='cuda').expand(5, 3, 3).contiguous()
    t = torch.as_tensor(np.c_[rng.uniform(50, 250, (5, 2)), np.zeros(5)], device='cuda')
    a = V.match_objects(ObjectGrid(m, 0.8), R, t, q)
    b = V.match_objects(SparseObjectGrid(m, 0.8), R, t, q)
    assert all(torch.equal(u, v) for u, v in zip(a[:3], b[:3])) and len(a[0]) > 50


def test_soft_samples_spread_along_the_weak_rotation():
    """A nearly collinear tuple beside the origin: its roll is weak, so the origin moves along z."""
    from ellipse_recog.core.votes import soft_samples
    P = torch.tensor([[[0.0, 10.0, 0.0], [5.0, 10.0, 0.01], [10.0, 10.02, 0.0], [15.0, 10.0, -0.01]]],
                     dtype=torch.float64, device='cuda')
    R = torch.eye(3, dtype=torch.float64, device='cuda')[None]
    t = torch.zeros(1, 3, dtype=torch.float64, device='cuda')
    pos, owner = soft_samples(R, t, P, 0.15, 3.0, 2.0)
    assert len(pos) > 3 and (owner == 0).all()
    d = pos - t
    assert d[:, 2].abs().max() > 1.5 and d[:, :2].abs().max() < 0.01 * d[:, 2].abs().max()


def test_engine_known_vertical_options(scene3):
    """extra.fit = 'gravity' (heading-only fits) and extra.max_tilt_deg with a levelled query."""
    from ellipse_recog.core.engine import Engine
    x, eng = scene3
    q, R, t = _query(x, np.array([300.0, 300.0, 0.0]), seed=14, tilt=0.0)
    for extra in (dict(fit='gravity'), dict(max_tilt_deg=10.0), dict(fit='gravity', max_tilt_deg=5.0)):
        e = Engine(eng.map, EngineConfig(vote_dof='gravity', extra=extra), tuples=eng.map_tuples,
                   hashes=eng.map_hashes)
        res = e.localize(LandmarkSet(q))
        assert res.accepted and _angle(res.R, R) < 0.5 and np.linalg.norm(res.t - t) < 0.3
        if extra.get('fit') == 'gravity':
            assert abs(res.R[2, 2] - 1) < 1e-12 and np.allclose(res.groups['R'][:, 2, 2], 1)
    # a strongly tilted query frame: every candidate is dropped by the tilt gate
    Rx = Rotation.from_euler('x', 30, degrees=True).as_matrix()
    e = Engine(eng.map, EngineConfig(vote_dof='gravity', extra=dict(max_tilt_deg=10.0)), tuples=eng.map_tuples,
               hashes=eng.map_hashes)
    assert not e.localize(LandmarkSet(q @ Rx.T)).accepted


def test_engine_scale_gate():
    from ellipse_recog.core.engine import Engine
    x = _scene(3)
    eng = Engine(LandmarkSet(x), EngineConfig(scale='normalised', hash_radius=0.4, extra=dict(scale_gate=3.0)))
    q, R, t = _query(x, np.array([300.0, 300.0, 0.0]), seed=15, scale=1.15)
    assert eng.localize(LandmarkSet(q, scale_sigma=0.1)).accepted          # 1.15 inside exp(+-0.3)
    assert not eng.localize(LandmarkSet(q, scale_sigma=0.02)).accepted     # outside exp(+-0.06)


def test_engine_kind_match_and_ratio(scene3):
    from ellipse_recog.core.engine import Engine
    x, eng = scene3
    rng = np.random.default_rng(16)
    kind = rng.integers(0, 3, len(x))
    kind[:200] = -1
    m = LandmarkSet(x, kind=kind)
    q, R, t = _query(x, np.array([300.0, 300.0, 0.0]), seed=17, clutter=0)
    # query kinds: those of the true map landmarks (nearest at the true pose)
    from scipy.spatial import cKDTree
    _, nn = cKDTree(x).query(q @ R.T + t)
    e = Engine(m, EngineConfig(extra=dict(kind_match=True)), tuples=eng.map_tuples, hashes=eng.map_hashes)
    good = e.localize(LandmarkSet(q, kind=kind[nn]))
    assert good.accepted and np.linalg.norm(good.t - t) < 0.3
    assert (kind[good.matches[:, 1]] == kind[nn][good.matches[:, 0]]).sum() + \
        (kind[good.matches[:, 1]] < 0).sum() + (kind[nn][good.matches[:, 0]] < 0).sum() >= len(good.matches)
    bad = e.localize(LandmarkSet(q, kind=(kind[nn] + 1) % 3))              # every kind wrong
    assert not bad.accepted
    # ratio: count_other is reported; a ratio above count / count_other rejects
    plain = eng.localize(LandmarkSet(q))
    assert plain.accepted and 0 <= plain.stats['count_other'] < plain.count
    r = plain.count / max(plain.stats['count_other'], 1) + 1
    e2 = Engine(eng.map, EngineConfig(extra=dict(min_ratio=r)), tuples=eng.map_tuples, hashes=eng.map_hashes)
    assert not e2.localize(LandmarkSet(q)).accepted


def test_triple_variants_hold_the_canonical_order():
    from ellipse_recog.core.triples import PERM3, canonical, variants
    rng = np.random.default_rng(21)
    P = rng.uniform(0, 20, (300, 3, 3))
    h, order, valid = canonical(P)
    hv, L, ti, oi = variants(torch.as_tensor(P, device='cuda'), 0.0)
    hv, ti, oi = hv.cpu().numpy(), ti.cpu().numpy(), oi.cpu().numpy()
    for k in np.flatnonzero(valid)[:100]:
        rows = np.flatnonzero(ti == k)
        got = [tuple(PERM3[o]) for o in oi[rows]]
        assert tuple(order[k]) in got
        assert np.allclose(hv[rows[got.index(tuple(order[k]))]], h[k])
    # invariance: a rotation about z and a translation leave the descriptor unchanged
    a = 0.7
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    h2, order2, _ = canonical(P @ Rz.T + [3.0, -2.0, 1.0])
    assert np.allclose(h2[valid], h[valid]) and np.array_equal(order2[valid], order[valid])
    # a mirror changes the signed across value
    h3, _, _ = canonical(P * [1, -1, 1])
    assert np.allclose(h3[valid][:, 2], -h[valid][:, 2])


def test_engine_triples_find_a_levelled_query():
    from ellipse_recog.core.engine import Engine
    x = _scene(3)
    cfg = EngineConfig(vote_dof='gravity', extra=dict(tuple='triple_gravity'))
    eng = Engine(LandmarkSet(x), cfg)
    assert eng.map_tuples.shape[1] == 3 and eng.map_hashes.shape[1] == 5
    q, R, t = _query(x, np.array([300.0, 300.0, 0.0]), seed=22, tilt=0.0)
    res = eng.localize(LandmarkSet(q))
    assert res.accepted and _angle(res.R, R) < 0.5 and np.linalg.norm(res.t - t) < 0.3
    assert res.votes['q_tuple'].shape[1] == 3
    for fit in ('gravity', 'full'):
        e = Engine(eng.map, EngineConfig(vote_dof='gravity', extra=dict(tuple='triple_gravity', fit=fit,
                                                                        regroup=1.5)),
                   tuples=eng.map_tuples, hashes=eng.map_hashes)
        r = e.localize(LandmarkSet(q))
        assert r.accepted and np.linalg.norm(r.t - t) < 0.3
    other = _scene(3, seed=9)
    q2, _, _ = _query(other, np.array([300.0, 300.0, 0.0]), seed=23, tilt=0.0)
    assert not eng.localize(LandmarkSet(q2)).accepted
