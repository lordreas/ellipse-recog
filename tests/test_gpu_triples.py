"""Triple kernels (``gpu/backend_tri.py``) against the PyTorch engine (``core/engine.py``, ``tuple = 'triple_gravity'``),
stage by stage and as a whole, on a synthetic levelled map."""
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('cupy')
if not torch.cuda.is_available():
    pytest.skip('no CUDA device', allow_module_level=True)

from ellipse_recog.core.engine import Engine, config_from_dict  # noqa: E402
from ellipse_recog.core.types import LandmarkSet  # noqa: E402
from ellipse_recog.gpu.backend_tri import TripleBackend, check_config  # noqa: E402
from ellipse_recog.methods.ours_vote import decide  # noqa: E402

OFFSET = np.array([2345.678, -1234.567, 3.0])      # map coordinates of several kilometres
FROZEN = dict(take=8, vote_dof='gravity', accept_count=24.0, accept_slope=0.13,
              extra=dict(tuple='triple_gravity', regroup=1.5))


def _cfg(**over):
    d = {**FROZEN, **over}
    d['extra'] = {**FROZEN['extra'], **over.get('extra', {})}
    return config_from_dict(d)


@pytest.fixture(scope='module')
def scene():
    rng = np.random.default_rng(11)
    n = 2500
    xyz = np.c_[rng.uniform(0, 500, n), rng.uniform(-30, 30, n), rng.uniform(-2, 6, n)] + OFFSET
    views = [np.flatnonzero(np.abs(xyz[:, 0] - OFFSET[0] - c) < 45) for c in range(0, 520, 20)]
    cfg = _cfg()
    eng = Engine(LandmarkSet(xyz, views=views), cfg)
    # query: map objects within 60 m of a point, in a levelled sensor frame (heading only), noise, 60% kept,
    # plus clutter
    center = OFFSET + np.array([250.0, 0.0, 0.0])
    near = np.flatnonzero(np.linalg.norm(xyz[:, :2] - center[:2], axis=1) < 60)
    near = near[rng.random(len(near)) < 0.6]
    a = 1.1
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    t = center + np.array([0.3, -0.2, 1.5])
    local = (xyz[near] - t) @ R + rng.normal(0, 0.05, (len(near), 3))     # x_map = R x + t
    clutter = rng.uniform(-60, 60, (40, 3)) * np.array([1, 1, 0.05])
    q = np.concatenate([local, clutter])
    be = TripleBackend(xyz, eng.map_tuples, eng.map_hashes, cfg)
    return dict(xyz=xyz, views=views, eng=eng, q=q, R=R, t=t, be=be, cfg=cfg)


def _ranked(got):
    order = np.lexsort((-got['votes'], -got['count']))
    return {k: got[k][order] for k in ('count', 'votes', 'pairs', 'R', 't', 'R_pool', 't_pool')}


def _same_result(got, res):
    assert got['groups'] == res.stats['groups'] > 0
    assert got['fits'] == res.stats['fits'] and got['probes'] == res.stats['probes']
    assert got['tuples'] == res.stats['tuples']
    r = _ranked(got)
    np.testing.assert_array_equal(r['count'], res.groups['count'])
    np.testing.assert_array_equal(r['votes'], res.groups['votes'])
    np.testing.assert_array_equal(r['pairs'], res.groups['pairs'])
    for k in ('R', 't', 'R_pool', 't_pool'):
        np.testing.assert_allclose(r[k], res.groups[k], rtol=0, atol=1e-9)


def test_stages_match_engine(scene):
    from ellipse_recog.core.fits import tuple_fit
    from ellipse_recog.core.tuples import query_descriptors, query_pool
    eng, be, q, cfg = scene['eng'], scene['be'], scene['q'], scene['cfg']
    got = be.run(q, keep=True)
    T = got['_t']
    # 1. triples: same rows in the same order
    pool = query_pool(q, cfg)
    assert len(pool) > 100
    nt = min(int(T['ntup'].item()), be.cap)
    np.testing.assert_array_equal(T['pool'][:nt].cpu().numpy(), pool)
    # 2. orderings and descriptors (bit-identical)
    xq = torch.as_tensor(q, device='cuda')
    pl = torch.as_tensor(pool, device='cuda')
    h, _, ti, oi = query_descriptors(xq[pl], cfg)
    slot = torch.nonzero(T['good']).squeeze(1)
    assert torch.equal(slot, 6 * ti + oi)
    assert torch.equal(T['h'][slot], h)
    # 3. lookup: same pairs in the same order (the engine's chunks of 512 probes)
    qr, mr = zip(*[(lambda r: (r[0] + a, r[1]))(eng.grid.query(h.float()[a:a + 512])) for a in range(0, len(h), 512)])
    qr, mr = torch.cat(qr), torch.cat(mr)
    cs, cr = be.rows_of(T['keys'])
    assert len(cs) > 200
    assert torch.equal(cs, (6 * ti + oi)[qr]) and torch.equal(cr, mr)
    # 4. 4-DoF fits: same gate decisions, bit-identical translations and headings
    qv = pl[ti[qr]].gather(1, eng.ord[oi[qr]])
    R, t, _, rms = tuple_fit(xq[qv], eng.x[eng.tuples[mr]], False, True)
    assert torch.equal(T['ok'] >= 0, rms <= cfg.fit_radius)
    assert torch.equal(T['tq'][:, :3], t)
    assert torch.equal(T['tq'][:, 3], torch.atan2(R[:, 1, 0], R[:, 0, 0]))


def test_run_matches_engine(scene):
    """Whole pipeline: same groups, votes, pooled pairs, counts and decision; poses within 1e-9."""
    eng, be, q = scene['eng'], scene['be'], scene['q']
    got = be.run(q)
    res = eng.localize(LandmarkSet(q))
    _same_result(got, res)
    best, score = decide(got, dict(accept_count=24.0, accept_slope=0.13, min_votes=1))
    assert res.accepted and best is not None
    np.testing.assert_allclose(got['t'][best], res.t, rtol=0, atol=1e-9)
    assert abs(score - res.score) < 1e-9
    assert np.linalg.norm(got['t'][best] - scene['t']) < 0.2
    sel = got['match_pose'] == best
    assert set(zip(got['match_q'][sel], got['match_m'][sel])) == set(map(tuple, res.matches))


@pytest.mark.parametrize('over', [dict(extra=dict(regroup=None)), dict(extra=dict(max_candidates=150)),
                                  dict(groups=3, pool_radii=(3.0, 0.8))])
def test_options_match_engine(scene, over):
    """Without regroup, with the candidate cap (the same candidates are kept), other group values."""
    cfg = _cfg(**over)
    eng = Engine(LandmarkSet(scene['xyz'], views=scene['views']), cfg, tuples=scene['eng'].map_tuples,
                 hashes=scene['eng'].map_hashes)
    be = TripleBackend(scene['xyz'], eng.map_tuples, eng.map_hashes, cfg)
    _same_result(be.run(scene['q']), eng.localize(LandmarkSet(scene['q'])))


def test_no_fit_passes_the_gate(scene):
    cfg = _cfg(fit_radius=1e-9)
    be = TripleBackend(scene['xyz'], scene['eng'].map_tuples, scene['eng'].map_hashes, cfg)
    got = be.run(scene['q'])
    assert got['candidates'] > 0 and got['fits'] == 0 and got['groups'] == 0
    assert decide(got, dict(accept_count=24.0, accept_slope=0.13))[0] is None


def test_too_few_objects_and_unsupported_values(scene):
    got = scene['be'].run(scene['q'][:5])
    assert got['groups'] == 0 and got['candidates'] == 0
    with pytest.raises(NotImplementedError):
        check_config(_cfg(vote_dof='full'))
    with pytest.raises(NotImplementedError):
        check_config(_cfg(extra=dict(fit='gravity')))
    with pytest.raises(NotImplementedError):
        check_config(replace(_cfg(), extra={'tuple': 'quad'}))


def test_small_member_buffers_repeat_the_query(scene):
    """Member buffers too small for the groups: the query is repeated with room for all members, same result."""
    eng, q = scene['eng'], scene['q']
    be = TripleBackend(scene['xyz'], eng.map_tuples, eng.map_hashes, scene['cfg'])
    be.member_cap = 4
    got = be.run(q)
    assert be.repeats == 1
    _same_result(got, eng.localize(LandmarkSet(q)))
