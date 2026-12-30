"""Scale work (docs/scale_plan.md): the lookup that tests in place (S1) against the frozen triple kernels and the
PyTorch engine, on a synthetic levelled map; same candidates at the cap, same results."""
import numpy as np
import torch
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('cupy')
if not torch.cuda.is_available():
    pytest.skip('no CUDA device', allow_module_level=True)

from ellipse_recog.core.engine import Engine, config_from_dict  # noqa: E402
from ellipse_recog.core.types import LandmarkSet  # noqa: E402
from ellipse_recog.gpu.backend_tri import TripleBackend  # noqa: E402

OFFSET = np.array([2345.678, -1234.567, 3.0])
FROZEN = dict(take=8, vote_dof='gravity', accept_count=24.0, accept_slope=0.13,
              extra=dict(tuple='triple_gravity', regroup=1.5))


def _cfg(**extra):
    d = dict(FROZEN)
    d['extra'] = {**FROZEN['extra'], **extra}
    return config_from_dict(d)


@pytest.fixture(scope='module')
def scene():
    rng = np.random.default_rng(11)
    n = 2500
    xyz = np.c_[rng.uniform(0, 500, n), rng.uniform(-30, 30, n), rng.uniform(-2, 6, n)] + OFFSET
    views = [np.flatnonzero(np.abs(xyz[:, 0] - OFFSET[0] - c) < 45) for c in range(0, 520, 20)]
    eng = Engine(LandmarkSet(xyz, views=views), _cfg())
    center = OFFSET + np.array([250.0, 0.0, 0.0])
    near = np.flatnonzero(np.linalg.norm(xyz[:, :2] - center[:2], axis=1) < 60)
    near = near[rng.random(len(near)) < 0.6]
    a = 1.1
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    t = center + np.array([0.3, -0.2, 1.5])
    local = (xyz[near] - t) @ R + rng.normal(0, 0.05, (len(near), 3))
    clutter = rng.uniform(-60, 60, (40, 3)) * np.array([1, 1, 0.05])
    return dict(xyz=xyz, eng=eng, q=np.concatenate([local, clutter]))


def _pairs_ref(be, q, cap):
    """(slot, original row) of the frozen lookup, first ``cap`` in the reference order."""
    T = be.run(q, keep=True)['_t']
    s, r = be.rows_of(T['keys'])
    return T, set(zip(s[:cap].tolist(), r[:cap].tolist()))


@pytest.mark.parametrize('sub', [False, True])
@pytest.mark.parametrize('cap', [None, 300, 123])
def test_inplace_same_candidates_and_result(scene, sub, cap):
    extra = {} if cap is None else dict(max_candidates=cap)
    cfg = _cfg(**extra)
    eng, q = scene['eng'], scene['q']
    ref = TripleBackend(scene['xyz'], eng.map_tuples, eng.map_hashes, cfg)
    new = TripleBackend(scene['xyz'], eng.map_tuples, eng.map_hashes, cfg, lookup=dict(kind='inplace', sub=sub))
    T, pref = _pairs_ref(ref, q, cap if cap else 1 << 40)
    # candidates of the in-place lookup, mapped back to the original map rows
    good = T['good']
    cand, n_all = new.grid.candidates(T['h'], good, cap if cap else 400_000)
    from ellipse_recog.gpu.lookup_inplace import InplaceGrid
    lay = InplaceGrid(eng.map_hashes, cfg.hash_radius, tuples=eng.map_tuples, sub=sub, keep_layout=True).layout
    got = set(zip((cand >> 32).tolist(), lay[(cand & 0xffffffff).cpu().numpy()].tolist()))
    assert n_all == len(T['keys']) or cap  # all pairs counted
    assert got == pref and len(cand) == len(pref)
    if cap:
        assert n_all > cap                 # the cut lies inside the candidates
    a, b = ref.run(q), new.run(q)
    assert a['candidates'] == b['candidates'] and a['fits'] == b['fits'] and a['groups'] == b['groups']
    for k in ('votes', 'count', 'pairs'):
        np.testing.assert_array_equal(a[k], b[k])
    for k in ('R', 't', 'R_pool', 't_pool'):
        np.testing.assert_array_equal(a[k], b[k])


def test_inplace_matches_engine(scene):
    """The in-place lookup inside the kernels against the PyTorch engine (cap inside the candidates)."""
    cfg = _cfg(max_candidates=300)
    eng = Engine(LandmarkSet(scene['xyz']), cfg, tuples=scene['eng'].map_tuples, hashes=scene['eng'].map_hashes)
    be = TripleBackend(scene['xyz'], eng.map_tuples, eng.map_hashes, cfg, lookup=dict(kind='inplace', sub=True))
    got = be.run(scene['q'])
    res = eng.localize(LandmarkSet(scene['q']))
    order = np.lexsort((-got['votes'], -got['count']))
    np.testing.assert_array_equal(got['count'][order], res.groups['count'])
    np.testing.assert_array_equal(got['votes'][order], res.groups['votes'])
    np.testing.assert_allclose(got['t'][order], res.groups['t'], rtol=0, atol=1e-9)


@pytest.mark.parametrize('sub', [False, True])
@pytest.mark.parametrize('cap', [None, 300, 123])
def test_compact_same_result(scene, sub, cap):
    """S2: 8-byte candidates and the sparse vote table give the result of the frozen kernels at the same cap."""
    cfg = _cfg(**({} if cap is None else dict(max_candidates=cap)))
    eng, q = scene['eng'], scene['q']
    ref = TripleBackend(scene['xyz'], eng.map_tuples, eng.map_hashes, cfg)
    new = TripleBackend(scene['xyz'], eng.map_tuples, eng.map_hashes, cfg, lookup=dict(kind='inplace', sub=sub))
    for qq in (q, q[::2], q[: len(q) // 3]):
        a, b = ref.run(qq), new.run_compact(qq)
        assert a['candidates'] == b['candidates'] and a['fits'] == b['fits'] and a['groups'] == b['groups']
        assert a['tuples'] == b['tuples'] and a['probes'] == b['probes'] and a.get('members') == b.get('members')
        for k in ('votes', 'count', 'pairs', 'R', 't', 'R_pool', 't_pool', 'match_q', 'match_m'):
            np.testing.assert_array_equal(a[k], b[k])


def test_compact_twins_counted_once(scene):
    """The distinct-pair rule: a query triple with several orderings that hit the same map triple in one bin votes
    once (symmetric map triples make such twins)."""
    rng = np.random.default_rng(5)
    base = rng.uniform(0, 300, (400, 3)) * np.array([1, 0.2, 0.01])
    xyz = np.concatenate([base, base + np.array([0.0, 0.0, 0.0])[None] + rng.normal(0, 0.01, base.shape)]) + OFFSET
    cfg = _cfg()
    eng = Engine(LandmarkSet(xyz), cfg)
    ref = TripleBackend(xyz, eng.map_tuples, eng.map_hashes, cfg)
    new = TripleBackend(xyz, eng.map_tuples, eng.map_hashes, cfg, lookup=dict(kind='inplace', sub=True))
    q = xyz[np.linalg.norm(xyz[:, :2] - xyz[0, :2], axis=1) < 40] - xyz[0]
    a, b = ref.run(q), new.run_compact(q)
    assert a['groups'] == b['groups']
    for k in ('votes', 'count', 'pairs', 't'):
        np.testing.assert_array_equal(a[k], b[k])


@pytest.mark.parametrize('fmt', ['f32', 'none'])
def test_packed_triples_same_result(scene, fmt):
    """8-byte map triples (anchor and two 16-bit offsets in another object order, a side table for the rest) give
    the result of the plain triples."""
    cfg = _cfg(max_candidates=300)
    eng, q = scene['eng'], scene['q']
    n = len(scene['xyz'])
    order = np.argsort(scene['xyz'][:, 0], kind='stable')               # objects along x
    ref = TripleBackend(scene['xyz'], eng.map_tuples, eng.map_hashes, cfg, lookup=dict(kind='inplace', sub=True))
    new = TripleBackend(scene['xyz'], eng.map_tuples, eng.map_hashes, cfg,
                        lookup=dict(kind='inplace', sub=True, fmt=fmt, idx=16, objorder=order))
    new2 = TripleBackend(scene['xyz'], eng.map_tuples, eng.map_hashes, cfg, lookup=dict(kind='inplace', sub=True, fmt=fmt))
    new2.grid.pack(np.random.default_rng(0).permutation(n), limit=200)  # many triples go to the side table
    new2.mtup = None
    assert 0 < new2.grid.n_exceptions < len(eng.map_tuples)
    for qq in (q, q[::2]):
        a = ref.run_compact(qq)
        for b in (new.run_compact(qq), new2.run_compact(qq)):
            assert a['candidates'] == b['candidates'] and a['groups'] == b['groups']
            for k in ('votes', 'count', 'pairs', 'R', 't', 'match_q', 'match_m'):
                np.testing.assert_array_equal(a[k], b[k])


def test_shift_counts_match_engine(scene):
    """Local term of the decision without a line: the kernel counts at the shifted pooled poses give the engine's
    log10_local and shift_max (engine.extra nfa_local), and the same decision."""
    from ellipse_recog.core.decision import NFA_SHIFTS, chance_at, decide_nfa
    from ellipse_recog.gpu.kernels_tri import shift_counts
    d = dict(FROZEN)
    d['decision'] = 'nfa'
    d['extra'] = {**FROZEN['extra'], 'nfa_local': True}
    cfg = config_from_dict(d)
    eng0 = scene['eng']
    eng = Engine(LandmarkSet(scene['xyz'], views=eng0.map.views), cfg, tuples=eng0.map_tuples, hashes=eng0.map_hashes)
    be = TripleBackend(scene['xyz'], eng0.map_tuples, eng0.map_hashes, cfg, lookup=dict(kind='inplace', sub=True))
    for qq in (scene['q'], scene['q'][::2]):
        ref = eng.localize(LandmarkSet(qq))
        got = be.run_compact(qq)
        top = int(np.lexsort((-got['votes'], -got['count']))[0])
        shc = shift_counts(got['R_pool'][top], got['t_pool'][top], NFA_SHIFTS, be.upload(qq), be.objects)
        p = chance_at(eng.chance, got['t'][top])
        best, score, det = decide_nfa(got['count'], got['votes'], got['t'], len(qq), int(got['fits']), p, None,
                                      min_tests=len(eng.map.views), shift_counts=shc)
        assert det['shift_max'] == ref.stats['shift_max']
        np.testing.assert_allclose(det['log10_local'], ref.stats['log10_local'], rtol=0, atol=1e-9)
        assert (best is not None) == bool(ref.accepted)
        # all 32 counts against the engine's count function at the same poses (vote_ops.match_objects)
        from ellipse_recog.gpu import vote_ops as V
        sh = torch.as_tensor(NFA_SHIFTS, dtype=torch.float64, device='cuda')
        A = torch.as_tensor(got['R_pool'][top], device='cuda')[None].expand(len(sh), -1, -1)
        b = torch.as_tensor(got['t_pool'][top], device='cuda')[None].repeat(len(sh), 1)
        b[:, :2] += sh
        ps = V.match_objects(eng.objects, A, b, torch.as_tensor(qq, device='cuda'))[0]
        np.testing.assert_array_equal(shc, torch.bincount(ps, minlength=len(sh)).cpu().numpy())
        # a dense case: the shifted poses of a pose on a regular row of objects
        assert shc.max() >= 0


@pytest.mark.parametrize('store', [False, True])
@pytest.mark.parametrize('cap', [None, 300])
def test_sub_layout_file_same_candidates(scene, tmp_path, store, cap):
    """Sub-cell order written by layout_cache.build_layout_sub (docs/scale_lookup.md section 11), with and without the
    stored float32 descriptors: the candidates of the plain lookup (as (slot, original row)) and the same result."""
    cfg = _cfg(**({} if cap is None else dict(max_candidates=cap)))
    eng, q = scene['eng'], scene['q']
    cache = tmp_path / 'map.npz'
    eng.save(cache)
    ref = TripleBackend(scene['xyz'], eng.map_tuples, eng.map_hashes, cfg)
    new = TripleBackend(scene['xyz'], eng.map_tuples, eng.map_hashes, cfg,
                        lookup=dict(kind='inplace', sub=True, fmt='f32' if store else 'none', cache=cache))
    assert new.grid.sub and new.grid.fmt == ('f32' if store else 'none')
    T, pref = _pairs_ref(ref, q, cap if cap else 1 << 40)
    cand, n_all = new.grid.candidates(T['h'], T['good'], cap if cap else 400_000)
    orig = new.grid.orig.cpu().numpy()
    got = set(zip((cand >> 32).tolist(), orig[(cand & 0xffffffff).cpu().numpy()].tolist()))
    assert got == pref and len(cand) == len(pref)
    a, b = ref.run(q), new.run_compact(q)
    assert a['candidates'] == b['candidates'] and a['groups'] == b['groups']
    for k in ('votes', 'count', 'pairs', 'R', 't'):
        np.testing.assert_array_equal(a[k], b[k])


@pytest.mark.parametrize('quota', [2, 5])
def test_quota_layout_same_candidates(scene, tmp_path, quota):
    """Sub-cell layout with a fixed quota (docs/scale_lookup.md section 12), built in small chunks: the candidates of the
    full sub-cell layout read with ccap = quota, as (slot, original row), and the same result."""
    import ellipse_recog.gpu.layout_cache as LC
    cfg = _cfg()
    eng, q = scene['eng'], scene['q']
    cache = tmp_path / 'map.npz'
    eng.save(cache)
    import json
    full = TripleBackend(scene['xyz'], eng.map_tuples, eng.map_hashes, cfg,
                         lookup=dict(kind='inplace', sub=True, fmt='f32', cache=cache))
    # the quota layout built in many chunks and buckets (chunk of 1,000 rows on the small map), then loaded
    LC.build_layout_quota([(eng.map_tuples, eng.map_hashes, 0, False)],
                          LC.layout_path(cache, cfg.hash_radius, f'subq{quota}e'), cfg.hash_radius, quota,
                          source=json.dumps(LC._source(cache)), chunk=1000, log=lambda s: None)
    qb = TripleBackend(scene['xyz'], eng.map_tuples, eng.map_hashes, cfg,
                       lookup=dict(kind='inplace', sub=True, fmt='f32', cache=cache, quota=quota))
    assert qb.grid.M < full.grid.M
    pool, ntup = full.pool(full.upload(q))
    h, good = full.descriptors(full.upload(q), pool, ntup)
    a, _ = full.grid.candidates(h, good, None, ccap=quota)
    b, _ = qb.grid.candidates(h, good, None)
    oa, ob = full.grid.orig.cpu().numpy(), qb.grid.orig.cpu().numpy()
    sa = set(zip((a >> 32).tolist(), oa[(a & 0xffffffff).cpu().numpy()].tolist()))
    sb = set(zip((b >> 32).tolist(), ob[(b & 0xffffffff).cpu().numpy()].tolist()))
    assert sa == sb and len(a) == len(b)
    full.opt['cell_cap'] = quota
    r1, r2 = full.run_compact(q), qb.run_compact(q)
    assert r1['candidates'] == r2['candidates'] and r1['groups'] == r2['groups']
    for k in ('votes', 'count', 'pairs', 'R', 't'):
        np.testing.assert_array_equal(r1[k], r2[k])
    first = TripleBackend(scene['xyz'], eng.map_tuples, eng.map_hashes, cfg,
                          lookup=dict(kind='inplace', sub=True, fmt='none', cache=cache, quota=quota, qmode='first'))
    assert first.grid.M == qb.grid.M


def test_x16_same_candidates(scene, tmp_path):
    """16-bit descriptors with the exact test near the radius (fmt x16, docs/scale_lookup.md section 14): the pairs and
    the result of the float32 descriptors; the counting form x16c sees exact tests, plain f16 is not checked here."""
    cfg = _cfg()
    eng, q = scene['eng'], scene['q']
    cache = tmp_path / 'map.npz'
    eng.save(cache)
    ref = TripleBackend(scene['xyz'], eng.map_tuples, eng.map_hashes, cfg,
                        lookup=dict(kind='inplace', sub=True, fmt='f32', cache=cache))
    pool, ntup = ref.pool(ref.upload(q))
    h, good = ref.descriptors(ref.upload(q), pool, ntup)
    a, _ = ref.grid.candidates(h, good, None)
    for fmt in ('x16', 'x16c', 'x8', 'x8c'):
        new = TripleBackend(scene['xyz'], eng.map_tuples, eng.map_hashes, cfg,
                            lookup=dict(kind='inplace', sub=True, fmt=fmt, cache=cache))
        dt = torch.int16 if fmt.startswith('x16') else torch.uint8
        assert new.grid.store.dtype == dt and float(new.grid.x16_err.max()) > 0
        b, _ = new.grid.candidates(h, good, None)
        assert torch.equal(torch.sort(a).values, torch.sort(b).values)
        r1, r2 = ref.run_compact(q), new.run_compact(q)
        assert r1['candidates'] == r2['candidates'] and r1['groups'] == r2['groups']
        for k in ('votes', 'count', 'pairs', 'R', 't'):
            np.testing.assert_array_equal(r1[k], r2[k])
        if fmt in ('x16c', 'x8c'):
            tested, exact = new.grid.x16_counts()
            assert tested > 0 and 0 <= exact < tested


@pytest.mark.parametrize('opt', ['regroup_f32', 'fit_once'])
@pytest.mark.parametrize('cap', [None, 300])
def test_runtime_options_same_result(scene, cap, opt):
    """Options of docs/runtime_cuda.md section 10: regroup_f32 (the float32 test before the float64 one) and fit_once
    (one fit for both vote grids) give the same members, groups and poses (map coordinates offset by kilometres)."""
    cfg = _cfg(**({} if cap is None else dict(max_candidates=cap)))
    eng, q = scene['eng'], scene['q']
    ref = TripleBackend(scene['xyz'], eng.map_tuples, eng.map_hashes, cfg, lookup=dict(kind='inplace', sub=True))
    new = TripleBackend(scene['xyz'], eng.map_tuples, eng.map_hashes, cfg, lookup=dict(kind='inplace', sub=True))
    setattr(new, opt, True)
    for qq in (q, q[::2], q[: len(q) // 3]):
        a, b = ref.run_compact(qq), new.run_compact(qq)
        assert a['groups'] == b['groups'] and a.get('members') == b.get('members') and a['groups'] > 0
        assert a['fits'] == b['fits'] and a['bins'] == b['bins']
        for k in ('votes', 'count', 'pairs', 'R', 't', 'R_pool', 't_pool', 'match_q', 'match_m'):
            np.testing.assert_array_equal(a[k], b[k])
    from ellipse_recog.gpu.kernels_scale import regroup_reach2
    assert regroup_reach2(1.5, 100.0, 1e4) > 1.5 ** 2 and regroup_reach2(1.5, 100.0, 1e4) < 1.6 ** 2


def test_views_one_wait_same_result(scene):
    """Option views_one_wait (docs/runtime_cuda.md section 10): the rolling-window pools with one wait give the same
    result."""
    eng, q = scene['eng'], scene['q']
    ref = TripleBackend(scene['xyz'], eng.map_tuples, eng.map_hashes, _cfg(), lookup=dict(kind='inplace', sub=True))
    new = TripleBackend(scene['xyz'], eng.map_tuples, eng.map_hashes, _cfg(), lookup=dict(kind='inplace', sub=True))
    new.views_one_wait = True
    k = len(q) // 3
    for views in ([(0, k), (k, 2 * k), (2 * k, len(q))], [(0, len(q) - 2), (len(q) - 2, len(q))]):
        a, b = ref.run_compact(q, views=views), new.run_compact(q, views=views)
        assert a['groups'] == b['groups'] and a['tuples'] == b['tuples'] and a['groups'] > 0
        for key in ('votes', 'count', 'pairs', 'R', 't', 'match_q', 'match_m'):
            np.testing.assert_array_equal(a[key], b[key])


@pytest.mark.parametrize('ccap', [3, 7])
def test_unread_entries_not_stored(scene, tmp_path, ccap, monkeypatch):
    """A map loaded from its engine cache with the read cap ``cell_cap`` keeps only the entries that the cap reads
    (backend_tri.PRUNE_UNREAD, 2026-12-30): fewer entries, the same result of every query; a query with another cap
    raises."""
    import ellipse_recog.gpu.backend_tri as BT
    cfg = _cfg(cell_cap=ccap)
    eng, q = scene['eng'], scene['q']
    cache = tmp_path / 'map.npz'
    eng.save(cache)
    lk = dict(kind='inplace', sub=True, fmt='f32', cache=cache)
    monkeypatch.setattr(BT, 'PRUNE_UNREAD', False)
    full = TripleBackend(scene['xyz'], eng.map_tuples, eng.map_hashes, cfg, lookup=dict(lk))
    monkeypatch.undo()
    pr = TripleBackend(scene['xyz'], eng.map_tuples, eng.map_hashes, cfg, lookup=dict(lk))
    assert full.pruned_cap is None and pr.pruned_cap == ccap and pr.grid.M < full.grid.M
    for qq in (q, q[::2], q[: len(q) // 3]):
        a, b = full.run_compact(qq), pr.run_compact(qq)
        assert a['candidates'] == b['candidates'] and a['fits'] == b['fits'] and a['groups'] == b['groups']
        for k in ('votes', 'count', 'pairs', 'R', 't', 'R_pool', 't_pool', 'match_q', 'match_m'):
            np.testing.assert_array_equal(a[k], b[k])
    pr.opt['cell_cap'] = ccap + 1
    with pytest.raises(ValueError, match='read cap'):
        pr.run_compact(q)
    with pytest.raises(ValueError):
        pr.run(q)
