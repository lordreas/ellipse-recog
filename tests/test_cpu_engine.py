"""CPU engine of the combined variants (docs/scale_cpu.md): the lookup against a brute-force float32 test, the lookup
variants and thread counts against each other, the emulation of torch.topk, and (with a GPU) every result against the
kernels on the synthetic maps of tests/test_gpu_scale.py and tests/test_gpu_quads.py."""
import os
import subprocess
import sys

import numpy as np
import pytest

from ellipse_recog.core.engine import Engine, config_from_dict
from ellipse_recog.core.tuples import map_tuples
from ellipse_recog.core.types import EngineConfig, LandmarkSet
from ellipse_recog.cpu import build
from ellipse_recog.cpu.engine import CpuEngine, CpuMap, topk32, values_quads, values_triples
from ellipse_recog.methods.ours_vote import VOTE_DEFAULTS
from ellipse_recog.tuplehash.index import SpatialConfig

try:
    subprocess.run(['g++', '--version'], capture_output=True, check=True)
except (OSError, subprocess.CalledProcessError):
    pytest.skip('no C++ compiler', allow_module_level=True)

OFFSET = np.array([2345.678, -1234.567, 3.0])
FROZEN = dict(take=8, vote_dof='gravity', accept_count=24.0, accept_slope=0.13, decision='nfa',
              extra=dict(tuple='triple_gravity', regroup=1.5, max_candidates=4_000_000))
QCFG = SpatialConfig(noise=0.1, hash_radius=0.8, fit_radius=0.5, verification_radius=0.8, neighborhood_radius=25.0,
                     min_span=4.0, max_span=40.0)
HAS_ISPC = build.ispc_path() is not None


def _cuda():
    try:
        import cupy  # noqa: F401
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


@pytest.fixture(scope='module')
def tri():
    """The levelled synthetic map of tests/test_gpu_scale.py and a query at a known pose."""
    rng = np.random.default_rng(11)
    n = 2500
    xyz = np.c_[rng.uniform(0, 500, n), rng.uniform(-30, 30, n), rng.uniform(-2, 6, n)] + OFFSET
    views = [np.flatnonzero(np.abs(xyz[:, 0] - OFFSET[0] - c) < 45) for c in range(0, 520, 20)]
    cfg = config_from_dict(FROZEN)
    tuples, hashes = map_tuples(xyz, views, cfg)
    center = OFFSET + np.array([250.0, 0.0, 0.0])
    near = np.flatnonzero(np.linalg.norm(xyz[:, :2] - center[:2], axis=1) < 60)
    near = near[rng.random(len(near)) < 0.6]
    a = 1.1
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    t = center + np.array([0.3, -0.2, 1.5])
    local = (xyz[near] - t) @ R + rng.normal(0, 0.05, (len(near), 3))
    clutter = rng.uniform(-60, 60, (40, 3)) * np.array([1, 1, 0.05])
    cmap = CpuMap(xyz, tuples, hashes, cfg.hash_radius, cfg.count_radius, store=True)
    return dict(xyz=xyz, tuples=tuples, hashes=hashes, cfg=cfg, q=np.concatenate([local, clutter]), map=cmap,
                values=values_triples(cfg), t=t, R=R)


@pytest.fixture(scope='module')
def quad():
    """The synthetic map of tests/test_gpu_quads.py and a query at a known pose."""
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
    vote = {**VOTE_DEFAULTS, 'max_candidates': 4_000_000}
    cmap = CpuMap(xyz, tuples, hashes, QCFG.hash_radius, QCFG.verification_radius, store=True)
    return dict(xyz=xyz, tuples=tuples, hashes=hashes, q=np.concatenate([q, rng.uniform(-50, 50, (30, 3))]), map=cmap,
                values=values_quads(QCFG, vote, 1024), vote=vote, t=t, R=R)


def _engine(sc, kind, **opt):
    return CpuEngine(sc['map'], kind, sc['values'], {'threads': 4, **opt})


def _brute(sc, e):
    """All (probe, map tuple) pairs within the radius by the float32 test on the stored descriptors (equal to the
    recomputed ones, docs/scale_kernels.md S7 and docs/scale_quads.md item 2), every map tuple against every probe."""
    _, _, h, good = e.tuples(sc['q'])
    D = h.shape[1]
    hm = np.asarray(sc['hashes'], np.float64).astype(np.float32)
    r2 = np.float32(0.8 * 0.8)
    out = set()
    for p in np.flatnonzero(good):
        s = (hm - h[p].astype(np.float32)) ** 2
        d2 = ((s[:, 0] + s[:, 4]) + s[:, 2]) + (s[:, 1] + s[:, 3]) if D == 5 else \
            ((s[:, 0] + s[:, 4]) + s[:, 2]) + ((s[:, 1] + s[:, 5]) + s[:, 3])
        out |= {(int(p), int(r)) for r in np.flatnonzero(d2 <= r2)}
    return out


@pytest.mark.parametrize('kind', [3, 4])
def test_lookup_matches_brute_force(tri, quad, kind):
    """The pairs of the lookup (cells of 2 x radius, descriptors recomputed from the objects) are all pairs within the
    radius of the brute-force test; the rows map back to the original tuples."""
    sc = tri if kind == 3 else quad
    e = _engine(sc, kind)
    keys, tw, n_all, tested = e.candidates(sc['q'])
    assert n_all == len(keys) > 100 and tested > n_all
    # layout rows -> original rows: the map tuples of the layout are a permutation of the tuples
    order = np.lexsort(np.asarray(sc['tuples']).T[::-1])
    layout = np.lexsort(sc['map'].mtup.T[::-1])
    to_orig = np.empty(len(layout), np.int64)
    to_orig[layout] = order
    got = {(int(k >> 32), int(to_orig[k & 0xffffffff])) for k in keys}
    assert got == _brute(sc, e)


@pytest.mark.parametrize('kind', [3, 4])
def test_lookup_variants_same(tri, quad, kind):
    """One pass and count-then-write, stored and recomputed descriptors, ISPC and plain C++, with and without prefetch:
    the same candidates in the same order and the same twin masks."""
    sc = tri if kind == 3 else quad
    ref = _engine(sc, kind).candidates(sc['q'])
    variants = [dict(lookup_mode='countwrite'), dict(store=True), dict(prefetch=0)]
    if HAS_ISPC:
        variants += [dict(simd='ispc'), dict(simd='ispc', store=True), dict(simd='ispc', prefetch=0)]
    for v in variants:
        got = _engine(sc, kind, **v).candidates(sc['q'])
        np.testing.assert_array_equal(got[0], ref[0])
        np.testing.assert_array_equal(got[1], ref[1])
        assert got[2:] == ref[2:]


@pytest.mark.parametrize('kind', [3, 4])
def test_threads_same_result(tri, quad, kind):
    """1 and 8 threads give the same groups bit by bit (every reduction has a fixed order)."""
    sc = tri if kind == 3 else quad
    a = _engine(sc, kind, threads=1).run(sc['q'])
    b = _engine(sc, kind, threads=8).run(sc['q'])
    assert a['groups'] == b['groups'] > 0
    for k in ('votes', 'count', 'pairs', 'R', 't', 'R_pool', 't_pool', 'match_q', 'match_m'):
        np.testing.assert_array_equal(a[k], b[k])


@pytest.mark.parametrize('kind', [3, 4])
def test_engine_keeps_no_state(tri, quad, kind):
    """A query gives the same result on a fresh engine and after a larger query on the same engine (the buffers kept
    between queries carry nothing over; small queries run some stages on one thread)."""
    sc = tri if kind == 3 else quad
    small = sc['q'][::3]                                       # 7 (triples) and 73 (quads) candidates; the query 414, 695
    fresh = _engine(sc, kind, threads=8, par_min=100).run(small)
    e = _engine(sc, kind, threads=8, par_min=100)              # the large query in parallel, the small one on one thread
    big = e.run(sc['q'])
    assert big['candidates'] > 100 > fresh['candidates']
    after = e.run(small)
    assert fresh['groups'] == after['groups']
    for k in ('votes', 'count', 'pairs', 'members', 'R', 't', 'match_q', 'match_m'):
        np.testing.assert_array_equal(fresh.get(k), after.get(k))


@pytest.mark.parametrize('kind', [3, 4])
def test_finds_the_pose(tri, quad, kind):
    """The best group of the synthetic query is at the true pose."""
    sc = tri if kind == 3 else quad
    res = _engine(sc, kind).run(sc['q'])
    top = int(np.lexsort((-res['votes'], -res['count']))[0])
    assert np.linalg.norm(res['t'][top] - sc['t']) < 0.2
    assert np.abs(res['R'][top] - sc['R']).max() < 0.01


def _topk_rule(v, k):
    """The tie rule of CUDA torch.topk for k <= 32 (docs/scale_cpu.md), in Python."""
    kth = np.sort(v)[::-1][k - 1]
    idx = [i for i in range(len(v)) if v[i] > kth]
    idx += [i for i in range(len(v)) if v[i] == kth][:k - len(idx)]
    K, V, ok = [int(v[i]) for i in idx] + [0] * (32 - len(idx)), idx + [0] * (32 - len(idx)), [True] * len(idx) + [
        False] * (32 - len(idx))

    def sw(a, b, d):
        if ((K[a] > K[b] and ok[a]) or not ok[b]) == d:
            K[a], K[b], V[a], V[b], ok[a], ok[b] = K[b], K[a], V[b], V[a], ok[b], ok[a]
    size = 2
    while size < 32:
        s = size // 2
        while s:
            for t in range(16):
                sw(2 * t - (t & (s - 1)), 2 * t - (t & (s - 1)) + s, (t & (size // 2)) != 0)
            s //= 2
        size *= 2
    s = 16
    while s:
        for t in range(16):
            sw(2 * t - (t & (s - 1)), 2 * t - (t & (s - 1)) + s, False)
        s //= 2
    return np.array(K[:k]), np.array(V[:k])


def test_topk_rule():
    rng = np.random.default_rng(0)
    for n in list(range(1, 70)) + [500, 3000]:
        v = rng.integers(1, 4, n).astype(np.int64)
        k = min(32, n)
        tv, ti = topk32(v, k)
        rv, ri = _topk_rule(v, k)
        np.testing.assert_array_equal(tv, rv)
        np.testing.assert_array_equal(ti, ri)
        assert np.all(np.diff(tv) <= 0)


@pytest.mark.skipif(not _cuda(), reason='no CUDA device')
def test_topk_matches_cuda():
    """The emulation gives torch.topk's values and indices on CUDA, ties included."""
    import torch
    rng = np.random.default_rng(1)
    for n in list(range(1, 80)) + [1000, 50_000, 120_000]:
        for mode in range(3):
            v = (rng.integers(1, 4, n) if mode == 0 else rng.geometric(0.5 if mode == 1 else 0.05, n)).astype(np.int64)
            k = min(32, n)
            t = torch.topk(torch.as_tensor(v, device='cuda'), k)
            tv, ti = topk32(v, k)
            np.testing.assert_array_equal(tv, t.values.cpu().numpy())
            np.testing.assert_array_equal(ti, t.indices.cpu().numpy())


@pytest.mark.skipif(not _cuda(), reason='no CUDA device')
@pytest.mark.parametrize('cap', [None, 300])
def test_triples_match_kernels(tri, cap):
    """The CPU engine gives the result of TripleBackend.run_compact (in-place lookup without stored descriptors) and the
    same local-term counts."""
    from ellipse_recog.gpu.backend_tri import TripleBackend
    from ellipse_recog.gpu.kernels_tri import shift_counts
    from ellipse_recog.core.decision import NFA_SHIFTS
    cfg = config_from_dict({**FROZEN, 'extra': {**FROZEN['extra'], 'max_candidates': cap or 0}})
    gpu = TripleBackend(tri['xyz'], tri['tuples'], tri['hashes'], cfg, lookup=dict(kind='inplace', fmt='none'))
    cpu = CpuEngine(tri['map'], 3, values_triples(cfg), {'threads': 4})
    a, b = gpu.run_compact(tri['q']), cpu.run(tri['q'])
    assert a['candidates'] == b['candidates'] and a['fits'] == b['fits'] and a['groups'] == b['groups'] > 0
    for k in ('votes', 'count', 'pairs', 'match_q', 'match_m'):
        np.testing.assert_array_equal(a[k], b[k])
    for k in ('t', 't_pool', 'R', 'R_pool'):
        np.testing.assert_allclose(a[k], b[k], rtol=0, atol=1e-9)
    top = int(np.lexsort((-a['votes'], -a['count']))[0])
    g = shift_counts(a['R_pool'][top], a['t_pool'][top], NFA_SHIFTS, gpu.upload(tri['q']), gpu.objects)
    c = cpu.shift_counts(b['R_pool'][top], b['t_pool'][top], NFA_SHIFTS, tri['q'])
    np.testing.assert_array_equal(g, c)


@pytest.mark.skipif(not _cuda(), reason='no CUDA device')
@pytest.mark.parametrize('cap', [None, 300])
def test_quads_match_kernels(quad, cap):
    """The CPU engine gives the result of Backend.run_vote_compact (in-place lookup without stored descriptors)."""
    from types import SimpleNamespace
    import torch
    from ellipse_recog.gpu.backend import Backend
    from ellipse_recog.gpu.lookup_inplace import InplaceGrid
    from ellipse_recog.tuplehash.descriptors import Descriptor
    xm = torch.as_tensor(quad['xyz'], dtype=torch.float64, device='cuda').contiguous()
    lk = InplaceGrid(quad['hashes'], QCFG.hash_radius, tuples=quad['tuples'], xm=xm, fmt='none')
    index = SimpleNamespace(xy=quad['xyz'], descriptor=Descriptor('frame', 3, 4), tuples=None, hashes=None)
    gpu = Backend(index, QCFG, cap=1024, lookup=lk)
    vote = {**quad['vote'], 'max_candidates': cap or 0}
    cpu = CpuEngine(quad['map'], 4, values_quads(QCFG, vote, 1024), {'threads': 4})
    a, b = gpu.run_vote_compact(quad['q'], vote), cpu.run(quad['q'])
    assert a['candidates'] == b['candidates'] and a['fits'] == b['fits'] and a['groups'] == b['groups'] > 0
    for k in ('votes', 'count', 'pairs'):
        np.testing.assert_array_equal(a[k], b[k])
    for k in ('t', 't_pool', 'R', 'R_pool'):
        np.testing.assert_allclose(a[k], b[k], rtol=0, atol=1e-9)


def test_no_gpu_stack_imported():
    """The CPU path imports neither torch nor CuPy."""
    code = ('import sys, numpy as np; from ellipse_recog.cpu.engine import CpuEngine, CpuMap; '
            'from ellipse_recog.methods import ours_cpu; '
            'print(int("torch" in sys.modules), int("cupy" in sys.modules))')
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    env['CUDA_VISIBLE_DEVICES'] = ''
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True, env=env)
    assert out.stdout.split() == ['0', '0']
