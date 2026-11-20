"""Upright-free vote bins on the CPU engine (docs/scale_cpu3d.md): the vote3d bins of the quad reference (quaternion
cube, neighbour sums of the top bins, frame of the map or of the query, optional z) against the kernels of
gpu/vote3d.py (with a GPU), the rotation test, threads, the 8-byte map quads, the tie order of the top bins, and the
margin of the neighbour cells beyond a face border."""
import math
import subprocess

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ellipse_recog.core.tuples import map_tuples
from ellipse_recog.core.types import EngineConfig
from ellipse_recog.cpu.engine import (CpuEngine, CpuMap, pack_quads, quad_rows, topk_v3, v3_all_rotation_keys,
                                      values_quads)
from ellipse_recog.gpu.vote3d_config import parse_options, query_rotation
from ellipse_recog.methods.ours_vote import VOTE_DEFAULTS
from ellipse_recog.tuplehash.index import SpatialConfig

try:
    subprocess.run(['g++', '--version'], capture_output=True, check=True)
except (OSError, subprocess.CalledProcessError):
    pytest.skip('no C++ compiler', allow_module_level=True)

OFFSET = np.array([2345.678, -1234.567, 3.0])
CFG = SpatialConfig(noise=0.1, hash_radius=0.8, fit_radius=0.5, verification_radius=0.8, neighborhood_radius=25.0,
                    min_span=4.0, max_span=40.0)
VOTE = {**VOTE_DEFAULTS, 'max_candidates': 4_000_000}
SPECS = [dict(bins='quat', border='nbsum'), dict(bins='quat', border='nbsum', rot_frame='query'),
         dict(bins='quat', border='nbsum', rot_frame='query', vote_z=3.0),
         dict(bins='quat', border='nbsum', rot_frame='query', nb_top=64),
         dict(bins='quat', border='nbsum', rot_frame='query', nb_top=16)]


def _cuda():
    try:
        import cupy  # noqa: F401
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


@pytest.fixture(scope='module')
def scene():
    """The scene of tests/test_vote3d.py: a query at a known pose with a tilt (yaw 0.7, pitch 0.05, roll -0.03)."""
    rng = np.random.default_rng(3)
    n = 1500
    xyz = np.c_[rng.uniform(0, 400, n), rng.uniform(-25, 25, n), rng.uniform(-2, 6, n)] + OFFSET
    views = [np.flatnonzero(np.abs(xyz[:, 0] - OFFSET[0] - c) < 40) for c in range(0, 420, 20)]
    tuples, hashes = map_tuples(xyz, views, EngineConfig())
    center = OFFSET + np.array([200.0, 0.0, 0.0])
    near = np.flatnonzero(np.linalg.norm(xyz[:, :2] - center[:2], axis=1) < 50)
    near = near[rng.random(len(near)) < 0.7]
    R = Rotation.from_euler('zyx', [0.7, 0.05, -0.03]).as_matrix()
    t = center + np.array([0.3, -0.2, 0.4])
    q = (xyz[near] - t) @ R + rng.normal(0, 0.04, (len(near), 3))
    order = np.lexsort((np.arange(n), xyz[:, 0]))                  # an object order along the drive (x)
    return dict(xyz=xyz, tuples=tuples, hashes=hashes, q=np.concatenate([q, rng.uniform(-50, 50, (30, 3))]), R=R, t=t,
                map=CpuMap(xyz, tuples, hashes, CFG.hash_radius, CFG.verification_radius, store=True),
                map8=CpuMap(xyz, tuples, hashes, CFG.hash_radius, CFG.verification_radius, objorder=order),
                order=order)


def _cpu(sc, spec, m='map', **opt):
    return CpuEngine(sc[m], 4, values_quads(CFG, VOTE, 1024), {'threads': 4, **opt}, v3=parse_options(spec), vote=VOTE)


def _same(a, b, atol=1e-9):
    for k in ('candidates', 'fits', 'groups', 'tuples', 'probes', 'bins', 'members'):
        assert a.get(k) == b.get(k), k
    for k in ('votes', 'count', 'pairs'):
        np.testing.assert_array_equal(a[k], b[k])
    for k in ('R', 't', 'R_pool', 't_pool'):
        np.testing.assert_allclose(a[k], b[k], rtol=0, atol=atol)


def _top(r):
    return int(np.lexsort((-np.asarray(r['votes']), -r['count']))[0])


@pytest.mark.parametrize('spec', SPECS[:3])
def test_finds_the_pose(scene, spec):
    r = _cpu(scene, spec).run(scene['q'])
    b = _top(r)
    assert r['count'][b] >= 40
    np.testing.assert_allclose(r['t'][b], scene['t'], atol=0.2)
    assert Rotation.from_matrix(r['R'][b].T @ scene['R']).magnitude() < math.radians(1.0)


@pytest.mark.parametrize('spec', SPECS[1:3])
def test_rotation_invariant(scene, spec):
    """Frame of the query: the turned query gives the same groups, votes and counts, and the same poses turned back."""
    e = _cpu(scene, spec)
    q = scene['q']
    a = e.run(q)
    for seed in range(4):
        Q = query_rotation(seed, 'test')
        b = e.run(q @ Q.T)
        assert a['groups'] == b['groups'] > 0
        np.testing.assert_array_equal(a['count'], b['count'])
        np.testing.assert_array_equal(a['votes'], b['votes'])
        ok = a['count'] >= 3
        np.testing.assert_allclose(a['t'][ok], b['t'][ok], rtol=0, atol=1e-7)
        np.testing.assert_allclose(a['R'][ok], b['R'][ok] @ Q, rtol=0, atol=1e-9)


def test_threads_and_variants_same(scene):
    """1 and 8 threads, stored descriptors, ISPC and the 8-byte map quads: the same result bit by bit."""
    from ellipse_recog.cpu import build
    spec = SPECS[1]
    a = _cpu(scene, spec, threads=1).run(scene['q'])
    variants = [dict(threads=8), dict(store=True), dict(par_min=10)]
    if build.ispc_path():
        variants += [dict(simd='ispc'), dict(simd='ispc', store=True)]
    for v in variants:
        _same(a, _cpu(scene, spec, **v).run(scene['q']), atol=0)
    for v in [dict(), dict(threads=1)] + ([dict(simd='ispc')] if build.ispc_path() else []):
        _same(a, _cpu(scene, spec, m='map8', **v).run(scene['q']), atol=0)


def test_keeps_no_state(scene):
    """A small query after a larger one on the same engine gives the result of a fresh engine."""
    small = scene['q'][::3]
    fresh = _cpu(scene, SPECS[1], threads=8, par_min=100).run(small)
    e = _cpu(scene, SPECS[1], threads=8, par_min=100)
    e.run(scene['q'])
    _same(fresh, e.run(small), atol=0)


def test_packed_quads(scene):
    """The 8-byte map quads decode to the plain rows (also with a limit that sends most quads to the side table)."""
    plain = scene['map'].mtup
    for limit in (4095, 300, 20):
        m = CpuMap(scene['xyz'], scene['tuples'], scene['hashes'], CFG.hash_radius, CFG.verification_radius,
                   objorder=scene['order'], pack_limit=limit)
        assert m.mtup is None and m.packed['nexc'] == pack_quads(plain, scene['order'], limit)['nexc']
        np.testing.assert_array_equal(quad_rows(m, np.arange(len(plain))), plain)
        if limit == 20:
            assert m.packed['nexc'] > len(plain) // 4
        e = CpuEngine(m, 4, values_quads(CFG, VOTE, 1024), {'threads': 2}, v3=parse_options(SPECS[1]), vote=VOTE)
        _same(e.run(scene['q']), _cpu(scene, SPECS[1]).run(scene['q']), atol=0)


def test_topk_order():
    """The order of the top bins: for k > 32 votes descending, ties by key (the measured rule of CUDA torch.topk); for
    k <= 32 the bitonic rule of tests/test_cpu_engine.py."""
    from test_cpu_engine import _topk_rule
    rng = np.random.default_rng(0)
    for n in list(range(1, 60)) + [500, 3000, 70_000]:
        for mode in range(3):
            v = (rng.integers(1, 4, n) if mode == 0 else rng.geometric(0.5 if mode == 1 else 0.05, n)).astype(np.int64)
            for k in sorted({min(n, kk) for kk in (5, 32, 33, 100, 1024)}):
                tv, ti = topk_v3(v, k)
                if k <= 32:
                    rv, ri = _topk_rule(v, k)
                else:
                    ri = np.lexsort((np.arange(n), -v))[:k]
                    rv = v[ri]
                np.testing.assert_array_equal(tv, rv)
                np.testing.assert_array_equal(ti, ri)


@pytest.mark.skipif(not _cuda(), reason='no CUDA device')
def test_topk_matches_cuda():
    """The selection and order of the top bins equal torch.topk on CUDA (values and indices, ties included)."""
    import torch
    rng = np.random.default_rng(2)
    for n in list(range(1, 40)) + [200, 1500, 50_000, 150_000]:
        for mode in range(3):
            v = (rng.integers(1, 4, n) if mode == 0 else rng.geometric(0.5 if mode == 1 else 0.05, n)).astype(np.int64)
            for k in sorted({min(n, kk) for kk in (5, 16, 32, 33, 64, 1024)}):
                t = torch.topk(torch.as_tensor(v, device='cuda'), k)
                tv, ti = topk_v3(v, k)
                np.testing.assert_array_equal(tv, t.values.cpu().numpy())
                np.testing.assert_array_equal(ti, t.indices.cpu().numpy())


@pytest.mark.skipif(not _cuda(), reason='no CUDA device')
@pytest.mark.parametrize('step', [10.0, 15.0])
def test_neighbour_rows_match_kernel(scene, step):
    """Every rotation cell of the cube (4 faces x n^3) as a top bin: the sorted unique neighbour keys of the kernel
    v3_nbsum and of the CPU are the same (a neighbour beyond a face border goes through tan and atan of each platform;
    some of these centres lie on a border, where the clamp or a tie of two equal components decides)."""
    import torch
    from ellipse_recog.gpu import vote3d as V
    for z in (0.0, 3.0):
        e = _cpu(scene, dict(bins='quat', border='nbsum', rot_step_deg=step, vote_z=z))
        lay = np.ctypeslib.as_array(e.p.lay).copy()
        bx, by, bz = (int(v) for v in lay[5:8])
        S, NB = (1024, 729) if bz else (256, 243)
        for tr in ((5, 7, 3), (0, 0, 0), ((1 << bx) - 1, (1 << by) - 1, (1 << bz) - 1 if bz else 0)):
            keys = np.sort(v3_all_rotation_keys(lay, tr=tr))
            dev = 'cuda'
            ub = torch.as_tensor(keys, device=dev)
            votes = torch.ones(len(keys), dtype=torch.int64, device=dev)
            tidx = torch.arange(len(keys), device=dev)
            nbk = torch.empty((len(keys), S), dtype=torch.int64, device=dev)
            nbn = torch.empty(len(keys), dtype=torch.int32, device=dev)
            nbv = torch.empty(len(keys), dtype=torch.int64, device=dev)
            V.launch('v3_nbsum', len(keys), 256, tidx, np.int32(len(keys)), ub, votes, np.int32(len(keys)),
                     torch.as_tensor(lay, device=dev), np.int32(S), nbk, nbn, nbv)
            g, gn = nbk.cpu().numpy(), nbn.cpu().numpy()
            for table in (True, False):
                rows, n = e.v3_rows(keys, table=table)
                assert rows.shape[1] == NB
                np.testing.assert_array_equal(gn, n)
                np.testing.assert_array_equal(np.where(np.arange(NB)[None, :] < n[:, None], g[:, :NB], 0),
                                              np.where(np.arange(NB)[None, :] < n[:, None], rows, 0))


@pytest.mark.skipif(not _cuda(), reason='no CUDA device')
@pytest.mark.parametrize('spec', SPECS)
def test_matches_kernels(scene, spec):
    """The CPU engine gives the result of gpu/vote3d.run_vote_v3 (in-place lookup without stored descriptors): the same
    candidates, fits, bins, groups, votes, counts and pairs, poses within 1e-9."""
    from types import SimpleNamespace
    import torch
    from ellipse_recog.gpu import vote3d as V
    from ellipse_recog.gpu.backend import Backend
    from ellipse_recog.gpu.lookup_inplace import InplaceGrid
    from ellipse_recog.tuplehash.descriptors import Descriptor
    xm = torch.as_tensor(scene['xyz'], dtype=torch.float64, device='cuda').contiguous()
    lk = InplaceGrid(scene['hashes'], CFG.hash_radius, tuples=scene['tuples'], xm=xm, fmt='none')
    index = SimpleNamespace(xy=scene['xyz'], descriptor=Descriptor('frame', 3, 4), tuples=None, hashes=None)
    be = Backend(index, CFG, cap=1024, lookup=lk)
    opt = parse_options(spec)
    e = _cpu(scene, spec)
    for qq in (scene['q'], scene['q'][::2], scene['q'] @ query_rotation(1, 'x').T):
        a, b = V.run_vote_v3(be, qq, VOTE, opt), e.run(qq)
        _same(a, b)
        # matches: the GPU writes them in the order of atomic counters, the CPU in query order: the same sets
        ma = np.c_[a['match_pose'], a['match_q'], a['match_m']]
        mb = np.c_[b['match_pose'], b['match_q'], b['match_m']]
        np.testing.assert_array_equal(ma[np.lexsort(ma.T[::-1])], mb[np.lexsort(mb.T[::-1])])
