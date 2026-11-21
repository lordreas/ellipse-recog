"""Number formats that bound the map size (docs/scale_limits.md).

- The key widths of ``cuda/item_math.cuh`` equal ``gpu/limits.py``.
- Map objects with indices above 2^23 (a map with 2^23 + 11 far padding objects in front of a small scene): the CPU
  engine and the kernels give the result of the scene alone (pooled-pair keys and count keys with wide map objects).
- The option ``count_local``: the counts and the status do not change when the whole map and the query's place move
  by 1,000 km (with the reference count and its centre pinned they may), the count equals the float64 count at the
  pooled pose, the CPU engine and the kernels agree, and with the option off nothing changes.
"""
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ellipse_recog.core.engine import config_from_dict
from ellipse_recog.core.tuples import map_tuples
from ellipse_recog.core.types import EngineConfig
from ellipse_recog.cpu.engine import CpuEngine, CpuMap, values_quads, values_triples
from ellipse_recog.gpu import limits
from ellipse_recog.gpu.count_grid import count_float64, local_grid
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
VOTE = {**VOTE_DEFAULTS, 'max_candidates': 4_000_000}
PAD = (1 << 23) + 11                     # padding objects in front of the scene: scene indices above 2^23
SHIFT = np.array([999_999.0, -300_000.0, 0.0])    # 1,044 km; a multiple of the 3 m vote cells of the triples


def _cuda():
    try:
        import cupy  # noqa: F401
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def test_header_constants():
    src = (Path(limits.__file__).parent / 'cuda' / 'item_math.cuh').read_text()
    got = {k: int(v) for k, v in re.findall(r'#define (PK_QBITS|PK_MBITS|CK_EBITS) (\d+)', src)}
    assert got == dict(PK_QBITS=limits.PK_QBITS, PK_MBITS=limits.PK_MBITS, CK_EBITS=limits.CK_EBITS)
    assert limits.PK_QBITS + limits.PK_MBITS == 40 and limits.PK_MBITS >= 27
    with pytest.raises(ValueError):
        limits.check_key_limits(n_map=1 << limits.PK_MBITS)
    with pytest.raises(ValueError):
        limits.check_key_limits(n_query=1 << limits.PK_QBITS)


def _scene(kind: int, seed: int):
    """A levelled synthetic map (triples: kind 3, quads: kind 4) and a query at a known pose."""
    rng = np.random.default_rng(seed)
    n = 1500
    xyz = np.c_[rng.uniform(0, 400, n), rng.uniform(-25, 25, n), rng.uniform(-2, 6, n)] + OFFSET
    views = [np.flatnonzero(np.abs(xyz[:, 0] - OFFSET[0] - c) < 40) for c in range(0, 420, 20)]
    cfg = config_from_dict(FROZEN) if kind == 3 else EngineConfig()
    tuples, hashes = map_tuples(xyz, views, cfg)
    center = OFFSET + np.array([200.0, 0.0, 0.0])
    near = np.flatnonzero(np.linalg.norm(xyz[:, :2] - center[:2], axis=1) < 50)
    near = near[rng.random(len(near)) < 0.7]
    a = 0.7
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    t = center + np.array([0.3, -0.2, 0.4])
    q = (xyz[near] - t) @ R + rng.normal(0, 0.04, (len(near), 3))
    q = np.concatenate([q, rng.uniform(-50, 50, (30, 3)) * np.array([1, 1, 0.05])])
    return dict(xyz=xyz, tuples=tuples, hashes=hashes, q=q, cfg=cfg, kind=kind)


@pytest.fixture(scope='module')
def scenes():
    return {3: _scene(3, 11), 4: _scene(4, 3)}


@pytest.fixture(scope='module')
def padding():
    """2^23 + 11 objects 50 km before the scene (lower grid cells, so the scene's grid entries are above 2^23 too)."""
    rng = np.random.default_rng(5)
    return OFFSET + np.array([-50_000.0, 0.0, 0.0]) + rng.uniform(0, 100, (PAD, 3)) * np.array([1, 0.5, 0.05])


def _values(sc):
    return values_triples(sc['cfg']) if sc['kind'] == 3 else values_quads(QCFG, VOTE, 1024)


def _radii(sc):
    return (sc['cfg'].hash_radius, sc['cfg'].count_radius) if sc['kind'] == 3 else \
        (QCFG.hash_radius, QCFG.verification_radius)


V3 = dict(bins='quat', border='nbsum', rot_frame='query')       # the bins of the quad reference v3_quat_nb_q


def _cpu(sc, xyz, tuples, **kw):
    from ellipse_recog.gpu.vote3d_config import parse_options
    cmap = CpuMap(xyz, tuples, sc['hashes'], *_radii(sc), **kw)
    if sc['kind'] == 3:
        return CpuEngine(cmap, 3, _values(sc), {'threads': 4})
    return CpuEngine(cmap, 4, _values(sc), {'threads': 4}, v3=parse_options(V3), vote=VOTE)


def _same(a, b, shift_m=None, atol=1e-9):
    assert a['groups'] == b['groups'] > 0
    for k in ('candidates', 'fits'):
        assert a[k] == b[k], k
    for k in ('votes', 'count', 'pairs'):
        np.testing.assert_array_equal(a[k], b[k])
    # the matches as a set (group_solve of the quads appends them in the order of shared-memory atomics)
    ma = np.unique(np.c_[a['match_pose'], a['match_q'], a['match_m'] + (shift_m or 0)], axis=0)
    mb = np.unique(np.c_[b['match_pose'], b['match_q'], b['match_m']], axis=0)
    np.testing.assert_array_equal(ma, mb)
    for k in ('R', 'R_pool'):
        np.testing.assert_allclose(a[k], b[k], rtol=0, atol=atol)


@pytest.mark.parametrize('kind', [3, 4])
def test_cpu_map_objects_above_2_23(scenes, padding, kind):
    """The scene behind 2^23 + 11 padding objects: the same groups, counts, matches (indices shifted) and poses."""
    sc = scenes[kind]
    c0 = sc['xyz'].mean(0)                       # the reference count with the scene's centre in both maps
    a = _cpu(sc, sc['xyz'], sc['tuples'], count_center=c0).run(sc['q'])
    big = np.concatenate([padding, sc['xyz']])
    b = _cpu(sc, big, sc['tuples'] + PAD, count_center=c0).run(sc['q'])
    _same(a, b, PAD)
    assert b['match_m'].min() >= 1 << 23
    for k in ('t', 't_pool'):
        np.testing.assert_allclose(a[k], b[k], rtol=0, atol=1e-9)


def _gpu(sc, xyz, tuples, **kw):
    import torch
    if sc['kind'] == 3:
        from ellipse_recog.gpu.backend_tri import TripleBackend
        be = TripleBackend(xyz, tuples, sc['hashes'], sc['cfg'], lookup=dict(kind='inplace', fmt='none'), **kw)
        return be, lambda q: be.run_compact(q)
    from types import SimpleNamespace
    from ellipse_recog.gpu.backend import Backend
    from ellipse_recog.gpu.lookup_inplace import InplaceGrid
    from ellipse_recog.gpu.vote3d import run_vote_v3
    from ellipse_recog.gpu.vote3d_config import parse_options
    from ellipse_recog.tuplehash.descriptors import Descriptor
    xm = torch.as_tensor(xyz, dtype=torch.float64, device='cuda').contiguous()
    lk = InplaceGrid(sc['hashes'], QCFG.hash_radius, tuples=tuples, xm=xm, fmt='none')
    index = SimpleNamespace(xy=xyz, descriptor=Descriptor('frame', 3, 4), tuples=None, hashes=None)
    be = Backend(index, QCFG, cap=1024, lookup=lk, **kw)
    opt = parse_options(V3)
    return be, lambda q: run_vote_v3(be, q, VOTE, opt)


@pytest.mark.skipif(not _cuda(), reason='no CUDA device')
@pytest.mark.parametrize('kind', [3, 4])
def test_gpu_map_objects_above_2_23(scenes, padding, kind):
    import torch
    sc = scenes[kind]
    c0 = sc['xyz'].mean(0)
    _, run = _gpu(sc, sc['xyz'], sc['tuples'], count_center=c0)
    a = run(sc['q'])
    big = np.concatenate([padding, sc['xyz']])
    be, run = _gpu(sc, big, sc['tuples'] + PAD, count_center=c0)
    b = run(sc['q'])
    _same(a, b, PAD)
    assert b['match_m'].min() >= 1 << 23
    for k in ('t', 't_pool'):
        np.testing.assert_allclose(a[k], b[k], rtol=0, atol=1e-9)
    del be, run
    torch.cuda.empty_cache()


def _top(r):
    return int(np.lexsort((-np.asarray(r['votes']), -r['count']))[0])


@pytest.mark.parametrize('kind', [3, 4])
def test_cpu_count_local(scenes, kind):
    """count_local: the same counts at 0 and 1,044 km, the float64 count at every pooled pose, and with the option off
    the result of the reference."""
    from ellipse_recog.core.decision import NFA_SHIFTS
    sc = scenes[kind]
    ref = _cpu(sc, sc['xyz'], sc['tuples']).run(sc['q'])
    pinned = _cpu(sc, sc['xyz'], sc['tuples'], count_center=sc['xyz'].mean(0)).run(sc['q'])
    _same(ref, pinned)                                     # the pinned centre is the mean: nothing changes
    e0 = _cpu(sc, sc['xyz'], sc['tuples'], count_local=True)
    a = e0.run(sc['q'])
    e1 = _cpu(sc, sc['xyz'] + SHIFT, sc['tuples'], count_local=True)
    b = e1.run(sc['q'])
    _same(a, b, atol=1e-9)
    ok = a['pairs'] >= 3                                   # groups with a pose
    np.testing.assert_allclose(b['t'][ok] - SHIFT, a['t'][ok], rtol=0, atol=1e-6)
    r = _radii(sc)[1]
    for g in range(a['groups']):
        assert a['count'][g] == count_float64(sc['xyz'], sc['q'], a['R_pool'][g], a['t_pool'][g], r) or \
            a['pairs'][g] < 3
    top = _top(a)
    s0 = e0.shift_counts(a['R_pool'][top], a['t_pool'][top], NFA_SHIFTS, sc['q'])
    s1 = e1.shift_counts(b['R_pool'][top], b['t_pool'][top], NFA_SHIFTS, sc['q'])
    np.testing.assert_array_equal(s0, s1)


@pytest.mark.skipif(not _cuda(), reason='no CUDA device')
@pytest.mark.parametrize('kind', [3, 4])
def test_gpu_count_local(scenes, kind):
    """The kernels with count_local: the CPU engine's result, the same counts at 0 and 1,044 km, the same local-term
    counts; with the option off and no centre the reference's result."""
    from ellipse_recog.core.decision import NFA_SHIFTS
    from ellipse_recog.gpu.kernels_tri import shift_counts
    sc = scenes[kind]
    be0, run0 = _gpu(sc, sc['xyz'], sc['tuples'], count_local=True)
    a = run0(sc['q'])
    cpu = _cpu(sc, sc['xyz'], sc['tuples'], count_local=True).run(sc['q'])
    _same(a, cpu)
    be1, run1 = _gpu(sc, sc['xyz'] + SHIFT, sc['tuples'], count_local=True)
    b = run1(sc['q'])
    _same(a, b)
    ok = a['pairs'] >= 3
    np.testing.assert_allclose(b['t'][ok] - SHIFT, a['t'][ok], rtol=0, atol=1e-6)
    grid0 = be0.objects if kind == 3 else be0._vote_grid
    grid1 = be1.objects if kind == 3 else be1._vote_grid
    top = _top(a)
    s0 = shift_counts(a['R_pool'][top], a['t_pool'][top], NFA_SHIFTS, be0.upload(sc['q']), grid0)
    s1 = shift_counts(b['R_pool'][top], b['t_pool'][top], NFA_SHIFTS, be1.upload(sc['q']), grid1)
    np.testing.assert_array_equal(s0, s1)
    _, run_ref = _gpu(sc, sc['xyz'], sc['tuples'])
    _same(run_ref(sc['q']), _cpu(sc, sc['xyz'], sc['tuples']).run(sc['q']))


def test_local_grid_cells():
    """Every object within the radius of a point lies in the 2 x 2 cells of the point's window (float64 cells)."""
    rng = np.random.default_rng(1)
    xyz = rng.uniform(-30, 30, (4000, 3)) + np.array([7.5e5, -2.5e5, 0.0])
    g = local_grid(xyz, 0.8)
    cell = np.empty(len(xyz), np.int64)
    ij = np.floor((xyz[:, :2] - g['lo']) / g['c']).astype(np.int64)
    cell[:] = ij[:, 0] * g['ny'] + ij[:, 1]
    for p in rng.uniform(-28, 28, (200, 3)) + np.array([7.5e5, -2.5e5, 0.0]):
        near = np.flatnonzero(np.linalg.norm(xyz - p, axis=1) <= 0.8)
        b = np.floor(((p[:2] - 0.8) - g['lo']) / g['c']).astype(np.int64)
        win = {(b[0] + i) * g['ny'] + b[1] + j for i in (0, 1) for j in (0, 1)}
        assert set(cell[near].tolist()) <= win


@pytest.mark.parametrize('name', ['v3_quat_nb_q8', 'ours_cpu_v3'])
def test_method_count_default(name):
    """count_local is the methods' default from 2026-11-21 (stored in the parameters); count_local = false and the test
    value count_center give the float32 count of the runs before."""
    import tomllib
    from ellipse_recog.api import make_method
    root = Path(limits.__file__).resolve().parents[3]
    base = tomllib.loads((root / 'configs' / 'boreas' / 'cpu3d_gs.toml').read_text())['methods'][name]
    for extra, want in (({}, True), ({'count_local': False}, False), ({'count_center': [1.0, 2.0, 3.0]}, False),
                        ({'count_local': True}, True)):
        p = {**base, **extra}
        m = make_method(p.pop('method'), p)
        assert m.count_local is want and m.params['count_local'] is want
    with pytest.raises(ValueError):
        p = {**base, 'count_local': True, 'count_center': [1.0, 2.0, 3.0]}
        make_method(p.pop('method'), p)


@pytest.fixture(scope='module')
def big_quads(scenes):
    """The quad scene behind 2^25 + 11 padding objects (more than the 25-bit anchor of the 8-byte quads holds)."""
    sc = scenes[4]
    n = (1 << limits.QUAD8_ANCHOR_BITS) + 11
    rng = np.random.default_rng(7)
    pad = OFFSET + np.array([-50_000.0, 0.0, 0.0]) + rng.uniform(0, 100, (n, 3)) * np.array([1, 0.5, 0.05])
    xyz = np.concatenate([pad, sc['xyz']])
    del pad
    return dict(xyz=xyz, tuples=sc['tuples'] + n, n=n, order=np.arange(len(xyz))[::-1].copy())


def test_cpu_quads_above_2_25_objects(scenes, big_quads):
    """8-byte quads requested on a map above 2^25 objects: the 16-byte form, the result of the 16-byte map."""
    from ellipse_recog.gpu.vote3d_config import parse_options
    sc, b = scenes[4], big_quads
    assert not limits.quad8_fits(len(b['xyz']))

    def run(m):
        return CpuEngine(m, 4, _values(sc), {'threads': 4}, v3=parse_options(V3), vote=VOTE).run(sc['q'])

    m8 = CpuMap(b['xyz'], b['tuples'], sc['hashes'], *_radii(sc), objorder=b['order'], count_local=True)
    assert m8.packed is None and m8.mtup is not None
    a = run(m8)
    del m8
    c = run(CpuMap(b['xyz'], b['tuples'], sc['hashes'], *_radii(sc), count_local=True))
    _same(a, c)
    np.testing.assert_array_equal(a['t'], c['t'])
    assert a['match_m'].min() >= b['n']


@pytest.mark.skipif(not _cuda(), reason='no CUDA device')
def test_gpu_quads_above_2_25_objects(scenes, big_quads):
    import torch
    from types import SimpleNamespace
    from ellipse_recog.gpu.backend import Backend
    from ellipse_recog.gpu.lookup_inplace import InplaceGrid
    from ellipse_recog.gpu.vote3d import run_vote_v3
    from ellipse_recog.gpu.vote3d_config import parse_options
    from ellipse_recog.tuplehash.descriptors import Descriptor
    sc, b = scenes[4], big_quads
    xm = torch.as_tensor(b['xyz'], dtype=torch.float64, device='cuda').contiguous()
    out = []
    for pack in (True, False):
        lk = InplaceGrid(sc['hashes'], QCFG.hash_radius, tuples=b['tuples'], xm=xm, fmt='none')
        if pack:
            lk.pack(b['order'])
        assert lk.form == 'plain' and lk.mtup is not None
        index = SimpleNamespace(xy=b['xyz'], descriptor=Descriptor('frame', 3, 4), tuples=None, hashes=None)
        be = Backend(index, QCFG, cap=1024, lookup=lk, count_local=True)
        out.append(run_vote_v3(be, sc['q'], VOTE, parse_options(V3)))
        del be, lk
        torch.cuda.empty_cache()
    _same(out[0], out[1])
    assert out[0]['match_m'].min() >= b['n']
