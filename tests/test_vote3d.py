"""Upright-free vote bins (docs/scale_vote3d.md, gpu/vote3d.py): with today's bins and no gate the v3 pipeline gives
the result of Backend.run_vote_compact; the quaternion cube bins and the lattice find the true group; with the frame of
the query (rot_frame = 'query') the result does not change when the query objects are turned (rotation test); a gate of
180 deg changes nothing."""
import math

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('cupy')
if not torch.cuda.is_available():
    pytest.skip('no CUDA device', allow_module_level=True)

from types import SimpleNamespace  # noqa: E402

from scipy.spatial.transform import Rotation  # noqa: E402

from ellipse_recog.core.tuples import map_tuples  # noqa: E402
from ellipse_recog.core.types import EngineConfig  # noqa: E402
from ellipse_recog.gpu import vote3d as V  # noqa: E402
from ellipse_recog.gpu.backend import Backend  # noqa: E402
from ellipse_recog.gpu.lookup_inplace import InplaceGrid  # noqa: E402
from ellipse_recog.methods.ours_vote import VOTE_DEFAULTS  # noqa: E402
from ellipse_recog.tuplehash.descriptors import Descriptor  # noqa: E402
from ellipse_recog.tuplehash.index import SpatialConfig  # noqa: E402

OFFSET = np.array([2345.678, -1234.567, 3.0])
CFG = SpatialConfig(noise=0.1, hash_radius=0.8, fit_radius=0.5, verification_radius=0.8, neighborhood_radius=25.0,
                    min_span=4.0, max_span=40.0)
VOTE = {**VOTE_DEFAULTS, 'max_candidates': 4_000_000}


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
    R = Rotation.from_euler('zyx', [a, 0.05, -0.03]).as_matrix()
    t = center + np.array([0.3, -0.2, 0.4])
    q = (xyz[near] - t) @ R + rng.normal(0, 0.04, (len(near), 3))
    return dict(xyz=xyz, tuples=tuples, hashes=hashes, q=np.concatenate([q, rng.uniform(-50, 50, (30, 3))]), R=R, t=t)


@pytest.fixture(scope='module')
def backend(scene):
    xm = torch.as_tensor(scene['xyz'], dtype=torch.float64, device='cuda').contiguous()
    lk = InplaceGrid(scene['hashes'], CFG.hash_radius, tuples=scene['tuples'], xm=xm, fmt='none')
    index = SimpleNamespace(xy=scene['xyz'], descriptor=Descriptor('frame', 3, 4), tuples=None, hashes=None)
    return Backend(index, CFG, cap=1024, lookup=lk)


def _same(a, b, atol=1e-9):
    for k in ('candidates', 'fits', 'groups', 'tuples', 'probes'):
        assert a[k] == b[k], k
    for k in ('votes', 'count', 'pairs'):
        np.testing.assert_array_equal(a[k], b[k])
    for k in ('R', 't', 'R_pool', 't_pool'):
        np.testing.assert_allclose(a[k], b[k], rtol=0, atol=atol)


def _top(r):
    return int(np.lexsort((-np.asarray(r['votes']), -r['count']))[0])


def test_options_off_same_as_compact(scene, backend):
    """bins = 'xyyaw' without a gate: the keys, the choice and the members of run_vote_compact."""
    q = scene['q']
    opt = V.parse_options({})
    for qq in (q, q[::2], q[: len(q) // 2]):
        _same(backend.run_vote_compact(qq, VOTE), V.run_vote_v3(backend, qq, VOTE, opt))
    c = V.run_vote_v3(backend, q, VOTE, opt, member_cap=1)          # member buffer too small: repeated
    assert c.get('repeated') == 1
    _same(backend.run_vote_compact(q, VOTE), c)


def test_gate_180_changes_nothing(scene, backend):
    q = scene['q']
    a = V.run_vote_v3(backend, q, VOTE, V.parse_options({}))
    b = V.run_vote_v3(backend, q, VOTE, V.parse_options({'rot_gate_deg': 180.0}))
    _same(a, b)
    assert b['members_gated'] == b['members']


@pytest.mark.parametrize('spec', [dict(bins='quat'), dict(bins='quat', border='nbsum'), dict(bins='perm'),
                                  dict(bins='quat', vote_z=3.0), dict(bins='perm', vote_z=3.0),
                                  dict(bins='xyyaw', rot_gate_deg=10.0)])
def test_true_group_found(scene, backend, spec):
    r = V.run_vote_v3(backend, scene['q'], VOTE, V.parse_options(spec))
    b = _top(r)
    assert r['count'][b] >= 40
    np.testing.assert_allclose(r['t'][b], scene['t'], atol=0.2)
    ang = Rotation.from_matrix(r['R'][b].T @ scene['R']).magnitude()
    assert ang < math.radians(1.0)


@pytest.mark.parametrize('spec', [dict(bins='quat', rot_frame='query'), dict(bins='quat', border='nbsum', rot_frame='query'),
                                  dict(bins='perm', rot_frame='query'), dict(bins='quat', vote_z=3.0, rot_frame='query')])
def test_rotation_invariant(scene, backend, spec):
    """Rotation test: the query objects turned by random rotations give the same groups (votes, counts) and, turned
    back, the same poses up to rounding."""
    opt = V.parse_options(spec)
    q = scene['q']
    a = V.run_vote_v3(backend, q, VOTE, opt)
    for seed in range(4):
        Q = V.query_rotation(seed, 'test')
        b = V.run_vote_v3(backend, q @ Q.T, VOTE, opt)
        assert a['groups'] == b['groups']
        np.testing.assert_array_equal(a['count'], b['count'])
        np.testing.assert_allclose(np.asarray(a['votes'], float), np.asarray(b['votes'], float), rtol=0, atol=1e-6)
        ok = a['count'] >= 3            # a group fitted on fewer than 3 pairs has the identity rotation (count 0)
        np.testing.assert_allclose(a['t'][ok], b['t'][ok], rtol=0, atol=1e-7)
        np.testing.assert_allclose(a['R'][ok], b['R'][ok] @ Q, rtol=0, atol=1e-9)


def test_frames_do_not_mix(scene, backend):
    """A query-frame variant writes its frame into its own buffer: a map-frame variant on the same back-end gives the
    same result before and after it."""
    q = scene['q']
    a = V.run_vote_v3(backend, q, VOTE, V.parse_options(dict(bins='quat', border='nbsum')))
    V.run_vote_v3(backend, q @ V.query_rotation(5, 'x').T, VOTE, V.parse_options(dict(bins='quat', border='nbsum',
                                                                                       rot_frame='query')))
    _same(a, V.run_vote_v3(backend, q, VOTE, V.parse_options(dict(bins='quat', border='nbsum'))))


def test_quat_cells():
    """Cells of the quaternion cube: the tangent warp gives a largest / smallest volume ratio of 2.11 at n = 18 (no warp
    13.2); a Monte Carlo count of uniform rotations agrees with the quadrature."""
    n = V.rot_cells(10.0)
    assert n == 18
    share = V.cube_cell_volumes(n)
    assert 4 * share.sum() == pytest.approx(1.0)
    assert share.max() / share.min() == pytest.approx(2.107, abs=0.01)
    plain = V.cube_cell_volumes(n, warp=False)
    assert plain.max() / plain.min() == pytest.approx(13.18, abs=0.05)
    q = Rotation.random(400_000, random_state=np.random.default_rng(0)).as_quat()[:, [3, 0, 1, 2]]
    k = np.argmax(np.abs(q), 1)
    assert np.allclose(np.bincount(k, minlength=4) / len(q), 0.25, atol=0.005)
    others = np.array([[j for j in range(4) if j != f] for f in range(4)])[k]
    u = np.take_along_axis(q, others, 1) / q[np.arange(len(q)), k][:, None]
    idx = np.clip(np.floor((np.arctan(u) * 4 / np.pi + 1) * 0.5 * n).astype(int), 0, n - 1)
    centre = (idx == n // 2).all(1).mean() / 4, ((idx == 0).all(1)).mean() / 4
    assert centre[0] == pytest.approx(share[n // 2, n // 2, n // 2], rel=0.25)
    assert centre[1] == pytest.approx(share[0, 0, 0], rel=0.25)


def test_lattice_density():
    """The lattice of the splat ((d+1) A*_d, generated by the canonical simplex vertices) seen through the elevation
    (orthonormal basis of the hyperplane times alpha) has one vertex per unit volume of the input space."""
    for d in (6, 7):
        E = np.zeros((d + 1, d))
        for i in range(d):
            E[:i + 1, i] = 1
            E[i + 1, i] = -(i + 1)
            E[:, i] /= np.sqrt((i + 1) * (i + 2))
        np.testing.assert_allclose(E.T @ E, np.eye(d), atol=1e-12)
        B = np.array([[r if j <= d - r else r - (d + 1) for j in range(d + 1)] for r in range(1, d + 1)]).T
        assert abs(np.linalg.det(E.T @ B)) / V.lattice_alpha(d) ** d == pytest.approx(1.0)
