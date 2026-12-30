"""A query with more landmarks than the group kernels hold in shared memory (2,144 for ``group_solve3``, 3,464 for
``group_pool``, 3,754 for ``shift_counts``): the kernels run the same code on per-block scratch in global memory
(``kernels_tri.block_scratch``). Before 2026-12-30 such a query raised ValueError."""
import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('cupy')
if not torch.cuda.is_available():
    pytest.skip('no CUDA device', allow_module_level=True)

from ellipse_recog.core.decision import NFA_SHIFTS  # noqa: E402
from ellipse_recog.core.engine import Engine, config_from_dict  # noqa: E402
from ellipse_recog.core.types import LandmarkSet  # noqa: E402
from ellipse_recog.gpu import kernels_tri as KT  # noqa: E402
from ellipse_recog.gpu.backend_tri import TripleBackend  # noqa: E402

OFFSET = np.array([2345.678, -1234.567, 3.0])
FROZEN = dict(take=8, vote_dof='gravity', accept_count=24.0, accept_slope=0.13,
              extra=dict(tuple='triple_gravity', regroup=1.5))
KEYS = ('votes', 'count', 'pairs', 'R', 't', 'R_pool', 't_pool', 'match_q', 'match_m')


@pytest.fixture(scope='module')
def scene():
    """A dense levelled map (16,000 landmarks on 400 m x 60 m) and a query of about 4,500 landmarks at a known pose."""
    rng = np.random.default_rng(7)
    n = 16000
    xyz = np.c_[rng.uniform(0, 400, n), rng.uniform(-30, 30, n), rng.uniform(-2, 6, n)] + OFFSET
    views = [np.flatnonzero(np.abs(xyz[:, 0] - OFFSET[0] - c) < 45) for c in range(0, 420, 20)]
    cfg = config_from_dict(FROZEN)
    eng = Engine(LandmarkSet(xyz, views=views), cfg)
    center = OFFSET + np.array([200.0, 0.0, 0.0])
    near = np.flatnonzero(np.linalg.norm(xyz[:, :2] - center[:2], axis=1) < 70)
    near = near[rng.random(len(near)) < 0.75]
    a = 0.9
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    t = center + np.array([0.3, -0.2, 1.5])
    q = (xyz[near] - t) @ R + rng.normal(0, 0.04, (len(near), 3))
    q = np.concatenate([q, rng.uniform(-60, 60, (100, 3)) * np.array([1, 1, 0.05])])
    be = TripleBackend(xyz, eng.map_tuples, eng.map_hashes, cfg, lookup=dict(kind='inplace', sub=True))
    return dict(xyz=xyz, eng=eng, cfg=cfg, q=q, be=be, R=R, t=t)


def _same(a, b):
    assert a['candidates'] == b['candidates'] and a['fits'] == b['fits'] and a['groups'] == b['groups']
    for k in KEYS:
        np.testing.assert_array_equal(a[k], b[k])


def test_large_query_runs(scene):
    q, be = scene['q'], scene['be']
    assert len(q) > 4000 > KT.GROUP_SOLVE3_MAX
    got = be.run_compact(q)                     # raised ValueError (shared memory of group_pool) before 2026-12-30
    top = int(np.lexsort((-got['votes'], -got['count']))[0])
    # the right place: the inverse of the query's pose
    np.testing.assert_allclose(got['t'][top], scene['t'], atol=0.2)
    assert got['count'][top] > 1000
    # against the PyTorch engine (no shared-memory limit)
    res = scene['eng'].localize(LandmarkSet(q))
    order = np.lexsort((-got['votes'], -got['count']))
    np.testing.assert_array_equal(got['count'][order], res.groups['count'])
    np.testing.assert_array_equal(got['votes'][order], res.groups['votes'])
    np.testing.assert_allclose(got['t'][order], res.groups['t'], rtol=0, atol=1e-9)
    # shift_counts (3,754 objects in shared memory): against the engine's count function at the same poses
    from ellipse_recog.gpu import vote_ops as V
    sc = KT.shift_counts(got['R_pool'][top], got['t_pool'][top], NFA_SHIFTS, be.upload(q), be.objects)
    sh = torch.as_tensor(NFA_SHIFTS, dtype=torch.float64, device='cuda')
    A = torch.as_tensor(got['R_pool'][top], device='cuda')[None].expand(len(sh), -1, -1)
    b = torch.as_tensor(got['t_pool'][top], device='cuda')[None].repeat(len(sh), 1)
    b[:, :2] += sh
    ps = V.match_objects(scene['eng'].objects, A, b, torch.as_tensor(q, device='cuda'))[0]
    np.testing.assert_array_equal(sc, torch.bincount(ps, minlength=len(sh)).cpu().numpy())


def test_global_scratch_same_result(scene, monkeypatch):
    """The global-memory path gives bit-equal outputs on queries that fit in shared memory."""
    be = scene['be']
    for qq in (scene['q'][:2000], scene['q'][::3]):
        assert len(qq) <= KT.GROUP_SOLVE3_MAX
        a = be.run_compact(qq)
        top = int(np.lexsort((-a['votes'], -a['count']))[0])
        sa = KT.shift_counts(a['R_pool'][top], a['t_pool'][top], NFA_SHIFTS, be.upload(qq), be.objects)
        monkeypatch.setattr(KT, 'SHARED_MAX', 0)
        b = be.run_compact(qq)
        sb = KT.shift_counts(a['R_pool'][top], a['t_pool'][top], NFA_SHIFTS, be.upload(qq), be.objects)
        monkeypatch.undo()
        _same(a, b)
        np.testing.assert_array_equal(sa, sb)


def test_query_limit_is_clear(scene):
    """The one limit left: 8,191 query landmarks (13 bits of the query object in the pooled-pair keys), a clear error
    before any work."""
    q = np.random.default_rng(1).uniform(-50, 50, (1 << 13, 3))
    with pytest.raises(ValueError, match='pooled-pair keys'):
        scene['be'].run_compact(q)
    scene['be'].run_compact(q[:-1])             # 8,191 landmarks run
