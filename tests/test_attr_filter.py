"""Option attr_filter (docs/tuple_selectivity.md, task 4): the GPU shape code equals its processor reference, the
candidate test equals a direct evaluation, a filter that keeps everything gives the result of the run without it, and
wall edges are found on a synthetic L-shaped wall."""
import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('cupy')
if not torch.cuda.is_available():
    pytest.skip('no CUDA device', allow_module_level=True)

from ellipse_recog.core.engine import Engine, config_from_dict  # noqa: E402
from ellipse_recog.core.triples import PERM3  # noqa: E402
from ellipse_recog.core.types import LandmarkSet  # noqa: E402
from ellipse_recog.gpu.backend_tri import TripleBackend  # noqa: E402
from ellipse_recog.landmarks.shape_code import codes_numpy, codes_torch  # noqa: E402

OFFSET = np.array([2345.678, -1234.567, 3.0])
FROZEN = dict(take=8, vote_dof='gravity', accept_count=24.0, accept_slope=0.13,
              extra=dict(tuple='triple_gravity', regroup=1.5))


def _cloud(rng):
    g = rng.uniform(-30, 30, (20000, 2))
    ground = np.c_[g, rng.normal(0, 0.02, len(g))]
    posts = rng.uniform(-25, 25, (40, 2))
    pts = [ground]
    for c in posts:
        z = rng.uniform(0, rng.uniform(1, 5), 60)
        a = rng.uniform(0, 2 * np.pi, 60)
        pts.append(np.c_[c[0] + 0.2 * np.cos(a), c[1] + 0.2 * np.sin(a), z])
    return np.concatenate(pts).astype(np.float32), posts


def test_codes_torch_equal_numpy():
    rng = np.random.default_rng(3)
    p, posts = _cloud(rng)
    x = np.c_[posts[:20] + rng.normal(0, 0.3, (20, 2)), np.ones(20)]
    phis = 2 * np.pi * np.arange(36) / 36
    a = codes_numpy(p, x, phis)
    b = codes_torch(p, x, 36).cpu().numpy().astype(np.uint32)
    c = codes_torch(p, x, 36, kernel=True).cpu().numpy().astype(np.uint32)
    assert (a != 0).any()
    assert (a == b).mean() > 0.995           # float rounding at sector borders only
    assert (a == c).mean() > 0.995           # the CUDA kernel of the bank part


@pytest.fixture(scope='module')
def scene():
    rng = np.random.default_rng(11)
    n = 2500
    xyz = np.c_[rng.uniform(0, 500, n), rng.uniform(-30, 30, n), rng.uniform(-2, 6, n)] + OFFSET
    views = [np.flatnonzero(np.abs(xyz[:, 0] - OFFSET[0] - c) < 45) for c in range(0, 520, 20)]
    cfg = config_from_dict(FROZEN)
    eng = Engine(LandmarkSet(xyz, views=views), cfg)
    center = OFFSET + np.array([250.0, 0.0, 0.0])
    near = np.flatnonzero(np.linalg.norm(xyz[:, :2] - center[:2], axis=1) < 60)
    near = near[rng.random(len(near)) < 0.6]
    a = 1.1
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    t = center + np.array([0.3, -0.2, 1.5])
    local = (xyz[near] - t) @ R + rng.normal(0, 0.05, (len(near), 3))
    clutter = rng.uniform(-60, 60, (40, 3)) * np.array([1, 1, 0.05])
    q = np.concatenate([local, clutter])
    mtag = rng.integers(0, 2, n).astype(np.int8)
    qtag = np.r_[mtag[near], rng.integers(0, 2, 40)].astype(np.int8)
    mcode = rng.integers(1, 2 ** 32, n, dtype=np.uint64).astype(np.uint32)
    return dict(xyz=xyz, eng=eng, cfg=cfg, q=q, mtag=mtag, qtag=qtag, mcode=mcode, a=a)


def test_keep_all_gives_the_same_result(scene):
    be = TripleBackend(scene['xyz'], scene['eng'].map_tuples, scene['eng'].map_hashes, scene['cfg'],
                       lookup=dict(kind='inplace'))
    ref = be.run_compact(scene['q'])
    be.set_attr(scene['mtag'], None, dict(type=False, code_sum=-1))
    be.query_attr = (torch.as_tensor(scene['qtag'], device='cuda'), None)
    new = be.run_compact(scene['q'])
    assert new['candidates_kept'] == ref['candidates']
    assert np.array_equal(new['count'], ref['count'])
    np.testing.assert_allclose(new['t'], ref['t'])


def test_type_and_code_test_equal_direct(scene):
    be = TripleBackend(scene['xyz'], scene['eng'].map_tuples, scene['eng'].map_hashes, scene['cfg'],
                       lookup=dict(kind='inplace'))
    q = scene['q']
    x = be.upload(np.asarray(q, np.float64))
    pool, ntup = be.pool(x)
    h, good = be.descriptors(x, pool, ntup)
    cand, _ = be.grid.candidates(h, good, None, nper=6)
    rng = np.random.default_rng(5)
    qcode = rng.integers(1, 2 ** 32, (len(q), 36), dtype=np.uint64).astype(np.int64)
    be.set_attr(scene['mtag'], scene['mcode'], dict(type=True, code_sum=40, spread=1))
    kept = be.attr.keep(cand, pool, be._mtup32, x, be.xm, torch.as_tensor(scene['qtag'], device='cuda'),
                        torch.as_tensor(qcode, device='cuda'))
    c = cand.cpu().numpy()
    slot, row = (c >> 32) & 0xffff, c & 0xffffffff
    P = pool.cpu().numpy()
    mt = be.mtup.cpu().numpy()
    qi = P[slot // 6][np.arange(len(c))[:, None], PERM3[slot % 6]]
    mi = mt[row]
    ok = (scene['qtag'][qi] == scene['mtag'][mi]).all(1)
    pq = np.arctan2(q[qi[:, 1], 1] - q[qi[:, 0], 1], q[qi[:, 1], 0] - q[qi[:, 0], 0])
    xm = scene['xyz']
    pm = np.arctan2(xm[mi[:, 1], 1] - xm[mi[:, 0], 1], xm[mi[:, 1], 0] - xm[mi[:, 0], 0])
    b = np.round((pm - pq) / (2 * np.pi / 36)).astype(int) % 36
    m = scene['mcode'][mi].astype(np.uint64)
    pc = np.vectorize(lambda v: bin(int(v)).count('1'))
    ham = np.min([pc(qcode[qi, ((b + d) % 36)[:, None]].astype(np.uint64) ^ m) for d in (-1, 0, 1)], axis=0)
    ok &= ham.sum(1) <= 40
    got = kept.cpu().numpy() & ((1 << 48) - 1)
    assert np.array_equal(got, c[ok] & ((1 << 48) - 1))
    assert 0 < ok.sum() < len(c)


def test_wall_edges_l_shape():
    from ellipse_recog.landmarks.wall_edges import WallEdges
    rng = np.random.default_rng(2)
    g = rng.uniform(-20, 20, (40000, 2))
    ground = np.c_[g, rng.normal(0, 0.02, len(g))]
    # two walls meeting at (8, 5): along +x and +y from the corner, 3 m high, seen from the origin side
    s = rng.uniform(0, 6, 6000)
    z = rng.uniform(0, 3, 6000)
    w1 = np.c_[8 + s, np.full_like(s, 5.0) + rng.normal(0, 0.01, len(s)), z]
    w2 = np.c_[np.full_like(s, 8.0) + rng.normal(0, 0.01, len(s)), 5 + s, z]
    p = np.concatenate([ground, w1, w2]).astype(np.float32)
    r = WallEdges().run(p)
    assert len(r['xyz']) >= 1
    d = np.linalg.norm(r['xyz'][:, :2] - [8, 5], axis=1)
    assert d.min() < 0.3
    k = int(np.argmin(d))
    assert abs(np.degrees(r['opening'][k]) - 90) < 10
