"""Generator of the saturation study (scripts/synth_saturation, docs/synth_saturation.md): tiles, nested maps, the map
triples per block and the streamed selection against the stock path, the query crop; the worlds with heights (x and y
of the plane world, cut gamma heights, the z noise as a third draw). Processor only, a few seconds."""
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parents[1] / 'scripts' / 'synth_saturation'


def _load(name):
    if name in sys.modules:
        return sys.modules[name]
    sys.path.insert(0, str(HERE))
    spec = importlib.util.spec_from_file_location(name, HERE / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


W = _load('world')
B = _load('build')


def _layout(R, block=4, Rmax=6, height=None):
    return W.MapLayout(R, W.tile_counts(W.SEED_WORLD, Rmax), block=block, height=height)


def _xyz(L):
    return np.concatenate([W.block_points(L.task(bj, bi), own_only=True)[0] for bj, bi in L.blocks()])


def test_tiles_nested_maps_and_ids():
    a, b = W.tile_points(W.SEED_WORLD, 3, -2), W.tile_points(W.SEED_WORLD, 3, -2)
    assert np.array_equal(a, b) and len(a) == W.tile_count(W.SEED_WORLD, 3, -2)
    assert (a[:, 2] == 0).all() and (a[:, 0] >= 150).all() and (a[:, 0] < 200).all()
    assert not np.array_equal(a, W.tile_points(W.SEED_CONTROL, 3, -2)[:len(a)])
    small, large = _layout(3), _layout(6)
    xs, xl = _xyz(small), _xyz(large)
    assert len(xs) == small.N and len(xl) == large.N
    rows = {tuple(r) for r in xl.tolist()}
    assert all(tuple(r) in rows for r in xs.tolist())                    # every landmark of the small map
    inside = (np.abs(xl[:, :2]) < 3 * W.TILE).all(1)
    assert inside.sum() == len(xs)                                       # and nothing else of its square
    # ids: one contiguous range per block, blocks in order
    assert large.block_off.ravel()[0] == 0 and np.all(np.diff(large.block_off.ravel()) == large.block_n.ravel()[:-1])


def test_block_triples_and_selection_equal_stock():
    from ellipse_recog.core.tuples import map_tuples, select_map_tuples
    ecfg, sel = B._ecfg()
    L = _layout(6)
    assert L.nb == 3
    x = _xyz(L)
    ts, hs = map_tuples(x, None, ecfg)
    parts = [W.block_triples(L.task(bj, bi), ecfg) for bj, bi in L.blocks()]
    assert np.array_equal(np.concatenate([p[0] for p in parts]), ts)
    assert np.array_equal(np.concatenate([p[1] for p in parts]), hs)
    assert (hs[:, 3:] == 0).all() and np.isfinite(hs).all()
    rows, info = select_map_tuples(ts, hs, sel, ecfg.hash_radius)
    st, xyz = B.select_state(L, map, log=lambda s: None)
    assert np.array_equal(xyz, x) and st['K'] == info['limit'] and st['M'] == len(rows) and st['T'] == len(ts)
    assert len(st['over']) > 0                                           # the cap acts on this map
    got = [B.w_select(t) for t in B.select_tasks(L, st)]
    assert np.array_equal(np.concatenate([g[0] for g in got]), ts[rows])
    assert np.array_equal(np.concatenate([g[1] for g in got]), hs[rows].astype(np.float32))


def test_nested_triples_of_inner_tiles():
    ecfg, _ = B._ecfg()
    a = B.inner_triples(_layout(4), 4, ecfg)
    b = B.inner_triples(_layout(6), 4, ecfg)
    assert len(a) > 1000 and a.shape == b.shape and np.array_equal(a, b)


@pytest.mark.parametrize('world', [W.SEED_WORLD, W.SEED_CONTROL])
def test_query_crop_and_noise(world):
    Q = W.make_queries(world, 7, 8, n=4)
    xs = _xyz(W.MapLayout(W.R_LIST[0], W.tile_counts(world, W.R_LIST[0]), seed=world))
    for k in range(4):
        c = Q['centre'][k]
        assert (np.abs(c) + W.QUERY_RADIUS <= W.R_LIST[0] * W.TILE).all()
        T = W.truth(Q, k)
        q0 = W.query_landmarks(Q, k, 0.0)
        back = q0 @ T[:3, :3].T + T[:3, 3]
        ref = xs[np.hypot(xs[:, 0] - c[0], xs[:, 1] - c[1]) <= W.QUERY_RADIUS]
        assert len(back) == len(ref) > 300
        np.testing.assert_allclose(np.sort(back[:, 0]), np.sort(ref[:, 0]), atol=1e-9)
        assert (q0[:, 2] == 0).all()
        d = W.query_landmarks(Q, k, 0.3) - q0
        a, b = Q['off'][k], Q['off'][k + 1]
        np.testing.assert_allclose(d[:, :2], 0.3 * Q['e'][a:b], atol=1e-12)
        assert (d[:, 2] == 0).all()


@pytest.mark.parametrize('world', ['h1', 'h2'])
def test_heights_keep_xy(world):
    from scipy.special import gammainc
    h = W.HEIGHTS[world]
    zs = []
    for i in range(-6, 6):
        for j in range(-6, 6):
            a = W.tile_points(W.SEED_WORLD, i, j)
            b = W.tile_points(W.SEED_WORLD, i, j, height=h)
            assert np.array_equal(a[:, :2], b[:, :2])                   # x and y of the plane world
            assert np.array_equal(b, W.tile_points(W.SEED_WORLD, i, j, height=h))
            zs.append(b[:, 2])
    z = np.concatenate(zs)
    assert len(z) > 4000 and z.min() >= 0 and z.max() <= h[2]
    k, theta, zmax = h
    share = gammainc(k, 2.0 / theta) / gammainc(k, zmax / theta)       # share in [0, 2] m of the cut distribution
    assert abs((z <= 2.0).mean() - share) < 0.03
    u = np.array([0.0, 0.25, 0.5, 0.999999])
    assert np.allclose(gammainc(k, W.height_ppf(u, h) / theta) / gammainc(k, zmax / theta), u, atol=1e-9)


@pytest.mark.parametrize('world', ['h1', 'h2'])
def test_query_noise_third_draw(world):
    h = W.HEIGHTS[world]
    P = W.make_queries(W.SEED_WORLD, 7, 8, n=3)
    Q = W.make_queries(W.SEED_WORLD, 7, 8, n=3, height=h)
    assert P['e'].shape[1] == 2 and Q['e'].shape[1] == 3
    assert np.array_equal(P['e'], Q['e'][:, :2]) and np.array_equal(P['x'][:, :2], Q['x'][:, :2])
    assert np.array_equal(P['off'], Q['off']) and np.array_equal(P['centre'], Q['centre'])
    for k in range(3):
        a, b = Q['off'][k], Q['off'][k + 1]
        q0, q1 = W.query_landmarks(Q, k, 0.0), W.query_landmarks(Q, k, 0.4)
        np.testing.assert_allclose(q1 - q0, 0.4 * Q['e'][a:b], atol=1e-12)    # same sigma on x, y and z
        np.testing.assert_allclose(q1[:, :2], W.query_landmarks(P, k, 0.4)[:, :2], atol=0)
        T = W.truth(Q, k)
        assert T[2, 3] == 0 and (q0[:, 2] >= 0).all()                     # pose z = 0: the query z are the heights
        p0 = W.query_landmarks(P, k, 0.0)
        assert (p0[:, 2] == 0).all() and (W.query_landmarks(P, k, 0.4)[:, 2] == 0).all()


@pytest.mark.parametrize('world', ['h1', 'h2'])
def test_block_triples_heights_equal_stock(world):
    from ellipse_recog.core.tuples import map_tuples, select_map_tuples
    ecfg, sel = B._ecfg()
    L = _layout(6, height=W.HEIGHTS[world])
    x = _xyz(L)
    assert (x[:, 2] > 0).all()
    ts, hs = map_tuples(x, None, ecfg)
    parts = [W.block_triples(L.task(bj, bi), ecfg) for bj, bi in L.blocks()]
    assert np.array_equal(np.concatenate([p[0] for p in parts]), ts)
    assert np.array_equal(np.concatenate([p[1] for p in parts]), hs)
    assert np.array_equal(hs[:, 3], x[ts[:, 1], 2] - x[ts[:, 0], 2])       # dz entries = height differences
    assert np.array_equal(hs[:, 4], x[ts[:, 2], 2] - x[ts[:, 0], 2])
    assert sum(B.dz_mismatch(L.task(bj, bi), *p) for (bj, bi), p in zip(L.blocks(), parts)) == 0
    rows, info = select_map_tuples(ts, hs, sel, ecfg.hash_radius)
    st, xyz = B.select_state(L, map, log=lambda s: None)
    assert np.array_equal(xyz, x) and st['K'] == info['limit'] and st['M'] == len(rows)
    got = [B.w_select(t) for t in B.select_tasks(L, st)]
    assert np.array_equal(np.concatenate([g[0] for g in got]), ts[rows])
