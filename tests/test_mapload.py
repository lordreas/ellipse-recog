"""Map load within the host memory rule (docs/scale_limits.md item 4): the memory-mapped engine cache, the reference
grid built in chunks and the 8-byte quads packed in chunks give the arrays of the whole-array code."""
import numpy as np
import pytest

from ellipse_recog.gpu.mapload import npz_mmap, read_rows

torch = pytest.importorskip('torch')


def _cuda():
    try:
        import cupy  # noqa: F401
        return torch.cuda.is_available()
    except ImportError:
        return False


def test_npz_mmap(tmp_path):
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(1000, 6)), rng.integers(0, 1 << 30, (1000, 4)).astype(np.int32)
    np.savez(tmp_path / 'c.npz', hashes=a, tuples=b, cfg='{}', x=np.zeros((3, 3)))
    m = npz_mmap(tmp_path / 'c.npz', ('hashes', 'tuples'))
    assert isinstance(m['hashes'], np.memmap) and isinstance(m['tuples'], np.memmap)
    np.testing.assert_array_equal(m['hashes'], a)
    np.testing.assert_array_equal(m['tuples'], b)
    for lo, hi in ((0, 1000), (10, 517), (990, 2000)):         # file reads of row ranges
        np.testing.assert_array_equal(read_rows(m['hashes'], lo, hi), a[lo:hi])
        np.testing.assert_array_equal(read_rows(m['tuples'], lo, hi), b[lo:hi])
    np.testing.assert_array_equal(read_rows(a, 3, 9), a[3:9])
    np.testing.assert_array_equal(read_rows(np.asarray(m['hashes']), 7, 70), a[7:70])     # a plain view of the map
    np.savez_compressed(tmp_path / 'z.npz', hashes=a)
    np.testing.assert_array_equal(npz_mmap(tmp_path / 'z.npz', ('hashes',))['hashes'], a)


@pytest.mark.skipif(not _cuda(), reason='no CUDA device')
@pytest.mark.parametrize('dim', [5, 6])
def test_hash_grid_chunked(dim):
    """The same layout, cells and origin as torch_ops.HashGrid, with chunks smaller than the array."""
    from ellipse_recog.gpu.mapload import hash_grid_chunked
    from ellipse_recog.gpu.torch_ops import HashGrid
    rng = np.random.default_rng(dim)
    h = rng.normal(0, 8, (50_000, dim)) + 20
    h[::7] = h[3::7][:len(h[::7])]                         # equal descriptors: ties in the sort
    ref = HashGrid(h, 0.8)
    got = hash_grid_chunked(h, 0.8, chunk=4096)
    assert got.bits == ref.bits and got.dim == ref.dim
    for k in ('rows', 'ukeys', 'start', 'count', 'lo'):
        assert torch.equal(getattr(got, k), getattr(ref, k)), k


@pytest.mark.skipif(not _cuda(), reason='no CUDA device')
def test_inplace_grid_chunked_load():
    """InplaceGrid without stored descriptors from memory maps: the same tuple layout and 8-byte words as with whole
    arrays (packed in one chunk and in many)."""
    from ellipse_recog.core.tuples import map_tuples
    from ellipse_recog.core.types import EngineConfig
    from ellipse_recog.gpu.lookup_inplace import InplaceGrid
    rng = np.random.default_rng(3)
    n = 1500
    xyz = np.c_[rng.uniform(0, 400, n), rng.uniform(-25, 25, n), rng.uniform(-2, 6, n)]
    views = [np.flatnonzero(np.abs(xyz[:, 0] - c) < 40) for c in range(0, 420, 20)]
    tuples, hashes = map_tuples(xyz, views, EngineConfig())
    xm = torch.as_tensor(xyz, dtype=torch.float64, device='cuda')
    a = InplaceGrid(hashes, 0.8, tuples=tuples, xm=xm, fmt='none', keep_layout=True)
    from ellipse_recog.gpu.torch_ops import HashGrid
    ref = HashGrid(hashes, 0.8)
    np.testing.assert_array_equal(a.layout, ref.rows.cpu().numpy())
    np.testing.assert_array_equal(a.mtup.cpu().numpy(), np.asarray(tuples)[ref.rows.cpu().numpy()].astype(np.int32))
    order = np.lexsort((np.arange(n), xyz[:, 0]))
    b = InplaceGrid(hashes, 0.8, tuples=tuples, xm=xm, fmt='none')
    a.pack4(order, 20)                                     # one chunk, a small limit: a side table
    b.pack4(order, 20, chunk=1000)
    assert a.n_exceptions == b.n_exceptions > 0
    for x, y in zip(a.tup, b.tup):
        if isinstance(x, torch.Tensor):
            assert torch.equal(x, y)


def _same_grid(a, b):
    for k in ('M', 'D', 'W', 'width', 'radius', 'ncells', 'top_step', 'bits', 'form', 'sub', 'fmt'):
        assert getattr(a, k) == getattr(b, k), k
    for k in ('ukeys', 'cstart', 'lo', 'dpar', 'store', 'xm'):
        x, y = getattr(a, k), getattr(b, k)
        assert x.dtype == y.dtype and torch.equal(x, y), k
    for x, y in zip(a.tup, b.tup):
        if isinstance(x, torch.Tensor):
            assert x.dtype == y.dtype and torch.equal(x, y)
        else:
            assert (x is None and y is None) or x == y
    for x, y in zip(a.scal, b.scal):
        assert type(x) is type(y) and x == y


@pytest.mark.skipif(not _cuda(), reason='no CUDA device')
@pytest.mark.parametrize('width', [3, 4])
def test_layout_file_same_grid(tmp_path, width):
    """The lookup from its layout file (gpu/layout_cache.py) holds the arrays of the lookup built at load, for the
    plain form (triples, quads) and the 8-byte quads (small chunks); the file is built again when the cache changes."""
    from ellipse_recog.core.engine import config_from_dict
    from ellipse_recog.core.tuples import map_tuples
    from ellipse_recog.core.types import EngineConfig
    from ellipse_recog.gpu import layout_cache as LC
    from ellipse_recog.gpu.lookup_inplace import InplaceGrid
    rng = np.random.default_rng(width)
    n = 1500
    xyz = np.c_[rng.uniform(0, 400, n), rng.uniform(-25, 25, n), rng.uniform(-2, 6, n)]
    views = [np.flatnonzero(np.abs(xyz[:, 0] - c) < 40) for c in range(0, 420, 20)]
    cfg = EngineConfig() if width == 4 else config_from_dict(dict(take=8, vote_dof='gravity',
                                                                 extra=dict(tuple='triple_gravity')))
    tuples, hashes = map_tuples(xyz, views, cfg)
    cache = tmp_path / 'map-key.npz'
    np.savez(cache, x=xyz, tuples=np.asarray(tuples, np.int32), hashes=hashes)
    xm = torch.as_tensor(xyz, dtype=torch.float64, device='cuda')
    ref = InplaceGrid(hashes, 0.8, tuples=tuples, xm=xm, fmt='none')
    LC.build_layout(cache, 0.8, None, chunk=999, log=lambda *a: None)
    got = InplaceGrid.from_cache(cache, 0.8, xm=xm)
    _same_grid(ref, got)
    if width == 4:                                         # the 8-byte quads
        order = np.lexsort((np.arange(n), xyz[:, 0]))
        ref.pack(order)
        LC.build_layout(cache, 0.8, order, chunk=777, log=lambda *a: None)
        got = InplaceGrid.from_cache(cache, 0.8, xm=xm, objorder=order)
        assert got.form == 'pack4'
        _same_grid(ref, got)
        assert not LC.valid(LC.layout_path(cache, 0.8, 'pack4'), cache, 0.8, order[::-1].copy())
    path = LC.layout_path(cache, 0.8, 'plain')
    assert LC.valid(path, cache, 0.8)
    np.savez(cache, x=xyz, tuples=np.asarray(tuples, np.int32)[::-1].copy(), hashes=hashes[::-1].copy())
    assert not LC.valid(path, cache, 0.8)                  # another cache: the layout is built again
    got = InplaceGrid.from_cache(cache, 0.8, xm=xm)
    _same_grid(InplaceGrid(hashes[::-1].copy(), 0.8, tuples=np.asarray(tuples)[::-1].copy(), xm=xm, fmt='none'), got)


@pytest.mark.skipif(not _cuda(), reason='no CUDA device')
def test_layout_file_not_writable(tmp_path):
    """No write access next to the engine cache: the grid is built at the load (the same arrays)."""
    import os
    from ellipse_recog.core.tuples import map_tuples
    from ellipse_recog.core.types import EngineConfig
    from ellipse_recog.gpu.lookup_inplace import InplaceGrid
    if os.geteuid() == 0:
        pytest.skip('root writes everywhere')
    rng = np.random.default_rng(9)
    n = 800
    xyz = np.c_[rng.uniform(0, 200, n), rng.uniform(-25, 25, n), rng.uniform(-2, 6, n)]
    views = [np.flatnonzero(np.abs(xyz[:, 0] - c) < 40) for c in range(0, 220, 20)]
    tuples, hashes = map_tuples(xyz, views, EngineConfig())
    d = tmp_path / 'ro'
    d.mkdir()
    cache = d / 'map-key.npz'
    np.savez(cache, x=xyz, tuples=np.asarray(tuples, np.int32), hashes=hashes)
    xm = torch.as_tensor(xyz, dtype=torch.float64, device='cuda')
    d.chmod(0o555)
    try:
        got = InplaceGrid.from_cache(cache, 0.8, xm=xm, log=lambda *a: None)
    finally:
        d.chmod(0o755)
    assert not list(d.glob('*.layout-*'))
    _same_grid(InplaceGrid(hashes, 0.8, tuples=tuples, xm=xm, fmt='none'), got)


def test_sort_order_matches_torch():
    """numpy's stable argsort of int64 keys with many ties gives the order of torch.argsort on the GPU (the layout)."""
    if not _cuda():
        pytest.skip('no CUDA device')
    rng = np.random.default_rng(0)
    for n in (5000, 300_000, 3_000_000):
        key = rng.integers(0, max(2, n // 50), n).astype(np.int64)
        dev = torch.argsort(torch.as_tensor(key, device='cuda')).cpu().numpy()
        np.testing.assert_array_equal(np.argsort(key, kind='stable'), dev)

def test_npz_writer(tmp_path):
    """The streamed .npz reads back with np.load and npz_mmap (the same arrays as np.savez)."""
    from ellipse_recog.gpu.mapload import NpzWriter
    rng = np.random.default_rng(1)
    t = rng.integers(0, 1 << 20, (1000, 4)).astype(np.int32)
    h = rng.normal(size=(1000, 6))
    w = NpzWriter(tmp_path / 'u.npz')
    w.add('x', h[:5])
    w.add('cfg', '{"a": 1}')
    w.stream('tuples', t.shape, np.int32, (t[a:a + 300] for a in range(0, 1000, 300)))
    w.stream('hashes', h.shape, np.float64, (h[a:a + 77] for a in range(0, 1000, 77)))
    w.add('version', 1)
    w.close()
    z = np.load(tmp_path / 'u.npz')
    np.testing.assert_array_equal(z['tuples'], t)
    np.testing.assert_array_equal(z['hashes'], h)
    np.testing.assert_array_equal(z['x'], h[:5])
    assert str(z['cfg']) == '{"a": 1}' and int(z['version']) == 1
    m = npz_mmap(tmp_path / 'u.npz', ('tuples', 'hashes'))
    np.testing.assert_array_equal(read_rows(m['hashes'], 100, 900), h[100:900])
    np.savez(tmp_path / 'ref.npz', x=h[:5], cfg='{"a": 1}', tuples=t, hashes=h, version=1)
    r = np.load(tmp_path / 'ref.npz')
    for k in r.files:
        np.testing.assert_array_equal(r[k], z[k])
        assert r[k].dtype == z[k].dtype
