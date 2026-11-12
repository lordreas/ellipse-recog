"""GPU fixed-radius lookups (grid with sorted keys, grid with hash table, k-d tree) against cKDTree."""
import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('cupy')
if not torch.cuda.is_available():
    pytest.skip('no GPU', allow_module_level=True)

from scipy.spatial import cKDTree  # noqa: E402

from ellipse_recog.gpu.lookup_grid import GridHash, GridSorted  # noqa: E402
from ellipse_recog.gpu.lookup_kdtree import KDTree  # noqa: E402


def _data(m, q, seed, clustered=False):
    rng = np.random.default_rng(seed)
    if clustered:                                                      # dense clusters and duplicates
        c = rng.uniform(0, 8, (20, 6))
        h = c[rng.integers(0, 20, m)] + rng.normal(0, 0.4, (m, 6))
        h[: m // 10] = h[m // 10: 2 * (m // 10)]
        x = c[rng.integers(0, 20, q)] + rng.normal(0, 0.6, (q, 6))
    else:
        h, x = rng.uniform(-3, 5, (m, 6)), rng.uniform(-4, 6, (q, 6))
    return h.astype(np.float32), x.astype(np.float32)


def _pairs(a, b, m):
    return np.sort(a.cpu().numpy().astype(np.int64) * m + b.cpu().numpy())


def _reference(h, x, r):
    res = cKDTree(h.astype(np.float64)).query_ball_point(x.astype(np.float64), r)
    return np.sort(np.concatenate([i * len(h) + np.asarray(l, dtype=np.int64) for i, l in enumerate(res)] + [np.zeros(0, np.int64)]))


def _edge_free(h, x, r, pairs_a, pairs_b, tol=1e-5):
    """Pairs in one set and not the other must lie within tol of the radius (single precision)."""
    diff = np.setxor1d(pairs_a, pairs_b)
    d = np.linalg.norm(x[diff // len(h)].astype(np.float64) - h[diff % len(h)], axis=1)
    return bool(np.all(np.abs(d - r) <= tol))


@pytest.mark.parametrize('clustered', [False, True])
@pytest.mark.parametrize('make', [
    lambda h, r: GridSorted(h, r, cell=2.0), lambda h, r: GridSorted(h, r, cell=1.0),
    lambda h, r: GridHash(h, r, cell=2.0), lambda h, r: GridHash(h, r, cell=1.0), lambda h, r: GridHash(h, r, cell=0.5),
    lambda h, r: GridHash(h, r, cell=1.0, blockbuf=True), lambda h, r: GridSorted(h, r, cell=0.75, blockbuf=True),
    lambda h, r: KDTree(h, r, start_level=0), lambda h, r: KDTree(h, r, start_level=4),
    lambda h, r: KDTree(h, r, start_level=4, qmajor=False, sort_queries=True, stride=8),
    lambda h, r: KDTree(h, r, start_level=3, blockbuf=True)])
def test_lookup_matches_ckdtree(make, clustered):
    for m, q, r, seed in ((1, 50, 1.0, 0), (5, 200, 2.0, 1), (777, 500, 0.9, 2), (5000, 2000, 0.8, 3)):
        h, x = _data(m, q, seed, clustered)
        lk = make(h, r)
        got = _pairs(*lk.query(torch.as_tensor(x, device='cuda')), m)
        want = _reference(h, x, r)
        assert np.array_equal(got, want) or _edge_free(h, x, r, got, want)
        assert lk.measure(x, 'count')['pairs'] == len(got)


def test_output_buffer_grows():
    h, x = _data(3000, 3000, 4, clustered=True)
    lk = GridHash(h, 1.5, cell=1.0)
    lk.cap = 16
    lk.out = lk.out[:16]
    got = _pairs(*lk.query(x), len(h))
    assert len(got) > 16 and np.array_equal(got, _reference(h, x, 1.5))
    assert lk.cap >= len(got)


def test_kdtree_is_left_balanced_kd_tree():
    for n in (1, 2, 3, 6, 7, 8, 100, 1000):
        h, _ = _data(n, 1, n, clustered=True)
        t = KDTree(h, 1.0, start_level=2)
        assert t.check()
        assert sorted(t.rows.cpu().tolist()) == list(range(n))


def test_empty_query():
    h, _ = _data(100, 1, 5)
    for lk in (GridSorted(h, 1.0), GridHash(h, 1.0), KDTree(h, 1.0)):
        a, b = lk.query(np.zeros((0, 6), np.float32))
        assert len(a) == len(b) == 0


def test_query_chunks():
    """Queries split over several kernel launches keep their row numbers."""
    h, x = _data(2000, 1000, 6, clustered=True)
    want = _reference(h, x, 1.0)
    for lk in (GridHash(h, 1.0, cell=1.0), KDTree(h, 1.0, start_level=3)):
        lk.chunk = 77
        assert np.array_equal(_pairs(*lk.query(x), len(h)), want)


def test_many_pairs_per_block_and_ties():
    """Thousands of equal map points: the block output buffer overflows, k-d tree splits on ties."""
    rng = np.random.default_rng(7)
    h = np.repeat(rng.uniform(0, 2, (3, 6)), 1500, axis=0).astype(np.float32)
    x = np.concatenate([h[::300] + 0.01, rng.uniform(0, 2, (50, 6))]).astype(np.float32)
    want = _reference(h, x, 0.5)
    assert len(want) > 10000
    for lk in (GridHash(h, 0.5, cell=1.0), GridHash(h, 0.5, cell=1.0, blockbuf=True), GridSorted(h, 0.5, cell=2.0),
               KDTree(h, 0.5, start_level=0), KDTree(h, 0.5, start_level=5, blockbuf=True)):
        assert np.array_equal(_pairs(*lk.query(x), len(h)), want)
