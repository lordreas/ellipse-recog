import numpy as np

from ellipse_recog.methods.ours import CosineKernel, wide_pool
from ellipse_recog.tuplehash.descriptors import Descriptor
from ellipse_recog.tuplehash.index import SpatialConfig, tuple_pool


def test_wide_pool_reproduces_the_map_rule():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 30, (80, 3))
    cfg = SpatialConfig(neighborhood_radius=12, min_span=2, max_span=20)
    for k in (3, 4):
        d = Descriptor('frame', 3, k)
        a = tuple_pool(x, np.zeros((len(x), 1)), d, cfg, 'geometry')
        b = wide_pool(x, d, cfg, k + 1)
        assert np.array_equal(a, b)
        assert len(wide_pool(x, d, cfg, k + 3)) > len(b)


def test_cosine_kernel_skips_missing_features():
    q = np.array([[[1.0, 0], [0, 0]]])          # second vertex has no feature
    c = np.array([[[1.0, 0], [0, 1.0]]])
    w = CosineKernel(0.3)(q, c)
    np.testing.assert_allclose(w, 1.0)           # only the first pair counts, cosine 1
    none = CosineKernel(0.3)(np.zeros((1, 2, 2)), c)
    np.testing.assert_allclose(none, np.exp(-1 / 0.3))   # neutral: as an orthogonal pair
