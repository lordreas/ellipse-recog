"""Object features of the scale study (``landmarks/object_features.py``): same objects as ``Objects``, and the
class encoding of the prototype (the cosine test equals the class test)."""
import numpy as np

from ellipse_recog.api import Frame
from ellipse_recog.landmarks.base import make_extractor
from ellipse_recog.landmarks.object_features import NAMES, class_sets, class_vectors, scan_objects

PARAMS = dict(max_footprint=4.0, min_extent_z=0.25, min_points=6, max_range=100.0)   # the frozen methods


def scene(seed=0):
    """Sloped ground with poles, boxes and bushes from 3 m to 95 m range; intensity per object."""
    rng = np.random.default_rng(seed)
    g = rng.uniform(-100, 100, (40000, 2))
    parts = [np.c_[g, 0.01 * g[:, 0] - 1.8 + rng.normal(0, 0.02, len(g))]]
    inten = [np.full(len(g), 5.0)]
    for _ in range(80):
        r, a = rng.uniform(3, 95), rng.uniform(-np.pi, np.pi)
        c = np.array([r * np.cos(a), r * np.sin(a)])
        base = 0.01 * c[0] - 1.8
        k = int(rng.integers(40, 400))
        kind = rng.integers(3)
        if kind == 0:
            t = rng.uniform(0, 2 * np.pi, k)
            p = np.c_[c + 0.12 * np.c_[np.cos(t), np.sin(t)], base + rng.uniform(0, rng.uniform(1, 6), k)]
        elif kind == 1:
            p = np.c_[c + rng.uniform([-1.5, -0.8], [1.5, 0.8], (k, 2)), base + rng.uniform(0.2, 1.6, k)]
        else:
            p = np.r_[c, base + 1.0] + rng.normal(0, rng.uniform(0.2, 0.6), (k, 3))
        parts.append(p)
        inten.append(np.full(k, rng.uniform(0, 100)))
    pts, it = np.concatenate(parts).astype(np.float32), np.concatenate(inten).astype(np.float32)
    perm = rng.permutation(len(pts))
    return Frame('synthetic', pts[perm], it[perm], np.zeros(len(pts), np.uint8), np.zeros((0, 0, 3), np.uint8),
                 np.eye(3), np.eye(4))


def test_same_objects_as_extractor():
    f = scene()
    ref = make_extractor('objects', **PARAMS).extract(f)
    xyz, geom, F = scan_objects(f.points, f.intensity)
    assert len(ref) > 20
    assert np.array_equal(ref.xyz, xyz)
    g = geom / np.linalg.norm(geom, axis=1, keepdims=True)
    assert np.allclose(g, ref.features['geom'], atol=1e-6)
    assert F.shape == (len(xyz), len(NAMES))
    # height is the extent of the geom feature; intensity within the range of the scene
    assert np.allclose(F[:, NAMES.index('height')], np.expm1(geom[:, 2]))
    im = F[:, NAMES.index('int_mean')]
    assert np.all((im >= 0) & (im <= 100))
    assert np.median(F[:, NAMES.index('int_std')]) < 5
    s = F[:, [NAMES.index(f'slice{i}') for i in range(4)]].sum(1)
    assert np.allclose(s, 1.0)
    assert np.all(F[:, NAMES.index('base')] > 0.3 - 1e-9)


def test_cosine_equals_class_test():
    rng = np.random.default_rng(1)
    names = ['a', 'b']
    Fm, Fq = rng.normal(size=(300, 2)), rng.normal(size=(200, 2))
    Fm[rng.random(300) < 0.1, 0] = np.nan
    Fq[rng.random(200) < 0.1, 1] = np.nan
    key = dict(features=['a', 'b'], borders=[[-0.8, 0.0, 0.7], [-0.3, 0.4]], margin=[0.3, 0.6])
    ms, qs = class_sets(Fm, names, key, query=False), class_sets(Fq, names, key, query=True)
    K = 4 * 3
    cos = class_vectors(qs) @ class_vectors(ms).T
    agree = np.ones(cos.shape, bool)
    for (qlo, qhi, _), (mlo, mhi, _) in zip(qs, ms):
        agree &= (mhi[None] >= qlo[:, None]) & (mlo[None] <= qhi[:, None])
    assert np.array_equal(cos >= 0.9 / np.sqrt(K), agree)
    assert agree.mean() > 0.2 and (~agree).mean() > 0.2
