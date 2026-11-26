"""SegMatch baseline (src/ellipse_recog/methods/segmatch.py): point-cloud steps and the native calls."""
import numpy as np
import pytest

from ellipse_recog.methods import segmatch as sm


def test_voxel_filter_min_points():
    p = np.array([[0.01, 0.01, 0.01], [0.02, 0.02, 0.02], [0.51, 0.51, 0.51]])
    v = sm.voxel_filter(p, 0.1, 2)
    assert v.shape == (1, 3)
    np.testing.assert_allclose(v[0], [0.015, 0.015, 0.015])
    assert len(sm.voxel_filter(p, 0.1, 1)) == 2


def test_euclidean_clusters_size_limits():
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 1, (150, 3)) * [3, 0.1, 0.1]          # one connected rod, 150 points
    b = rng.uniform(0, 1, (50, 3)) * 0.2 + [10, 0, 0]          # too small
    lab = sm.euclidean_clusters(np.r_[a, b], 0.2, 100, 15000)
    assert set(lab[:150]) == {0} and set(lab[150:]) == {-1}


def test_features_roundtrip_and_values():
    e = np.array([[0.05, 0.15, 0.8], [0.2, 0.3, 0.5]])
    f2016 = np.stack([(e[:, 0] - e[:, 1]) / e[:, 0], (e[:, 1] - e[:, 2]) / e[:, 0], e[:, 2] / e[:, 0],
                      np.cbrt(e.prod(1)), (e[:, 0] - e[:, 2]) / e[:, 0], (e * np.log(e)).sum(1), e[:, 2]], 1)
    np.testing.assert_allclose(sm.eig_from_features_2016(f2016), e)
    f = sm.features_from_eig(e)
    assert f.shape == (2, 7)
    np.testing.assert_allclose(f[:, 6], e[:, 2] / sm.K_MAX[6])
    # eigen_entropy: only the last term is divided by its constant (release)
    np.testing.assert_allclose(f[:, 5], e[:, 0] * np.log(e[:, 0]) + e[:, 1] * np.log(e[:, 1])
                               + e[:, 2] * np.log(e[:, 2]) / sm.K_MAX[5])


def test_dedupe_keeps_first():
    c = np.array([[0, 0, 0], [1, 0, 0], [10, 0, 0], [30, 0, 0.0]])
    keep = sm.dedupe(c, 2.0)
    assert keep.tolist() == [True, False, True, True]


def test_pair_features_layout():
    fq = np.array([[1.0, 2, 3, 4, 5, 6, 7]])
    fm = np.array([[2.0, 2, 1, 4, 5, 6, 0]])
    X = sm.pair_features(fq, fm)
    assert X.shape == (1, 35)
    np.testing.assert_allclose(X[0, :7], np.abs(fq - fm)[0])
    np.testing.assert_allclose(X[0, 21:28], np.abs(fq)[0])
    np.testing.assert_allclose(X[0, 28:35], np.abs(fq)[0])
    assert X[0, 13] == np.finfo(np.float32).max          # |df| / |f_map| with f_map = 0


native = pytest.mark.skipif(not sm.NATIVE_LIB.exists(), reason='run scripts/native/build_segmatch.sh')


@native
def test_gc_recovers_rigid_transform():
    rng = np.random.default_rng(1)
    src = rng.uniform(-30, 30, (12, 3))
    a = np.radians(30)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    tgt = src @ R.T + [100, -50, 2]
    out_src = rng.uniform(-30, 30, (40, 3))
    out_tgt = rng.uniform(-30, 30, (40, 3)) + [100, -50, 2]
    cl, sizes, T = sm.geometric_consistency(np.r_[src, out_src], np.r_[tgt, out_tgt], np.full(52, 0.9), 0.4, 3)
    best = int(np.argmax(sizes))
    assert sizes[best] >= 12
    assert set(np.flatnonzero(cl == best)) >= set(range(12))
    np.testing.assert_allclose(T[best][:3, :3], R, atol=1e-3)
    np.testing.assert_allclose(T[best][:3, 3], [100, -50, 2], atol=1e-2)


@native
def test_forest_learns_separable_data(tmp_path):
    rng = np.random.default_rng(2)
    X = rng.normal(size=(600, 35)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int32)
    f = sm.Forest.train(X, y, ntrees=10, max_depth=5, min_sample=5)
    assert f.ntrees == 10
    p = f.predict(X)
    assert ((p > 0.5) == (y == 1)).mean() > 0.95
    f.save(tmp_path / 'rf.xml')
    np.testing.assert_allclose(sm.Forest.load(tmp_path / 'rf.xml').predict(X), p)
