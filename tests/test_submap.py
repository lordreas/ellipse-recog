"""Submap construction (src/ellipse_recog/submap): scan selection, the transform of a rate, the de-skew on the
GPU, and (with the data on disk) that the last scan of an oracle submap is the runner's query frame."""
import numpy as np
import pytest

from ellipse_recog.boreas.sequence import deskew
from ellipse_recog.submap.build import SubmapSpec, deskew_torch, select_scans
from ellipse_recog.submap.motion import rate_transform, travelled


def test_select_scans_spacing_and_length():
    s = np.arange(0, 50, 0.7)                          # a scan every 0.7 m
    idx = select_scans(s, 60, 10.0, 2.0)
    assert idx[-1] == 60
    assert s[60] - s[idx[0]] <= 10.0
    assert np.all(np.diff(s[idx]) >= 2.0 - 1e-9)
    assert len(select_scans(s, 60, 10.0, 0.0)) == int(10.0 / 0.7) + 1
    assert list(select_scans(s, 60, 0.0, 0.0)) == [60]
    # unavailable scans are skipped, the next available one is taken
    idx = select_scans(s, 60, 10.0, 2.0, available=lambda i: i % 2 == 0)
    assert all(i % 2 == 0 for i in idx[:-1])


def test_rate_transform_matches_deskew():
    rng = np.random.default_rng(0)
    rate = np.r_[rng.normal(0, 5, 3), rng.normal(0, 0.3, 3)]
    p = rng.normal(0, 20, (50, 3))
    for dt in (-0.06, 0.0, 0.03):
        E = rate_transform(rate, dt)
        ref = deskew(p, np.full(len(p), dt), rate, 0.0)
        assert np.allclose(p @ E[:3, :3].T + E[:3, 3], ref, atol=1e-9)
        assert np.allclose(E[:3, :3] @ E[:3, :3].T, np.eye(3), atol=1e-12)


def test_deskew_torch_matches_numpy():
    torch = pytest.importorskip('torch')
    rng = np.random.default_rng(1)
    rate = np.r_[rng.normal(0, 5, 3), rng.normal(0, 0.3, 3)]
    p = rng.normal(0, 30, (1000, 3))
    t = rng.uniform(-0.05, 0.05, 1000)
    out = deskew_torch(p, t, rate, torch.device('cpu')).numpy()
    assert np.allclose(out, deskew(p, t, rate, 0.0), atol=1e-9)
    # a composition: sweep middle, then the rigid move to tref, equals the de-skew to tref
    tref = 0.021
    E = rate_transform(rate, -tref)
    assert np.allclose(out @ E[:3, :3].T + E[:3, 3], deskew(p, t, rate, tref), atol=1e-9)


def test_travelled():
    T = np.tile(np.eye(4), (4, 1, 1))
    T[:, 0, 3] = [0, 1, 3, 6]
    assert np.allclose(travelled(T), [0, 1, 3, 6])


def test_spec_names_are_stable():
    a = SubmapSpec(length=20, spacing=2, form='points')
    assert a.name() == 'L20-s2-pts-oracle'
    assert a.key() == SubmapSpec(length=20.0, spacing=2.0).key()
    with pytest.raises(ValueError):
        SubmapSpec(form='voxels')


def test_last_scan_of_oracle_submap_is_the_query_frame():
    """With the data on disk: the query scan moved into the query frame by the submap rule equals the scan of
    ``Sequence.deskewed_scan`` (the runner's query frame)."""
    from ellipse_recog.boreas.paths import boreas_root
    from ellipse_recog.boreas.sequence import Sequence
    from ellipse_recog.submap.build import QuerySubmap
    from ellipse_recog.submap.motion import OracleMotion
    torch = pytest.importorskip('torch')
    name = 'boreas-2020-12-01-13-26'
    if not (boreas_root() / name / 'applanix' / 'lidar_poses.csv').exists():
        pytest.skip('Boreas data not on disk')
    seq = Sequence(name, require_complete=False)
    ok = np.flatnonzero(seq.pairing >= 0)
    i = int(ok[len(ok) // 2])
    stamp = int(seq.lidar.stamps[i])
    if not seq.scan_path(stamp).exists():
        pytest.skip('scan not on disk')
    qs = QuerySubmap(SubmapSpec(length=10, spacing=2), None, OracleMotion)
    qs.dev = torch.device('cpu')
    motion, idx, M = qs.scans(seq, stamp)
    assert idx[-1] == i and len(idx) > 1
    p = qs.scan_points(seq, motion, i).numpy()
    q = p @ M[-1, :3, :3].T + M[-1, :3, 3]
    assert np.allclose(q, seq.deskewed_scan(stamp)[:, :3], atol=1e-4)
    # an earlier scan lands on the same static structure: nearest-neighbour distance mostly small
    from scipy.spatial import cKDTree
    k = 0
    p0 = qs.scan_points(seq, motion, idx[k]).numpy()
    q0 = p0 @ M[k, :3, :3].T + M[k, :3, 3]
    near = np.linalg.norm(q0[:, :2], axis=1) < 30
    d, _ = cKDTree(q).query(q0[near][::20])
    assert np.median(d) < 0.15


def test_log_se3_inverts_rate_transform():
    from ellipse_recog.submap.odometry import log_se3
    rng = np.random.default_rng(2)
    for _ in range(5):
        xi = np.r_[rng.normal(0, 3, 3), rng.normal(0, 0.4, 3)]
        assert np.allclose(log_se3(rate_transform(xi, 1.0)), xi, atol=1e-9)
    assert np.allclose(log_se3(np.eye(4)), 0)


def test_window_views_half_overlap():
    """Keyframes 2 m apart on a line, one object per keyframe seen by it and its two neighbours: windows of 10 m
    every 5 m; min_obs 2 drops the objects seen by one keyframe of the window."""
    from ellipse_recog.landmarks.map import LandmarkMap
    from ellipse_recog.submap.build import window_views
    K = 26                                            # 0 .. 50 m
    T = np.tile(np.eye(4), (K, 1, 1))
    T[:, 0, 3] = 2.0 * np.arange(K)
    kf, owner = [], []
    for k in range(K):
        for o in (k - 1, k, k + 1):
            if 0 <= o < K:
                kf.append(k)
                owner.append(o)
    lm = LandmarkMap(np.c_[2.0 * np.arange(K), np.zeros((K, 2))], np.ones(K), np.ones(K), np.full(K, 3), {}, T,
                     'objects', np.array(kf, np.int32), np.array(owner, np.int32))
    views, refs = window_views(lm, 10.0, 1)
    assert len(views) == 9                            # windows start at 0, 5, ..., 40 m
    assert set(views[0]) == set(range(0, 7))          # keyframes 0-5 (0-10 m) see objects 0-6
    views2, _ = window_views(lm, 10.0, 2)
    assert set(views2[0]) == set(range(0, 6))         # object 6 is seen by keyframe 5 only
    assert np.allclose(refs[0][0, 3], 4.0) or np.allclose(refs[0][0, 3], 6.0)
