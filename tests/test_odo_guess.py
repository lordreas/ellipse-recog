"""Repair A of the scan-to-scan odometry guess (docs/odo_fix.md): scaling of the last step by the ratio of the
reference-time steps (scripts/lidar_benchmarks/lc.py: scale_motion, StepGuess)."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'lidar_benchmarks'))
import lc as L  # noqa: E402


def motion(rotvec, t):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    T[:3, 3] = t
    return T


def test_scale_motion():
    T = motion([0.01, -0.02, 0.05], [1.5, 0.1, -0.02])
    assert np.array_equal(L.scale_motion(T, 1.0), T)                  # k = 1: bit for bit
    T2 = L.scale_motion(T, 2.0)
    assert np.allclose(Rotation.from_matrix(T2[:3, :3]).as_rotvec(), [0.02, -0.04, 0.10])
    assert np.allclose(T2[:3, 3], [3.0, 0.2, -0.04])
    assert np.allclose(L.scale_motion(T2, 0.5), T)
    assert np.allclose(L.scale_motion(T, 0.0), np.eye(4))


def test_step_guess_scales_by_time_ratio():
    t = np.array([0.0, 0.1, 0.2, 0.4, 0.5, 0.5, 0.6])                # a 200 ms step and a zero step
    g = L.StepGuess(t)
    assert np.array_equal(g.guess(1), np.eye(4))
    T = motion([0.0, 0.0, 0.02], [1.0, 0.0, 0.0])                     # 1 m per 100 ms
    g.update(1, T)
    assert np.array_equal(g.guess(2), T)                             # same time step: the last step as it is
    g.update(2, T)
    assert np.allclose(g.guess(3)[:3, 3], [2.0, 0.0, 0.0])            # 200 ms: twice the step
    T3 = L.scale_motion(T, 2.0)
    g.update(3, T3)
    assert np.allclose(g.guess(4), T)                                # back to 100 ms: half the 200 ms step
    g.update(4, T)
    assert np.allclose(g.guess(5), np.eye(4))                        # zero time step: no motion
    g.update(5, np.eye(4))                                           # a zero time step does not replace the last step
    assert np.allclose(g.guess(6), T)
    g.reset()
    assert np.array_equal(g.guess(6), np.eye(4))


def test_step_guess_without_times_is_previous_step():
    g = L.StepGuess(None)
    T = motion([0.0, 0.0, 0.02], [1.0, 0.0, 0.0])
    assert np.array_equal(g.guess(1), np.eye(4))
    g.update(1, T)
    assert g.guess(2) is T


def test_ref_times_needs_a_stated_reference_time():
    import pytest

    class OnlyTimes:                       # a loader with scan stamps but no stated reference time (finding 6)
        def times(self, s):
            return np.arange(5) * 0.1
    with pytest.raises(ValueError):
        L.ref_times(OnlyTimes(), 'x')

    class Stated(OnlyTimes):
        ref_times = OnlyTimes.times
    np.testing.assert_allclose(L.ref_times(Stated(), 'x'), np.arange(5) * 0.1)


def test_time_ratio_count():
    t = np.cumsum([0, 0.1, 0.1, 0.4, 0.1, 0.0, 0.1, 0.02])      # ratios 1, 4, 0.25, 0 (zero step), 1, 0.2
    c = L.time_ratio_count(t)
    assert c == dict(steps=6, above=1, below=3)


def test_odo_chain_reproduces_a_stored_a_file():
    """The one implementation (lc.odo_chain) gives the stored A file of a Road Trip drive (odo_fix/odo.py, 20
    neighbours) on its first 300 scans (finding 4). Needs the drive on the T9; skipped otherwise."""
    import os
    import pytest
    q = '2024-12-04-11-56'
    f = Path('/media/leonard/T9/ellipse-recog/odo_fix/A') / f'rel_{q}.npy'
    if not f.exists() or os.environ.get('ODO_DATA_TEST', '1') == '0':
        pytest.skip('stored A file not available')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'boreas'))
    import rt_night as N
    D = N.FullDrive(q)
    n = 300
    stored = np.load(f, mmap_mode='r')[:n]
    rel = np.tile(np.eye(4), (n, 1, 1))
    L.odo_chain(lambda j: D.scan(None, j), range(1, n), rel, L.boreas_ref_times(D.S, D.stamps[:n]), threads=2)
    assert np.abs(rel[:, :3, 3] - stored[:, :3, 3]).max() < 1e-9
    assert np.abs(rel[:, :3, :3] - stored[:, :3, :3]).max() < 1e-9


def test_odometry_must_be_chosen_explicitly():
    """Ours and the same-data baselines read the odometry chosen for the run (finding 3): no default."""
    import pytest
    old = L._ODO['name']
    try:
        L._ODO['name'] = None
        with pytest.raises(ValueError):
            L.odo_path('/r', 's', 'npy')
        with pytest.raises(ValueError):
            L.odometry(None, Path('/nonexistent'), 's')
        with pytest.raises(ValueError):
            L.select_odo('rel')
        L.select_odo('A')
        assert L.odo_path('/r', 's', 'npz') == Path('/r/kf/s/rel_a.npz')
        L.select_odo('stored')
        assert L.odo_path('/r', 's', 'npy') == Path('/r/kf/s/rel.npy')
    finally:
        L._ODO['name'] = old
