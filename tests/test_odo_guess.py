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
