import numpy as np
from scipy.spatial.transform import Rotation

from ellipse_recog.core.sequence_rule import accept, agreement


def _T(yaw_deg, t):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler('z', yaw_deg, degrees=True).as_matrix()
    T[:3, 3] = t
    return T


def test_agreement_counts_consistent_corrections():
    rng = np.random.default_rng(0)
    odo = [_T(10 * i, [i, 0.5 * i, 0]) for i in range(8)]
    C = _T(30, [5, -2, 1])                                  # one correction of the odometry frame (a true loop)
    answers = [C @ T for T in odo]
    answers[3] = _T(rng.uniform(0, 360), rng.uniform(-50, 50, 3))   # a wrong answer
    answers[5] = None                                       # no answer
    a = agreement(answers, np.stack(odo), K=5)
    assert a[0] == 0 and a[1] == 1 and a[2] == 2
    assert a[3] == 0                                        # the wrong answer agrees with nothing
    assert a[4] == 3                                        # 0, 1, 2 agree (3 is wrong)
    assert a[5] == 0
    assert a[6] == 3                                        # 1, 2, 4 of the previous 5 (3 wrong, 5 none)
    assert list(accept(a, 2)) == [False, False, True, False, True, False, True, True]


def test_agreement_limits():
    odo = np.stack([np.eye(4), np.eye(4)])
    a0 = np.eye(4)
    a1 = _T(1.0, [0.4, 0, 0])
    assert agreement([a0, a1], odo)[1] == 1
    assert agreement([a0, _T(3.0, [0, 0, 0])], odo)[1] == 0       # 3 deg > 2 deg
    assert agreement([a0, _T(0.0, [0.6, 0, 0])], odo)[1] == 0     # 0.6 m > 0.5 m
