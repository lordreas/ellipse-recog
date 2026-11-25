"""Planar wheel odometry (limits/odometry.py): counter unwrap, dead reckoning on a circle, sensor lever arm."""
import math

import numpy as np

from ellipse_recog.limits import odometry as O
from ellipse_recog.limits import scanpair as SP


def test_unwrap_counter():
    c = np.array([16777200, 16777210, 5, 20, 20, 40]) % (1 << 24)
    assert O.unwrap_counter(c).tolist() == [0, 10, 21, 36, 36, 56]


def test_dead_reckon_circle_and_sensor_pose():
    # wheel at 20 m/s on a left turn of radius 400 m, 200 Hz, a 24-bit counter at 1,900 pulses per metre
    v, r, ppm = 20.0, 400.0, 1900.0
    t = np.arange(0, 60, 0.005)
    w = v / r
    pulses = np.floor(v * t * ppm).astype(np.int64) % (1 << 24)
    tt, x, y, psi = O.dead_reckon(t, pulses, ppm, t, np.full_like(t, w))
    # true wheel path: x = r sin(wt), y = r (1 - cos(wt))
    assert np.allclose(x, r * np.sin(w * t), atol=0.01) and np.allclose(y, r * (1 - np.cos(w * t)), atol=0.01)
    assert np.allclose(psi, w * t, atol=1e-9)
    # sensor 1.5 m ahead and 0.8 m to the right of the wheel, its x axis turned by -47 deg against the forward axis
    lever, yoff = (1.5, -0.8), math.radians(-47.0)
    P = O.sensor_poses(np.array([10.0, 30.0]), tt, x, y, psi, lever, yoff)
    for k, tq in enumerate((10.0, 30.0)):
        a = w * tq
        wheel = np.array([r * math.sin(a), r * (1 - math.cos(a))])
        exp = wheel + np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ np.array(lever)
        assert np.allclose(P[k, :2], exp, atol=0.02) and abs(SP.wrap(P[k, 2] - (a + yoff))) < 1e-6
    # the relative motion of the two sensor poses: the sensor runs on a circle of radius hypot(1.5, r + 0.8)
    phi, d = SP.motion(P[0], P[1])
    rs = math.hypot(lever[0], r - lever[1])
    assert abs(phi - w * 20.0) < 1e-6 and abs(np.hypot(*d) - 2 * rs * math.sin(w * 20.0 / 2)) < 0.05
