"""VPAIR pose conventions and levelling (aerial/vpair.py)."""
import math

import numpy as np

from ellipse_recog.aerial import camera as C
from ellipse_recog.aerial import vpair as V


def test_level_flight_looks_down_and_heading_follows_yaw():
    for yaw_deg in (0.0, 30.0, 90.0, -135.0):
        R = V.R_enu_cam(0.0, 0.0, math.radians(yaw_deg))
        theta, tilt = C.camera_heading_tilt(R)
        assert tilt < 0.5                                   # camera-IMU calibration only (about 0.2 deg)
        # camera x axis = right wing: east when flying north; yaw is clockwise from north, heading counter-clockwise
        # from east, so heading = -yaw (within the 0.74 deg of the calibration)
        d = (math.degrees(theta) + yaw_deg + 180) % 360 - 180
        assert abs(d) < 1.0


def test_roll_tilts_the_optical_axis():
    R = V.R_enu_cam(math.radians(5.0), 0.0, 0.0)
    assert abs(C.camera_heading_tilt(R)[1] - 5.0) < 0.5


def test_nadir_image_of_a_level_camera():
    img = np.zeros((V.H_IMG, V.W, 3), np.uint8)
    img[290:310, 390:410] = 255                             # bright square at the principal point
    R = V.R_enu_cam(0.0, 0.0, 0.0)
    out, valid, nad = V.nadir_image(img, C.rz(-float(C.camera_heading_tilt(R)[0])) @ R, 350.0, 1.0)
    assert valid.mean() > 0.7
    u, v = int(round(nad[0])), int(round(nad[1]))
    assert out[v, u].mean() > 100                           # the nadir pixel shows the square
    # 800 px at 350 m with f = 750 px: about 373 m wide at 1 m per pixel
    assert 340 < out.shape[1] < 420
