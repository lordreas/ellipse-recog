import numpy as np
import pytest

pyboreas = pytest.importorskip('pyboreas')
from pyboreas.data.pointcloud import PointCloud  # noqa: E402
from pyboreas.utils.utils import get_transform, se3ToSE3  # noqa: E402

from ellipse_recog.boreas.sequence import PoseTable, deskew, ypr_to_rot  # noqa: E402
from ellipse_recog.geometry import inv, kabsch, pose_errors, rot_z  # noqa: E402


def test_ypr_matches_devkit():
    rng = np.random.default_rng(0)
    for _ in range(20):
        y, p, r = rng.uniform(-np.pi, np.pi), rng.uniform(-.3, .3), rng.uniform(-.3, .3)
        row = [0, 1., 2., 3., 0, 0, 0, r, p, y, 0, 0, 0]
        np.testing.assert_allclose(ypr_to_rot(np.array([y]), np.array([p]), np.array([r]))[0],
                                   get_transform(row)[:3, :3], atol=1e-12)


def test_pose_table_body_rate_matches_devkit(tmp_path):
    rng = np.random.default_rng(1)
    rows = rng.normal(size=(5, 13))
    rows[:, 0] = np.arange(5) * 100000 + 1606417000000000
    path = tmp_path / 'p.csv'
    header = 'GPSTime,easting,northing,altitude,vel_east,vel_north,vel_up,roll,pitch,heading,angvel_z,angvel_y,angvel_x'
    np.savetxt(path, rows, delimiter=',', header=header, comments='', fmt='%.12f')
    table = PoseTable.load(path)
    for i, gt in enumerate(rows):
        T = get_transform(gt)
        np.testing.assert_allclose(table.T[i], T, atol=1e-9)
        vbar = T[:3, :3].T @ gt[4:7]
        np.testing.assert_allclose(table.body_rate(i), [*vbar, gt[12], gt[11], gt[10]], atol=1e-9)


def test_deskew_matches_devkit_remove_motion():
    rng = np.random.default_rng(2)
    n = 20000
    pts = np.zeros((n, 6))
    pts[:, :3] = rng.uniform(-40, 40, (n, 3))
    pts[:, 5] = np.sort(rng.uniform(-0.052, 0.052, n))
    body = np.array([15.0, 0.4, 0.1, 0.02, -0.03, 0.4])
    tref = 0.013
    ours = deskew(pts[:, :3], pts[:, 5], body, tref)
    # exact reference: the devkit's own transform evaluated per point (remove_motion bins it)
    for i in rng.choice(n, 200, replace=False):
        T = se3ToSE3((pts[i, 5] - tref) * body.reshape(6, 1))
        np.testing.assert_allclose(ours[i], T[:3, :3] @ pts[i, :3] + T[:3, 3], atol=1e-9)
    pc = PointCloud(pts.copy())
    pc.remove_motion(body.reshape(6, 1), tref=tref)       # 21 bins at bin-start times: coarse
    assert np.median(np.abs(ours - pc.points[:, :3])) < 0.05
    # exact: a point measured at tref does not move; translation-only motion is linear
    np.testing.assert_allclose(deskew(pts[:1, :3], np.array([tref]), body, tref), pts[:1, :3], atol=1e-12)
    lin = deskew(pts[:, :3], pts[:, 5], np.r_[body[:3], 0, 0, 0], tref)
    np.testing.assert_allclose(lin, pts[:, :3] + (pts[:, 5:6] - tref) * body[:3], atol=1e-12)


def test_geometry_helpers():
    rng = np.random.default_rng(3)
    T = np.eye(4); T[:3, :3] = rot_z(0.7); T[:3, 3] = [1, 2, 3]
    np.testing.assert_allclose(inv(T) @ T, np.eye(4), atol=1e-12)
    x = rng.normal(size=(30, 3))
    y = x @ T[:3, :3].T + T[:3, 3]
    np.testing.assert_allclose(kabsch(x, y), T, atol=1e-10)
    U = T.copy(); U[:3, 3] += [0.3, 0.4, 0]
    te, re = pose_errors(U, T)
    assert abs(te - 0.5) < 1e-12 and re < 1e-6
    assert pose_errors(None, T) == (float('inf'), float('inf'))
