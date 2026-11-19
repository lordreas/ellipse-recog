"""Plane extractors of the investigation in docs/extractor_planes.md: synthetic room and pole."""
import numpy as np
from scipy.spatial.transform import Rotation

from ellipse_recog.landmarks.base import make_extractor
from ellipse_recog.landmarks.planes import find_planes


def room(seed=0, noise=0.01):
    """A 10 x 8 x 3 m room (floor, ceiling, four walls) with a pole and a box inside; sensor at the origin."""
    rng = np.random.default_rng(seed)
    x0, x1, y0, y1, z0, z1 = -4.0, 6.0, -3.0, 5.0, -1.2, 1.8
    pts = []

    def grid(a0, a1, b0, b1, n_a, n_b):
        a, b = np.meshgrid(np.linspace(a0, a1, n_a), np.linspace(b0, b1, n_b), indexing='ij')
        return a.ravel(), b.ravel()

    a, b = grid(x0, x1, y0, y1, 200, 160)
    pts += [np.c_[a, b, np.full_like(a, z0)], np.c_[a, b, np.full_like(a, z1)]]
    a, b = grid(y0, y1, z0, z1, 160, 60)
    pts += [np.c_[np.full_like(a, x0), a, b], np.c_[np.full_like(a, x1), a, b]]
    a, b = grid(x0, x1, z0, z1, 200, 60)
    pts += [np.c_[a, np.full_like(a, y0), b], np.c_[a, np.full_like(a, y1), b]]
    t = rng.uniform(0, 2 * np.pi, 600)
    h = rng.uniform(z0, z0 + 2.0, 600)
    pts.append(np.c_[2.0 + 0.1 * np.cos(t), 2.0 + 0.1 * np.sin(t), h])            # pole at (2, 2)
    p = np.concatenate(pts)
    return p + rng.normal(0, noise, p.shape)


def corners_of_room():
    return np.array([[x, y, z] for x in (-4.0, 6.0) for y in (-3.0, 5.0) for z in (-1.2, 1.8)])


def test_room_planes_corners_and_pole():
    p = room()
    P = make_extractor('plane_clusters', min_range=0.5).params
    ps = find_planes(p, P)
    assert len(ps.plane_n) == 6
    assert ps.removed.mean() > 0.9
    clusters, _, _ = make_extractor('plane_clusters', min_range=0.5).run(p)
    d = np.linalg.norm(clusters.xyz[:, :2] - [2.0, 2.0], axis=1)
    assert d.min() < 0.2                                   # the pole is a cluster
    corners, _, _ = make_extractor('plane_corners', min_range=0.5).run(p)
    assert len(corners) == 8
    d = np.linalg.norm(corners.xyz[:, None] - corners_of_room()[None], axis=2).min(0)
    assert (d < 0.05).all()


def test_rotation_invariance():
    """No vertical: a rotated room gives the rotated landmarks."""
    p = room(seed=1)
    R = Rotation.from_euler('xyz', [35, -50, 70], degrees=True).as_matrix()
    for kind in ('plane_corners', 'plane_clusters'):
        e = make_extractor(kind, min_range=0.5)
        a = e.run(p)[0].xyz.astype(np.float64)
        b = e.run(p @ R.T)[0].xyz.astype(np.float64)
        assert len(a) == len(b)
        d = np.linalg.norm((a @ R.T)[:, None] - b[None], axis=2).min(1)
        assert np.median(d) < 0.1
