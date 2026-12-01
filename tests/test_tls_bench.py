"""Detectors and TLS helpers of the TLS bench (docs/spires_tls_bench.md) on synthetic scenes."""
import numpy as np

from ellipse_recog.landmarks.objects import Objects
from ellipse_recog.landmarks.scale_space import ScaleSpace
from ellipse_recog.landmarks.topview_corners import TopviewCorners
from ellipse_recog.spires_tls import pcd_layout, thin_file, tiles, virtual_scan


def _ground(rng, half=12.0, n=40000):
    return np.c_[rng.uniform(-half, half, (n, 2)), rng.normal(0, 0.01, n)]


def _wall(rng, a, b, h, n):
    t = rng.uniform(0, 1, n)
    xy = a + (b - a) * t[:, None]
    return np.c_[xy, rng.uniform(0, h, n)]


def test_topview_corner_of_two_walls():
    rng = np.random.default_rng(0)
    p = np.r_[_ground(rng), _wall(rng, np.array([5.0, 5.0]), np.array([11.0, 5.0]), 4.0, 20000),
              _wall(rng, np.array([5.0, 5.0]), np.array([5.0, 11.0]), 4.0, 20000)]
    x, s, k = TopviewCorners(max_range=None).run(p)
    assert len(x)
    for band in (0, 1):
        d = np.linalg.norm(x[k == band, :2] - [5.0, 5.0], axis=1)
        assert d.min() < 0.4
    assert abs(x[k == 0, 2].mean() - 1.25) < 0.2          # ground + middle of the band 0.5-2.0 m


def test_scale_space_finds_a_pole():
    rng = np.random.default_rng(1)
    ang = rng.uniform(0, 2 * np.pi, 20000)
    pole = np.c_[3.0 + 0.15 * np.cos(ang), 4.0 + 0.15 * np.sin(ang), rng.uniform(0, 3.0, 20000)]
    p = np.r_[_ground(rng, 8.0), pole]
    ss = ScaleSpace(device='cpu', half_xy=8.0, z_range=(-1.0, 5.0), max_range=None, voxel=0.15)
    x, r, k, sz, ax = ss.run(p)
    near = np.linalg.norm(x[:, :2] - [3.0, 4.0], axis=1) < 0.4
    assert near.any()
    # a line along the pole (type 1) or a blob at one of its ends; lines have a vertical axis
    lines = near & (k == 1)
    if lines.any():
        assert np.abs(ax[lines, 2]).max() > 0.9


def test_ellipsoids_pole_and_wall():
    from ellipse_recog.landmarks.ellipsoids import Ellipsoids
    rng = np.random.default_rng(3)
    ang = rng.uniform(0, 2 * np.pi, 20000)
    pole = np.c_[3.0 + 0.1 * np.cos(ang), 4.0 + 0.1 * np.sin(ang), rng.uniform(0.3, 3.0, 20000)]
    wall = _wall(rng, np.array([-6.0, -3.0]), np.array([6.0, -3.0]), 3.0, 60000)
    x, C, k, n, src = Ellipsoids(min_range=0.0, max_range=None, link_slope=0.0).run(np.r_[pole, wall])
    near = np.linalg.norm(x[:, :2] - [3.0, 4.0], axis=1) < 0.3
    assert near.sum() == 1 and k[near][0] == 0                           # the pole: one line
    w = np.abs(x[:, 1] + 3.0) < 0.1
    assert w.any() and (k[w] == 1).all() and (src[w] == 0).all()           # the wall: plane patches
    assert (4 * np.sqrt(np.linalg.eigvalsh(C[w])[:, -1]) <= 4.0 * 1.8).all()   # bounded patch size (4 m cells)


def test_truncated_distance_is_euclidean():
    import torch
    from ellipse_recog.landmarks.scale_space import truncated_distance
    occ = torch.zeros((21, 21, 21), dtype=torch.bool)
    occ[10, 10, 10] = True
    d = truncated_distance(torch, occ, 6)
    i, j, k = np.meshgrid(*[np.arange(21)] * 3, indexing='ij')
    ref = np.minimum(np.sqrt((i - 10) ** 2 + (j - 10) ** 2 + (k - 10) ** 2), 6)
    assert np.allclose(d.numpy(), ref, atol=1e-5)


def test_objects_default_unchanged():
    assert 'link_slope' not in Objects().params
    assert Objects(link_slope=0.0).params['link_slope'] == 0.0


def test_pcd_thin_and_tiles(tmp_path):
    rng = np.random.default_rng(2)
    p = rng.uniform(0, 50, (5000, 3)).astype(np.float32)
    head = ('VERSION 0.7\nFIELDS x y z _\nSIZE 4 4 4 1\nTYPE F F F U\nCOUNT 1 1 1 4\n'
            f'WIDTH {len(p)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(p)}\nDATA binary\n').encode()
    rec = np.zeros(len(p), np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('pad', 'V4')]))
    rec['x'], rec['y'], rec['z'] = p.T
    f = tmp_path / 'c.pcd'
    f.write_bytes(head + rec.tobytes())
    dt, n, off = pcd_layout(f)
    assert n == len(p) and dt.itemsize == 16
    xyz, cnt = thin_file(f, 100.0, chunk=1700, log=lambda *_: None)   # one voxel: the mean of all points
    assert len(xyz) == 1 and cnt[0] == len(p)
    assert np.allclose(xyz[0], p.astype(np.float64).mean(0), atol=1e-3)
    seen = np.zeros(len(p), int)
    for _, idx, inner in tiles(p.astype(np.float64), 20.0, 6.0):
        seen[idx[inner]] += 1
    assert (seen == 1).all()


def test_virtual_scan_torch_keeps_the_nearest():
    import torch
    from ellipse_recog.spires_tls import virtual_scan_torch
    near = np.c_[np.full(50, 5.0), np.zeros(50), np.zeros(50)]
    far = np.c_[np.full(50, 9.0), np.zeros(50), np.zeros(50)]
    P = torch.as_tensor(np.r_[far, near].astype(np.float32))
    q = virtual_scan_torch(P, np.zeros(3), max_range=20.0)
    assert len(q) == 1 and abs(q[0, 0] - 5.0) < 1e-6


def test_scale_space_doh_selective():
    rng = np.random.default_rng(4)
    box = np.c_[rng.uniform(2.6, 3.4, (20000, 2)), rng.uniform(0, 0.8, 20000)]   # a block of 0.8 m on the floor
    p = np.r_[_ground(rng, 8.0), box]
    ss = ScaleSpace(device='cpu', half_xy=8.0, z_range=(-1.0, 5.0), max_range=None, field='tsdf', trunc=0.5,
                    response='doh', gamma=3.0, min_scale=0.6, nms_scale=2.0, max_points=None, min_response=1e-3)
    x, r, k, sz, ax = ss.run(p)
    assert len(x) and (sz / np.sqrt(3) >= 0.6 - 1e-9).all()
    assert np.linalg.norm(x[np.argmax(r), :2] - [3.0, 3.0]) < 1.0


def test_range_edges_pole_in_front_of_a_wall():
    from ellipse_recog.landmarks.range_edges import RangeEdges
    pts, rows = [], []
    for k, el in enumerate(np.radians(np.linspace(-15, 15, 16))):
        for az in np.radians(np.arange(-30, 30, 0.3)):
            d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
            # pole: vertical cylinder of 0.2 m radius at (5, 0) from z = -1.5 to 2; wall: x = 10; floor: z = -1.5
            a, b = d[0] ** 2 + d[1] ** 2, -2 * 5 * d[0]
            disc = b * b - 4 * a * (25 - 0.04)
            hits = []
            if disc >= 0:
                t = (-b - np.sqrt(disc)) / (2 * a)
                if -1.5 <= t * d[2] <= 2.0:
                    hits.append(t)
            hits.append(10 / d[0])
            if d[2] < 0:
                hits.append(-1.5 / d[2])
            pts.append(min(hits) * d)
            rows.append(k)
    p = np.array(pts)
    x, dr, kind, ln = RangeEdges(min_range=0.5).run([(p, np.array(rows), None, np.eye(4))], np.eye(3))
    occv = x[kind == 0]
    assert len(occv) >= 1
    assert np.linalg.norm(occv[:, :2] - [5.0, 0.0], axis=1).min() < 0.4        # the pole silhouette, foreground side


def test_virtual_scan_keeps_the_nearest():
    from scipy.spatial import cKDTree
    near = np.c_[np.full(50, 5.0), np.zeros(50), np.zeros(50)]
    far = np.c_[np.full(50, 9.0), np.zeros(50), np.zeros(50)]
    p = np.r_[far, near]
    q = virtual_scan(p, cKDTree(p), np.zeros(3), max_range=20.0)
    assert len(q) == 1 and abs(q[0, 0] - 5.0) < 1e-9
