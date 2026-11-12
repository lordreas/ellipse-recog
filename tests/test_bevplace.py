"""BEVPlace++ port: BEV image, RANSAC, descriptor shape and self-retrieval on synthetic scans.

The network tests need the upstream clone with its released weights and a CUDA GPU; they skip otherwise.
"""
from pathlib import Path

import numpy as np
import pytest

from ellipse_recog.api import Frame, MapFrame
from ellipse_recog.methods import bevplace as B

torch = pytest.importorskip('torch')
HAVE_NET = (B.UPSTREAM / B.WEIGHTS).exists() and torch.cuda.is_available()


def test_voxel_down_matches_bruteforce():
    rng = np.random.default_rng(0)
    p = rng.uniform(-5, 5, (2000, 3)).astype(np.float32)
    d = B.voxel_down(p, 0.4)
    mb = p.astype(np.float64).min(0) - 0.2
    keys = {}
    for q in p.astype(np.float64):
        keys.setdefault(tuple(np.floor((q - mb) / 0.4).astype(int)), []).append(q)
    ref = np.array(sorted(np.mean(v, 0).tolist() for v in keys.values()))
    assert np.allclose(np.array(sorted(d.tolist())), ref)


def test_bev_orientation_and_scale():
    # upstream: row = 100 - floor(x / 0.4), col = 100 - floor(y / 0.4); pixel = min(30 * count, 255)
    p = np.array([[10.1, 0.1, 0.0], [10.1, 0.1, 1.0], [0.1, -6.1, 0.0], [50.0, 0.0, 0.0]], np.float32)
    img = B.bev_image(p)
    assert img.shape == (201, 201)
    assert img[75, 100] == 60 and img[100, 116] == 30
    assert int((img > 0).sum()) == 2          # the point outside the 40 m crop is dropped


def test_rigid_ransac_recovers_transform():
    rng = np.random.default_rng(1)
    src = rng.uniform(-30, 30, (300, 2))
    th = np.deg2rad(170.0)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    dst = src @ R.T + [3.0, -1.5]
    dst[:150] = rng.uniform(-30, 30, (150, 2))     # half outliers
    gen = torch.Generator().manual_seed(0)
    Re, te, n = B.rigid_ransac(torch.tensor(src, dtype=torch.float32), torch.tensor(dst, dtype=torch.float32), gen=gen)
    assert n >= 150
    assert np.allclose(Re.numpy(), R, atol=1e-4) and np.allclose(te.numpy(), [3.0, -1.5], atol=1e-3)


def _scene(rng, n_walls=25, n_poles=40):
    pts = []
    for _ in range(n_walls):
        a, L, c = rng.uniform(0, np.pi), rng.uniform(3, 15), rng.uniform(-60, 60, 2)
        s, z = rng.uniform(0, L, 1500), rng.uniform(-2, 3, 1500)
        pts.append(np.c_[c[0] + s * np.cos(a), c[1] + s * np.sin(a), z])
    for _ in range(n_poles):
        c, ang, z = rng.uniform(-60, 60, 2), rng.uniform(0, 2 * np.pi, 200), rng.uniform(-2, 4, 200)
        pts.append(np.c_[c[0] + 0.2 * np.cos(ang), c[1] + 0.2 * np.sin(ang), z])
    g = rng.uniform(-60, 60, (20000, 2))
    pts.append(np.c_[g, np.full(len(g), -2.0)])
    return np.concatenate(pts)


def _frame(world, T_world_lidar, uid):
    p = (world - T_world_lidar[:3, 3]) @ T_world_lidar[:3, :3]
    p = p[np.linalg.norm(p[:, :2], axis=1) < 50].astype(np.float32)
    return Frame(uid, p, np.zeros(len(p), np.float32), np.zeros(len(p), np.uint8), np.zeros((4, 4, 3), np.uint8),
                 np.eye(3), np.eye(4))


def _pose(x, y, yaw_deg, offset):
    th = np.deg2rad(yaw_deg)
    T = np.eye(4)
    T[:2, :2] = [[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]
    T[:3, 3] = [x + offset, y, 0.0]
    return T


@pytest.mark.skipif(not HAVE_NET, reason='needs external/bevplace2 with released weights and a CUDA GPU')
def test_descriptor_shapes():
    img = B.bev_image(_scene(np.random.default_rng(2))[:, :3])
    g, local = B.describe([img, img])
    assert tuple(g.shape) == (2, 8192) and tuple(local.shape) == (2, 128, 201, 201)
    assert torch.allclose(g.norm(dim=1), torch.ones(2, device=g.device), atol=1e-4)


@pytest.mark.skipif(not HAVE_NET, reason='needs external/bevplace2 with released weights and a CUDA GPU')
def test_self_retrieval_synthetic(tmp_path: Path):
    rng = np.random.default_rng(3)
    scenes = [_scene(rng) for _ in range(4)]
    # four places far apart; the map keyframe of each place, the query rotated by 120 deg and moved by 1.5 m
    mfs = [MapFrame(_frame(w, _pose(0, 0, 0, 0), f'm{i}'), _pose(0, 0, 0, 1000.0 * i)) for i, w in enumerate(scenes)]
    m = B.BEVPlace(top_k=2)
    m.build_map(mfs, tmp_path)
    m.load_map(tmp_path)
    T_q = _pose(1.5, -0.8, 120.0, 0.0)
    est = m.localize(_frame(scenes[2], T_q, 'q'))
    T_true = _pose(0, 0, 0, 2000.0) @ T_q
    assert est.T_map_lidar is not None
    assert np.linalg.norm(est.T_map_lidar[:3, 3] - T_true[:3, 3]) < 0.5
    dR = est.T_map_lidar[:3, :3].T @ T_true[:3, :3]
    assert np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))) < 2.0
