"""GPU object extractor (``objects_gpu``) against the processor extractor (``objects``) on a synthetic scene."""
import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('cupy')
if not torch.cuda.is_available():
    pytest.skip('no GPU', allow_module_level=True)

from ellipse_recog.api import Frame  # noqa: E402
from ellipse_recog.landmarks.base import make_extractor  # noqa: E402
from ellipse_recog.landmarks.lidar_corners import voxel_downsample  # noqa: E402
from ellipse_recog.landmarks.objects import Objects, cluster, height_above_ground  # noqa: E402
from ellipse_recog.landmarks.objects_gpu import ObjectsGPU, Stages  # noqa: E402

PARAMS = dict(max_footprint=4.0, min_extent_z=0.25, min_points=6, max_range=100.0)   # as `ours`


def scene(seed=0, plateau=False) -> Frame:
    """Sloped ground with poles, boxes, bushes and walls from 3 m to 95 m range."""
    rng = np.random.default_rng(seed)
    parts = []
    g = rng.uniform(-100, 100, (60000, 2))
    parts.append(np.c_[g, 0.01 * g[:, 0] - 1.8 + rng.normal(0, 0.02, len(g))])
    for _ in range(140):
        r, a = rng.uniform(3, 95), rng.uniform(-np.pi, np.pi)
        c = np.array([r * np.cos(a), r * np.sin(a)])
        base = 0.01 * c[0] - 1.8
        kind = rng.integers(4)
        k = int(rng.integers(40, 400))
        if kind == 0:                                      # pole
            t = rng.uniform(0, 2 * np.pi, k)
            p = np.c_[c + 0.12 * np.c_[np.cos(t), np.sin(t)], base + rng.uniform(0, rng.uniform(1, 6), k)]
        elif kind == 1:                                    # box (car)
            p = np.c_[c + rng.uniform([-2, -0.9], [2, 0.9], (k, 2)), base + rng.uniform(0.2, 1.6, k)]
        elif kind == 2:                                    # bush
            p = np.r_[c, base + 1.0] + rng.normal(0, rng.uniform(0.2, 0.8), (k, 3))
        else:                                              # wall, longer than max_footprint
            d = rng.normal(size=2)
            d /= np.linalg.norm(d)
            s = rng.uniform(-4, 4, k)
            p = np.c_[c + s[:, None] * d, base + rng.uniform(0, 3, k)]
        parts.append(p)
    if plateau:                                            # 40 m up: voxel z index beyond the 32-bit key
        low = np.concatenate(parts)
        parts = [low[~((np.abs(low[:, 0] - 35) < 7) & (np.abs(low[:, 1] - 35) < 7))]]
        q = rng.uniform([30, 30], [40, 40], (3000, 2))
        parts.append(np.c_[q, np.full(len(q), 40.0) + rng.normal(0, 0.02, len(q))])
        t = rng.uniform(0, 2 * np.pi, 200)
        parts.append(np.c_[35 + 0.15 * np.cos(t), 35 + 0.15 * np.sin(t), 40 + rng.uniform(0, 3, 200)])
    pts = np.concatenate(parts).astype(np.float32)
    pts = pts[rng.permutation(len(pts))]
    return Frame('synthetic', pts, np.zeros(len(pts), np.float32), np.zeros(len(pts), np.uint8),
                 np.zeros((0, 0, 3), np.uint8), np.eye(3), np.eye(4))


def processor_voxels(frame, P):
    p = frame.points.astype(np.float64)
    r = np.linalg.norm(p[:, :2], axis=1)
    p = p[(r > 2.5) & (r < P['max_range'])]
    h = height_above_ground(p)
    p = p[(h > P['min_height']) & (h < P['max_height'])]
    v = voxel_downsample(p, P['voxel'])
    lab = cluster(v)
    first = np.full(lab.max() + 1, len(v))
    np.minimum.at(first, lab, np.arange(len(v)))
    return v, first[lab]                                   # label = smallest voxel index of the cluster


@pytest.mark.parametrize('seed,plateau', [(0, False), (1, False), (2, True)])
def test_same_voxels_clusters_and_objects(seed, plateau):
    frame = scene(seed, plateau)
    cpu, gpu = Objects(**PARAMS), ObjectsGPU(**PARAMS)
    a = cpu.extract(frame)
    dbg = {}
    b, _ = gpu.run(frame, Stages(False), dbg)
    v, lab = processor_voxels(frame, cpu.params)
    assert int(gpu._flag[0]) == plateau                    # the plateau needs the 64-bit voxel key
    assert np.array_equal(v, dbg['v'])                     # bit-identical voxel centroids
    assert np.array_equal(lab, dbg['label'])               # same partition, same label order
    assert len(a) > 50 and len(a) == len(b)
    assert np.array_equal(a.xyz, b.xyz)                    # bit-identical float32 positions
    assert np.array_equal(a.saliency, b.saliency) and np.array_equal(a.size, b.size)
    np.testing.assert_allclose(a.features['geom'], b.features['geom'], rtol=0, atol=1e-6)


def test_wide_keys_only_when_needed():
    assert not ObjectsGPU(**PARAMS).wide                   # 11 + 11 + 9 bits for 100 m at 0.15 m
    assert ObjectsGPU(max_range=400.0).wide
    frame = scene(3)
    p = dict(PARAMS, max_range=400.0)
    a, b = Objects(**p).extract(frame), ObjectsGPU(**p).extract(frame)
    assert np.array_equal(a.xyz, b.xyz)


def test_registered_and_empty():
    ex = make_extractor('objects_gpu', **PARAMS)
    assert isinstance(ex, ObjectsGPU)
    assert ex.config_hash() != Objects(**PARAMS).config_hash()
    few = Frame('few', np.array([[5, 0, 0], [6, 0, 1]], np.float32), np.zeros(2, np.float32), np.zeros(2, np.uint8),
                np.zeros((0, 0, 3), np.uint8), np.eye(3), np.eye(4))
    assert len(ex.extract(few)) == 0
    with pytest.raises(NotImplementedError):
        ObjectsGPU(position='axis')
