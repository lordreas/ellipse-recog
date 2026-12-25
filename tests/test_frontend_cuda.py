"""CuPy front-end (``landmarks/frontend_cuda.py``) against the processor detectors on synthetic scenes."""
import numpy as np
import pytest

cp = pytest.importorskip('cupy')
try:
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip('no GPU', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('no GPU', allow_module_level=True)

from scipy.spatial.transform import Rotation  # noqa: E402

from ellipse_recog.api import Frame  # noqa: E402
from ellipse_recog.landmarks.base import make_extractor  # noqa: E402
from ellipse_recog.landmarks.frontend_cuda import FrontendCuda, ObjectsCuda, TopviewCuda  # noqa: E402
from ellipse_recog.landmarks.objects import Objects  # noqa: E402
from ellipse_recog.landmarks.topview_corners import TopviewCorners  # noqa: E402

from test_objects_gpu import PARAMS, scene  # noqa: E402

TOPVIEW = dict(min_response=0.3)                     # topview@r03 of the bench


def rooms(seed=0) -> np.ndarray:
    """Levelled cloud with a floor, walls with right-angle corners and furniture, within 40 m."""
    rng = np.random.default_rng(seed)
    parts = [np.c_[rng.uniform(-38, 38, (80000, 2)), rng.normal(-1.5, 0.02, 80000)]]
    for _ in range(25):
        c, L = rng.uniform(-30, 30, 2), rng.uniform(2, 8, 2)
        k = 1500
        s = rng.uniform(0, 1, k)
        h = rng.uniform(-1.5, 2.5, k)
        side = rng.integers(4, size=k)
        x = np.where(side < 2, c[0] + s * L[0], c[0] + (side == 3) * L[0])
        y = np.where(side < 2, c[1] + (side == 1) * L[1], c[1] + s * L[1])
        parts.append(np.c_[x, y, h])
        q = rng.uniform(c, c + L, (200, 2))
        parts.append(np.c_[q, rng.uniform(-1.5, -0.6, 200)])
    p = np.concatenate(parts)
    return p[np.hypot(p[:, 0], p[:, 1]) > 0.5]


def test_join_and_level_as_numpy():
    rng = np.random.default_rng(4)
    scans = [rng.uniform(-50, 50, (int(n), 3)).astype(np.float32) for n in rng.integers(1000, 5000, 6)]
    T = np.tile(np.eye(4), (len(scans), 1, 1))
    for t in T:
        t[:3, :3] = Rotation.random(random_state=rng).as_matrix()
        t[:3, 3] = rng.normal(0, 3, 3)
    R = Rotation.from_rotvec([0.05, -0.03, 0.4]).as_matrix()
    fe = FrontendCuda(objects=PARAMS)
    p64, p32 = fe.upload(scans, T, R)
    ref = np.concatenate([s.astype(np.float64) @ t[:3, :3].T + t[:3, 3] for s, t in zip(scans, T)]) @ R.T
    # NumPy's matrix product here is fma(z, c, fma(y, b, x * a)) (OpenBLAS); another BLAS may round differently
    np.testing.assert_allclose(p64.get(), ref, rtol=0, atol=1e-12)
    assert np.array_equal(p32.get(), p64.get().astype(np.float32))


@pytest.mark.parametrize('seed,plateau', [(0, False), (1, False), (2, True)])
def test_objects_as_processor(seed, plateau):
    frame = scene(seed, plateau)
    a = Objects(**PARAMS).extract(frame)
    b = ObjectsCuda(**PARAMS).extract(frame)
    assert len(a) > 50 and len(a) == len(b)
    assert np.array_equal(a.xyz, b.xyz)                    # bit-identical float32 positions
    assert np.array_equal(a.saliency, b.saliency) and np.array_equal(a.size, b.size)
    np.testing.assert_allclose(a.features['geom'], b.features['geom'], rtol=0, atol=1e-6)


@pytest.mark.parametrize('sensor', [dict(link_slope=0.04, ground_cell=1.0), dict(min_range=1.0, ground_cell=4.0)])
def test_objects_sensor_values_as_processor(sensor):
    """Sensor-level values of Objects (link slope, ground cell, minimum range) on the GPU (docs/runtime_cuda.md 10)."""
    p = dict(PARAMS, min_points=4, **sensor)
    frame = scene(1)
    a = Objects(**p).extract(frame)
    xo = FrontendCuda(objects=p).run([np.asarray(frame.points, np.float32)])['objects'][0]
    assert len(a) > 20 and np.array_equal(a.xyz, xo)
    b = Objects(**dict(PARAMS, min_points=4)).extract(frame)                # the values change the objects
    assert len(b) != len(a) or not np.array_equal(b.xyz, a.xyz)


def test_objects_wide_keys():
    p = dict(PARAMS, max_range=400.0)
    frame = scene(3)
    assert FrontendCuda(objects=p).wide
    assert np.array_equal(Objects(**p).extract(frame).xyz, ObjectsCuda(**p).extract(frame).xyz)


@pytest.mark.parametrize('seed', [0, 1])
def test_topview_as_processor(seed):
    p = rooms(seed)
    x, s, k = TopviewCorners(**TOPVIEW).run(p)
    fe = FrontendCuda(topview=TOPVIEW)
    xg, sg, kg = fe.topview(cp.asarray(p))                 # the float64 cloud as it is (no float32 upload)
    assert len(x) > 10
    assert np.array_equal(x, xg) and np.array_equal(s, sg) and np.array_equal(k, kg)


def test_radius_nms_pairs_same_indices():
    from ellipse_recog.landmarks.topview_corners import radius_nms, radius_nms_pairs
    rng = np.random.default_rng(5)
    for _ in range(300):
        n = int(rng.integers(0, 300))
        x = (np.floor(rng.uniform(-30, 30, (n, 2)) / 0.15) + 0.5) * 0.15      # pixel centres, as the corners
        s = rng.choice(rng.uniform(0.1, 3, 15), n)                           # many equal scores
        assert np.array_equal(radius_nms(x, s, 1.0), radius_nms_pairs(x, s, 1.0))


@pytest.mark.parametrize('gpu_corners', [False, True])
def test_fast_nms_same_corners(gpu_corners):
    p = rooms(3)
    tv = dict(TOPVIEW, gpu_corners=True) if gpu_corners else TOPVIEW
    a = FrontendCuda(topview=tv).topview(cp.asarray(p))
    fe = FrontendCuda(topview=tv)
    fe.fast_nms = True
    b = fe.topview(cp.asarray(p))
    assert len(a[0]) > 10 and all(np.array_equal(u, v) for u, v in zip(a, b))


def test_both_from_one_upload():
    p = rooms(2)
    R = Rotation.from_rotvec([0.02, 0.01, 0.0]).as_matrix()
    raw = (p @ R).astype(np.float32)                        # a tilted cloud; R levels it
    lev = raw.astype(np.float64) @ R.T
    fe = FrontendCuda(objects=PARAMS, topview=TOPVIEW)
    out = fe.run([raw[:40000], raw[40000:]], np.tile(np.eye(4), (2, 1, 1)), R, timed=True)
    n = len(lev)
    fr = Frame('x', lev.astype(np.float32), np.zeros(n, np.float32), np.zeros(n, np.uint8),
               np.zeros((0, 0, 3), np.uint8), np.eye(3), np.eye(4))
    a = Objects(**PARAMS).extract(fr)
    assert np.array_equal(a.xyz, out['objects'][0])
    x, s, k = TopviewCorners(**TOPVIEW).run(lev)
    assert np.array_equal(x, out['topview'][0]) and np.array_equal(s, out['topview'][1])
    assert {'upload', 'join_level', 'obj_link_union', 'tv_gpu', 'tv_corners_gpu', 'host_tv_finish'} <= set(out['times'])


def test_registered_and_empty():
    ex = make_extractor('objects_cuda', **PARAMS)
    assert isinstance(ex, ObjectsCuda)
    assert ex.config_hash() != Objects(**PARAMS).config_hash()
    assert isinstance(make_extractor('topview_cuda', **TOPVIEW), TopviewCuda)
    few = Frame('few', np.array([[5, 0, 0], [6, 0, 1]], np.float32), np.zeros(2, np.float32), np.zeros(2, np.uint8),
                np.zeros((0, 0, 3), np.uint8), np.eye(3), np.eye(4))
    assert len(ex.extract(few)) == 0
    assert len(make_extractor('topview_cuda', **TOPVIEW).extract(few)) == 0
    with pytest.raises(NotImplementedError):
        ObjectsCuda(position='axis')
    with pytest.raises(NotImplementedError):
        FrontendCuda(topview=dict(max_range=None))


@pytest.mark.parametrize('seed', [0, 1, 2, 3])
def test_corner_step_as_reference(seed):
    """The corner step on the GPU (default, topview_exact.py) and ``_corners`` on the host (peaks at the pixels above the
    threshold, pair suppression, bands in two threads; and with the bands one after the other) give the corners of
    ``_corners_ref`` (the code of devel 8d87568e), bit for bit."""
    p = rooms(seed)
    for tv in (TOPVIEW, {}):
        fe = FrontendCuda(topview=tv)
        gpu = fe.topview(cp.asarray(p))
        fe.host_corners = True
        cap = []
        fe._corners_saved = fe._corners
        fe._corners = lambda *a: (cap.append(a), fe._corners_saved(*a))[1]
        new = fe.topview(cp.asarray(p))
        ref = fe._corners_ref(*cap[0])
        fe.serial_corners = True
        ser = fe._corners_saved(*cap[0])
        assert len(ref[0]) > 5
        for u, v, w, z in zip(new, ref, ser, gpu):
            assert u.dtype == v.dtype == z.dtype and np.array_equal(u, v) and np.array_equal(w, v) and np.array_equal(z, v)


def test_peaks_as_dilate():
    """``_peaks`` = the pixels of (R >= dilate(R)) & (R >= thr) with a 3-pixel border off, also with plateaus."""
    import cv2
    from ellipse_recog.landmarks.frontend_cuda import _peaks
    rng = np.random.default_rng(0)
    for shape in ((40, 57), (7, 7), (6, 30), (120, 90)):
        for R in (rng.normal(0, 1, shape).astype(np.float32),
                  np.round(rng.normal(0, 1, shape), 0).astype(np.float32)):
            peak = (R >= cv2.dilate(R, np.ones((3, 3), np.uint8))) & (R >= 0.1)
            peak[:3], peak[-3:], peak[:, :3], peak[:, -3:] = False, False, False, False
            i, j = np.nonzero(peak)
            a, b = _peaks(R, 0.1)
            assert np.array_equal(i, a) and np.array_equal(j, b)


def test_objects_topview_gpu_objects_as_processor():
    """``objects_topview`` with the objects on the GPU (default) gives the landmarks of the processor objects."""
    f = scene(5)
    params = dict(max_footprint=4.0, min_extent_z=0.25, min_points=4, max_range=100.0, link_slope=0.04,
                  ground_cell=1.0)
    a = make_extractor('objects_topview', objects=params, topview={})
    from ellipse_recog.landmarks.objects_topview import ObjectsTopview
    b = ObjectsTopview(objects=params, topview={}, gpu_objects=False)
    assert a.fe is not None and b.fe is None and a.config() == b.config()
    la, lb = a.extract(f), b.extract(f)
    assert (la.tag == 0).sum() > 3
    for u, v in ((la.xyz, lb.xyz), (la.saliency, lb.saliency), (la.size, lb.size), (la.tag, lb.tag)):
        assert np.array_equal(u, v)


@pytest.mark.parametrize('seed', range(6))
def test_exact_corner_kernels_as_opencv(seed):
    """The GPU corner step (topview_exact.py) gives OpenCV's response bit for bit (blur, Harris, division by the ideal
    corner) and the peaks of ``_peaks``, on binary images of many widths (odd and even, every rest of H W modulo 8)."""
    import cv2
    from ellipse_recog.landmarks.frontend_cuda import _peaks
    from ellipse_recog.landmarks.topview_corners import TOPVIEW_DEFAULTS, ideal_corner
    from ellipse_recog.landmarks.topview_exact import peaks, response
    P = dict(TOPVIEW_DEFAULTS)
    ref = ideal_corner(P['pixel'], P['blur'], P['block'], P['k'])
    rng = np.random.default_rng(seed)
    for _ in range(4):
        H, W = (int(v) for v in rng.integers(16, 300, 2))
        img = np.zeros((H, W), np.uint8)
        for _ in range(int(rng.integers(5, 40))):                   # walls: lines of occupied pixels
            r0, c0 = rng.integers(0, H), rng.integers(0, W)
            L = int(rng.integers(3, 60))
            if rng.random() < 0.5:
                img[r0, c0:c0 + L] = 1
            else:
                img[r0:r0 + L, c0] = 1
        img[rng.random((H, W)) < 0.01] = 1
        ss = max(H, W) + int(rng.integers(0, 9))                    # the layout of FrontendCuda.topview
        dev = cp.zeros((2, ss, ss), cp.uint8)
        dev[1, :H, :W] = cp.asarray(img)
        flat = dev.reshape(-1)
        Rg = response(flat[ss * ss:], ss, H, W, P, ref).get().reshape(H, W)
        Rc = cv2.cornerHarris(cv2.GaussianBlur(img.astype(np.float32), (0, 0), P['blur'] / P['pixel']),
                              int(P['block']), 3, P['k']) / ref
        assert Rg.dtype == Rc.dtype and np.array_equal(Rg, Rc), (H, W, int((Rg != Rc).sum()))
        f, v = peaks(flat, ss, H, W, [1], P, ref)[1]
        i, j = _peaks(Rc, P['min_response'])
        assert np.array_equal(f // W, i) and np.array_equal(f % W, j) and np.array_equal(v, Rc[i, j])
