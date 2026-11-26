"""Loader of MARS-LVIG frames from the UAVScenes release: truth similarity, levelling input, LiDAR height, images."""
import zipfile

import numpy as np

from ellipse_recog.aerial import camera as C
from ellipse_recog.aerial import uavscenes as U


def _cam(heading, roll_deg=0.0):
    """Camera looking down, camera x axis at ``heading`` (rad from east), tilted by ``roll_deg`` about its x axis."""
    a = np.radians(roll_deg)
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return C.rz(heading) @ C.R0 @ Rx


def _write(tmp_path, n=3):
    img = np.zeros((C.H_IMG, C.W, 3), np.uint8)
    img[1000:1100, 1200:1300] = 200
    import cv2
    ok, jpg = cv2.imencode('.jpg', img)
    zpath = tmp_path / 'a.zip'
    members = [f'interval5_CAM_LIDAR/interval5_AMtown02/interval5_CAM/{k}.jpg' for k in range(n)]
    with zipfile.ZipFile(zpath, 'w') as z:
        for m in members:
            z.writestr(m, jpg.tobytes())
    heads = np.array([0.3, -2.0, 1.2])[:n]
    R = np.stack([_cam(h, 3.0) for h in heads])
    enu = np.array([[10.0, 20.0, 80.0], [15.0, 25.0, 81.0], [20.0, 30.0, 79.0]])[:n]
    p = tmp_path / 'frames.npz'
    np.savez(p, seq='AMtown02', t=np.arange(n, dtype=float), member=np.array(members), enu=enu, R_enu_cam=R,
             agl=np.array([80.0, 88.0, np.nan])[:n], ok=np.ones(n, bool), cruise=np.ones(n, bool),
             origin=np.array(U.ORIGINS['AM']), zip=str(zpath))
    return p, heads, enu


def test_true_similarity_and_gravity_rotation(tmp_path):
    p, heads, enu = _write(tmp_path)
    F = U.SeqFrames('AMtown02', path=str(p))
    assert F.n == 3 and F.ok.tolist() == [True, True, False]          # no height above ground -> not ok
    for i in range(2):
        R, t, s = F.true_similarity(i, None, 80.0)
        assert np.allclose(R, C.rot2(heads[i])) and np.allclose(t, enu[i, :2])
        assert abs(s - F.agl[i] / 80.0) < 1e-12
        Rg = F.R_gravity_cam(i)
        th, tilt = C.camera_heading_tilt(Rg)
        assert abs(th) < 1e-9 and abs(tilt - 3.0) < 1e-6                 # heading removed, tilt kept
        assert abs(F.tilt_deg(i) - 3.0) < 1e-6


def test_image_from_archive_and_query_image(tmp_path):
    p, _, _ = _write(tmp_path)
    F = U.SeqFrames('AMtown02', path=str(p))
    img = F.image(0)
    assert img.shape == (C.H_IMG, C.W, 3) and img[1050, 1250].mean() > 150
    out, valid, nad = F.query_image(0, None, 0.5, 80.0)
    assert out.shape[:2] == valid.shape and valid.mean() > 0.5 and np.all(np.isfinite(nad))
    assert list(F.queries(every=1)) == [0, 1]


def test_lidar_agl_rule():
    rng = np.random.default_rng(0)
    pts = np.c_[rng.normal(78.0, 0.5, 5000), rng.uniform(-40, 40, 5000), rng.uniform(-40, 40, 5000)]
    txt = '\n'.join(f'{a:.3f} {b:.3f} {c:.3f}' for a, b, c in pts).encode()
    xyz = U.parse_lidar_txt(txt)
    assert xyz.shape == (5000, 3)
    assert abs(U.lidar_agl(xyz) - 78.0) < 0.1
    assert np.isnan(U.lidar_agl(xyz[:10]))
    assert U.area('HKisland_GNSS02') == 'HKisland' and U.area('AMvalley01') == 'AM'


def test_generic_levelling_equals_the_amtown_one():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, (C.H_IMG, C.W, 3), dtype=np.uint8)
    R = _cam(0.4, 4.0)
    a, va, na = U.nadir_image_k(img, R, 80.0, 1.0, C.K, C.DIST)
    b, vb, _, nb = C.nadir_image(img, R, 80.0, 1.0)
    assert a.shape == b.shape and np.allclose(na, nb)
    assert np.abs(a.astype(int) - b.astype(int)).max() <= 1 and (va == vb).mean() > 0.999
    K, dist, _, _ = U.camera_model('HKisland02')
    assert abs(K[0, 0] - 1444.43) < 0.01 and U.camera_model('AMvalley01')[0] is C.K
