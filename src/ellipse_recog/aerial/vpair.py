"""VPAIR (Schleiss, Rouatbi, Cremers 2022; https://github.com/AerVisLoc/vpair; academic use only): nadir images of a
light aircraft at 300-400 m above ground (Bonn to Eifel, Germany, 2020-10-13), 6-DoF GNSS/INS poses, and per image a
nadir, north-up reference render (Geobasis NRW orthophoto and surface model) with metric depth.

``scripts/aerial/prep_vpair.py`` builds the frame table (``data/datasets/vpair/frames_vpair.npz``): camera pose in a
local ENU frame, height above ground from the depth render, query list. Images stay in ``vpair.zip`` on the external
drive. Same interface as :class:`ellipse_recog.aerial.data.Frames`; the ``mount`` arguments are ignored (the pose
holds the camera-IMU rotation of ``camera_calibration.yaml``).

Pose conventions (checked against the reference renders, docs/aerial_datasets.md section 4): ``roll, pitch, yaw``
(rad) are the IMU orientation in NED (z-y-x Euler, yaw clockwise from north); ``R_ned_imu = Rz(yaw) Ry(pitch)
Rx(roll)``; ``R_imu_cam = R_cam_imu^T`` from ``T_cam_imu``; ``R_enu_cam = R_enu_ned R_ned_imu R_imu_cam``.
"""
from __future__ import annotations

import math
import zipfile

import numpy as np

from . import camera as C
from . import geo

ZIP = '/media/leonard/T9/ellipse-recog/datasets/vpair/vpair.zip'
DATA = '/home/leonard/git/ellipse-recog/data/datasets/vpair'
W, H_IMG = 800, 600
K = np.array([[750.62614972, 0.0, 402.41007535], [0.0, 750.26301185, 292.98832147], [0.0, 0.0, 1.0]])
DIST = np.array([-0.11592226392258145, 0.1332261251415265, -0.00043977637330175616, 0.0002380609784102606])
R_CAM_IMU = np.array([[0.012858067322034039, 0.9999102686262149, -0.0037582975656914553],
                      [-0.9999169997865642, 0.012861034406219052, 0.0007663757808519512],
                      [0.0008146426072014672, 0.003748131514807178, 0.9999926439067288]])
R_ENU_NED = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


def euler_ned(roll, pitch, yaw) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]])
    Ry = np.array([[cp, 0, sp], [0, 1.0, 0], [-sp, 0, cp]])
    Rx = np.array([[1.0, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def R_enu_cam(roll, pitch, yaw) -> np.ndarray:
    return R_ENU_NED @ euler_ned(roll, pitch, yaw) @ R_CAM_IMU.T


def undistort_points(uv):
    import cv2
    return cv2.undistortPoints(np.asarray(uv, np.float64).reshape(-1, 1, 2), K, DIST, P=K).reshape(-1, 2)


def nadir_image(img, R, height: float, gsd: float):
    """VPAIR camera version of :func:`ellipse_recog.aerial.camera.nadir_image` (levelled, undistorted, resampled to
    ``gsd`` m per pixel for the height ``height``). Returns (image, valid, nadir pixel)."""
    import cv2
    F = 0.5 * (K[0, 0] + K[1, 1])
    s = (height / F) / gsd
    Hl = K @ C.level_rotation(R) @ np.linalg.inv(K)
    corners = undistort_points(np.array([[0, 0], [W - 1, 0], [W - 1, H_IMG - 1], [0, H_IMG - 1]], float))
    c = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), Hl).reshape(-1, 2) * s
    x0, y0 = np.floor(c.min(0))
    x1, y1 = np.ceil(c.max(0))
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
    M = T @ np.diag([s, s, 1.0]) @ Hl
    size = (int(x1 - x0), int(y1 - y0))
    gx, gy = np.meshgrid(np.arange(size[0], dtype=np.float64), np.arange(size[1], dtype=np.float64))
    src = np.linalg.inv(M) @ np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)], 0)
    src = (src[:2] / src[2]).T
    xn = (src - K[:2, 2]) / np.array([K[0, 0], K[1, 1]])
    x, y = xn[:, 0], xn[:, 1]
    r2 = x * x + y * y
    k1, k2, p1, p2 = DIST
    rad = 1 + k1 * r2 + k2 * r2 * r2
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    mapx = (xd * K[0, 0] + K[0, 2]).reshape(size[1], size[0]).astype(np.float32)
    mapy = (yd * K[1, 1] + K[1, 2]).reshape(size[1], size[0]).astype(np.float32)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    out = cv2.remap(img, mapx, mapy, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = cv2.remap(np.full(img.shape[:2], 255, np.uint8), mapx, mapy, cv2.INTER_NEAREST,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    nad = T @ np.diag([s, s, 1.0]) @ np.array([K[0, 2], K[1, 2], 1.0])
    return out, valid, nad[:2] / nad[2]


class VpairFrames:
    """Frames of the VPAIR flight (see module doc)."""

    def __init__(self, path: str | None = None, zip_path: str | None = None):
        z = np.load(path or f'{DATA}/frames_vpair.npz')
        self.z = {k: z[k] for k in z.files}
        self.n = len(self.z['name'])
        self.enu = self.z['enu']
        self.R = self.z['R_enu_cam']
        self.agl = self.z['agl']
        self.ok = np.isfinite(self.agl)
        self.origin = tuple(float(v) for v in self.z['origin'])
        self.zip_path = zip_path or ZIP
        self._zip = None

    def _archive(self):
        if self._zip is None:
            self._zip = zipfile.ZipFile(self.zip_path)
        return self._zip

    def image(self, i: int, gray: bool = False) -> np.ndarray:
        import cv2
        b = self._archive().read(f'queries/{self.z["name"][i]}')
        return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)

    def reference(self, i: int) -> np.ndarray:
        """The dataset's nadir north-up render at the query position (truth side: evaluation and checks only)."""
        import cv2
        b = self._archive().read(f'reference_views/{self.z["name"][i]}')
        return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)

    def queries(self, every: int | None = None) -> np.ndarray:
        every = int(self.z.get('query_every', 8)) if every is None else every
        return np.flatnonzero(self.ok)[::every]

    def R_enu_cam(self, i: int, mount=None) -> np.ndarray:
        return self.R[i]

    def R_gravity_cam(self, i: int, mount=None) -> np.ndarray:
        Rc = self.R[i]
        return C.rz(-float(C.camera_heading_tilt(Rc)[0])) @ Rc

    def query_image(self, i: int, mount, gsd: float, height: float, img=None):
        img = self.image(i) if img is None else img
        return nadir_image(img, self.R_gravity_cam(i), height, gsd)

    def true_similarity(self, i: int, mount, height_used: float):
        theta = float(C.camera_heading_tilt(self.R[i])[0])
        return C.rot2(theta), self.enu[i, :2].copy(), float(self.agl[i]) / height_used

    def tilt_deg(self, i: int, mount=None) -> float:
        return float(C.camera_heading_tilt(self.R[i])[1])

    def latlon(self, i: int):
        lat, lon, _ = geo.enu_to_geodetic(self.enu[i, 0], self.enu[i, 1], self.enu[i, 2], self.origin)
        return float(lat), float(lon)
