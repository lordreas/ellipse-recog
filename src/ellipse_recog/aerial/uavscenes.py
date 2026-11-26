"""MARS-LVIG sequences from the UAVScenes release: images, camera pose truth and height above ground per frame.

UAVScenes (Wang et al., ICCV 2025, https://huggingface.co/datasets/sijieaaa/UAVScenes, CC BY-NC-SA 4.0) re-publishes
every 5th camera frame (2 Hz) of all MARS-LVIG sequences: the raw images of the bags (same pixels, re-encoded JPEG),
one LiDAR scan per image, the raw RTK fixes and a 6-DoF camera pose per frame (``T4x4``, camera to its world frame).
``scripts/aerial/prep_uavscenes.py`` turns one sequence into a frame table (``frames_uavscenes.npz``): the camera pose
in the local east-north-up frame of the area (rigid fit of the UAVScenes world frame to the RTK track), the height
above ground from the LiDAR, the cruise flag. The images stay in the archive on the external drive.

Same interface as :class:`ellipse_recog.aerial.data.Frames` (``n``, ``enu``, ``agl``, ``ok``, ``image``,
``R_enu_cam``, ``R_gravity_cam``, ``query_image``, ``true_similarity``, ``tilt_deg``). The pose already contains
the camera mount (heading and tilt on the airframe), so the ``mount`` arguments are accepted and ignored. Truth
conventions (checked on AMtown01 against the bag truth, docs/aerial_datasets.md): ``p_enu = s R q + t`` with R the
camera heading, t the east-north camera centre and s = height above ground / height used. The query side uses only
the tilt from gravity (the heading is removed) and a height.
"""
from __future__ import annotations

import math
import os
import zipfile

import numpy as np

from . import camera as C
from . import geo

ZIP = '/media/leonard/T9/ellipse-recog/datasets/uavscenes/interval5_CAM_LIDAR.zip'
DATA = '/home/leonard/git/ellipse-recog/data/datasets/mars_lvig'
# local ENU origins (lat, lon, ellipsoid height): AM* share the AMtown01 frame (aerial/geo.ORIGIN); the Hong Kong
# areas use the site coordinates of the MARS-LVIG paper (sections 4.1, 4.2)
ORIGINS = {'AM': geo.ORIGIN, 'HKairport': (22.4164, 114.0428, 0.0), 'HKisland': (22.2057, 114.2597, 0.0)}


def area(seq: str) -> str:
    for k in ('HKairport', 'HKisland'):
        if seq.startswith(k):
            return k
    if seq.startswith('AM'):
        return 'AM'
    raise ValueError(seq)


def origin(seq: str):
    return ORIGINS[area(seq)]


def frames_path(seq: str) -> str:
    return f'{DATA}/{seq}/frames_uavscenes.npz'


def heading(R_enu_cam: np.ndarray) -> np.ndarray:
    return C.camera_heading_tilt(R_enu_cam)[0]


class SeqFrames:
    """Frames of one MARS-LVIG sequence from UAVScenes (see module doc)."""

    def __init__(self, seq: str, path: str | None = None, zip_path: str | None = None):
        z = np.load(path or frames_path(seq))
        self.seq = seq
        self.z = {k: z[k] for k in z.files}
        self.n = len(self.z['t'])
        self.enu = self.z['enu']
        self.R = self.z['R_enu_cam']
        self.agl = self.z['agl']
        self.ok = self.z['ok'] & np.isfinite(self.agl)
        self.origin = tuple(float(v) for v in self.z['origin'])
        self.zip_path = zip_path or str(self.z.get('zip', ZIP))
        self._zip = None

    # ---- data ---------------------------------------------------------------------------------------------
    def _archive(self) -> zipfile.ZipFile:
        if self._zip is None:
            self._zip = zipfile.ZipFile(self.zip_path)
        return self._zip

    def image_bytes(self, i: int) -> bytes:
        return self._archive().read(str(self.z['member'][i]))

    def image(self, i: int, gray: bool = False) -> np.ndarray:
        import cv2
        return cv2.imdecode(np.frombuffer(self.image_bytes(i), np.uint8),
                            cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)

    def queries(self, every: int | None = None) -> np.ndarray:
        """Every ``every``-th usable frame of the cruise (2 Hz frames: 5 = one query per 2.5 s, as AMtown01). Default:
        the step of the prepared query list (5, or less where 5 gives under 200 queries)."""
        every = int(self.z.get('query_every', 5)) if every is None else every
        idx = np.flatnonzero(self.ok & self.z['cruise'])
        return idx[::every]

    # ---- truth (interface of aerial.data.Frames; ``mount`` is ignored: the pose contains it) --------------
    def R_enu_cam(self, i: int, mount=None) -> np.ndarray:
        return self.R[i]

    def R_gravity_cam(self, i: int, mount=None) -> np.ndarray:
        """Camera orientation with the heading removed (what an IMU and the mount calibration give without GNSS)."""
        Rc = self.R[i]
        return C.rz(-float(heading(Rc))) @ Rc

    def query_image(self, i: int, mount, gsd: float, height: float, img=None):
        """Levelled nadir image at ``gsd`` m per pixel for an assumed height above ground ``height``.
        Returns (image, valid, nadir pixel)."""
        img = self.image(i) if img is None else img
        out, valid, _, nad = C.nadir_image(img, self.R_gravity_cam(i), height, gsd)
        return out, valid, nad

    def true_similarity(self, i: int, mount, height_used: float):
        """(R 2x2, t 2, s) with ``p_enu = s R q + t`` for query coordinates q (metres at ``height_used``)."""
        theta = float(heading(self.R[i]))
        return C.rot2(theta), self.enu[i, :2].copy(), float(self.agl[i]) / height_used

    def tilt_deg(self, i: int, mount=None) -> float:
        return float(C.camera_heading_tilt(self.R[i])[1])

    def latlon(self, i: int):
        lat, lon, _ = geo.enu_to_geodetic(self.enu[i, 0], self.enu[i, 1], self.enu[i, 2], self.origin)
        return float(lat), float(lon)


def lidar_agl(xyz: np.ndarray, cone: float = 15.0) -> float:
    """Height above ground from one LiDAR scan in the LiDAR frame (Livox Avia, x axis points down): median x of
    the points within ``cone`` m of the axis (the AMtown01 rule of scripts/aerial/frames.py)."""
    if xyz.size == 0:
        return math.nan
    sel = (xyz[:, 0] > 5) & (np.abs(xyz[:, 1]) < cone) & (np.abs(xyz[:, 2]) < cone)
    return float(np.median(xyz[sel, 0])) if sel.sum() > 100 else math.nan


def parse_lidar_txt(b: bytes) -> np.ndarray:
    a = np.array(b.split(), dtype=np.float64)
    return a.reshape(-1, 3) if a.size % 3 == 0 else a[: a.size // 3 * 3].reshape(-1, 3)


def available(seq: str) -> bool:
    return os.path.exists(frames_path(seq))
