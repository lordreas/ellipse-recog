"""Frames of the AMtown bag: images, the levelled query image, and the true image -> map similarity.

The truth (``true_similarity``) uses RTK, the full attitude and the mount; the query image (``query_image``)
uses only the tilt from gravity (roll and pitch of the attitude, which an IMU gives without GNSS) and a height
for the scale; the heading never enters the query side.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

import numpy as np

from . import bag as B
from . import camera as C

WORK = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
OUT = f'{WORK}/demos/aerial'
IMG_TIME_OFFSET = -0.1          # s, FAST-LIVO2 config for AMtown01 (image time = header time + offset)


@dataclass
class Mount:
    phi: float                      # rad, heading of the camera x axis relative to the body x axis
    tilt: tuple = (0.0, 0.0)        # rad, small tilt of the mount about body x, y
    shift_en: tuple = (0.0, 0.0)    # m, constant offset of the map georeference against RTK (truth side)
    shift_q: tuple = (0.0, 0.0)     # m, constant offset of the nadir point in the query frame (mount tilt; truth side)

    @classmethod
    def load(cls, path=None):
        path = path or f'{OUT}/mount.json'
        c = json.load(open(f'{OUT}/calib_mount.json'))
        if os.path.exists(path):
            d = json.load(open(path))
            return cls(c['phi_rad'], tuple(d.get('tilt', (0.0, 0.0))), tuple(d.get('shift_en', (0.0, 0.0))),
                       tuple(d.get('shift_q', (0.0, 0.0))))
        return cls(c['phi_rad'])

    def save(self, path=None, **extra):
        path = path or f'{OUT}/mount.json'
        json.dump(dict(phi=self.phi, tilt=list(self.tilt), shift_en=list(self.shift_en), shift_q=list(self.shift_q),
                       **extra), open(path, 'w'), indent=1)


class Frames:
    def __init__(self, path=None):
        z = np.load(path or f'{OUT}/frames.npz')
        self.z = {k: z[k] for k in z.files}
        self.bag = str(z['bag'])
        if not os.path.exists(self.bag) or self.bag.endswith('.crdownload'):
            found = B.find_bag()                     # the bag was completed or moved: same bytes, same offsets
            if os.path.exists(found) and os.path.getsize(found) >= int(self.z['offset'].max() + self.z['length'].max()):
                self.bag = found
        self.n = len(self.z['t'])
        # position at the corrected image time
        t = self.z['t'] + IMG_TIME_OFFSET
        tr, er = self.z['t_rtk'], self.z['enu_rtk']
        self.enu = np.stack([np.interp(t, tr, er[:, k]) for k in range(3)], -1)
        self.q = self.z['q']
        self.agl = self.z['agl']
        self.ok = self.z['ok'] & np.isfinite(self.agl)

    def image(self, i: int, gray: bool = False) -> np.ndarray:
        import cv2
        msg = B.compressed_image(B.read(self.bag, int(self.z['offset'][i]), int(self.z['length'][i])))
        return cv2.imdecode(np.frombuffer(msg['data'], np.uint8), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)

    def R_enu_cam(self, i: int, mount: Mount) -> np.ndarray:
        return C.quat_to_R(self.q[i]) @ C.mount(mount.phi, mount.tilt)

    def R_gravity_cam(self, i: int, mount: Mount) -> np.ndarray:
        """Camera orientation with the heading removed (what an IMU gives without a compass)."""
        Rb = C.quat_to_R(self.q[i])
        yaw = math.atan2(Rb[1, 0], Rb[0, 0])
        return C.rz(-yaw) @ Rb @ C.mount(mount.phi, mount.tilt)

    def query_image(self, i: int, mount: Mount, gsd: float, height: float, img=None):
        """Levelled nadir image at ``gsd`` m per pixel for an assumed height above ground ``height``.
        Returns (image, valid, nadir pixel)."""
        img = self.image(i) if img is None else img
        out, valid, _, nad = C.nadir_image(img, self.R_gravity_cam(i, mount), height, gsd)
        return out, valid, nad

    def true_similarity(self, i: int, mount: Mount, height_used: float):
        """(R 2x2, t 2, s) with ``p_enu = s R q + t`` for query coordinates q (metres at ``height_used``)."""
        Rc = self.R_enu_cam(i, mount)
        theta, tilt = C.camera_heading_tilt(Rc)
        s = float(self.agl[i]) / height_used
        R = C.rot2(float(theta))
        t = self.enu[i, :2] + np.asarray(mount.shift_en) + R @ np.asarray(mount.shift_q)
        return R, t, s

    def tilt_deg(self, i: int, mount: Mount) -> float:
        return float(C.camera_heading_tilt(self.R_enu_cam(i, mount))[1])
