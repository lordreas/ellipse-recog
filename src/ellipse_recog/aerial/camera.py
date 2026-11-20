"""Camera model of the MARS-LVIG AMtown sequences and the nadir rectification of one image.

Intrinsics: FAST-LIVO2 config ``camera_MARS_LVIG.yaml`` (AMtown / AMvalley block), pinhole with radial-tangential
distortion (k1, k2, p1, p2), 2448 x 2048 px. The camera is rigid on the airframe and looks down.

Frames. Camera: x right, y down, z forward (optical axis). Body: FLU (DJI ``attitude``, w.r.t. ENU). The mount is
``R_body_cam = Rz(phi) @ diag(1, -1, -1)`` (optical axis = -z of the body), ``phi`` measured from the data.

Query frame of a levelled image: the virtual camera at the same centre looks straight down; a pixel (u, v) of
the virtual image maps to ``q = gsd * (u - cx, -(v - cy))`` (x right, y up as seen from above, origin at the nadir
point). The ground point is then ``p_enu = c_en + Rot(theta) @ q * (H / f / gsd)``, theta = heading of the
camera x axis in ENU (counter-clockwise from east), H = height above ground.
"""
from __future__ import annotations

import math

import numpy as np

W, H_IMG = 2448, 2048
K = np.array([[1453.88, 0.0, 1182.53], [0.0, 1452.85, 1045.82], [0.0, 0.0, 1.0]])
DIST = np.array([-0.052, 0.1168, 0.0015, 0.00013])
F = 0.5 * (K[0, 0] + K[1, 1])
R0 = np.diag([1.0, -1.0, -1.0])                      # camera axes in the body frame for phi = 0


def quat_to_R(q):
    """(x, y, z, w) -> 3x3 rotation matrix (batch allowed)."""
    q = np.asarray(q, float)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def mount(phi: float, tilt=(0.0, 0.0)) -> np.ndarray:
    """R_body_cam: heading offset ``phi`` and an optional small tilt (rotation about body x, then y; rad)."""
    ax, ay = tilt
    Rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    Ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    return Rx @ Ry @ rz(phi) @ R0


def camera_heading_tilt(R_enu_cam: np.ndarray):
    """Heading theta of the horizontal projection of the camera x axis (rad, from east, counter-clockwise) and the
    tilt of the optical axis from straight down (deg)."""
    x = R_enu_cam[..., :, 0]
    z = R_enu_cam[..., :, 2]
    theta = np.arctan2(x[..., 1], x[..., 0])
    tilt = np.degrees(np.arccos(np.clip(-z[..., 2], -1, 1)))
    return theta, tilt


def level_rotation(R_enu_cam: np.ndarray) -> np.ndarray:
    """R_virt_cam: rotation from the real camera to the virtual nadir camera with the same heading."""
    theta, _ = camera_heading_tilt(R_enu_cam)
    c, s = math.cos(theta), math.sin(theta)
    R_enu_virt = np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])   # columns: x=(c,s,0), y=(s,-c,0), z=down
    return R_enu_virt.T @ R_enu_cam


def level_homography(R_enu_cam: np.ndarray, K_out: np.ndarray | None = None) -> np.ndarray:
    """Homography from undistorted real pixels to pixels of the virtual nadir camera (intrinsics K_out)."""
    K_out = K if K_out is None else K_out
    return K_out @ level_rotation(R_enu_cam) @ np.linalg.inv(K)


def undistort_points(uv: np.ndarray) -> np.ndarray:
    import cv2
    p = cv2.undistortPoints(np.asarray(uv, np.float64).reshape(-1, 1, 2), K, DIST, P=K)
    return p.reshape(-1, 2)


def nadir_image(img: np.ndarray, R_enu_cam: np.ndarray | None, height: float, gsd: float,
                level: bool = True, border: float = 0.0):
    """Undistorted (and, with ``level``, levelled) image resampled to ``gsd`` metres per pixel.

    ``height``: height above ground used for the scale (the query may only use a nominal or measured height,
    never the truth heading). With ``level`` the rotation of ``R_enu_cam`` enters only through its tilt (the
    heading of the virtual camera equals that of the real one, so the result is independent of the heading).
    Returns the image, the 3x3 map from original pixels to output pixels (after undistortion) and the output
    principal point (the nadir point) in output pixels.
    """
    import cv2
    s = (height / F) / gsd                           # output pixels per input pixel
    Hl = level_homography(R_enu_cam) if (level and R_enu_cam is not None) else np.eye(3)
    corners = undistort_points(np.array([[0, 0], [W - 1, 0], [W - 1, H_IMG - 1], [0, H_IMG - 1]], float))
    c = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), Hl).reshape(-1, 2)
    S = np.diag([s, s, 1.0])
    c = c * s
    x0, y0 = np.floor(c.min(0) - border)
    x1, y1 = np.ceil(c.max(0) + border)
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
    Mtot = T @ S @ Hl
    size = (int(x1 - x0), int(y1 - y0))
    # undistortion map at full resolution would be large: undistort by remapping the output grid instead
    gx, gy = np.meshgrid(np.arange(size[0], dtype=np.float32), np.arange(size[1], dtype=np.float32))
    pts = np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size, np.float32)], 0).astype(np.float64)
    src = np.linalg.inv(Mtot) @ pts                  # undistorted input pixels
    src = (src[:2] / src[2]).T
    # distort: undistorted pixel -> normalised -> distorted pixel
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
    if s < 0.5:                                      # pre-blur against aliasing when shrinking strongly
        k = int(2 * round(0.5 / s) + 1)
        img = cv2.GaussianBlur(img, (k, k), 0.5 / s * 0.6)
        interp = cv2.INTER_LINEAR
    out = cv2.remap(img, mapx, mapy, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = cv2.remap(np.full(img.shape[:2], 255, np.uint8), mapx, mapy, cv2.INTER_NEAREST,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    nad = T @ S @ np.array([K[0, 2], K[1, 2], 1.0])  # the nadir point is the principal point of the virtual camera
    return out, valid > 0, Mtot, nad[:2] / nad[2]


def pixels_to_query(uv: np.ndarray, nadir_px: np.ndarray, gsd: float) -> np.ndarray:
    """Output pixels of :func:`nadir_image` -> query frame (metres at the assumed height; x right, y up)."""
    d = np.asarray(uv, float) - nadir_px
    return np.c_[d[:, 0], -d[:, 1]] * gsd


def query_to_pixels(q: np.ndarray, nadir_px: np.ndarray, gsd: float) -> np.ndarray:
    q = np.asarray(q, float) / gsd
    return np.c_[q[:, 0], -q[:, 1]] + nadir_px


def rot2(a: float) -> np.ndarray:
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
