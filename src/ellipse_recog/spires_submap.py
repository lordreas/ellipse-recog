"""Short submaps of Oxford Spires scans joined with scan-to-scan ICP odometry (no ground truth).

Investigation of docs/extractor_planes.md, used only when single hand-held scans are too sparse for stable
planes. The submap of scan ``k`` holds the scans of the last ``span_s`` seconds, in the frame of scan ``k``
(at its stamp). Every scan is de-skewed with the IMU rotation (``SpiresSequence.points``). Scan ``j`` is
registered to scan ``j + 1`` with GICP (``small_gicp``; points down-sampled to 0.25 m, correspondences within
1 m); the initial guess is the IMU rotation between the two stamps and the translation of the previous pair
(constant velocity). The relative poses are chained back to scan ``k``. Neither the pose file nor the ground
truth is read.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

DOWNSAMPLE = 0.25
MAX_CORR = 1.0
THREADS = 4


def imu_rotation(seq, t0: float, t1: float) -> np.ndarray:
    """Rotation of the LiDAR frame at t0 relative to the frame at t1 (R_{t1 <- t0}) from the gyro rate."""
    w = seq.gyro_lidar(min(t0, t1), max(t0, t1))
    return Rotation.from_rotvec(w * (t0 - t1)).as_matrix()


def chain(seq, k: int, span_s: float, threads: int = THREADS):
    """Scan indices of the window (oldest first, ``k`` last) and their poses T_{k <- j}."""
    import small_gicp
    st = seq.times
    idx = [j for j in range(k, -1, -1) if st[k] - st[j] <= span_s + 1e-6][::-1]
    pts = {j: seq.points(j).astype(np.float64) for j in idx}
    T = {k: np.eye(4)}
    t_prev = np.zeros(3)
    for j in idx[::-1][1:]:                                  # j is one step older than j + 1
        nxt = idx[idx.index(j) + 1]
        init = np.eye(4)
        init[:3, :3] = imu_rotation(seq, st[j], st[nxt])
        init[:3, 3] = t_prev
        r = small_gicp.align(pts[nxt], pts[j], init, registration_type='GICP', downsampling_resolution=DOWNSAMPLE,
                             max_correspondence_distance=MAX_CORR, num_threads=threads, max_iterations=30)
        rel = np.asarray(r.T_target_source)
        t_prev = rel[:3, 3]
        T[j] = T[nxt] @ rel
    return idx, T, pts


def icp_submap(seq, k: int, span_s: float, threads: int = THREADS) -> np.ndarray:
    """(N, 3) float32 points of the submap of scan ``k`` in its frame."""
    idx, T, pts = chain(seq, k, span_s, threads)
    out = [pts[j] @ T[j][:3, :3].T + T[j][:3, 3] for j in idx]
    return np.concatenate(out).astype(np.float32)
