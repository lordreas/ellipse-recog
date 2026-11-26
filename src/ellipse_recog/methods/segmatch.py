"""``segmatch``: SegMatch (Dube, Dugas, Stumm, Nieto, Siegwart, Cadena, ICRA 2017) as a baseline.

The released code (github.com/ethz-asl/segmap, the SegMatch part) needs ROS Kinetic, catkin and laser_slam. It
is re-implemented here; the reference for every step is the released source at the first public commit
(78429432, November 2016, the version of the paper) and at 3bdff9f (February 2017). Two steps call the same
library code as the release, through ``scripts/native/segmatch_native.cpp``: the random forest (OpenCV ml RTrees,
the successor of the CvRTrees the release used) and the geometric verification
(``pcl::GeometricConsistencyGrouping`` with its RANSAC rejector). Deviations are listed in docs/lidar_baseline_seg.md.

Pipeline (paper section III and IV-A, Table I, values in :class:`SegParams`):

1. Input filter per scan (released ``input_filters_outdoor.yaml`` and paper IV-A): keep every second point
   (uniform-rate subsampling), remove the ground by a minimum height in the sensor frame, keep points within 50 m.
2. Local cloud: filtered scans placed with the odometry, a cylinder of radius 60 m around the newest scan, voxel
   grid 0.1 m with at least 2 points per voxel (the voxel centroid is the point).
3. Segmentation: Euclidean clustering with 0.2 m tolerance; clusters of 100 to 15,000 points. Segments with a point
   within 1 m of the cylinder boundary are removed; of two segments with centroids within 2 m, one is removed
   (``filterBoundarySegmentsOfSourceCloud``, ``filterNearestSegmentsInCloud``).
4. Description: the 7 eigenvalue features of the release (normalised eigenvalues sorted ascending; the formulas
   of ``eigenvalue_based.cpp`` as released, which differ from Weinmann's definitions the paper cites).
5. Matching: k = 200 nearest map segments in the raw feature space (exact k-d tree, as libnabo), then the random
   forest on the 35 pair features of ``OpenCvRandomForest::computeFeaturesDistance`` (|df|, |df|/|f_map|,
   |df|/|f_query|, |f_query|, |f_query|); keep a candidate if its probability exceeds the threshold.
6. Geometric verification: PCL geometric consistency grouping of the candidate centroids (resolution 0.4 m) with
   its RANSAC rejector; the largest cluster with at least ``gc_min`` matches gives the 6-DoF pose (the RANSAC
   model of that cluster) and the score (cluster size).

The map: the same filtered scans of the map drive placed with the map poses (the map builder may read them),
voxel grid and segmentation as above in tiles of 200 m, then the duplicate filter over the whole map.
Everything runs on the processor; the native calls use one thread.
"""
from __future__ import annotations

import ctypes
import json
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..api import Estimate, Frame, MapFrame, PlaceRecognizer, register
from ..boreas.paths import REPO
from ..geometry import kabsch

NATIVE_LIB = REPO / 'external' / 'native_runtime' / 'libsegmatch_native.so'
N_FEAT = 7
# kLinearityMax, kPlanarityMax, kScatteringMax, kOmnivarianceMax, kAnisotropyMax, kEigenEntropyMax,
# kChangeOfCurvatureMax of eigenvalue_based.cpp (3bdff9f)
K_MAX = (28890.9, 95919.2, 124811.0, 0.278636, 124810.0, 0.956129, 0.99702)


@dataclass(frozen=True)
class SegParams:
    # input filter (per scan, sensor frame)
    point_step: int = 2            # paper IV-A: "a uniform rate sub-sampling filter ... removing half of the points"
    z_min: float = -1.60           # KITTI zMin -1.2 m at 1.73 m sensor height = 0.53 m above ground; Boreas LiDAR at 2.13 m
    max_range: float = 50.0        # released input filter MaxDistDataPointsFilter
    # local cloud
    radius: float = 60.0           # paper IV-A: cylinder R = 60 m
    voxel: float = 0.10            # paper IV-A: leaf 0.1 m
    voxel_min_points: int = 2      # paper IV-A: at least two points per voxel
    boundary: bool = True          # released kitti_localization.yaml: filter_boundary_segments (radius - 1 m)
    # segmentation
    tolerance: float = 0.2         # paper IV-A
    min_size: int = 100            # paper IV-A
    max_size: int = 15000          # paper IV-A
    dedupe_m: float = 2.0          # released centroid_distance_threshold_m (5 nearest centroids)
    # matching
    knn: int = 200                 # paper Table I
    rf_threshold: float = 0.5      # set from the validation pairs at the paper's operating point (FPR 0.2)
    # geometric verification
    gc_resolution: float = 0.4     # paper Table I
    gc_min: int = 4                # paper Table I (at least 4 consistent segments)

    def key(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------------------------------- point cloud steps
def prefilter(points: np.ndarray, p: SegParams) -> np.ndarray:
    """Input filter of one scan in its sensor frame: every ``point_step``-th point, above ``z_min``, within range."""
    q = np.asarray(points, np.float64)[::max(p.point_step, 1), :3]
    keep = (q[:, 2] > p.z_min) & (np.einsum('ij,ij->i', q, q) <= p.max_range ** 2)
    return q[keep]


def voxel_filter(points: np.ndarray, leaf: float, min_points: int) -> np.ndarray:
    """Centroid of the points of every voxel with at least ``min_points`` points (PCL VoxelGrid with
    ``setMinimumPointsNumberPerVoxel``)."""
    if not len(points):
        return np.zeros((0, 3))
    k = np.floor(points / leaf).astype(np.int64)
    k -= k.min(0)
    dims = k.max(0) + 1
    lin = (k[:, 0] * dims[1] + k[:, 1]) * dims[2] + k[:, 2]
    order = np.argsort(lin, kind='stable')
    lin_s = lin[order]
    starts = np.flatnonzero(np.r_[True, lin_s[1:] != lin_s[:-1]])
    counts = np.diff(np.r_[starts, len(lin_s)])
    sums = np.add.reduceat(points[order], starts, axis=0)
    keep = counts >= min_points
    return sums[keep] / counts[keep, None]


def euclidean_clusters(points: np.ndarray, tol: float, min_size: int, max_size: int) -> np.ndarray:
    """Label per point (-1 = in no kept cluster): connected components of the ``tol`` ball graph, kept if their
    size is in [min_size, max_size] (pcl::EuclideanClusterExtraction)."""
    n = len(points)
    if n == 0:
        return np.zeros(0, np.int64)
    pairs = cKDTree(points).query_pairs(tol, output_type='ndarray')
    g = coo_matrix((np.ones(len(pairs), np.int8), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    size = np.bincount(lab)
    ok = (size >= min_size) & (size <= max_size)
    new = np.full(len(size), -1, np.int64)
    new[ok] = np.arange(int(ok.sum()))
    return new[lab]


def normalized_eigenvalues(points: np.ndarray, labels: np.ndarray, n_seg: int
                           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centroids (S, 3), eigenvalues of the covariance (divided by N) sorted ascending and normalised by their sum
    (S, 3) and point counts (S,) of the segments ``labels`` (-1 = no segment)."""
    m = labels >= 0
    lab, pts = labels[m], points[m]
    cnt = np.bincount(lab, minlength=n_seg).astype(np.float64)
    o = pts.mean(0) if len(pts) else np.zeros(3)
    q = pts - o
    s1 = np.stack([np.bincount(lab, q[:, i], n_seg) for i in range(3)], 1)
    c = s1 / cnt[:, None]
    d = q - c[lab]
    cov = np.zeros((n_seg, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            v = np.bincount(lab, d[:, i] * d[:, j], n_seg) / cnt
            cov[:, i, j] = v
            cov[:, j, i] = v
    ev = np.maximum(np.linalg.eigvalsh(cov), 1e-30)        # ascending
    return c + o, ev / ev.sum(1, keepdims=True), cnt.astype(np.int64)


def features_from_eig(e: np.ndarray) -> np.ndarray:
    """The 7 eigenvalue features of the released ``eigenvalue_based.cpp`` (commit 3bdff9f, February 2017) from the
    normalised eigenvalues e1 <= e2 <= e3: linearity (e1-e2)/e1, planarity (e2-e3)/e1, scattering e3/e1,
    omnivariance (e1 e2 e3)^(1/3), anisotropy (e1-e3)/e1, eigen_entropy e1 ln e1 + e2 ln e2 + e3 ln e3 / k (only
    the last term is divided, as in the release), change_of_curvature e3/(e1+e2+e3); each divided by the release's
    constant ``k*Max``. (The first public commit has no division; the k-d tree search is then dominated by the
    1/e1 terms.)"""
    e1, e2, e3 = e[:, 0], e[:, 1], e[:, 2]
    return np.stack([(e1 - e2) / e1 / K_MAX[0], (e2 - e3) / e1 / K_MAX[1], e3 / e1 / K_MAX[2],
                     np.cbrt(e1 * e2 * e3) / K_MAX[3], (e1 - e3) / e1 / K_MAX[4],
                     e1 * np.log(e1) + e2 * np.log(e2) + e3 * np.log(e3) / K_MAX[5],
                     e3 / (e1 + e2 + e3) / K_MAX[6]], 1)


def eig_from_features_2016(f: np.ndarray) -> np.ndarray:
    """Normalised eigenvalues from the unscaled features of the first public commit (maps stored before the change
    to the 3bdff9f features): e3 = change of curvature, e1 = e3 / scattering, e2 = 1 - e1 - e3."""
    e3 = f[:, 6]
    e1 = e3 / f[:, 2]
    return np.stack([e1, 1.0 - e1 - e3, e3], 1)


def boundary_segments(points: np.ndarray, labels: np.ndarray, n_seg: int, center: np.ndarray,
                      radius: float) -> np.ndarray:
    """True for segments with a point at a horizontal distance of at least ``radius`` - 1 m from ``center``."""
    m = labels >= 0
    r2 = ((points[m, :2] - center[:2]) ** 2).sum(1)
    out = np.zeros(n_seg, bool)
    out[labels[m][r2 >= (radius - 1.0) ** 2]] = True
    return out


def dedupe(centroids: np.ndarray, dist: float, k: int = 5) -> np.ndarray:
    """Keep mask of ``SegMatch::filterNearestSegmentsInCloud`` for one cloud (all segments of equal time stamp): in
    segment order, a segment not yet removed removes every other of its ``k`` - 1 nearest centroids within
    ``dist``."""
    n = len(centroids)
    keep = np.ones(n, bool)
    if n <= 2:
        return keep
    kk = min(k, n)
    dd, ii = cKDTree(centroids).query(centroids, kk)
    close = dd[:, 1:] <= dist
    rows = np.flatnonzero(close.any(1))
    for r in rows:
        if keep[r]:
            keep[ii[r, 1:][close[r]]] = False
    return keep


@dataclass
class Segments:
    """Segments of one cloud: centroids (S, 3) in the cloud frame, features (S, 7), point counts (S,)."""
    centroids: np.ndarray
    features: np.ndarray
    npts: np.ndarray
    info: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.centroids)

    def take(self, m: np.ndarray) -> 'Segments':
        return Segments(self.centroids[m], self.features[m], self.npts[m], self.info)


def segment_cloud(voxels: np.ndarray, p: SegParams, center: np.ndarray | None = None) -> tuple[Segments, dict]:
    """Segmentation, boundary filter (when ``center`` is given), duplicate filter and description of a voxelised
    cloud. Returns the segments and the time of each step (s)."""
    t = {}
    t0 = time.perf_counter()
    lab = euclidean_clusters(voxels, p.tolerance, p.min_size, p.max_size)
    n_seg = int(lab.max()) + 1 if len(lab) else 0
    t['segment_s'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    c, e, npts = normalized_eigenvalues(voxels, lab, n_seg) if n_seg else (np.zeros((0, 3)), np.ones((0, 3)),
                                                                             np.zeros(0, np.int64))
    f = features_from_eig(e)
    keep = np.ones(n_seg, bool)
    n_boundary = 0
    if center is not None and p.boundary and n_seg:
        b = boundary_segments(voxels, lab, n_seg, center, p.radius)
        n_boundary = int(b.sum())
        keep &= ~b
    idx = np.flatnonzero(keep)
    k2 = dedupe(c[idx], p.dedupe_m)
    idx = idx[k2]
    t['describe_s'] = time.perf_counter() - t0
    info = dict(clusters=n_seg, boundary_removed=n_boundary, dup_removed=int((~k2).sum()), segments=len(idx))
    return Segments(c[idx], f[idx], npts[idx], info), t


def local_cloud(scans: list[np.ndarray], poses: list[np.ndarray], p: SegParams) -> np.ndarray:
    """Voxelised local cloud in the frame of the newest scan: ``scans`` are raw (N, >=3) points in each scan's
    frame, ``poses`` the transforms of each scan into the newest scan's frame (the newest last, identity)."""
    parts = []
    for pts, T in zip(scans, poses):
        q = prefilter(pts, p)
        parts.append(q @ T[:3, :3].T + T[:3, 3])
    P = np.concatenate(parts) if parts else np.zeros((0, 3))
    P = P[(P[:, :2] ** 2).sum(1) <= p.radius ** 2]
    return voxel_filter(P, p.voxel, p.voxel_min_points)


# ------------------------------------------------------------------------------------------------ native code
class Native:
    """ctypes wrapper of ``libsegmatch_native.so`` (random forest and geometric consistency grouping)."""
    _lib = None

    @classmethod
    def lib(cls):
        if cls._lib is None:
            if not NATIVE_LIB.exists():
                raise FileNotFoundError(f'{NATIVE_LIB} missing: run scripts/native/build_segmatch.sh')
            L = ctypes.CDLL(str(NATIVE_LIB))
            P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
            L.sm_rf_train.restype = P
            L.sm_rf_train.argtypes = [P, P, I, I, I, I, I, I, ctypes.c_ulonglong]
            L.sm_rf_save.argtypes = [P, ctypes.c_char_p]
            L.sm_rf_load.restype = P
            L.sm_rf_load.argtypes = [ctypes.c_char_p]
            L.sm_rf_ntrees.argtypes = [P]
            L.sm_rf_predict.argtypes = [P, P, I, I, P]
            L.sm_rf_free.argtypes = [P]
            L.sm_gc.restype = I
            L.sm_gc.argtypes = [P, P, P, I, F, I, P, P, P, I]
            cls._lib = L
        return cls._lib


class Forest:
    """Random forest of the matching step (35 pair features, label 1 = same segment)."""

    def __init__(self, handle):
        self.h = handle

    @classmethod
    def train(cls, X: np.ndarray, y: np.ndarray, ntrees: int = 25, max_depth: int = 25, min_sample: int = 10,
              nactive: int = 0, seed: int = 1) -> 'Forest':
        X = np.ascontiguousarray(X, np.float32)
        y = np.ascontiguousarray(y, np.int32)
        h = Native.lib().sm_rf_train(X.ctypes.data, y.ctypes.data, len(X), X.shape[1], ntrees, max_depth,
                                     min_sample, nactive, seed)
        return cls(h)

    @classmethod
    def load(cls, path: Path) -> 'Forest':
        h = Native.lib().sm_rf_load(str(path).encode())
        if not h:
            raise FileNotFoundError(path)
        return cls(h)

    def save(self, path: Path) -> None:
        Native.lib().sm_rf_save(self.h, str(path).encode())

    @property
    def ntrees(self) -> int:
        return Native.lib().sm_rf_ntrees(self.h)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.ascontiguousarray(X, np.float32)
        out = np.zeros(len(X), np.float32)
        if len(X):
            Native.lib().sm_rf_predict(self.h, X.ctypes.data, len(X), X.shape[1], out.ctypes.data)
        return out


def pair_features(fq: np.ndarray, fm: np.ndarray) -> np.ndarray:
    """The 35 random-forest inputs of ``computeFeaturesDistance`` (release; f1 = query, f2 = map):
    |df|, |df| / |f2|, |df| / |f1|, |f1|, |f1|. Division by zero gives the largest float32, as Eigen's inf."""
    d = np.abs(fq - fm)
    a1, a2 = np.abs(fq), np.abs(fm)
    big = np.float64(np.finfo(np.float32).max)
    with np.errstate(divide='ignore', invalid='ignore'):
        r2 = np.where(a2 > 0, d / np.where(a2 > 0, a2, 1), np.where(d > 0, big, 0.0))
        r1 = np.where(a1 > 0, d / np.where(a1 > 0, a1, 1), np.where(d > 0, big, 0.0))
    X = np.concatenate([d, r2, r1, a1, a1], 1)
    return np.clip(X, -big, big).astype(np.float32)


def geometric_consistency(src: np.ndarray, tgt: np.ndarray, conf: np.ndarray, resolution: float,
                          gc_threshold: int, max_clusters: int = 4096):
    """``pcl::GeometricConsistencyGrouping`` (native). Returns (cluster id per correspondence or -1, sizes,
    transforms (K, 4, 4) mapping ``src`` to ``tgt``). PCL keeps consensus sets of more than ``gc_threshold``."""
    n = len(src)
    cl = np.full(n, -1, np.int32)
    sizes = np.zeros(max_clusters, np.int32)
    T = np.zeros((max_clusters, 16), np.float32)
    if n == 0:
        return cl, sizes[:0], T[:0].reshape(0, 4, 4)
    s = np.ascontiguousarray(src, np.float32)
    t = np.ascontiguousarray(tgt, np.float32)
    c = np.ascontiguousarray(conf, np.float32)
    k = Native.lib().sm_gc(s.ctypes.data, t.ctypes.data, c.ctypes.data, n, float(resolution), int(gc_threshold),
                           cl.ctypes.data, sizes.ctypes.data, T.ctypes.data, max_clusters)
    return cl, sizes[:k].copy(), T[:k].reshape(k, 4, 4).astype(np.float64)


# ---------------------------------------------------------------------------------------------------- the map
@dataclass
class SegmentMap:
    centroids: np.ndarray       # (M, 3) map frame
    eig: np.ndarray             # (M, 3) normalised eigenvalues, ascending
    npts: np.ndarray            # (M,)
    features: np.ndarray | None = None    # (M, 7), from ``eig``
    tree: cKDTree | None = None
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self):
        if self.features is None:
            self.features = features_from_eig(self.eig)
        if self.tree is None and len(self.features):
            self.tree = cKDTree(self.features)
        if len(self.centroids):
            self.origin = np.round(self.centroids.mean(0))   # float32 GC input stays near zero

    def save(self, path: Path) -> None:
        np.savez(path, centroids=self.centroids, eig=self.eig, npts=self.npts)

    @classmethod
    def load(cls, path: Path) -> 'SegmentMap':
        z = np.load(path)
        eig = z['eig'] if 'eig' in z else eig_from_features_2016(z['features'])
        return cls(z['centroids'], eig, z['npts'])

    def nbytes(self) -> int:
        """Bytes the matching needs: centroids and the 7 features as float32, point count as uint16."""
        return int(len(self.centroids) * (3 * 4 + N_FEAT * 4 + 2))


def match(seg: Segments, smap: SegmentMap, forest: Forest | None, p: SegParams) -> tuple[dict, dict]:
    """kNN in feature space, then the forest. Returns all first-stage candidates (query index, map index,
    probability) and the timing."""
    t = {}
    t0 = time.perf_counter()
    k = min(p.knn, len(smap.centroids) - 1)
    if len(seg) == 0 or k < 1:
        z = np.zeros(0, np.int64)
        return dict(q=z, m=z, prob=np.zeros(0, np.float32)), dict(knn_s=0.0, rf_s=0.0)
    _, ii = smap.tree.query(seg.features, k)
    ii = ii.reshape(len(seg), k)
    q = np.repeat(np.arange(len(seg)), k)
    m = ii.ravel()
    t['knn_s'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    prob = forest.predict(pair_features(seg.features[q], smap.features[m])) if forest is not None else \
        np.ones(len(q), np.float32)
    t['rf_s'] = time.perf_counter() - t0
    return dict(q=q, m=m, prob=prob), t


def verify(seg: Segments, smap: SegmentMap, cand: dict, threshold: float, p: SegParams,
           gc_min: int | None = None) -> dict:
    """Candidates with probability above ``threshold``, geometric consistency grouping, the largest cluster.
    ``gc_min``: least cluster size (default ``p.gc_min``); PCL is called with ``gc_min - 1`` (consensus sets of at
    least ``gc_min``) and the cluster must keep at least ``gc_min`` after the RANSAC rejector."""
    gmin = p.gc_min if gc_min is None else gc_min
    sel = np.flatnonzero(cand['prob'] > threshold)
    t0 = time.perf_counter()
    cl, sizes, T = geometric_consistency(seg.centroids[cand['q'][sel]], smap.centroids[cand['m'][sel]] - smap.origin,
                                         cand['prob'][sel], p.gc_resolution, gmin - 1)
    out = dict(n_cand=len(sel), gc_s=time.perf_counter() - t0, n_clusters=len(sizes), size=0, T=None,
               members=np.zeros(0, np.int64), ransac_failed=False)
    if len(sizes):
        best = int(len(sizes) - 1 - np.argmax(sizes[::-1]))      # largest; ties: the later cluster (release uses >=)
        if sizes[best] >= gmin:
            members = sel[cl == best]
            Tm = T[best].copy()
            if np.array_equal(Tm, np.eye(4)):
                # PCL's RANSAC rejector found no sample of 3 centroids farther apart than its spread threshold and
                # returned the identity with the whole cluster. The release would answer with the identity; here
                # the cluster's matches are fitted (Kabsch, as SegMap's later recognizer does with umeyama).
                Tm = kabsch(seg.centroids[cand['q'][members]], smap.centroids[cand['m'][members]] - smap.origin)
                out['ransac_failed'] = True
            Tm[:3, 3] += smap.origin
            out.update(size=int(sizes[best]), T=Tm, members=members)
        else:
            out.update(size=int(sizes[best]))
    return out


# --------------------------------------------------------------------------------------------- map building
TILE_CELL_M = 200.0
TILE_MARGIN_M = 60.0


def map_tiles(positions: np.ndarray, p: SegParams, cell: float = TILE_CELL_M) -> list[tuple[int, int]]:
    """Grid cells of ``cell`` metres that a scan at one of ``positions`` can reach."""
    tree = cKDTree(positions[:, :2])
    lo = np.floor((positions[:, :2].min(0) - p.max_range) / cell).astype(int)
    hi = np.floor((positions[:, :2].max(0) + p.max_range) / cell).astype(int)
    out = []
    for i in range(lo[0], hi[0] + 1):
        for j in range(lo[1], hi[1] + 1):
            if tree.query_ball_point((np.array([i, j]) + 0.5) * cell, cell * 0.7072 + p.max_range):
                out.append((i, j))
    return out


def tile_scans(positions: np.ndarray, ij: tuple[int, int], p: SegParams, cell: float = TILE_CELL_M,
               margin: float = TILE_MARGIN_M) -> list[int]:
    """Indices of the scans whose points can fall into the cloud of tile ``ij`` (tile plus margin)."""
    a = np.array(ij, float) * cell
    ctr = a + cell / 2
    r = (cell / 2 + margin) * np.sqrt(2) + p.max_range
    return sorted(cKDTree(positions[:, :2]).query_ball_point(ctr, r))


def tile_segments(ij: tuple[int, int], clouds: list[np.ndarray], p: SegParams, cell: float = TILE_CELL_M,
                  margin: float = TILE_MARGIN_M) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Segments of one map tile. ``clouds``: prefiltered scans in the map frame. The tile's cloud holds every point
    within ``margin`` of the tile; a cluster is kept by the tile that holds its centroid, and dropped when it comes
    within one voxel of the outer edge of the tile's cloud (it may be cut there)."""
    a = np.array(ij, float) * cell
    b = a + cell
    parts = []
    for P in clouds:
        m = np.all((P[:, :2] >= a - margin) & (P[:, :2] < b + margin), 1)
        if m.any():
            parts.append(np.asarray(P[m], np.float64))
    st = dict(voxels=0, clusters=0, cut=0, kept=0)
    empty = (np.zeros((0, 3)), np.ones((0, 3)), np.zeros(0, np.int64), st)
    if not parts:
        return empty
    V = voxel_filter(np.concatenate(parts), p.voxel, p.voxel_min_points)
    lab = euclidean_clusters(V, p.tolerance, p.min_size, p.max_size)
    n_seg = int(lab.max()) + 1 if len(lab) else 0
    st.update(voxels=len(V), clusters=n_seg)
    if not n_seg:
        return empty
    c, e, npts = normalized_eigenvalues(V, lab, n_seg)
    m = lab >= 0
    edge = np.any((V[m, :2] < a - margin + p.voxel) | (V[m, :2] >= b + margin - p.voxel), 1)
    cut = np.zeros(n_seg, bool)
    cut[lab[m][edge]] = True
    own = np.all((c[:, :2] >= a) & (c[:, :2] < b), 1)
    keep = own & ~cut
    st.update(cut=int((own & cut).sum()), kept=int(keep.sum()))
    return c[keep], e[keep], npts[keep], st


def finish_map(parts: list[tuple], p: SegParams) -> tuple[SegmentMap, dict]:
    """Concatenate the tiles (in tile order) and apply the duplicate filter over the whole map."""
    c = np.concatenate([x[0] for x in parts]) if parts else np.zeros((0, 3))
    e = np.concatenate([x[1] for x in parts]) if parts else np.ones((0, 3))
    n = np.concatenate([x[2] for x in parts]) if parts else np.zeros(0, np.int64)
    k2 = dedupe(c, p.dedupe_m)
    stats = {k: int(sum(x[3][k] for x in parts)) for k in ('voxels', 'clusters', 'cut', 'kept')}
    stats.update(tiles=len(parts), dup_removed=int((~k2).sum()), segments=int(k2.sum()))
    return SegmentMap(c[k2], e[k2], n[k2]), stats


def build_tiles(items: list[tuple[np.ndarray, np.ndarray]], p: SegParams, log=print) -> tuple[SegmentMap, dict]:
    """Sequential map build from (prefiltered points in the map frame, scan position) pairs."""
    pos = np.array([it[1] for it in items])
    parts = []
    tiles = map_tiles(pos, p)
    for n, ij in enumerate(tiles):
        parts.append(tile_segments(ij, [items[k][0] for k in tile_scans(pos, ij, p)], p))
        if n % 20 == 0:
            log(f'tile {n + 1}/{len(tiles)}: {parts[-1][3]}')
    return finish_map(parts, p)


# -------------------------------------------------------------------------------------------- the method
@register('segmatch')
class SegMatch(PlaceRecognizer):
    """SegMatch on one scan (the runner's query) or on a local cloud (``localize_cloud``). The forest file and the
    threshold come from ``scripts/boreas/sg_train.py`` (Glen Shields validation pairs)."""

    def __init__(self, forest: str = '', params: dict | None = None, gc_mins: list[int] | None = None,
                 keep_debug: bool = False):
        prm = SegParams(**(params or {}))
        super().__init__(forest=forest, params=prm.key(), gc_mins=list(gc_mins or []), keep_debug=keep_debug)
        self.p = prm
        self.forest = Forest.load(Path(forest)) if forest else None
        self.smap: SegmentMap | None = None

    def map_key(self) -> dict:
        p = self.p
        return {k: getattr(p, k) for k in ('point_step', 'z_min', 'max_range', 'voxel', 'voxel_min_points',
                                            'tolerance', 'min_size', 'max_size', 'dedupe_m')}

    def needs_images_for_map(self) -> bool:
        return False

    def build_map(self, frames: Iterable[MapFrame], workdir: Path) -> None:
        def items():
            for mf in frames:
                q = prefilter(mf.frame.points, self.p)
                T = mf.T_map_lidar
                yield (q @ T[:3, :3].T + T[:3, 3]).astype(np.float32), T[:3, 3].copy()
        t0 = time.perf_counter()
        smap, stats = build_tiles(list(items()), self.p)
        stats['build_s'] = time.perf_counter() - t0
        smap.save(Path(workdir) / 'segments.npz')
        (Path(workdir) / 'segments.json').write_text(json.dumps(stats, indent=1))

    def load_map(self, workdir: Path) -> None:
        self.smap = SegmentMap.load(Path(workdir) / 'segments.npz')

    def localize(self, frame: Frame, budget_s: float | None = None) -> Estimate:
        t0 = time.perf_counter()
        V = local_cloud([frame.points], [np.eye(4)], self.p)
        t_cloud = time.perf_counter() - t0
        return self.localize_cloud(V, extra_timing={'cloud_s': t_cloud})

    def localize_cloud(self, voxels: np.ndarray, extra_timing: dict | None = None) -> Estimate:
        """Answer for a voxelised local cloud in the frame of the newest scan."""
        timing = dict(extra_timing or {})
        seg, t = segment_cloud(voxels, self.p, center=np.zeros(3))
        timing.update(t)
        cand, t = match(seg, self.smap, self.forest, self.p)
        timing.update(t)
        res = verify(seg, self.smap, cand, self.p.rf_threshold, self.p)
        timing['gc_s'] = res['gc_s']
        debug = dict(voxels=len(voxels), segments=len(seg), n_cand=res['n_cand'], gc_size=res['size'],
                     ransac_failed=bool(res['ransac_failed']),
                     n_clusters=res['n_clusters'], **{f'seg_{k}': v for k, v in seg.info.items()})
        for g in self.params['gc_mins']:
            r = res if g == self.p.gc_min else verify(seg, self.smap, cand, self.p.rf_threshold, self.p, gc_min=g)
            debug[f'gc{g}_size'] = r['size']
            debug[f'gc{g}_T'] = None if r['T'] is None else r['T']
        if self.params['keep_debug']:
            debug.update(seg=seg, cand=cand, members=res['members'])
        est = Estimate(res['T'], float(res['size']) if res['T'] is not None else -np.inf, timing, {})
        est.extra = debug
        return est
