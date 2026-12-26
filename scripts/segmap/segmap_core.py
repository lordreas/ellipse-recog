"""SegMap (Dube et al., RSS 2018 / IJRR 2020; github.com/ethz-asl/segmap) ported to Python for the LiDAR test sets
(docs/baseline_segmap.md). The values are those of the authors' CNN loop-closure configuration
(segmapper/launch/kitti/cnn_kitti_loop_closure.yaml and input_filters_outdoor.yaml); every deviation is listed in the
doc. Runs in data/work/envs/segmap/venv (TensorFlow 2.18 processor build, tf.compat.v1, the released checkpoint).

Stages (each the function of the same name below):
  prep_scan     libpointmatcher input filters of laser_slam: FixStepSampling (every k-th point), BoundingBox
                (z >= z_min in the sensor frame: the ground removal of the KITTI demonstration), MaxDist 50 m
  local_map     scans joined in the frame of the newest scan, voxel grid 0.1 m (centroid per voxel, at least 1
                point), radius 50 m in x, y around the newest scan (LocalMap)
  segment       Euclidean region growing, radius 0.2 m, segments of 100-15,000 points (IncrementalEuclideanDistance)
  cnn_input     CNN input (cnn.cpp: alignment by the main axis of the x-y covariance, 32 x 32 x 16 occupancy grid,
                scales); Network: the 64 values of the released network (OutputScope/descriptor_read)
  Target        target segment map built entry by entry, duplicates within 2 m of an older segment removed (the older
                segment keeps its centroid and takes the newer features: SegMatch::filterNearestSegmentsInCloud);
                every descriptor version keeps its validity interval, so that a loop-closure query sees the target
                as it was when its last allowed map entry was added
  Matcher       25 nearest target segments per query segment (L2 on the 64 values), geometric consistency grouping
                (pcl::GeometricConsistencyGrouping of the system PCL 1.14, resolution 0.6 m, at least 6
                correspondences) and the RANSAC transform of the largest cluster (PCL's rejector inside the grouping)
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

MAIN = Path(os.environ.get('MAIN_CHECKOUT', '/home/leonard/git/ellipse-recog'))
ENV = MAIN / 'data' / 'work' / 'envs' / 'segmap'
WEIGHTS = ENV / 'weights' / 'segmap'
NATIVE = ENV / 'native' / 'libsegmatch_native.so'          # scripts/native/segmatch_native.cpp, built by setup_env.sh
WEIGHTS_MD5 = {'graph.pb': '5e6af4fe9c8d2d23d6163d009a125dfc',
               'model.ckpt.data-00000-of-00001': 'b19f83546da843f7de1227cc17edbd0e',
               'model.ckpt.index': 'f7c124b0fb988fcd17607c8e5c172239',
               'model.ckpt.meta': '9b60e64dfc2b91cd3e839a3a6e81fdb0'}
CODE_COMMIT = '7b9b2581cdf2de92e29df8c8ea7fcb6909acf617'      # github.com/ethz-asl/segmap, master, 2021-03-17

# ---- values of cnn_kitti_loop_closure.yaml / input_filters_outdoor.yaml / cnn.hpp ---------------------------------
MAX_DIST = 50.0              # MaxDistDataPointsFilter
VOXEL = 0.10                 # LocalMap voxel_size_m (min_points_per_voxel 1)
RADIUS = 50.0                # LocalMap radius_m (x, y)
GROW = 0.20                  # radius_for_growing
MIN_SEG, MAX_SEG = 100, 15000
CENTROID_DUP = 2.0           # centroid_distance_threshold_m
N_NN = 25                    # n_nearest_neighbours (knn_feature_dim 64: the CNN values)
MIN_TARGET = 50              # kMinNumberSegmentInTargetCloud
GC_RES = 0.6                 # GeometricConsistency resolution
GC_MIN = 6                   # GeometricConsistency min_cluster_size
NX, NY, NZ = 32, 32, 16      # cnn.hpp
MIN_VOX = 0.1                # cnn.hpp min_voxel_size_m_
GROUND_ABOVE = 0.73          # KITTI: BoundingBox zMin -1.0 m with the ground 1.73 m below the sensor

# Per sensor (docs/baseline_segmap.md section 2): FixStepSampling step and the z limit in the sensor frame of the
# stored scans. KITTI z limit as input_filters_outdoor.yaml; MulRan and NCLT the same 0.73 m above the ground measured
# in their frames. Step: STEP_AUTHORS = KITTI as the file, MulRan and NCLT the step that gives about the KITTI number of
# points per scan; the step is a development choice, frozen in configs/lidar_benchmarks/segmap_frozen.json.
GROUND = {'kitti': -1.73, 'mulran': -1.63, 'nclt': -0.25, 'helipr': -1.63}   # helipr: MulRan value (open point)
STEP_AUTHORS = {'kitti': 9, 'mulran': 3, 'nclt': 4, 'helipr': 3}


def sensor(data: str, step: int) -> dict:
    z = -1.0 if data == 'kitti' else GROUND[data] + GROUND_ABOVE
    return dict(step=int(step), z_min=float(z))


def prep_scan(p: np.ndarray, s: dict) -> np.ndarray:
    """Input filters of laser_slam on one scan in its own frame: every step-th point, z >= z_min, range <= 50 m."""
    q = np.asarray(p[::int(s['step']), :3], np.float32)
    keep = (q[:, 2] >= s['z_min']) & (np.einsum('ij,ij->i', q, q) <= MAX_DIST * MAX_DIST)
    return q[keep]


def local_map(parts) -> np.ndarray:
    """parts: [(points (N, 3) in their own frame, 4 x 4 transform into the frame of the newest scan or None)].
    Voxel grid 0.1 m (centroid of the points of every occupied voxel), then the 50 m radius in x, y."""
    pts = []
    for p, T in parts:
        if T is None:
            pts.append(p.astype(np.float64))
        else:
            pts.append(p.astype(np.float64) @ T[:3, :3].T + T[:3, 3])
    P = np.concatenate(pts) if pts else np.zeros((0, 3))
    if not len(P):
        return np.zeros((0, 3), np.float32)
    key = np.floor(P / VOXEL).astype(np.int64)
    key -= key.min(0)
    dims = key.max(0) + 1
    lin = (key[:, 0] * dims[1] + key[:, 1]) * dims[2] + key[:, 2]
    uniq, inv, cnt = np.unique(lin, return_inverse=True, return_counts=True)
    C = np.zeros((len(uniq), 3))
    np.add.at(C, inv, P)
    C /= cnt[:, None]
    C = C[np.einsum('ij,ij->i', C[:, :2], C[:, :2]) <= RADIUS * RADIUS]
    return C.astype(np.float32)


def segment(C: np.ndarray):
    """Euclidean region growing (radius 0.2 m) on the voxel centroids; segments of 100 to 15,000 points.
    Returns a list of index arrays."""
    if len(C) < MIN_SEG:
        return []
    pairs = cKDTree(C).query_pairs(GROW, output_type='ndarray')
    n = len(C)
    g = coo_matrix((np.ones(len(pairs), np.int8), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    cnt = np.bincount(lab)
    good = np.flatnonzero((cnt >= MIN_SEG) & (cnt <= MAX_SEG))
    if not len(good):
        return []
    order = np.argsort(lab, kind='stable')
    starts = np.concatenate([[0], np.cumsum(cnt)])
    return [order[starts[k]:starts[k + 1]] for k in good]


def cnn_input(seg: np.ndarray):
    """cnn.cpp CNNDescriptor::describe for one segment: (32, 32, 16) occupancy, scale (x, y, z of the aligned
    bounding box), alignment angle. Single precision as the C++ code."""
    p = seg.astype(np.float32)
    c = p.mean(0)
    d = p - c
    cov = (d.T @ d) / len(p)                                  # computeCovarianceMatrixNormalized
    _, v = np.linalg.eigh(cov[:2, :2].astype(np.float64))
    major = v[:, 1]                                           # eigenvector of the larger eigenvalue
    a = -np.arctan2(major[1], major[0])
    ca, sa = np.cos(a), np.sin(a)
    R = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]], np.float32)
    r = p @ R.T
    mn, mx = r.min(0), r.max(0)
    cy = mn[1] + (mx[1] - mn[1]) / 2.0
    if (r[:, 1] < cy).sum() < len(r) / 2.0:                   # turn by pi when fewer than half lie below the middle
        a += np.pi
        r = r * np.array([-1, -1, 1], np.float32)
        mn, mx = r.min(0), r.max(0)
    scale = mx - mn
    ts = np.maximum(scale, np.array([NX * MIN_VOX, NY * MIN_VOX, NZ * MIN_VOX], np.float32))
    q = (r - mn) / ts * np.array([NX - 1, NY - 1, NZ - 1], np.float32)
    cen = q.mean(0)
    idx = np.floor(q + np.array([(NX - 1) / 2.0, (NY - 1) / 2.0, (NZ - 1) / 2.0], np.float32) - cen).astype(np.int64)
    ok = (idx >= 0).all(1) & (idx[:, 0] < NX) & (idx[:, 1] < NY) & (idx[:, 2] < NZ)
    grid = np.zeros((NX, NY, NZ), np.float32)
    grid[idx[ok, 0], idx[ok, 1], idx[ok, 2]] = 1.0
    return grid, scale.astype(np.float32), float(a)


class Network:
    """The released network (TensorFlow 1 checkpoint) in tf.compat.v1 on the processor: input InputScope/input
    (N, 32, 32, 16, 1), scales (N, 3); output OutputScope/descriptor_read (N, 64); 'training' keeps its default
    (False)."""

    def __init__(self, threads: int = 1, weights: Path = WEIGHTS):
        os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
        import tensorflow as tf
        tf1 = tf.compat.v1
        tf1.disable_eager_execution()
        self.g = tf.Graph()
        cfg = tf1.ConfigProto(intra_op_parallelism_threads=threads, inter_op_parallelism_threads=1,
                              device_count={'GPU': 0})
        with self.g.as_default():
            self.sess = tf1.Session(graph=self.g, config=cfg)
            saver = tf1.train.import_meta_graph(str(weights / 'model.ckpt.meta'), clear_devices=True)
            saver.restore(self.sess, str(weights / 'model.ckpt'))
            self.x = self.g.get_tensor_by_name('InputScope/input:0')
            self.s = self.g.get_tensor_by_name('scales:0')
            self.d = self.g.get_tensor_by_name('OutputScope/descriptor_read:0')

    def __call__(self, grids: np.ndarray, scales: np.ndarray, batch: int = 256) -> np.ndarray:
        out = []
        for k in range(0, len(grids), batch):
            out.append(self.sess.run(self.d, {self.x: grids[k:k + batch, ..., None], self.s: scales[k:k + batch]}))
        return np.concatenate(out) if out else np.zeros((0, 64), np.float32)


def describe_window(C: np.ndarray, net: Network, times: dict | None = None):
    """Segments of one local map and their descriptors: dict(centroid (n, 3), desc (n, 64), npts (n,), scale (n, 3))."""
    t0 = time.perf_counter()
    segs = segment(C)
    t1 = time.perf_counter()
    if segs:
        inp = [cnn_input(C[s]) for s in segs]
        grids = np.stack([x[0] for x in inp])
        scales = np.stack([x[1] for x in inp])
        t2 = time.perf_counter()
        desc = net(grids, scales).astype(np.float32)
        cen = np.stack([C[s].mean(0) for s in segs]).astype(np.float32)
        npts = np.array([len(s) for s in segs], np.int32)
    else:
        t2 = time.perf_counter()
        desc, cen, npts, scales = (np.zeros((0, 64), np.float32), np.zeros((0, 3), np.float32),
                                   np.zeros(0, np.int32), np.zeros((0, 3), np.float32))
    t3 = time.perf_counter()
    if times is not None:
        times.update(segment=t1 - t0, cnn_input=t2 - t1, network=t3 - t2)
    return dict(centroid=cen, desc=desc, npts=npts, scale=scales)


# ---- target segment map -----------------------------------------------------------------------------------------------
class Target:
    """Target map of one map sequence from the segments of its entries (in entry order k = 0, 1, ...; centroids in the
    map frame). Duplicates (SegMatch::transferSourceToTarget + filterNearestSegmentsInCloud, one robot): of two
    segments of the same entry with centroids within 2 m the one with fewer points is removed; a new segment within
    2 m of an older target segment is removed and the older segment takes its features (a new descriptor version
    valid from entry k). The target after entry n-1 is the map a query with n allowed entries sees."""

    def __init__(self):
        self.cen, self.first = [], []                          # per segment: centroid, first entry
        self.v_seg, self.v_desc, self.v_from = [], [], []      # per descriptor version
        self.grid = {}

    def _near(self, c):
        k = np.floor(c / CENTROID_DUP).astype(np.int64)
        best, bd = -1, CENTROID_DUP * CENTROID_DUP
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for s in self.grid.get((k[0] + dx, k[1] + dy, k[2] + dz), ()):
                        d = float(((self.cen[s] - c) ** 2).sum())
                        if d <= bd:
                            best, bd = s, d
        return best

    def add(self, k: int, cen: np.ndarray, desc: np.ndarray, npts: np.ndarray):
        if not len(cen):
            return
        order = np.argsort(-npts, kind='stable')
        keep = []
        for i in order:
            if all(((cen[i] - cen[j]) ** 2).sum() > CENTROID_DUP * CENTROID_DUP for j in keep):
                keep.append(i)
        for i in keep:
            c = cen[i].astype(np.float64)
            s = self._near(c)
            if s < 0:
                s = len(self.cen)
                self.cen.append(c)
                self.first.append(k)
                self.grid.setdefault(tuple(np.floor(c / CENTROID_DUP).astype(np.int64)), []).append(s)
            self.v_seg.append(s)
            self.v_desc.append(desc[i])
            self.v_from.append(k)

    def freeze(self) -> dict:
        """Arrays: centroid (S, 3), first (S,), version seg / desc / from / to (to = from of the next version of the same
        segment, or a large number)."""
        v_seg = np.asarray(self.v_seg, np.int64)
        v_from = np.asarray(self.v_from, np.int64)
        v_to = np.full(len(v_seg), np.iinfo(np.int64).max // 2, np.int64)
        last = {}
        for v in range(len(v_seg)):                           # versions are in entry order
            s = int(v_seg[v])
            if s in last:
                v_to[last[s]] = v_from[v]
            last[s] = v
        return dict(centroid=np.asarray(self.cen, np.float64).reshape(-1, 3), first=np.asarray(self.first, np.int64),
                    v_seg=v_seg, v_desc=np.asarray(self.v_desc, np.float32).reshape(-1, 64), v_from=v_from, v_to=v_to)


def valid_mask(T: dict, n: int) -> np.ndarray:
    """Descriptor versions of the target after entries 0 .. n-1: from < n and the next version not yet there."""
    return (T['v_from'] < n) & (T['v_to'] >= n)


# ---- geometric verification --------------------------------------------------------------------------------------------
def rigid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """estimateRigidTransformationSVD: T with b ~ R a + t (no scale)."""
    ca, cb = a.mean(0), b.mean(0)
    H = (a - ca).T @ (b - cb)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[2] *= -1
        R = Vt.T @ U.T
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = cb - R @ ca
    return T


_LIB = None


def pcl_gcg(src: np.ndarray, dst: np.ndarray, gc: float = GC_RES, thr: int = GC_MIN - 1, max_clusters: int = 256):
    """pcl::GeometricConsistencyGrouping (system PCL 1.14) through scripts/native/segmatch_native.cpp (sm_gc), set as
    GeometricConsistencyRecognizer::recognize: correspondence i = (source centroid i, target centroid i), distance
    1 - confidence = 0, setGCSize(resolution), setGCThreshold(min_cluster_size - 1); PCL's RANSAC rejector gives the
    transform of each cluster (source -> target). Returns (label per correspondence, sizes, transforms)."""
    global _LIB
    import ctypes
    if _LIB is None:
        _LIB = ctypes.CDLL(str(NATIVE))
        P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        _LIB.sm_gc.argtypes = [P, P, P, I, F, I, P, P, P, I]
        _LIB.sm_gc.restype = I
    n = len(src)
    a = np.ascontiguousarray(src, np.float32)
    b = np.ascontiguousarray(dst, np.float32)
    conf = np.ones(n, np.float32)
    lab = np.empty(n, np.int32)
    sizes = np.zeros(max_clusters, np.int32)
    Ts = np.zeros((max_clusters, 4, 4), np.float32)
    k = _LIB.sm_gc(a.ctypes.data, b.ctypes.data, conf.ctypes.data, n, float(gc), int(thr), lab.ctypes.data,
                   sizes.ctypes.data, Ts.ctypes.data, max_clusters)
    return lab.astype(np.int64), sizes[:k].astype(np.int64), Ts[:k].astype(np.float64)


class Matcher:
    """Retrieval and verification against one target: the 25 nearest descriptor versions (L2) among those valid for
    the query's map limit n, then pcl_gcg; the answer is the transform of the largest cluster."""

    def __init__(self, T: dict):
        self.T = T
        self.desc = T['v_desc'].astype(np.float32)
        self.norm = (self.desc.astype(np.float64) ** 2).sum(1)
        self._mask_n, self._mask = None, None

    def mask(self, n: int):
        """Indices of the valid versions for map limit n, their descriptors and squared norms (kept for repeated n)."""
        if n != self._mask_n:
            idx = np.flatnonzero(valid_mask(self.T, n))
            self._mask_n, self._mask = n, (idx, self.desc[idx], self.norm[idx])
        return self._mask

    def __call__(self, q: dict, n: int, n_nn: int = N_NN, times: dict | None = None) -> dict:
        t0 = time.perf_counter()
        T = self.T
        idx, Dv, Nv = self.mask(n)
        nv = int(len(idx))
        out = dict(T=None, T_ls=None, clusters=0, score=None, second=None, n_q=int(len(q['desc'])), n_t=nv, n_corr=0,
                   inliers=None, center=None, ransac_failed=None)
        if nv < MIN_TARGET or not len(q['desc']):
            if times is not None:
                times.update(knn=time.perf_counter() - t0, gcg=0.0, pose=0.0)
            return out
        k = min(n_nn, nv - 1)
        qd = q['desc'].astype(np.float32)
        d2 = (qd.astype(np.float64) ** 2).sum(1)[:, None] - 2.0 * (qd @ Dv.T).astype(np.float64) + Nv[None, :]
        nn = np.argpartition(d2, k - 1, axis=1)[:, :k]
        o = np.argsort(np.take_along_axis(d2, nn, 1), axis=1, kind='stable')
        nn = np.take_along_axis(nn, o, 1)                       # source order, then nearest first (libnabo)
        src = np.repeat(q['centroid'].astype(np.float64), k, axis=0)
        dst = T['centroid'][T['v_seg'][idx[nn.ravel()]]]
        t1 = time.perf_counter()
        lab, size, Ts = pcl_gcg(src, dst)
        # PCL 1.14 returns each cluster after its RANSAC rejector; GeometricConsistencyRecognizer keeps only clusters of
        # at least min_cluster_size correspondences (no answer without one)
        keep = np.flatnonzero(size >= GC_MIN)
        remap = -np.ones(len(size) + 1, np.int64)
        remap[keep] = np.arange(len(keep))
        lab = remap[lab]
        size, Ts = size[keep], Ts[keep]
        nc = len(size)
        t2 = time.perf_counter()
        out.update(n_corr=int(len(src)), clusters=int(nc))
        if nc:
            order = np.argsort(-size, kind='stable')           # candidate transformations sorted by cluster size
            best = order[0]
            sel = lab == best
            Tq = Ts[best]
            out['ransac_failed'] = bool(np.allclose(Tq, np.eye(4)))
            if out['ransac_failed']:                            # PCL gives the identity when its RANSAC fails
                Tq = rigid(src[sel], dst[sel])
            r = src[sel] @ Tq[:3, :3].T + Tq[:3, 3] - dst[sel]
            inl = np.einsum('ij,ij->i', r, r) < GC_RES * GC_RES
            out.update(T=Tq, inliers=int(inl.sum()), score=int(size[best]),
                       T_ls=rigid(src[sel][inl], dst[sel][inl]) if inl.sum() >= 3 else Tq,
                       second=int(size[order[1]]) if nc > 1 else 0, center=dst[sel].mean(0))
        t3 = time.perf_counter()
        if times is not None:
            times.update(knn=t1 - t0, gcg=t2 - t1, pose=t3 - t2)
        return out
