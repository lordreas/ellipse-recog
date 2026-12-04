"""L3: objects from the LiDAR, appearance from the camera (plan section 7).

Ground removal (local minimum height on a 2 m grid), voxel downsampling,
Euclidean clustering with a range-adaptive radius, compact clusters only
(footprint up to ``max_footprint``, enough height and points). Position =
cluster centroid. Features:

- ``geom``: log extents (major, minor, height), normalised eigenvalues and
  relative base height; always present;
- ``clip``: CLIP embedding of the object's image crop masked by a SAM mask
  prompted with the projected cluster box; present only where the cluster
  projects into the image and the mask agrees with the projected points
  (enabled with ``clip=True``; needs the ``vision`` extra and a GPU).

The zero-shot ``transient`` flag of the plan is not implemented yet.

``position = "axis"`` (improvement idea, not the default): the landmark is the
object's vertical axis at ground height instead of the centroid. For thin
objects (poles, trunks) the axis is a circle fit to the horizontal points,
otherwise the centre of the footprint box; z is the local ground. A centroid
moves with the visible side of an object, the axis does not.

``ground = "csf"`` (ablation of 2026-11-19, not the default; docs/extractor_csf.md):
the height above ground comes from the cloth of the cloth simulation filter
(CSF; Zhang et al. 2016, package ``cloth-simulation-filter``) in place of the
3 x 3 cell minimum of ``height_above_ground``. The steps after the ground step
do not change. Values in ``csf`` (defaults ``CSF_DEFAULTS``).
"""
from __future__ import annotations

import os
import sys
from contextlib import contextmanager

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..api import Frame
from .base import Extractor, Landmarks, normalise
from .lidar_corners import voxel_downsample


def circle_fit(xy: np.ndarray):
    """Algebraic (Kasa) circle fit; returns centre and radius."""
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:2]
    return c, float(np.sqrt(max(sol[2] + c @ c, 0)))


def height_above_ground(p: np.ndarray, cell: float = 2.0) -> np.ndarray:
    key = np.floor(p[:, :2] / cell).astype(np.int64)
    key -= key.min(0)
    w = key[:, 1].max() + 1
    lin = key[:, 0] * w + key[:, 1]
    uniq, inv = np.unique(lin, return_inverse=True)
    low = np.full(len(uniq), np.inf)
    np.minimum.at(low, inv, p[:, 2])
    # neighbourhood minimum (3 x 3 cells) is robust to cells covered only by objects
    grid = dict(zip(uniq.tolist(), low.tolist()))
    ground = np.empty(len(uniq))
    for k, u in enumerate(uniq.tolist()):
        i, j = divmod(u, w)
        ground[k] = min(grid.get((i + di) * w + (j + dj), np.inf) for di in (-1, 0, 1) for dj in (-1, 0, 1))
    return p[:, 2] - ground[inv]


# Cloth simulation filter (ground = "csf"). Start values: the library defaults (cloth resolution 1 m, rigidness 3,
# time step 0.65, 500 iterations, class threshold 0.5, slope smoothing on) with the values of ori-drs/realtime_trees
# (terrain.fit_terrain: slope smoothing off, input voxel-downsampled to resolution / 4, the exported cloth used as
# the ground surface and interpolated linearly, no ground / non-ground split).
#   resolution: cloth grid step (m); rigidness: 1-3 (constraint passes per step, 3 = stiff); slope_smooth: the
#   library's post-processing of movable cloth parts next to steep slopes; time_step, iterations: cloth simulation;
#   down: voxel size of the filter's input as a share of the resolution (0 = every point);
#   class_threshold: None = no split (only the unchanged height filter); a value = the library's split, points
#   within this distance of the cloth are ground and are removed before the height filter.
CSF_DEFAULTS = dict(resolution=1.0, rigidness=3, slope_smooth=False, time_step=0.65, iterations=500, down=0.25,
                    class_threshold=None)


@contextmanager
def _quiet_stdout():
    """The CSF library prints its progress with std::cout; send file descriptor 1 to /dev/null meanwhile."""
    sys.stdout.flush()
    saved = os.dup(1)
    null = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 1)
        yield
    finally:
        os.dup2(saved, 1)
        os.close(null)
        os.close(saved)


def cloth_surface(p: np.ndarray, resolution: float = 1.0, rigidness: int = 3, slope_smooth: bool = False,
                  time_step: float = 0.65, iterations: int = 500, down: float = 0.25, **_):
    """Cloth of the CSF over the points ``p`` (N, 3), z up: (z grid (rows = y, columns = x), x0, y0, step).

    The library turns the cloud upside down and lets a cloth fall onto it; every cloth particle stops at the
    height of the input point nearest to it in its cell. Particles whose cell holds no point take the height of
    the first particle with a point along their cloth row, then column (the library's scanline fill).
    """
    import CSF
    from .lidar_corners import voxel_downsample
    v = voxel_downsample(p, resolution * down) if down else p
    csf = CSF.CSF()
    csf.params.bSloopSmooth = bool(slope_smooth)
    csf.params.cloth_resolution = float(resolution)
    csf.params.rigidness = int(rigidness)
    csf.params.time_step = float(time_step)
    csf.params.interations = int(iterations)
    csf.setPointCloud(np.ascontiguousarray(v, dtype=np.float64))      # (N, 3), row-major overload
    with _quiet_stdout():
        verts = np.asarray(csf.do_cloth_export(), dtype=np.float64).reshape(-1, 3)
    # particle (i, j) is stored at j * width + i with x = x0 + i * step, y = y0 + j * step (exact: only z moves)
    width = int(np.count_nonzero(verts[:, 1] == verts[0, 1]))
    rows = len(verts) // width
    if width * rows != len(verts) or not np.all(verts[:width, 1] == verts[0, 1]):
        raise RuntimeError('unexpected cloth layout')
    return verts[:, 2].reshape(rows, width), float(verts[0, 0]), float(verts[0, 1]), float(resolution)


def cloth_height(z: np.ndarray, x0: float, y0: float, step: float, xy: np.ndarray) -> np.ndarray:
    """Cloth height at ``xy`` by the library's bilinear rule (``c2cdist``: lower cell corner, clamped)."""
    rows, cols = z.shape
    dx, dy = (xy[:, 0] - x0) / step, (xy[:, 1] - y0) / step
    c0 = np.clip(np.floor(dx).astype(np.int64), 0, cols - 1)
    r0 = np.clip(np.floor(dy).astype(np.int64), 0, rows - 1)
    c1, r1 = np.minimum(c0 + 1, cols - 1), np.minimum(r0 + 1, rows - 1)
    u, w = dx - c0, dy - r0
    return (z[r0, c0] * (1 - u) * (1 - w) + z[r1, c0] * (1 - u) * w + z[r1, c1] * u * w + z[r0, c1] * u * (1 - w))


def height_above_cloth(p: np.ndarray, **csf) -> np.ndarray:
    """Height of every point above the CSF cloth (the ``ground = "csf"`` replacement of ``height_above_ground``)."""
    z, x0, y0, step = cloth_surface(p, **csf)
    return p[:, 2] - cloth_height(z, x0, y0, step, p[:, :2])


def cluster(p: np.ndarray, base: float = 0.3, slope: float = 0.012, cap: float = 0.9) -> np.ndarray:
    r = np.linalg.norm(p[:, :2], axis=1)
    pairs = cKDTree(p).query_pairs(cap, output_type='ndarray')
    if not len(pairs):
        return np.arange(len(p))
    d = np.linalg.norm(p[pairs[:, 0]] - p[pairs[:, 1]], axis=1)
    lim = np.clip(base + slope * 0.5 * (r[pairs[:, 0]] + r[pairs[:, 1]]), base, cap)
    pairs = pairs[d <= lim]
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(p), len(p)))
    return connected_components(g, directed=False)[1]


def range_image_clusters(p: np.ndarray, ring: np.ndarray, voxel: float, base: float = 0.3, slope: float = 0.012,
                         cap: float = 0.9, width: int = 1800):
    """Clusters from range-image adjacency (improvement idea: a fast replacement for ``cluster``).

    Points are placed in a rings x azimuth image (one point per cell, the nearest). Cells up to two
    steps apart are linked if their points are closer than the same range-adaptive distance that
    ``cluster`` uses; connected components give the clusters. Returns the voxel-downsampled points
    of every cluster and their labels, the inputs of the per-cluster statistics.
    """
    rows = int(ring.max()) + 1
    col = np.minimum(((np.arctan2(p[:, 1], p[:, 0]) + np.pi) / (2 * np.pi) * width).astype(np.int64), width - 1)
    cell = ring.astype(np.int64) * width + col
    order = np.lexsort((np.einsum('ij,ij->i', p, p), cell))
    rep = order[np.r_[True, cell[order][1:] != cell[order][:-1]]]
    p, cell = p[rep], cell[rep]
    img = np.full(rows * width, -1, np.int64)
    img[cell] = np.arange(len(p))
    img = img.reshape(rows, width)
    r_, c_ = cell // width, cell % width
    rr = np.hypot(p[:, 0], p[:, 1])
    src, dst = [], []
    for dr, dc in ((0, 1), (0, 2), (1, -1), (1, 0), (1, 1), (2, -1), (2, 0), (2, 1)):
        r2 = r_ + dr
        ok = r2 < rows
        j = np.full(len(p), -1, np.int64)
        j[ok] = img[r2[ok], (c_[ok] + dc) % width]
        i = np.flatnonzero(j >= 0)
        j = j[i]
        d = np.linalg.norm(p[i] - p[j], axis=1)
        keep = d <= np.clip(base + slope * 0.5 * (rr[i] + rr[j]), base, cap)
        src.append(i[keep])
        dst.append(j[keep])
    src, dst = np.concatenate(src), np.concatenate(dst)
    lab = connected_components(coo_matrix((np.ones(len(src)), (src, dst)), shape=(len(p), len(p))), directed=False)[1]
    vox = np.floor(p / voxel).astype(np.int64)
    vox -= vox.min(axis=0)
    dims = vox.max(axis=0) + 1
    lin = ((lab.astype(np.int64) * dims[0] + vox[:, 0]) * dims[1] + vox[:, 1]) * dims[2] + vox[:, 2]
    _, inv, cnt = np.unique(lin, return_inverse=True, return_counts=True)
    v = np.zeros((len(cnt), 3))
    np.add.at(v, inv, p)
    lab_v = np.zeros(len(cnt), np.int64)
    lab_v[inv] = lab
    return v / cnt[:, None], lab_v


def cluster_statistics(v: np.ndarray, lab: np.ndarray, P: dict, gtree=None, ground_z=None):
    """Compact clusters -> landmark position, saliency, size, geometric feature and member points.

    ``v`` are the voxel points, ``lab`` their cluster labels. With ``gtree`` (a 2D tree over the
    points that ``ground_z`` belongs to) the position is the object's axis at ground height.
    """
    order = np.argsort(lab, kind='stable')
    lab_s = lab[order]
    starts = np.flatnonzero(np.r_[True, lab_s[1:] != lab_s[:-1]])
    ends = np.r_[starts[1:], len(lab_s)]
    big = ends - starts >= P['min_points']
    xyz, sal, size, geom, members = [], [], [], [], []
    for s, e in zip(starts[big], ends[big]):
        c = v[order[s:e]]
        xy = c[:, :2] - c[:, :2].mean(0)
        ev2, vec2 = np.linalg.eigh(np.cov(xy.T) + 1e-9 * np.eye(2))
        proj = xy @ vec2
        ext = proj.max(0) - proj.min(0)
        major, minor = float(ext.max()), float(ext.min())
        ez = float(c[:, 2].max() - c[:, 2].min())
        if major > P['max_footprint'] or ez < P['min_extent_z']:
            continue
        ev3 = np.clip(np.linalg.eigvalsh(np.cov(c.T)), 0, None)[::-1]
        if gtree is not None:
            centre = c[:, :2].mean(0) + vec2 @ ((proj.max(0) + proj.min(0)) / 2)
            if major < 0.8 and len(c) >= 8:
                cc, rad = circle_fit(c[:, :2])
                if rad < 0.6 and np.linalg.norm(cc - c[:, :2].mean(0)) < 0.6:
                    centre = cc
            _, gi = gtree.query(centre)
            xyz.append(np.r_[centre, ground_z[gi]])
        else:
            xyz.append(c.mean(0))
        sal.append(np.log(len(c)))
        size.append(max(major, ez))
        geom.append([np.log1p(major), np.log1p(minor), np.log1p(ez), *(ev3 / max(ev3.sum(), 1e-12)),
                     np.log1p(max(c[:, 2].min() + 3.0, 0))])
        members.append(c)
    return xyz, sal, size, geom, members


class Objects(Extractor):
    kind = 'objects'

    def __init__(self, voxel=0.15, min_height=0.3, max_height=6.0, max_range=60.0, max_footprint=2.0,
                 min_extent_z=0.5, min_points=12, clip=False, clip_model='ViT-B-16', sam_model='facebook/sam-vit-base',
                 position='centroid', cluster='euclidean', ground='grid', csf=None, min_range=2.5, link_slope=0.012,
                 ground_cell=2.0):
        super().__init__(voxel=voxel, min_height=min_height, max_height=max_height, max_range=max_range,
                         max_footprint=max_footprint, min_extent_z=min_extent_z, min_points=min_points, clip=clip,
                         clip_model=clip_model if clip else None, sam_model=sam_model if clip else None)
        if float(min_range) != 2.5:                # horizontal minimum range (2.5 m: the vehicle body of Boreas); stored
            self.params['min_range'] = float(min_range)     # only when changed (docs/spires_e2e.md, hand-held sensor)
        if float(link_slope) != 0.012:             # range slope of the cluster link; 0 for a cloud without a sensor
            self.params['link_slope'] = float(link_slope)   # (TLS tiles, docs/spires_tls_bench.md); stored only when set
        if float(ground_cell) != 2.0:              # cell of the grid ground (3 x 3 minimum); stored only when set
            self.params['ground_cell'] = float(ground_cell)     # (docs/nclt_diagnosis.md, sensor at 1.2 m)
        if position != 'centroid':                 # keeps the cache key of the default unchanged
            self.params['position'] = position
        if cluster != 'euclidean':
            self.params['cluster'] = cluster
        if ground not in ('grid', 'csf'):
            raise ValueError("ground must be 'grid' (3 x 3 cell minimum) or 'csf' (cloth simulation filter)")
        if ground == 'csf':                        # ablation; stored only when set (cache key of the default kept)
            unknown = set(csf or {}) - set(CSF_DEFAULTS)
            if unknown:
                raise ValueError(f'unknown csf parameters {sorted(unknown)}')
            c = {**CSF_DEFAULTS, **(csf or {})}
            for k in ('resolution', 'time_step', 'down'):           # one type per value: one cache key per setting
                c[k] = float(c[k])
            c['rigidness'], c['iterations'], c['slope_smooth'] = int(c['rigidness']), int(c['iterations']), \
                bool(c['slope_smooth'])
            if c['class_threshold'] is not None:
                c['class_threshold'] = float(c['class_threshold'])
            self.params['ground'] = 'csf'
            self.params['csf'] = c
        elif csf:
            raise ValueError('csf parameters need ground="csf"')

    def extract(self, frame: Frame) -> Landmarks:
        P = self.params
        p = frame.points.astype(np.float64)
        r = np.linalg.norm(p[:, :2], axis=1)
        sel = (r > P.get('min_range', 2.5)) & (r < P['max_range'])
        p, ring = p[sel], frame.ring[sel]
        csf = P['csf'] if P.get('ground', 'grid') == 'csf' else None
        h = height_above_cloth(p, **csf) if csf else height_above_ground(p, P.get('ground_cell', 2.0))
        ground_z = p[:, 2] - h
        keep = (h > P['min_height']) & (h < P['max_height'])
        if csf and csf['class_threshold'] is not None:      # the library's ground / non-ground split first
            keep &= np.abs(h) >= csf['class_threshold']
        p, ground_z, ring = p[keep], ground_z[keep], ring[keep]
        axis = P.get('position', 'centroid') == 'axis'
        gtree = cKDTree(p[:, :2]) if axis else None
        if len(p) < P['min_points']:
            return Landmarks.empty(self.kind)
        if P.get('cluster', 'euclidean') == 'range_image':
            v, lab = range_image_clusters(p, ring, P['voxel'])
        else:
            v = voxel_downsample(p, P['voxel'])
            lab = cluster(v, slope=P.get('link_slope', 0.012))
        xyz, sal, size, geom, members = cluster_statistics(v, lab, P, gtree, ground_z)
        if not xyz:
            return Landmarks.empty(self.kind)
        feats = {'geom': normalise(np.asarray(geom))}
        if P['clip']:
            from .appearance import object_clip
            feats['clip'] = object_clip(frame, members, P['clip_model'], P['sam_model'])
        return Landmarks(np.asarray(xyz, np.float32), np.asarray(sal, np.float32), np.asarray(size, np.float32),
                         feats, self.kind)
