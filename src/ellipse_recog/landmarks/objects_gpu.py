"""L3 objects extracted on the GPU: the same rule and the same output as ``objects.Objects``.

Steps (``gpu/extract_kernels.py`` holds the CUDA kernels, PyTorch does sorts, prefix sums and
compaction):

1. upload the points once (float32);
2. ground: range filter and lowest z per 2 m ground cell (atomic minimum), height above the 3 x 3
   cell minimum with the linear cell index of ``height_above_ground``, height filter;
3. voxels: sort the kept points by voxel key (stable radix sort), centroid per voxel summed in input
   order;
4. links: uniform grid with cells slightly larger than the largest link distance (0.9 m); every
   voxel tests the forward half of its 27 neighbour cells with the range-dependent link distance of
   ``objects.cluster`` and joins linked voxels in a union-find (atomic compare-and-swap, smaller
   root wins, so the root is the smallest voxel index of the component);
5. components: one find per voxel; clusters in root order, which is SciPy's label order;
6. statistics: exact bounding box per cluster (rejects large clusters at once), then one thread
   block per remaining cluster with at least ``min_points`` voxels (sums, covariance, footprint axes
   by one Jacobi rotation, 3 x 3 eigenvalues by Jacobi sweeps, extents); filters and features on the
   processor with the expressions of ``objects.cluster_statistics``.

Voxels, cluster membership and float32 positions are bit-identical to the processor code (every
deciding float operation is evaluated in NumPy's order without fused multiply-add); the features
differ by float64 rounding of the covariances and eigenvalues. Only ``position = "centroid"`` and
``cluster = "euclidean"`` run on the GPU; CLIP features use the member voxels as in ``Objects``.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from ..api import Frame
from ..gpu.extract_kernels import CLUSTER_THREADS, kernels, ptr
from .base import Extractor, Landmarks, normalise

INT_MAX, INT_MIN = 2 ** 31 - 1, -2 ** 31
BLOCK = 256
LINK = dict(base=0.3, slope=0.012, cap=0.9)   # defaults of objects.cluster
STAGES = ('upload', 'ground', 'voxel_sort', 'voxel_mean', 'grid', 'link_union', 'components', 'grouping',
          'statistics', 'features')
i32, f64 = np.int32, np.float64


def blocks(n: int) -> tuple[int]:
    return (max((n + BLOCK - 1) // BLOCK, 1),)


class Stages:
    """Stage times; with ``sync`` every stage waits for the GPU (only for profiling)."""

    def __init__(self, sync: bool):
        self.sync, self.t, self.times = sync, time.perf_counter(), {}

    def __call__(self, name: str) -> None:
        if self.sync:
            torch.cuda.synchronize()
            now = time.perf_counter()
            self.times[name] = self.times.get(name, 0.0) + now - self.t
            self.t = now


class ObjectsGPU(Extractor):
    kind = 'objects_gpu'

    def __init__(self, voxel=0.15, min_height=0.3, max_height=6.0, max_range=60.0, max_footprint=2.0,
                 min_extent_z=0.5, min_points=12, clip=False, clip_model='ViT-B-16', sam_model='facebook/sam-vit-base',
                 position='centroid', cluster='euclidean'):
        super().__init__(voxel=voxel, min_height=min_height, max_height=max_height, max_range=max_range,
                         max_footprint=max_footprint, min_extent_z=min_extent_z, min_points=min_points, clip=clip,
                         clip_model=clip_model if clip else None, sam_model=sam_model if clip else None)
        if position != 'centroid' or cluster != 'euclidean':
            raise NotImplementedError('objects_gpu: only position="centroid" and cluster="euclidean"')
        self.dev = torch.device('cuda')
        # ground grid: cells of 2 m inside the range limit (row length and offsets are data-dependent)
        self.gsize = (2 * math.ceil(max_range / 2.0) + 2) ** 2
        # 32-bit voxel keys if x and y voxel indices inside the range limit fit in bxy bits each (z: 9 bits)
        self.bxy = math.ceil(math.log2(math.ceil(max_range / voxel) + 2)) + 1
        self.wide = 2 * self.bxy + 9 > 31
        # neighbour grid: cells of the largest link distance (plus 1e-9 so rounding of x / cell never
        # puts two points within that distance two cells apart); z is clamped, which only adds candidates
        self.cell = LINK['cap'] * (1 + 1e-9)
        h = math.ceil(max_range / self.cell) + 1
        self.gx = self.gy = 2 * h + 1
        self.gz, self.oz = 32, 12
        self.oxy = h
        self.ncells = self.gx * self.gy * self.gz
        self._bounds0 = self._flag = None

    # ---------------------------------------------------------------------------------------------
    def extract(self, frame: Frame) -> Landmarks:
        return self.run(frame, Stages(False))[0]

    def upload(self, points: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(points, dtype=np.float32)).to(self.dev)

    def _voxel_keys(self, pts, gk, bounds, grid, wide: bool) -> torch.Tensor:
        P, n = self.params, len(pts)
        key = torch.empty(n, dtype=torch.int64 if wide else torch.int32, device=self.dev)
        kernels()['height_voxel_key'](blocks(n), (BLOCK,), (
            ptr(pts), ptr(gk), i32(n), ptr(bounds), ptr(grid), i32(self.gsize), f64(P['min_height']), f64(P['max_height']),
            f64(P['voxel']), i32(wide), i32(self.bxy), ptr(key)))
        return key

    def _voxel_starts(self, key, bounds, wide: bool):
        n = len(key)
        sk, perm = torch.sort(key, stable=True)
        first = torch.empty(n, dtype=torch.uint8, device=self.dev)
        kernels()['voxel_flags'](blocks(n), (BLOCK,), (ptr(sk), i32(n), i32(wide), ptr(first), ptr(bounds)))
        return first.nonzero().squeeze(1), perm                              # waits for the GPU

    def run(self, frame: Frame, st: Stages, debug: dict | None = None):
        """Landmarks and the number of voxels; ``debug`` (a dict) receives voxels and labels."""
        P, K, dev = self.params, kernels(), self.dev
        pts = self.upload(frame.points)
        st('upload')
        n = len(pts)
        if n < P['min_points']:
            return Landmarks.empty(self.kind), 0
        if self._bounds0 is None:
            # [min kx, min ky, max ky, max kx, key overflow, kept points]
            self._bounds0 = torch.tensor([INT_MAX, INT_MAX, INT_MIN, INT_MIN, 0, 0], dtype=torch.int32, device=dev)
            self._flag = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        bounds = self._bounds0.clone()
        gk = torch.empty((n, 2), dtype=torch.int32, device=dev)
        grid = torch.empty(self.gsize, dtype=torch.int64, device=dev)
        K['range_cells'](blocks(n), (BLOCK,), (ptr(pts), i32(n), f64(2.5), f64(P['max_range']), f64(2.0), ptr(gk),
                                               ptr(bounds), ptr(grid), i32(self.gsize)))
        K['ground_min'](blocks(n), (BLOCK,), (ptr(pts), ptr(gk), i32(n), ptr(bounds), ptr(grid)))
        key = self._voxel_keys(pts, gk, bounds, grid, self.wide)
        st('ground')
        # ---- voxels (np.unique order = lexicographic voxel key)
        if not self.wide:
            self._flag.copy_(bounds[4:5], non_blocking=True)                 # read after the next wait
        start, perm = self._voxel_starts(key, bounds, self.wide)
        if not self.wide and int(self._flag[0]):                            # a voxel index did not fit in 32 bits
            key = self._voxel_keys(pts, gk, bounds, grid, True)
            start, perm = self._voxel_starts(key, bounds, True)
        m = len(start)
        st('voxel_sort')
        if m < P['min_points']:                     # fewer voxels than min_points: no cluster can pass
            return Landmarks.empty(self.kind), m
        v = torch.empty((m, 3), dtype=torch.float64, device=dev)
        r = torch.empty(m, dtype=torch.float64, device=dev)
        ck = torch.empty(m, dtype=torch.int32, device=dev)
        off = torch.zeros(self.ncells + 1, dtype=torch.int32, device=dev)
        K['voxel_mean'](blocks(m), (BLOCK,), (ptr(pts), ptr(perm), ptr(start), ptr(bounds), i32(m), f64(self.cell),
                                              i32(self.gx), i32(self.gy), i32(self.gz), i32(self.oxy), i32(self.oxy),
                                              i32(self.oz), ptr(v), ptr(r), ptr(ck), ptr(off)))
        st('voxel_mean')
        # ---- neighbour grid: voxels in cell order, start of every cell
        cks, perm2 = torch.sort(ck, stable=True)
        vs, rs = torch.empty_like(v), torch.empty_like(r)
        vf = torch.empty((m, 4), dtype=torch.float32, device=dev)
        parent = torch.empty(m, dtype=torch.int32, device=dev)
        cnt = torch.empty(m, dtype=torch.int32, device=dev)
        K['gather_sorted'](blocks(m), (BLOCK,), (ptr(v), ptr(r), ptr(perm2), i32(m), ptr(vs), ptr(rs), ptr(vf),
                                                 ptr(parent), ptr(cnt)))
        off.cumsum_(0)
        st('grid')
        K['link_union'](blocks(5 * m), (BLOCK,), (ptr(vs), ptr(rs), ptr(vf), ptr(cks), ptr(perm2), ptr(off), i32(m),
                                                  i32(self.gx), i32(self.gy), i32(self.gz), i32(self.oxy),
                                                  i32(self.oxy), i32(self.oz), f64(self.cell), f64(LINK['base']),
                                                  f64(LINK['slope'] * 0.5), f64(LINK['cap']), ptr(parent)))
        st('link_union')
        label = torch.empty(m, dtype=torch.int32, device=dev)
        bmin = torch.empty((m, 3), dtype=torch.int64, device=dev)
        bmax = torch.empty((m, 3), dtype=torch.int64, device=dev)
        K['flatten'](blocks(m), (BLOCK,), (ptr(parent), i32(m), ptr(label), ptr(cnt), ptr(bmin), ptr(bmax)))
        st('components')
        # ---- clusters with enough voxels, in root order (= SciPy's label order)
        ls, members = torch.sort(label, stable=True)
        roots = (cnt >= P['min_points']).nonzero().squeeze(1)                   # waits for the GPU
        nc = len(roots)
        st('grouping')
        if debug is not None:
            debug.update(v=v.cpu().numpy(), label=label.cpu().numpy())
        if nc == 0:
            return Landmarks.empty(self.kind), m
        vm = torch.empty_like(v)
        K['cluster_bounds'](blocks(m), (BLOCK,), (ptr(v), ptr(members), ptr(ls), ptr(cnt), i32(m), i32(P['min_points']),
                                                  ptr(vm), ptr(bmin), ptr(bmax)))
        out = torch.empty((nc, 11), dtype=torch.float64, device=dev)
        K['cluster_stats']((nc,), (CLUSTER_THREADS,), (
            ptr(vm), ptr(ls), i32(m), ptr(roots), ptr(cnt), ptr(bmin), ptr(bmax), f64(P['min_extent_z']),
            f64(P['max_footprint'] * math.sqrt(2) * (1 + 1e-9)), ptr(out)))
        S = out.cpu().numpy()
        st('statistics')
        lm = self.landmarks(S, frame, vm, ls, roots)
        st('features')
        return lm, m

    def landmarks(self, S, frame, vm, ls, roots) -> Landmarks:
        """Filters and features with the expressions of ``objects.cluster_statistics``."""
        P = self.params
        n, mean, major, minor, ez, ev, zmin = S[:, 0], S[:, 1:4], S[:, 4], S[:, 5], S[:, 6], S[:, 7:10], S[:, 10]
        keep = ~((major > P['max_footprint']) | (ez < P['min_extent_z']))
        if not keep.any():
            return Landmarks.empty(self.kind)
        n, mean, major, minor, ez, ev, zmin = n[keep], mean[keep], major[keep], minor[keep], ez[keep], ev[keep], zmin[keep]
        ev3 = np.clip(ev, 0, None)[:, ::-1]
        geom = np.c_[np.log1p(major), np.log1p(minor), np.log1p(ez),
                     ev3 / np.maximum(ev3.sum(1), 1e-12)[:, None], np.log1p(np.maximum(zmin + 3.0, 0))]
        feats = {'geom': normalise(geom)}
        if P['clip']:
            from .appearance import object_clip
            vmh, lsh = vm.cpu().numpy(), ls.cpu().numpy()
            rt = roots.cpu().numpy()[keep]
            s = np.searchsorted(lsh, rt)
            feats['clip'] = object_clip(frame, [vmh[a:a + int(c)] for a, c in zip(s, n)], P['clip_model'], P['sam_model'])
        return Landmarks(mean.astype(np.float32), np.log(n).astype(np.float32),
                         np.maximum(major, ez).astype(np.float32), feats, self.kind)


EXTRACTOR = ObjectsGPU
