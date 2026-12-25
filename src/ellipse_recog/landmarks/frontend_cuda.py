"""Front-end on the GPU with CuPy and CUDA kernels only (no PyTorch): objects and top-view corners from one upload of
the cloud (docs/runtime_cuda.md, 2026-12-03). New extractor kinds, off by default: ``objects_cuda``,
``topview_cuda``; the combined runner ``FrontendCuda`` (both detectors, one upload, shared join and levelling).

Same rules and the same outputs as the processor detectors:

- objects: ``objects.Objects`` (default ``position``, ``cluster`` and ``ground``; ``min_range``, ``link_slope`` and
  ``ground_cell`` as values); the kernels and the order of every step are those of ``objects_gpu.ObjectsGPU`` (voxels,
  clusters and float32
  positions bit-identical to the processor), with CuPy in place of PyTorch for the sorts (``cupy.argsort``, stable),
  the prefix sums and the compaction;
- top-view corners: ``topview_corners.TopviewCorners``. The GPU does the range crop, the ground grid, the height
  above the ground and the two binary band images (``gpu/frontend_kernels.py``). Corner step (blur, Harris response,
  peaks): since 2026-12-25 on the GPU with kernels that repeat OpenCV's float operations bit for bit
  (``topview_exact.py``, docs/runtime_frontend.md; checked against the installed OpenCV once per process, else the
  host step); the host does the steps after the peaks (ground, range crop, radius suppression) with the unchanged
  code. Option ``host_corners``: the OpenCV steps on the downloaded images (the corners of the processor by
  construction);
- input: the de-skewed float32 scans of the window with their poses (the join of ``tls_bench.load_cloud``) or one
  cloud, and the levelling rotation; the join and the levelling run on the GPU with NumPy's operation order.

``FrontendCuda.run`` returns the landmarks in the levelled frame and, with ``timed``, the GPU time of every stage
(CUDA events) and the host time of the processor steps.
"""
from __future__ import annotations

import math
import time

import numpy as np

from ..api import Frame
from .base import Extractor, Landmarks, normalise
from .objects_gpu import LINK
from .topview_corners import TOPVIEW_DEFAULTS, ground_at, ideal_corner, radius_nms_pairs
from .topview_exact import matches_opencv as exact_matches, peaks as exact_peaks, supported
from .topview_gpu import corners

INT_MAX, INT_MIN = 2 ** 31 - 1, -2 ** 31
BLOCK = 256
OBJECT_DEFAULTS = dict(voxel=0.15, min_height=0.3, max_height=6.0, max_range=60.0, max_footprint=2.0, min_extent_z=0.5,
                       min_points=12)
# sensor-level values of ``objects.Objects`` (docs/nclt_diagnosis.md, docs/runtime_cuda.md section 10): accepted by the
# object detector of FrontendCuda with the defaults of ``Objects``; kept apart from OBJECT_DEFAULTS so that the
# parameters (cache keys) of ``objects_cuda`` stay as they were
OBJECT_SENSOR = dict(min_range=2.5, link_slope=LINK['slope'], ground_cell=2.0)
i32, f64 = np.int32, np.float64


def blocks(n: int) -> tuple[int]:
    return (max((n + BLOCK - 1) // BLOCK, 1),)


class _Events:
    """Stage times on the GPU (CUDA events, no waits) and host times of processor steps."""

    def __init__(self, on: bool):
        self.on, self.names, self.ev, self.host = on, [], [], {}
        if on:
            import cupy as cp
            e = cp.cuda.Event()
            e.record()
            self.ev.append(e)

    def __call__(self, name: str) -> None:
        if self.on:
            import cupy as cp
            e = cp.cuda.Event()
            e.record()
            self.names.append(name)
            self.ev.append(e)

    def add_host(self, name: str, dt: float) -> None:
        self.host[name] = self.host.get(name, 0.0) + dt

    def times(self) -> dict:
        if not self.on:
            return {}
        import cupy as cp
        self.ev[-1].synchronize()
        t = {}
        for k, a, b in zip(self.names, self.ev[:-1], self.ev[1:]):
            t[k] = t.get(k, 0.0) + cp.cuda.get_elapsed_time(a, b) / 1e3
        t.update({f'host_{k}': v for k, v in self.host.items()})
        return t


class FrontendCuda:
    """Objects and top-view corners of one levelled cloud on the GPU; ``objects`` / ``topview``: the parameters
    of each detector (``None``: not run)."""

    def __init__(self, objects: dict | None = None, topview: dict | None = None):
        import cupy as cp
        from ..gpu.frontend_kernels import kernels
        self.K, self.cp = kernels(), cp
        self.po = None if objects is None else {**OBJECT_DEFAULTS, **OBJECT_SENSOR, **objects}
        if self.po is not None:
            extra = set(self.po) - set(OBJECT_DEFAULTS) - set(OBJECT_SENSOR)
            if extra:
                raise NotImplementedError(f'objects_cuda: parameters {sorted(extra)} are not supported')
            P = self.po
            for k in OBJECT_SENSOR:
                P[k] = float(P[k])
            # ground grid: cells of ground_cell inside the range limit (as objects_gpu with 2 m)
            self.gsize = (2 * math.ceil(P['max_range'] / P['ground_cell']) + 2) ** 2
            self.bxy = math.ceil(math.log2(math.ceil(P['max_range'] / P['voxel']) + 2)) + 1
            self.wide = 2 * self.bxy + 9 > 31
            self.cell = LINK['cap'] * (1 + 1e-9)
            h = math.ceil(P['max_range'] / self.cell) + 1
            self.gx = self.gy = 2 * h + 1
            self.gz, self.oz, self.oxy = 32, 12, h
            self.ncells = self.gx * self.gy * self.gz
            self._bounds0 = cp.asarray(np.array([INT_MAX, INT_MAX, INT_MIN, INT_MIN, 0, 0], np.int32))
        self.pt = None if topview is None else {**TOPVIEW_DEFAULTS, **topview}
        if self.pt is not None:
            P = self.pt
            P['bands'] = tuple(tuple(map(float, b)) for b in P['bands'])
            if not P['max_range'] or len(P['bands']) != 2:
                raise NotImplementedError('topview_cuda: needs max_range (a sensor at the origin) and two bands')
            reach = 2 * P['max_range']
            self.tg = int(math.ceil(reach / P['ground_cell'])) + 3              # ground cells per axis (room)
            self.S = 4 * ((int(math.ceil(reach / P['pixel'])) + 16) // 4 + 1)   # image pixels per axis (room)
            self.ref = ideal_corner(P['pixel'], P['blur'], P['block'], P['k'])
        self._host = None                                                       # pinned upload buffer
        self._cap = 0

    # ---- upload, join and levelling -----------------------------------------------------------------------------
    def upload(self, scans, T=None, R=None, ev=None):
        """Levelled cloud on the GPU: float64 (N, 3) and its float32 copy. ``scans``: list of (Ni, 3) float32 arrays;
        ``T``: (len(scans), 4, 4) poses T_{k <- j} or None (one cloud, no move); ``R``: levelling rotation or None."""
        cp = self.cp
        ev = ev or _Events(False)
        sizes = [len(s) for s in scans]
        n = int(sum(sizes))
        if n > self._cap:
            self._cap = max(n, 2 * self._cap)
            self._host = cp.cuda.alloc_pinned_memory(12 * self._cap)
            self._dev32_in = cp.empty((self._cap, 3), cp.float32)
        t0 = time.perf_counter()
        h = np.frombuffer(self._host, np.float32, 3 * n).reshape(n, 3)
        o = 0
        for s, k in zip(scans, sizes):
            h[o:o + k] = s
            o += k
        ev.add_host('pack', time.perf_counter() - t0)
        src = self._dev32_in[:n]
        src.set(h)
        ev('upload')
        flags, Td, starts = 0, None, None
        if T is not None and not (len(scans) == 1 and np.array_equal(T[0], np.eye(4))):
            flags |= 1
            Td = cp.asarray(np.ascontiguousarray(np.asarray(T, np.float64)[:, :3, :4]).reshape(-1))
            starts = cp.asarray(np.r_[0, np.cumsum(sizes)].astype(np.int32))
        if R is not None:
            flags |= 2
            Rd = cp.asarray(np.ascontiguousarray(R, np.float64).reshape(-1))
        else:
            Rd = cp.zeros(9, cp.float64)
        if Td is None:
            Td = cp.zeros(12, cp.float64)
            starts = cp.zeros(2, cp.int32)
        p32 = cp.empty((n, 3), cp.float32)
        if getattr(self, 'f32', False):             # option f32: float32 join and levelling, no float64 copy
            self.K['fe_join_level_f'](blocks(n), (BLOCK,), (src, i32(n), starts, i32(len(scans)),
                                                             Td.astype(cp.float32), Rd.astype(cp.float32), i32(flags),
                                                             p32))
            ev('join_level')
            return p32, p32
        p64 = cp.empty((n, 3), cp.float64)
        self.K['fe_join_level'](blocks(n), (BLOCK,), (src, i32(n), starts, i32(len(scans)), Td, Rd, i32(flags), p64,
                                                       p32))
        ev('join_level')
        return p64, p32

    # ---- objects --------------------------------------------------------------------------------------------------
    def _voxel_keys(self, pts, gk, bounds, grid, wide: bool):
        cp, P, n = self.cp, self.po, len(pts)
        key = cp.empty(n, cp.int64 if wide else cp.int32)
        self.K['height_voxel_key'](blocks(n), (BLOCK,), (
            pts, gk, i32(n), bounds, grid, i32(self.gsize), f64(P['min_height']), f64(P['max_height']),
            f64(P['voxel']), i32(wide), i32(self.bxy), key))
        return key

    def _voxel_starts(self, key, bounds, wide: bool):
        cp, n = self.cp, len(key)
        perm = cp.argsort(key)                                              # stable (thrust stable_sort_by_key)
        sk = key[perm]
        first = cp.empty(n, cp.uint8)
        self.K['voxel_flags'](blocks(n), (BLOCK,), (sk, i32(n), i32(wide), first, bounds))
        return cp.flatnonzero(first), perm                                  # waits for the GPU

    def objects(self, pts, ev=None):
        """Object landmarks of the float32 levelled cloud ``pts`` (N, 3): (xyz float32, saliency, size, geom)."""
        cp, K, P = self.cp, self.K, self.po
        ev = ev or _Events(False)
        n = len(pts)
        empty = (np.zeros((0, 3), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros((0, 9)))
        if n < P['min_points']:
            return empty
        bounds = self._bounds0.copy()
        gk = cp.empty((n, 2), cp.int32)
        grid = cp.empty(self.gsize, cp.uint64)
        K['range_cells'](blocks(n), (BLOCK,), (pts, i32(n), f64(P['min_range']), f64(P['max_range']),
                                               f64(P['ground_cell']), gk, bounds, grid, i32(self.gsize)))
        K['ground_min'](blocks(n), (BLOCK,), (pts, gk, i32(n), bounds, grid))
        key = self._voxel_keys(pts, gk, bounds, grid, self.wide)
        ev('obj_ground')
        start, perm = self._voxel_starts(key, bounds, self.wide)
        if not self.wide and int(bounds[4].get()):                          # a voxel index did not fit in 32 bits
            key = self._voxel_keys(pts, gk, bounds, grid, True)
            start, perm = self._voxel_starts(key, bounds, True)
        m = len(start)
        ev('obj_voxel_sort')
        if m < P['min_points']:
            return empty
        v = cp.empty((m, 3), cp.float64)
        r = cp.empty(m, cp.float64)
        ck = cp.empty(m, cp.int32)
        off = cp.zeros(self.ncells + 1, cp.int32)
        K['voxel_mean'](blocks(m), (BLOCK,), (pts, perm, start, bounds, i32(m), f64(self.cell), i32(self.gx),
                                              i32(self.gy), i32(self.gz), i32(self.oxy), i32(self.oxy), i32(self.oz),
                                              v, r, ck, off))
        ev('obj_voxel_mean')
        perm2 = cp.argsort(ck)
        cks = ck[perm2]
        vs, rs = cp.empty_like(v), cp.empty_like(r)
        vf = cp.empty((m, 4), cp.float32)
        parent = cp.empty(m, cp.int32)
        cnt = cp.empty(m, cp.int32)
        K['gather_sorted'](blocks(m), (BLOCK,), (v, r, perm2, i32(m), vs, rs, vf, parent, cnt))
        off = cp.cumsum(off, dtype=cp.int32)
        ev('obj_grid')
        K['link_union'](blocks(5 * m), (BLOCK,), (vs, rs, vf, cks, perm2, off, i32(m), i32(self.gx), i32(self.gy),
                                                  i32(self.gz), i32(self.oxy), i32(self.oxy), i32(self.oz),
                                                  f64(self.cell), f64(LINK['base']), f64(P['link_slope'] * 0.5),
                                                  f64(LINK['cap']), parent))
        ev('obj_link_union')
        label = cp.empty(m, cp.int32)
        bmin = cp.empty((m, 3), cp.uint64)
        bmax = cp.empty((m, 3), cp.uint64)
        K['flatten'](blocks(m), (BLOCK,), (parent, i32(m), label, cnt, bmin, bmax))
        members = cp.argsort(label)
        ls = label[members]
        roots = cp.flatnonzero(cnt >= P['min_points'])                      # waits for the GPU
        nc = len(roots)
        ev('obj_components')
        if nc == 0:
            return empty
        vm = cp.empty_like(v)
        K['cluster_bounds'](blocks(m), (BLOCK,), (v, members, ls, cnt, i32(m), i32(P['min_points']), vm, bmin, bmax))
        out = cp.empty((nc, 11), cp.float64)
        K['cluster_stats']((nc,), (128,), (vm, ls, i32(m), roots, cnt, bmin, bmax, f64(P['min_extent_z']),
                                           f64(P['max_footprint'] * math.sqrt(2) * (1 + 1e-9)), out))
        S = out.get()
        ev('obj_statistics')
        t0 = time.perf_counter()
        res = self._object_features(S)
        ev.add_host('obj_features', time.perf_counter() - t0)
        return res

    def _object_features(self, S):
        """Filters and features with the expressions of ``objects.cluster_statistics`` (as ``ObjectsGPU.landmarks``)."""
        P = self.po
        n, mean, major, minor, ez, ev, zmin = S[:, 0], S[:, 1:4], S[:, 4], S[:, 5], S[:, 6], S[:, 7:10], S[:, 10]
        keep = ~((major > P['max_footprint']) | (ez < P['min_extent_z']))
        n, mean, major, minor, ez, ev, zmin = n[keep], mean[keep], major[keep], minor[keep], ez[keep], ev[keep], zmin[keep]
        ev3 = np.clip(ev, 0, None)[:, ::-1]
        geom = np.c_[np.log1p(major), np.log1p(minor), np.log1p(ez),
                     ev3 / np.maximum(ev3.sum(1), 1e-12)[:, None], np.log1p(np.maximum(zmin + 3.0, 0))]
        return (mean.astype(np.float32), np.log(n).astype(np.float32), np.maximum(major, ez).astype(np.float32), geom)

    # ---- top-view corners ------------------------------------------------------------------------------------------
    def topview(self, p64, ev=None, defer: bool = False):
        """Top-view corners of the float64 levelled cloud ``p64``: positions (M, 3) float64, score, band index."""
        cp, K, P = self.cp, self.K, self.pt
        ev = ev or _Events(False)
        n = len(p64)
        empty = (np.zeros((0, 3)), np.zeros(0), np.zeros(0, np.int64))
        cell, px, S, tg = P['ground_cell'], P['pixel'], self.S, self.tg
        sel = cp.empty(n, cp.uint8)
        mm = cp.asarray(np.array([2 ** 64 - 1, 2 ** 64 - 1, 0, 0], np.uint64))
        grid = cp.empty(tg * tg, cp.uint64)
        img = cp.empty(2 * S * S, cp.uint8)
        F = getattr(self, 'f32', False)             # option f32: the top-view steps in float32
        sf, fl = ('_f', np.float32) if F else ('', f64)
        K['tv_select' + sf](blocks(max(n, 1)), (BLOCK,), (p64, i32(n), fl(P['min_range']), fl(P['max_range']), sel,
                                                          mm, grid, i32(tg * tg), img, i32(2 * S * S // 4)))
        dims = cp.zeros(3, cp.int32)
        K['tv_ground' + sf](blocks(n), (BLOCK,), (p64, i32(n), sel, mm, fl(cell), i32(tg), i32(tg), grid, dims))
        g = cp.empty(tg * tg, cp.float64)
        K['tv_ground3'](blocks(tg * tg), (BLOCK,), (grid, i32(tg), i32(tg), dims, g))
        cnt = cp.zeros(3, cp.int32)
        (lo0, hi0), (lo1, hi1) = P['bands']
        K['tv_image' + sf](blocks(n), (BLOCK,), (p64, i32(n), sel, mm, fl(cell), g, i32(tg), fl(px), fl(lo0), fl(hi0),
                                                 fl(lo1), fl(hi1), i32(S), img, cnt))
        ev('tv_gpu')
        nsel = int(cp.count_nonzero(sel).get())
        info = cp.concatenate([dims, cnt]).get()
        mmh = mm.get()
        ev('tv_wait')
        if nsel < 10:
            return (lambda: empty) if defer else empty
        if info[2] or info[5]:
            raise RuntimeError('topview_cuda: grid or image too small')
        mn = _ord_dec(mmh[:2])
        mx = _ord_dec(mmh[2:])
        go = np.floor(mn / cell) * cell
        A, Bd = int(info[0]), int(info[1])
        o = np.floor(mn / px) * px - 4 * px
        shape = tuple((np.ceil((mx - o) / px) + 4).astype(int))
        if shape[0] > S or shape[1] > S:
            raise RuntimeError('topview_cuda: image too small')
        if P.get('gpu_corners'):                    # option: corner step on the GPU, no image download
            gd = g.reshape(tg, tg)[:A, :Bd]
            out = corners(img, S, shape[0], shape[1], P['bands'], info[3:5], gd, tg, go, o, P, self.ref,
                          nms=radius_nms_pairs if getattr(self, 'fast_nms', False) else None)
            ev('tv_corners_gpu')
            return (lambda: out) if defer else out
        if (not getattr(self, 'host_corners', False) and supported(P, shape[0], shape[1])
                and exact_matches(P['pixel'], P['blur'], int(P['block']), P['k'], self.ref)):
            # corner step on the GPU, bit-identical to the OpenCV calls (topview_exact.py); the host does the steps
            # after the peaks with the unchanged code
            run = [b for b in range(len(P['bands'])) if info[3 + b] >= 3]
            pk = exact_peaks(img, S, shape[0], shape[1], run, P, self.ref) if run else {}
            gh = g.reshape(tg, tg)[:A, :Bd].get()
            ev('tv_corners_gpu')
            t0 = time.perf_counter()
            W = shape[1]
            parts = [self._band_finish(b, pk[b][0] // W, pk[b][0] % W, pk[b][1], gh, go, o) for b in run]
            parts = [x for x in parts if x is not None]
            out = tuple(np.concatenate(v) for v in zip(*parts)) if parts else empty
            ev.add_host('tv_finish', time.perf_counter() - t0)
            return (lambda: out) if defer else out
        gh = g.reshape(tg, tg)[:A, :Bd].get()
        imgs = img.reshape(2, S, S)[:, :shape[0], :shape[1]].get()
        ev('tv_download')
        if defer:                                   # the host step is left to the caller (option overlap)
            return lambda: self._corners(imgs, info[3:5], gh, go, o)
        t0 = time.perf_counter()
        out = self._corners(imgs, info[3:5], gh, go, o)
        ev.add_host('tv_opencv', time.perf_counter() - t0)
        return out

    def _corners(self, imgs, counts, g, go, o):
        """The OpenCV steps of ``TopviewCorners.run`` on the band images: the same OpenCV calls on the same images, so
        the same corners (docs/runtime_frontend.md). Run time: the 3 x 3 peak test only at the pixels at or above
        ``min_response`` (``_peaks``, the same pixels), the radius suppression with one pair search
        (``radius_nms_pairs``, the same indices) and, with two bands, the first band in a host thread (OpenCV
        releases the GIL) while the second runs here. Option ``serial_corners``: the bands one after the other."""
        P = self.pt
        run = [b for b, _ in enumerate(P['bands']) if counts[b] >= 3]
        if len(run) == 2 and not getattr(self, 'serial_corners', False):
            if getattr(self, '_bpool', None) is None:
                from concurrent.futures import ThreadPoolExecutor
                self._bpool = ThreadPoolExecutor(1)
            fut = self._bpool.submit(self._band, run[0], imgs[run[0]], g, go, o)
            last = self._band(run[1], imgs[run[1]], g, go, o)
            parts = [fut.result(), last]
        else:
            parts = [self._band(b, imgs[b], g, go, o) for b in run]
        parts = [x for x in parts if x is not None]
        if not parts:
            return np.zeros((0, 3)), np.zeros(0), np.zeros(0, np.int64)
        return tuple(np.concatenate(v) for v in zip(*parts))

    def _band(self, b, im, g, go, o):
        """Corners of band ``b`` from its occupancy image ``im`` (uint8): (xyz, score, band) or None."""
        import cv2
        P = self.pt
        px = P['pixel']
        lo, hi = P['bands'][b]
        img = im.astype(np.float32)
        if P['blur'] > 0:
            img = cv2.GaussianBlur(img, (0, 0), P['blur'] / px)
        R = cv2.cornerHarris(img, int(P['block']), 3, P['k']) / self.ref
        i, j = _peaks(R, P['min_response'])
        return self._band_finish(b, i, j, R[i, j], g, go, o)

    def _band_finish(self, b, i, j, sc, g, go, o):
        """Corners of band ``b`` from its peaks (row-major pixel indices ``i``, ``j``, responses ``sc``): the code of
        ``TopviewCorners.run`` after the peaks (pixel centre, ground, range crop, radius suppression)."""
        P = self.pt
        px = P['pixel']
        lo, hi = P['bands'][b]
        if not len(i):
            return None
        xy = o + (np.c_[i, j] + 0.5) * px
        gz = ground_at(g, go, P['ground_cell'], xy)
        ok = np.isfinite(gz)
        if P['max_range']:
            ok &= np.hypot(xy[:, 0], xy[:, 1]) <= P['max_range']
        xy, sc, gz = xy[ok], sc[ok], gz[ok]
        keep = radius_nms_pairs(xy, sc, P['nms']) if len(xy) else np.zeros(0, np.int64)
        return np.c_[xy[keep], gz[keep] + (lo + hi) / 2], sc[keep], np.full(len(keep), b, np.int64)

    def _corners_ref(self, imgs, counts, g, go, o):
        """Reference: ``_corners`` as of ``devel`` 8d87568e (dilate over the whole image, ball-search suppression, bands
        one after the other); kept for the checks of ``_corners`` (tests/test_frontend_cuda.py)."""
        import cv2
        from .topview_corners import radius_nms
        P = self.pt
        px = P['pixel']
        xs, ss, ks = [], [], []
        for b, (lo, hi) in enumerate(P['bands']):
            if counts[b] < 3:
                continue
            img = imgs[b].astype(np.float32)
            if P['blur'] > 0:
                img = cv2.GaussianBlur(img, (0, 0), P['blur'] / px)
            R = cv2.cornerHarris(img, int(P['block']), 3, P['k']) / self.ref
            peak = (R >= cv2.dilate(R, np.ones((3, 3), np.uint8))) & (R >= P['min_response'])
            peak[:3], peak[-3:], peak[:, :3], peak[:, -3:] = False, False, False, False
            i, j = np.nonzero(peak)
            if not len(i):
                continue
            xy = o + (np.c_[i, j] + 0.5) * px
            sc = R[i, j]
            gz = ground_at(g, go, P['ground_cell'], xy)
            ok = np.isfinite(gz)
            if P['max_range']:
                ok &= np.hypot(xy[:, 0], xy[:, 1]) <= P['max_range']
            xy, sc, gz = xy[ok], sc[ok], gz[ok]
            keep = radius_nms(xy, sc, P['nms']) if len(xy) else np.zeros(0, np.int64)
            xs.append(np.c_[xy[keep], gz[keep] + (lo + hi) / 2])
            ss.append(sc[keep])
            ks.append(np.full(len(keep), b, np.int64))
        if not xs:
            return np.zeros((0, 3)), np.zeros(0), np.zeros(0, np.int64)
        return np.concatenate(xs), np.concatenate(ss), np.concatenate(ks)

    # ---- both ------------------------------------------------------------------------------------------------------
    def run(self, scans, T=None, R=None, timed: bool = False) -> dict:
        """Both detectors on one upload: dict(objects=(xyz, saliency, size, geom), topview=(xyz, score, band),
        n_points, times)."""
        ev = _Events(timed)
        p64, p32 = self.upload(scans, T, R, ev)
        out = dict(n_points=len(p64))
        if getattr(self, 'overlap', False) and self.po is not None and self.pt is not None:
            # option overlap: top-view GPU stages and download first, then the OpenCV corner step in a thread while
            # the object stages run on the GPU (same code and inputs: same landmarks)
            from concurrent.futures import ThreadPoolExecutor
            if not hasattr(self, '_pool'):
                self._pool = ThreadPoolExecutor(1)
            host = self.topview(p64, ev, defer=True)
            fut = self._pool.submit(host)
            out['objects'] = self.objects(p32, ev)
            out['topview'] = fut.result()
            out['times'] = ev.times()
            return out
        if self.po is not None:
            out['objects'] = self.objects(p32, ev)
        if self.pt is not None:
            out['topview'] = self.topview(p64, ev)
        out['times'] = ev.times()
        return out


def _peaks(R: np.ndarray, thr: float):
    """Row-major (i, j) of the pixels with ``R >= thr`` that are not below any of their 8 neighbours, 3-pixel border
    off: the pixels of ``(R >= cv2.dilate(R, 3 x 3)) & (R >= thr)`` with the border off (``TopviewCorners.run``), with
    the neighbour test only at the pixels at or above the threshold (the 3 x 3 maximum is the largest neighbour; every
    tested neighbour lies inside the image)."""
    H, W = R.shape
    m = R >= thr
    m[:3], m[-3:], m[:, :3], m[:, -3:] = False, False, False, False
    f = np.flatnonzero(m)
    if len(f):
        flat = R.reshape(-1)
        v = flat[f]
        ok = np.ones(len(f), bool)
        for d in (-W - 1, -W, -W + 1, -1, 1, W - 1, W, W + 1):
            ok &= v >= flat[f + d]
        f = f[ok]
    return f // W, f % W


def _ord_dec(u: np.ndarray) -> np.ndarray:
    """Inverse of the kernels' order-preserving code of a double."""
    u = np.asarray(u, np.uint64)
    neg = (u & np.uint64(1 << 63)) == 0
    bits = np.where(neg, ~u, u & np.uint64((1 << 63) - 1))
    return bits.view(np.float64)


def _frame_points(frame: Frame) -> list:
    return [np.asarray(frame.points, np.float32)]


class ObjectsCuda(Extractor):
    """``objects.Objects`` on the GPU with CuPy only (the frame's points as they are; no levelling)."""
    kind = 'objects_cuda'

    def __init__(self, **params):
        super().__init__(**{**OBJECT_DEFAULTS, **params})
        self.fe = FrontendCuda(objects=dict(self.params))

    def extract(self, frame: Frame) -> Landmarks:
        xyz, sal, size, geom = self.fe.run(_frame_points(frame))['objects']
        if not len(xyz):
            return Landmarks.empty(self.kind)
        return Landmarks(xyz, sal, size, {'geom': normalise(geom)}, self.kind)


class FrontendCudaExtractor(Extractor):
    """Extractor kind ``frontend_cuda``: objects and / or top-view corners of one cloud with ``FrontendCuda``, as one
    landmark set (with both: ``tag`` 0 objects, 1 corners; score = object saliency, |corner response|). ``objects``,
    ``topview``: the detector values (None: not run); ``topview_cap``: the strongest N corners by response (the
    query-side cap ``#N`` of the bench). ``extract`` reads the frame's points as a levelled cloud;
    ``extract_scans`` joins and levels the scans of a window on the GPU."""
    kind = 'frontend_cuda'

    def __init__(self, objects: dict | None = None, topview: dict | None = None, topview_cap: int | None = None,
                 overlap: bool = False, f32: bool = False, fast_nms: bool = False):
        kw = {'overlap': True} if overlap else {}          # options (docs/jetson_bevplace.md), stored only when set
        if f32:
            kw['f32'] = True
        if fast_nms:                                       # option (docs/runtime_cuda.md 10): the same corners
            kw['fast_nms'] = True
        super().__init__(objects=objects, topview=topview, topview_cap=topview_cap, **kw)
        if objects is None and topview is None:
            raise ValueError('frontend_cuda: objects, topview or both')
        self.fe = FrontendCuda(objects=objects, topview=topview)
        self.fe.overlap = bool(overlap)
        self.fe.f32 = bool(f32)
        self.fe.fast_nms = bool(fast_nms)

    def extract(self, frame: Frame) -> Landmarks:
        return self.extract_scans(_frame_points(frame))

    def extract_scans(self, scans, T=None, R=None) -> Landmarks:
        out = self.fe.run(scans, T, R)
        parts = []
        if 'objects' in out:
            xo, so, zo, _ = out['objects']
            parts.append((xo.astype(np.float64), so, zo))
        if 'topview' in out:
            xt, st, _ = out['topview']
            st = np.abs(st)
            cap = self.params['topview_cap']
            if cap is not None and len(xt) > cap:
                k = np.argsort(-st, kind='stable')[:int(cap)]
                xt, st = xt[k], st[k]
            parts.append((np.asarray(xt, np.float64).reshape(-1, 3), st, np.zeros(len(xt))))
        x = np.concatenate([p[0] for p in parts]).astype(np.float32)
        s = np.concatenate([p[1] for p in parts]).astype(np.float32)
        z = np.concatenate([p[2] for p in parts]).astype(np.float32)
        tag = np.concatenate([np.full(len(p[0]), i, np.int8) for i, p in enumerate(parts)]) if len(parts) > 1 else None
        return Landmarks(x, s, z, {}, self.kind, 0.0, tag)


EXTRACTOR = FrontendCudaExtractor


class TopviewCuda(Extractor):
    """``topview_corners.TopviewCorners`` with the GPU steps of ``FrontendCuda`` (the frame's points: a levelled
    cloud)."""
    kind = 'topview_cuda'

    def __init__(self, **params):
        super().__init__(**{**TOPVIEW_DEFAULTS, **params})
        self.fe = FrontendCuda(topview=dict(self.params))

    def extract(self, frame: Frame) -> Landmarks:
        x, s, _ = self.fe.run(_frame_points(frame))['topview']
        return Landmarks(x.astype(np.float32), s.astype(np.float32), np.zeros(len(x), np.float32), {}, self.kind)
