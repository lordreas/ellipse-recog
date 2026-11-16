"""Common ICP applied by the runner to every method's estimate (plan section 8.7).

The dense map of a map split is built once from the motion-compensated scans
of the split's map keyframes (one per 2 m of travel; the plan said one per
metre, see docs/boreas_log.md), voxel-downsampled at three resolutions, with
normals. Refinement is coarse-to-fine point-to-plane ICP
(voxel size / max correspondence distance 1.0/10 m, 0.5/3 m, 0.25/1 m), the
schedule of the test in plan section 3. Methods never call this.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..boreas import splits as splits_mod
from ..boreas.paths import allow_incomplete

LEVELS = ((1.0, 10.0), (0.5, 3.0), (0.25, 1.0))
FITNESS_DIST_M = 0.5
EGO_RADIUS_M = 2.5
MAX_RANGE_M = 80.0
# Large map splits (the 57 km freeway map: about 400 M points at 0.25 m, which does not fit in memory with
# normals and kd-trees) store the dense map in square tiles; the ICP target is then the tiles within the scan
# range plus a margin of the estimate. The voxel grids are aligned with the tile edges (TILE_M is a multiple of
# every voxel size), so a region gives the same voxels as the whole map; the ICP schedule is the same.
TILED_ABOVE_KEYFRAMES = 5000
TILE_M = 100.0
REGION_MARGIN_M = 20.0
TILE_IDLE_SCANS = 300      # a tile with no new points for this many keyframes is written and dropped from memory


def dense_map_dir(map_split: str, wroot: Path) -> Path:
    return wroot / 'dense_map' / map_split


def crop_scan(points: np.ndarray, max_range: float = MAX_RANGE_M) -> np.ndarray:
    r = np.linalg.norm(points[:, :2], axis=1)
    return points[(r > EGO_RADIUS_M) & (r < max_range)]


def map_scan_stamps(map_split: str, sdir: Path, seqs) -> np.ndarray:
    """LiDAR stamps of the map split's keyframes."""
    return splits_mod.load_map(map_split, sdir)['lidar_stamp'].to_numpy()


def map_sequence(map_split: str, sdir: Path) -> str:
    """The one sequence the map split's keyframes come from."""
    names = splits_mod.load_map(map_split, sdir)['sequence'].unique()
    assert len(names) == 1, f'map split {map_split}: keyframes from {len(names)} sequences'
    return str(names[0])


def build_dense_map(map_split: str, wroot: Path, sdir: Path, seqs, log=print) -> Path:
    import small_gicp
    out = dense_map_dir(map_split, wroot)
    out.mkdir(parents=True, exist_ok=True)
    seq = seqs(map_sequence(map_split, sdir))
    stamps = map_scan_stamps(map_split, sdir, seqs)
    n_all = len(stamps)
    stamps = np.array([s for s in stamps if seq.scan_path(int(s)).exists()])
    log(f'dense map {map_split}: {len(stamps)} scans')
    fine = LEVELS[-1][0]
    acc, chunk, t0 = None, [], time.time()
    for k, s in enumerate(stamps):
        rec = seq.record(int(s), with_image=False)
        p = crop_scan(rec.frame.points.astype(np.float64))
        p = small_gicp.voxelgrid_sampling(p, fine, num_threads=8).points()[:, :3]
        T = rec.T_map_lidar
        chunk.append(p @ T[:3, :3].T + T[:3, 3])
        if len(chunk) == 100 or k == len(stamps) - 1:
            pts = np.concatenate(chunk + ([acc] if acc is not None else []))
            acc = small_gicp.voxelgrid_sampling(pts, fine, num_threads=8).points()[:, :3]
            chunk = []
            log(f'  {k + 1}/{len(stamps)} scans, {len(acc) / 1e6:.1f} M points, {time.time() - t0:.0f} s')
    for res, _ in LEVELS:
        pts = acc if res == fine else small_gicp.voxelgrid_sampling(acc, res, num_threads=8).points()[:, :3]
        np.save(out / f'points_{res:g}.npy', pts.astype(np.float32))
    (out / 'info.json').write_text(json.dumps({'scans': int(len(stamps)), 'points': int(len(acc)),
                                               'incomplete_data': bool(len(stamps) < n_all),
                                               'build_s': time.time() - t0}))
    return out


def tile_path(d: Path, key) -> Path:
    return d / f'{int(key[0])}_{int(key[1])}.npy'


def build_dense_tiles(map_split: str, wroot: Path, sdir: Path, seqs, log=print) -> Path:
    """The dense map of ``build_dense_map`` at the finest resolution, stored in TILE_M squares.

    Same scans, crop, transform and chunk-wise voxel merge as ``build_dense_map``, done per tile; only the tiles
    that received points in the last TILE_IDLE_SCANS keyframes are kept in memory."""
    import small_gicp
    out = dense_map_dir(map_split, wroot)
    d = out / 'tiles'
    d.mkdir(parents=True, exist_ok=True)
    seq = seqs(map_sequence(map_split, sdir))
    stamps = map_scan_stamps(map_split, sdir, seqs)
    n_all = len(stamps)
    stamps = np.array([s for s in stamps if seq.scan_path(int(s)).exists()])
    log(f'dense map {map_split} (tiles of {TILE_M:g} m): {len(stamps)} scans')
    fine = LEVELS[-1][0]
    acc, last, chunk, t0 = {}, {}, [], time.time()

    def flush(key):
        np.save(tile_path(d, key), acc.pop(key).astype(np.float32))
        last.pop(key)

    for k, s in enumerate(stamps):
        rec = seq.record(int(s), with_image=False)
        p = crop_scan(rec.frame.points.astype(np.float64))
        p = small_gicp.voxelgrid_sampling(p, fine, num_threads=8).points()[:, :3]
        T = rec.T_map_lidar
        chunk.append(p @ T[:3, :3].T + T[:3, 3])
        if len(chunk) == 100 or k == len(stamps) - 1:
            pts = np.concatenate(chunk)
            chunk = []
            keys = np.floor(pts[:, :2] / TILE_M).astype(np.int64)
            uk, inv = np.unique(keys, axis=0, return_inverse=True)
            for j, key in enumerate(map(tuple, uk)):
                q = pts[inv.ravel() == j]
                if key not in acc and tile_path(d, key).exists():      # the route comes back to a written tile
                    acc[key] = np.load(tile_path(d, key)).astype(np.float64)
                if key in acc:
                    q = np.concatenate([q, acc[key]])
                acc[key] = small_gicp.voxelgrid_sampling(q, fine, num_threads=8).points()[:, :3]
                last[key] = k
            for key in [t for t in acc if k - last[t] > TILE_IDLE_SCANS]:
                flush(key)
            log(f'  {k + 1}/{len(stamps)} scans, {len(acc)} tiles in memory, {time.time() - t0:.0f} s')
    for key in list(acc):
        flush(key)
    files = sorted(d.glob('*.npy'))
    n_pts = int(sum(np.load(f, mmap_mode='r').shape[0] for f in files))
    (out / 'info.json').write_text(json.dumps({'scans': int(len(stamps)), 'points': n_pts, 'tiles': len(files),
                                               'tile_m': TILE_M, 'incomplete_data': bool(len(stamps) < n_all),
                                               'build_s': time.time() - t0}))
    log(f'dense map {map_split}: {len(files)} tiles, {n_pts / 1e6:.1f} M points, {time.time() - t0:.0f} s')
    return out


class Refiner:
    def __init__(self, directory: Path, threads: int = 8, levels=LEVELS, fitness_dist: float = FITNESS_DIST_M):
        import small_gicp
        self.sg = small_gicp
        self.levels, self.threads, self.fitness_dist = levels, threads, fitness_dist
        self.target, self.tree = {}, {}
        for res, _ in levels:
            pc = small_gicp.PointCloud(np.load(directory / f'points_{res:g}.npy').astype(np.float64))
            tree = small_gicp.KdTree(pc, num_threads=threads)
            small_gicp.estimate_normals(pc, tree, num_neighbors=20, num_threads=threads)
            self.target[res], self.tree[res] = pc, tree

    @classmethod
    def for_split(cls, map_split: str, wroot: Path, sdir: Path, seqs, log=print, tiled: bool | None = None) -> 'Refiner':
        if tiled is None:
            tiled = len(map_scan_stamps(map_split, sdir, seqs)) > TILED_ABOVE_KEYFRAMES
        if tiled:
            return TiledRefiner.for_split_tiled(map_split, wroot, sdir, seqs, log)
        d = dense_map_dir(map_split, wroot)
        info = d / 'info.json'
        if info.exists() and json.loads(info.read_text()).get('incomplete_data'):
            seq = seqs(map_sequence(map_split, sdir))
            if all(seq.scan_path(int(s)).exists() for s in map_scan_stamps(map_split, sdir, seqs)):
                log(f'dense map {map_split} was built from incomplete data; rebuilding')
                info.unlink()
        if not info.exists():
            build_dense_map(map_split, wroot, sdir, seqs, log)
        return cls(d)

    def refine(self, frame, T_init: np.ndarray) -> tuple[np.ndarray, float, float]:
        t0 = time.perf_counter()
        src = crop_scan(frame.points.astype(np.float64))
        T = np.asarray(T_init, dtype=np.float64)
        source = None
        for res, dist in self.levels:
            source = self.sg.voxelgrid_sampling(src, res, num_threads=self.threads)
            r = self.sg.align(self.target[res], source, self.tree[res], T, registration_type='PLANE_ICP',
                              max_correspondence_distance=dist, num_threads=self.threads, max_iterations=30)
            T = np.asarray(r.T_target_source)
        fitness = self.fitness(source.points()[:, :3], T)
        return T, fitness, time.perf_counter() - t0

    def fitness(self, src: np.ndarray, T: np.ndarray) -> float:
        fine = self.levels[-1][0]
        p = src @ T[:3, :3].T + T[:3, 3]
        _, d2 = self.tree[fine].batch_nearest_neighbor_search(p, num_threads=self.threads)
        return float(np.mean(np.asarray(d2) < self.fitness_dist ** 2))


class TiledRefiner(Refiner):
    """``Refiner`` on a tiled dense map: the target of a query is the union of the tiles that meet the disc of
    radius MAX_RANGE_M + REGION_MARGIN_M around the estimate, at the three resolutions, with normals. The last
    few regions are kept. The region build time is not part of ``refine_s`` (it is ``region_s``, summed)."""

    def __init__(self, directory: Path, threads: int = 8, levels=LEVELS, fitness_dist: float = FITNESS_DIST_M,
                 radius: float = MAX_RANGE_M + REGION_MARGIN_M, keep: int = 6):
        import small_gicp
        from collections import OrderedDict
        self.sg = small_gicp
        self.levels, self.threads, self.fitness_dist, self.radius, self.keep = levels, threads, fitness_dist, radius, keep
        self.tiles = {tuple(int(v) for v in p.stem.split('_')): p for p in (directory / 'tiles').glob('*.npy')}
        self.regions = OrderedDict()
        self.target, self.tree = {}, {}
        self.region_s, self.region_builds = 0.0, 0

    @classmethod
    def for_split_tiled(cls, map_split: str, wroot: Path, sdir: Path, seqs, log=print) -> 'TiledRefiner':
        d = dense_map_dir(map_split, wroot)
        info = d / 'info.json'
        if info.exists():
            meta = json.loads(info.read_text())
            if 'tiles' not in meta:
                raise RuntimeError(f'{d} holds an untiled dense map; move it away to build the tiled one')
            if meta.get('incomplete_data'):
                seq = seqs(map_sequence(map_split, sdir))
                if all(seq.scan_path(int(s)).exists() for s in map_scan_stamps(map_split, sdir, seqs)):
                    log(f'dense map {map_split} was built from incomplete data; rebuilding')
                    info.unlink()
                    for f in (d / 'tiles').glob('*.npy'):
                        f.unlink()
        if not info.exists():
            build_dense_tiles(map_split, wroot, sdir, seqs, log)
        return cls(d)

    def region_keys(self, xy) -> frozenset:
        r = self.radius
        lo = np.floor((np.asarray(xy) - r) / TILE_M).astype(int)
        hi = np.floor((np.asarray(xy) + r) / TILE_M).astype(int)
        keys = []
        for i in range(lo[0], hi[0] + 1):
            for j in range(lo[1], hi[1] + 1):
                if (i, j) not in self.tiles:
                    continue
                # distance from the disc centre to the square
                dx = max(i * TILE_M - xy[0], 0.0, xy[0] - (i + 1) * TILE_M)
                dy = max(j * TILE_M - xy[1], 0.0, xy[1] - (j + 1) * TILE_M)
                if dx * dx + dy * dy <= r * r:
                    keys.append((i, j))
        return frozenset(keys)

    def use_region(self, xy) -> bool:
        keys = self.region_keys(xy)
        if not keys:
            return False
        if keys not in self.regions:
            t0 = time.perf_counter()
            pts = np.concatenate([np.load(self.tiles[k]) for k in sorted(keys)]).astype(np.float64)
            fine = self.levels[-1][0]
            target, tree = {}, {}
            for res, _ in self.levels:
                p = pts if res == fine else self.sg.voxelgrid_sampling(pts, res, num_threads=self.threads).points()[:, :3]
                pc = self.sg.PointCloud(p)
                tr = self.sg.KdTree(pc, num_threads=self.threads)
                self.sg.estimate_normals(pc, tr, num_neighbors=20, num_threads=self.threads)
                target[res], tree[res] = pc, tr
            self.regions[keys] = (target, tree)
            while len(self.regions) > self.keep:
                self.regions.popitem(last=False)
            self.region_s += time.perf_counter() - t0
            self.region_builds += 1
        self.regions.move_to_end(keys)
        self.target, self.tree = self.regions[keys]
        return True

    def refine(self, frame, T_init: np.ndarray) -> tuple[np.ndarray, float, float]:
        T_init = np.asarray(T_init, dtype=np.float64)
        if not self.use_region(T_init[:2, 3]):     # no map near the estimate: keep it, fitness 0
            return T_init, 0.0, 0.0
        return super().refine(frame, T_init)
