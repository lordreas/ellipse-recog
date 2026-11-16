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
    def for_split(cls, map_split: str, wroot: Path, sdir: Path, seqs, log=print) -> 'Refiner':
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
