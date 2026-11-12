"""``ours_two_stage``: the vote-first tuple hash, and BEVPlace++ verified by the object count when it fails.

Stage 1 is the kernel version of the vote-first method (``ours_gpu`` with ``gpu.decision = "vote"`` and
live object extraction). If it answers, its answer is returned. Stage 2 runs only without an answer:
BEVPlace++ (``bevplace``, no inlier threshold) gives a pose, and that pose is verified with the object
count of the vote-first decision, treated as one more group seeded at that pose (study
``scripts/bench/seeded_verify.py``): the query objects of stage 1 are paired with map objects in fixed
passes (nearest map object within 4 m, then 0.8 m twice; one-to-one, the closest query object per map
object; one rigid fit per pass), counted once at 0.8 m, accepted with the frozen line
``count >= 20 + 0.16 N`` of ``ours_vote``, and the output pose is the fit on the counted matches plus one
refit within 0.4 m. A seed has no pooled candidate pairs, so each pass pairs objects by nearest
neighbour. The verification runs on the processor (k-d tree; well below 1 ms).

Maps: the method has its own small map folder with ``maps.json``, which names the folders of the two
sub-methods (``ours`` and ``bevplace`` under the same split); ``build_map`` only checks that they exist
and writes that file, ``load_map`` loads both. Nothing is rebuilt.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.spatial import cKDTree

from ..api import Estimate, Frame, MapFrame, PlaceRecognizer, make_method, register
from ..tuplehash.index import fit_rigid

VERIFY_DEFAULTS = dict(radii=(4.0, 0.8, 0.8), radius=0.8, final_radius=0.4, accept_count=20.0, accept_slope=0.16)


def _pairs(tree: cKDTree, p: np.ndarray, radius: float):
    """Unique pairs (query, map) within ``radius`` at the moved query points ``p``; closest query per map object."""
    d, nn = tree.query(p, distance_upper_bound=radius)
    ok = np.flatnonzero(np.isfinite(d))
    ok = ok[np.argsort(d[ok], kind='stable')]
    _, first = np.unique(nn[ok], return_index=True)
    q = ok[first]
    return q, nn[q]


def verify_seed(x: np.ndarray, T: np.ndarray, tree: cKDTree, xy: np.ndarray, radii=(4.0, 0.8, 0.8), radius=0.8,
                final_radius=0.4):
    """Seeded group: passes from the seed pose ``T`` (4 x 4, map from query), one count, output pose.

    Returns (count, pose or None). x (N, 3) query objects, xy (M, 3) map objects with ``tree`` over them.
    """
    R, t = T[:3, :3], T[:3, 3]
    for r in radii:
        q, m = _pairs(tree, x @ R.T + t, r)
        if len(q) < 3:
            return 0, None
        R, t, _ = fit_rigid(x[q], xy[m])
    q, m = _pairs(tree, x @ R.T + t, radius)
    count = len(q)
    if count >= 3:
        R, t, _ = fit_rigid(x[q], xy[m])
        keep = np.linalg.norm(x[q] @ R.T + t - xy[m], axis=1) <= final_radius
        if keep.sum() >= 6:
            R, t, _ = fit_rigid(x[q][keep], xy[m][keep])
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = R, t
    return count, out


@register('ours_two_stage')
class OursTwoStage(PlaceRecognizer):
    """Stage 1 ``ours_gpu`` (vote decision), stage 2 ``bevplace`` verified by the seeded object count."""

    def __init__(self, stage1: dict | None = None, stage2: dict | None = None, verify: dict | None = None,
                 gpu_memory_gb: float = 8.0):
        unknown = set(verify or {}) - set(VERIFY_DEFAULTS)
        if unknown:
            raise ValueError(f'unknown verify parameters {sorted(unknown)}')
        super().__init__(stage1=dict(stage1 or {}), stage2=dict(stage2 or {}),
                         verify={**VERIFY_DEFAULTS, **(verify or {})}, gpu_memory_gb=gpu_memory_gb)
        self.s1 = make_method('ours_gpu', dict(stage1 or {}))
        self.s2 = make_method('bevplace', dict(stage2 or {}))
        if self.s1.params['gpu']['decision'] != 'vote':
            raise ValueError('stage 1 must use gpu.decision = "vote"')

    def map_key(self) -> dict:
        return {'stage1': self.s1.map_key(), 'stage2': self.s2.map_key()}

    def needs_images_for_map(self) -> bool:
        return False

    def _sub_folders(self, workdir: Path) -> list[Path]:
        from ..eval.runner import map_workdir
        split_dir = Path(workdir).parent                      # maps/<split>/<this method>
        return [map_workdir(m, split_dir.name, split_dir.parent.parent) for m in (self.s1, self.s2)]

    def build_map(self, frames: Iterable[MapFrame], workdir: Path) -> None:
        subs = self._sub_folders(workdir)
        for d in subs:
            if not (d / '.built').exists():
                raise RuntimeError(f'sub-map {d} is not built; build it with its own method first')
        (Path(workdir) / 'maps.json').write_text(json.dumps({'stage1': subs[0].name, 'stage2': subs[1].name}, indent=1))

    def load_map(self, workdir: Path) -> None:
        import torch
        names = json.loads((Path(workdir) / 'maps.json').read_text())
        self.s1.load_map(Path(workdir).parent / names['stage1'])
        self.s2.load_map(Path(workdir).parent / names['stage2'])
        if self.params['gpu_memory_gb']:     # the sub-methods share one process; ours_gpu set a lower cap
            total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
            torch.cuda.set_per_process_memory_fraction(min(1.0, self.params['gpu_memory_gb'] / total))
        self.xy = np.asarray(self.s1.index.xy, np.float64)
        self.tree = cKDTree(self.xy)
        # warm-up of stage 2 (network, cuDNN), so that the first query without a stage-1 answer is not inflated
        rng = np.random.default_rng(0)
        pts = rng.uniform(-40, 40, (20000, 3)).astype(np.float32)
        self.s2.localize(Frame('warm-up', pts, np.zeros(len(pts), np.float32), np.zeros(len(pts), np.uint8),
                               np.zeros((1, 1, 3), np.uint8), np.eye(3), np.eye(4)))

    def localize(self, frame: Frame, budget_s: float | None = None) -> Estimate:
        est = self.s1.localize(frame)
        t1 = est.timing.get('backend_s', 0.0)
        timing = {'frontend_s': est.timing.get('frontend_s', 0.0), 'frontend_wall_s': est.timing.get('frontend_wall_s', 0.0),
                  'stage1_s': t1, 'stage2_s': 0.0, 'bevplace_s': 0.0, 'verify_s': 0.0}
        debug = dict(est.debug)
        if est.T_map_lidar is not None:
            timing['backend_s'] = t1
            debug['text'] = 'stage=1 ' + debug.get('text', '')
            return Estimate(est.T_map_lidar, est.score, timing, debug)
        t0 = time.perf_counter()
        seed = self.s2.localize(frame)
        tb = time.perf_counter()
        x = np.asarray(debug.get('q_landmarks', np.zeros((0, 3))), np.float64)
        V = self.params['verify']
        line = V['accept_count'] + V['accept_slope'] * len(x)
        count, T = (0, None)
        if seed.T_map_lidar is not None and len(x) >= 3:
            count, T = verify_seed(x, np.asarray(seed.T_map_lidar, np.float64), self.tree, self.xy, tuple(V['radii']),
                                   V['radius'], V['final_radius'])
        tv = time.perf_counter()
        timing.update(stage2_s=tv - t0, bevplace_s=tb - t0, verify_s=tv - tb, backend_s=t1 + tv - t0)
        ok = T is not None and count >= line
        debug['text'] = (f"stage={2 if ok else 'none'} seeded_count={count} line={line:.1f} "
                         f"bevplace_inliers={seed.score:.0f} | stage 1: {debug.get('text', '')}")
        if not ok:
            return Estimate(None, -np.inf, timing, debug)
        return Estimate(T, float(count - line), timing, debug)

    def close(self) -> None:
        self.s1.close()
        self.s2.close()
