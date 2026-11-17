"""``ours_submap``: the frozen triples of the shared engine with submaps on the map side, the query side or both
(scale plan S6 C, decision D4; results in ``docs/scale_submap.md``).

The engine is unchanged (``core/engine.py``, values of ``ours_engine_tri`` / ``ours_engine_tri_noline``). This
file only builds the map ``LandmarkSet`` (objects and views) and turns a query into a ``LandmarkSet``:

- map ``scan`` (``map_submap = None``): the frozen landmark map of ``ours_engine_tri`` (one view per keyframe)
  and its engine cache; nothing is rebuilt;
- map ``points`` (form i): windows of ``length`` metres of keyframes, half overlap, objects extracted once per
  window from the accumulated points, merged over windows; one view per window
  (:class:`~ellipse_recog.submap.build.MapWindows`);
- map ``objects`` (form ii): the objects of the frozen scan map, one view per window: the objects seen by at
  least ``min_obs`` keyframes of the window (:func:`~ellipse_recog.submap.build.window_views`).

Query: one scan (``localize``, the frozen cached objects) or the objects of a query submap
(``localize_objects``; built by :class:`~ellipse_recog.submap.build.QuerySubmap` outside the method, with the
labelled oracle odometry or an ICP odometry). The standard runner passes one scan only, so submap queries run
through ``scripts/study/lidar_submap_run.py``.

Maps and engine caches: ``<work>/demos/scale/submap/maps/<map split>/<key>/`` (``landmarks.npz``,
``engine.npz``, ``info.json``); the frozen maps and caches are only read.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..api import Estimate, Frame, register
from ..boreas.paths import work_root
from ..core.engine import Engine, map_key
from ..core.types import LandmarkSet
from .ours_engine import OursEngine, boreas_views, engine_cache_path

FROZEN_MAP_DIR = 'ours-681279b46ff1'          # map folder of ours_engine_tri (every map split)


def submap_root() -> Path:
    return work_root() / 'demos' / 'scale' / 'submap'


def save_engine_npz(path: Path, x: np.ndarray, views: list, ecfg, meta: dict) -> int:
    """The file of ``Engine.save`` (map landmarks, views, configuration, map tuples and descriptors), computed on
    the processor (``core.tuples.map_tuples``), so that a large map is built without holding the GPU.
    ``Engine.load`` reads it. Returns the number of map tuples."""
    from ..core.engine import config_to_dict
    from ..core.tuples import map_tuples
    tuples, hashes = map_tuples(np.asarray(x, np.float64), views, ecfg)
    path = Path(path)
    tmp = path.with_name(path.stem + '.tmp.npz')
    np.savez(tmp, x=np.asarray(x, np.float64), scale_sigma=0.0, has_views=True,
             views_flat=np.concatenate(views).astype(np.int64) if len(views) else np.zeros(0, np.int64),
             views_len=np.array([len(v) for v in views], np.int64), tuples=np.asarray(tuples, np.int64),
             hashes=np.asarray(hashes, np.float64), cfg=json.dumps(config_to_dict(ecfg), default=str),
             meta=json.dumps(meta, default=str), version=1)
    tmp.replace(path)
    return int(len(tuples))


@register('ours_submap')
class OursSubmap(OursEngine):
    map_registry_name = 'ours'      # the scan map is the one of ``ours`` / ``ours_engine`` (same key, same folder)

    def __init__(self, map_submap: dict | None = None, map_min_obs: int = 2, **params):
        super().__init__(**params)
        from ..submap.build import SubmapSpec
        self.map_spec = None if not map_submap else SubmapSpec(**map_submap)
        if self.map_spec is not None:
            self.params.update(map_submap=asdict(self.map_spec), map_min_obs=map_min_obs)
        self.map_info: dict = {}

    # ---- map ----------------------------------------------------------------------------------------------
    def submap_key(self) -> str:
        k = {'objects': self.map_key(), 'map_submap': self.params.get('map_submap'),
             'map_min_obs': self.params.get('map_min_obs'), 'engine': map_key(self.ecfg)}
        return hashlib.sha1(json.dumps(k, sort_keys=True, default=str).encode()).hexdigest()[:12]

    def map_dir(self, map_split: str) -> Path:
        name = 'scan' if self.map_spec is None else f'{self.map_spec.name()}-{self.submap_key()}'
        return submap_root() / 'maps' / map_split / name

    def build_submap_map(self, frames, scan_map_dir: Path, out: Path, log=print) -> None:
        """Landmark map and engine of the window map in ``out``. ``frames``: the map keyframes in route order
        (``MapFrame``, ground-truth poses; read only for form points). ``scan_map_dir``: the frozen map folder
        (form objects reads its landmarks)."""
        from ..landmarks.map import LandmarkMap
        from ..submap.build import MapWindows, window_views
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        sp = self.map_spec
        if sp.form == 'points':
            from ..landmarks.objects_gpu import ObjectsGPU
            ex = ObjectsGPU(**self.params['landmark_params'])
            lm, info = MapWindows(sp, ex, merge_radius=self.params['merge_radius'],
                                  min_obs=self.params['map_min_obs']).build(frames, log=log)
            views = boreas_views(lm)
            x = lm.xyz
        else:
            lm = LandmarkMap.load(scan_map_dir / 'landmarks.npz')
            views, refs = window_views(lm, sp.length, sp.min_obs)
            used = np.unique(np.concatenate(views)) if views else np.zeros(0, np.int64)
            # keep only objects of some view; renumber
            new = np.full(len(lm), -1)
            new[used] = np.arange(len(used))
            views = [new[v] for v in views]
            lm = LandmarkMap(lm.xyz[used], lm.saliency[used], lm.size[used], lm.n_obs[used],
                             {k: v[used] for k, v in lm.features.items()}, refs, lm.kind)
            x = lm.xyz
            info = dict(windows=len(views), map_objects=int(len(used)))
        t1 = time.perf_counter()
        lm.save(out / 'landmarks.npz')
        n_tuples = save_engine_npz(out / 'engine.npz', x, views, self.ecfg, dict(source=str(out)))
        info.update(map_triples=n_tuples, views=len(views), objects_s=t1 - t0,
                    tuples_s=time.perf_counter() - t1, spec=self.params.get('map_submap'))
        (out / 'info.json').write_text(json.dumps(info, indent=1, default=str))

    def load_map(self, workdir) -> None:
        """``workdir``: the frozen scan map folder (map ``scan``) or a window map folder."""
        from ..core.engine import limit_gpu_memory
        if self.params['gpu_memory_gb']:
            limit_gpu_memory(self.params['gpu_memory_gb'])
        workdir = Path(workdir)
        if self.map_spec is None:
            self.engine = Engine.load(engine_cache_path(workdir, self.ecfg), self.ecfg)
        else:
            self.engine = Engine.load(workdir / 'engine.npz', self.ecfg)
            self.map_info = json.loads((workdir / 'info.json').read_text())
        self.engine.warmup()

    # ---- query --------------------------------------------------------------------------------------------
    def localize_objects(self, x: np.ndarray, timing: dict | None = None):
        """Engine result for query objects ``x`` (N, 3) in the query frame."""
        import torch
        timing = dict(timing or {})
        t1 = time.perf_counter()
        res = self.engine.localize(LandmarkSet(np.asarray(x, np.float64)))
        timing.update(res.timing)
        timing['backend_s'] = time.perf_counter() - t1
        if torch.cuda.is_available():
            timing['gpu_peak_mb'] = torch.cuda.max_memory_allocated() / 2 ** 20
        return res, timing

    def localize(self, frame: Frame, budget_s: float | None = None) -> Estimate:
        lm = self.extract(frame)
        res, timing = self.localize_objects(lm.xyz, {'frontend_s': lm.extract_s})
        if not res.accepted:
            return Estimate(None, -np.inf, timing, {})
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = res.R, res.t
        return Estimate(T, float(res.score), timing, {})
