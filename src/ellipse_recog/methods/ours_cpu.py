"""``ours_cpu``: the query path of the kernel method ``ours_gpu`` on the processor (docs/scale_cpu.md).

The same method values as the GPU variant (the ``gpu``, ``engine``, ``vote``, ``spatial`` and ``map_select`` tables of
the config), the same map (map folder and engine cache), the same query objects (object cache), the same decision
(``OursGpu._decide``: the decision without a line with the local term). Only the back-end differs: every stage of the
compact pipeline of the in-place lookup without stored descriptors runs in C++ with OpenMP (``cpu/engine.py``,
``cpu/cpp/engine.cpp``), and the map arrays are built with numpy at load. No torch, no CuPy, no GPU.

Supported: the combined variants, i.e. ``gpu.decision = "vote"``, ``gpu.lookup = "inplace:fmt=none"``,
``gpu.compact = true``, no live extraction; triples (``gpu.tuple = "triple_gravity"``) and quads (``gpu.map =
"engine"``, query tuples of ``tuple_pool``'s map rule). Options in the ``cpu`` table (``cpu.engine.CPU_DEFAULTS``):
``threads``, ``lookup_mode`` (``onepass``: per-chunk buffers; ``countwrite``: count, then write, as the GPU),
``store`` (keep the float32 descriptors, more memory, no recomputation), ``simd`` (``none``; ``ispc``: the lookup loop
in ISPC), ``arch`` (``native``, ``avx2``, ``avx512``), ``chunk`` (good probes per work item of the lookup).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..api import register
from ..landmarks.map import LandmarkMap
from .ours_gpu import OursGpu, engine_map


@register('ours_cpu')
class OursCpu(OursGpu):
    def __init__(self, cpu: dict | None = None, **params):
        super().__init__(**params)
        from ..cpu.engine import CPU_DEFAULTS
        unknown = set(cpu or {}) - set(CPU_DEFAULTS)
        if unknown:
            raise ValueError(f'unknown cpu parameters {sorted(unknown)}')
        self.params['cpu'] = {**CPU_DEFAULTS, **(cpu or {})}
        g = self.params['gpu']
        need = dict(decision='vote', lookup='inplace:fmt=none', compact=True, live_extraction=False)
        bad = {k: g[k] for k, v in need.items() if g[k] != v}
        if not self.triple and g['map'] != 'engine':
            bad['map'] = g['map']
        if bad:
            raise NotImplementedError(f'ours_cpu runs the combined variants only; unsupported gpu values {bad}')
        if self.vote3d is not None:
            raise NotImplementedError('ours_cpu has the x, y, yaw vote bins only (no vote3d)')
        if not self.triple:
            vote = self.params['vote']
            if (vote['query_take'] or self.params['tuple_take']) is not None:
                raise NotImplementedError('ours_cpu quads: query tuples of tuple_pool\'s map rule only (no take)')

    def load_map(self, workdir) -> None:
        from ..cpu.engine import CpuEngine, CpuMap, values_quads, values_triples
        workdir = Path(workdir)
        c = self.params['cpu']
        self.lmap = LandmarkMap.load(workdir / 'landmarks.npz')
        if self.triple:
            xm, tuples, hashes = engine_map(workdir, self.ecfg, self.map_select)
            radius, count_radius = float(self.ecfg.hash_radius), float(self.ecfg.count_radius)
            values = values_triples(self.ecfg)
        else:
            from ..core.types import EngineConfig
            xm, tuples, hashes = engine_map(workdir, EngineConfig(), self.map_select)
            radius, count_radius = float(self.cfg.hash_radius), float(self.cfg.verification_radius)
            values = values_quads(self.cfg, self.params['vote'], self.params['query_cap'])
        if xm.shape != self.lmap.xyz.shape or not np.array_equal(xm, self.lmap.xyz):
            raise ValueError('the engine cache holds other map objects than landmarks.npz')
        cmap = CpuMap(xm, tuples, hashes, radius, count_radius, store=bool(c['store']))
        del tuples, hashes
        self.backend = CpuEngine(cmap, 3 if self.triple else 4, values,
                                 {k: c[k] for k in ('threads', 'lookup_mode', 'store', 'simd', 'arch', 'chunk', 'prefetch', 'par_min')})
        self.map_bytes = cmap.nbytes()
        # warm-up on map objects around the first one (thread pool, buffers), as the GPU methods
        local = xm[np.linalg.norm(xm[:, :2] - xm[0, :2], axis=1) < 50] - xm[0]
        self.backend.run(local)
        self._prepare_accept(workdir)

    def run_backend(self, x: np.ndarray) -> dict:
        return self.backend.run(x)

    def _shift_counts(self, R, t, shifts, x) -> np.ndarray:
        return self.backend.shift_counts(R, t, shifts, x)

    def _mem_begin(self) -> None:
        pass

    def _mem_end(self, res: dict) -> dict:
        """Working memory of the query (bytes of the engine's buffers at their largest), not time."""
        return {'cpu_work_mb': float(res.get('work_mb', 0.0))}
