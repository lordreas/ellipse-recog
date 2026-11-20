"""The CUDA triple reference ``ours_gpu_tri_comb`` on aerial points, unchanged: glue only, no matching logic.

The steps are those of ``methods/ours_gpu.py`` for the triples (``_load_map_tri``, ``run_backend``, ``_decide``):
map triples of the engine (``core.tuples.map_tuples`` with ``extra['tuple'] = 'triple_gravity'``), the stop list
``cap_random`` (``core.tuples.select_map_tuples``), ``gpu/backend_tri.TripleBackend`` with the in-place lookup and
the compact pipeline, and the decision without a line (``core.decision``: chance table of the map, ratio rule, bound,
local term with ``kernels_tri.shift_counts``). The 2D landmarks become 3D points with z = 0: the image is levelled,
so the vertical is known; the scale comes from the measured height (triples with gravity are metric).
"""
from __future__ import annotations

import time

import numpy as np

from ..core.types import EngineConfig, LandmarkSet, Result


def lift(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    return np.c_[x, np.zeros(len(x))] if x.shape[1] == 2 else x


class TriGpuEngine:
    def __init__(self, map_x: np.ndarray, cfg: EngineConfig, map_select: dict | None = None,
                 lookup: str = 'inplace:fmt=none', tuples: np.ndarray | None = None, hashes: np.ndarray | None = None):
        from ..core.decision import chance_table
        from ..core.tuples import map_tuples, select_map_tuples
        from ..gpu.backend_tri import TripleBackend
        from ..gpu.lookup_inplace import parse_spec
        self.cfg = cfg
        self.xm = lift(map_x)
        t0 = time.perf_counter()
        if tuples is None:
            tuples, hashes = map_tuples(self.xm, None, cfg)
        self.select = None
        if map_select:
            rows, self.select = select_map_tuples(tuples, hashes, map_select, cfg.hash_radius)
            tuples, hashes = tuples[rows], hashes[rows]
        self.n_tuples = len(tuples)
        self.backend = TripleBackend(self.xm, tuples, hashes, cfg, lookup=parse_spec(lookup))
        self.build_s = time.perf_counter() - t0
        self.map_bytes = int(self.xm.nbytes + 12 * len(tuples))   # objects + 3 int32 per map triple, no descriptor
        self.chance = chance_table(self.xm, float(cfg.count_radius))
        self.nfa_local = bool(cfg.extra.get('nfa_local', False))
        self.backend.warmup(compact=True)

    def localize(self, query: LandmarkSet) -> Result:
        import torch
        from ..core.decision import NFA_SHIFTS, chance_at, decide_nfa
        from ..gpu.kernels_tri import shift_counts
        x = lift(query.x)
        t0 = time.perf_counter()
        res = self.backend.run_compact(x)
        torch.cuda.synchronize()
        out = Result(n=len(x), stats=dict(tuples=res.get('tuples', 0), probes=res.get('probes', 0),
                                          candidates=res.get('candidates', 0), fits=res.get('fits', 0),
                                          groups=res.get('groups', 0)))
        if not res.get('groups'):
            out.timing['engine_s'] = time.perf_counter() - t0
            return out
        cnt, vts = np.asarray(res['count']), np.asarray(res['votes'])
        top = int(np.lexsort((-vts, -cnt))[0])
        p = chance_at(self.chance, res['t'][top])
        shc = None
        if self.nfa_local and cnt[top] > 0:          # as ours_gpu: the pooled pose of the top group
            shc = shift_counts(res['R_pool'][top], res['t_pool'][top], NFA_SHIFTS, self.backend.upload(x),
                               self.backend.objects)
        best, score, det = decide_nfa(cnt, vts, res['t'], len(x), int(res['fits']), p, self.cfg.extra,
                                      min_tests=0, shift_counts=shc)
        order = np.lexsort((-vts, -cnt))
        if best is not None:
            order = np.r_[best, order[order != best]]
        out.groups = dict(R=res['R'][order], t=res['t'][order], s=np.ones(len(order)), count=cnt[order],
                          votes=vts[order])
        out.count = int(cnt[order[0]])
        out.score = float(score)
        out.stats.update(chance_p=p, log10_nfa=det['log10_nfa'], count_far=det['count_far'])
        far = np.linalg.norm(res['t'][:, :2] - res['t'][top, :2], axis=1) > 5.0
        out.stats['count_other'] = int(cnt[far].max()) if far.any() else 0
        sel = res['match_pose'] == order[0]
        out.matches = np.c_[res['match_q'][sel], res['match_m'][sel]]
        if best is not None:
            out.R, out.t, out.s, out.accepted = res['R'][best], res['t'][best], 1.0, True
        out.timing['engine_s'] = time.perf_counter() - t0
        return out
