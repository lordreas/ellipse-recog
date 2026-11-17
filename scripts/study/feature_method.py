"""Scale plan S5, step 4: prototype of an object class key on the frozen triples, without an engine change.

Method ``ours_engine_feat`` (registered when this module is imported; run it with ``feature_run.py``, which
then calls the standard runner): ``ours_engine`` (``methods/ours_engine.py``) with object classes from the
features of ``landmarks/object_features.py``. A key design (from ``feature_study.py``, chosen on Glen Shields
validation) gives each object one class per feature (borders); a query object probes every class within
``margin`` of its value. Two modes:

- ``mode = 'cos'``: the engine option ``feat_min_cos`` (``core/engine.py``). Map object: one-hot vector of its
  class combination (NaN feature: the same weight on every class); query object: the normalised indicator
  of its probed combinations; threshold ``0.9 / sqrt(K)`` (K combinations), so the cosine test is exactly the
  class test. The engine applies it after the lookup and the cap, to every candidate (all pairs must agree)
  and to the count (matches whose classes disagree do not count).
- ``mode = 'key'``: the engine's lookup grid is wrapped so that it returns only rows whose object pairs all
  agree. The rows are removed before the cap, as a key in the lookup would do; the count is unchanged. The
  examined triples are not reduced (that needs the kernel change).

Map object features: the median over the observations of each map object (``feature_pairs.py``, stored in
``data/work/demos/scale/features/pairs_<region>.npz``; built from the map scans and the map poses, as any
map). Query features: from the query scan at query time (``object_features.scan_objects``; the per-frame files
of ``feature_extract.py`` are used as a cache when present). The objects must equal the method's own objects.
No ground truth reaches ``localize``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.api import register  # noqa: E402
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.landmarks.object_features import class_sets, class_vectors  # noqa: E402,F401
from ellipse_recog.methods.ours_engine import OursEngine  # noqa: E402

FEAT = work_root() / 'demos' / 'scale' / 'features'
MAP_FEATURES = {'outbound': ['pairs_gs_validation.npz', 'pairs_gs_test.npz'], 'freeway': ['pairs_freeway.npz']}


class KeyGrid:
    """Wrapper of the engine's ``HashGrid``: drops the rows whose object pairs do not all agree in class."""

    def __init__(self, grid, tuples, map_lo, map_hi):
        self.grid, self.tuples = grid, tuples
        self.map_lo, self.map_hi = map_lo, map_hi
        self.pq = self.qlo = self.qhi = None
        self.offset = 0
        self.rows_in = self.rows_out = 0

    def set_query(self, pq, qlo, qhi):
        self.pq, self.qlo, self.qhi, self.offset = pq, qlo, qhi, 0
        self.rows_in = self.rows_out = 0

    def __getattr__(self, name):
        return getattr(self.grid, name)

    def query(self, q):
        import torch
        qr, mr = self.grid.query(q)
        a = self.offset
        self.offset += len(q)
        if self.pq is None or not len(qr):
            return qr, mr
        qv = self.pq[qr + a]
        mv = self.tuples[mr]
        keep = torch.ones(len(qr), dtype=torch.bool, device=qr.device)
        for f in range(self.qlo.shape[1]):
            mlo, mhi = self.map_lo[mv, f], self.map_hi[mv, f]
            keep &= ((mhi >= self.qlo[qv, f]) & (mlo <= self.qhi[qv, f])).all(1)
        self.rows_in += len(qr)
        self.rows_out += int(keep.sum())
        return qr[keep], mr[keep]


@register('ours_engine_feat')
class OursEngineFeat(OursEngine):
    map_registry_name = 'ours'

    def __init__(self, key: dict | None = None, mode: str = 'key', **params):
        super().__init__(**params)
        if mode not in ('key', 'cos'):
            raise ValueError("mode must be 'key' or 'cos'")
        self.key, self.mode = key, mode
        self.params.update(key=key, mode=mode)
        if mode == 'cos':
            k = int(np.prod([len(b) + 1 for b in key['borders']]))
            self.ecfg.extra['feat_min_cos'] = 0.9 / np.sqrt(k)
            self.params['engine'] = {**self.params['engine'], 'extra': dict(self.ecfg.extra)}

    def load_map(self, workdir) -> None:
        import torch
        super().load_map(workdir)
        split = Path(workdir).parent.name
        Fm, names = None, None
        for f in MAP_FEATURES[split]:
            p = FEAT / f
            if not p.exists():
                continue
            z = np.load(p)
            names = [str(x) for x in z['names']]
            Fm = z['Fm'] if Fm is None else np.where(np.isfinite(Fm), Fm, z['Fm'])
        if Fm is None or len(Fm) != len(self.engine.map.x):
            raise RuntimeError('map object features missing or of another map')
        self.names = names
        sets = class_sets(Fm, names, self.key, query=False)
        eng = self.engine
        if self.mode == 'cos':
            feat = class_vectors(sets)
            eng.map.feat = feat
            eng.feat_m = torch.as_tensor(feat, device='cuda')
        else:
            lo = torch.as_tensor(np.stack([s[0] for s in sets], 1), device='cuda')
            hi = torch.as_tensor(np.stack([s[1] for s in sets], 1), device='cuda')
            eng.grid = KeyGrid(eng.grid, eng.tuples, lo, hi)

    def query_features(self, frame, xyz):
        from ellipse_recog.landmarks.object_features import scan_objects
        p = FEAT / 'frames' / frame.uid[:2] / f'{frame.uid}.npz'
        if p.exists():
            z = np.load(p)
            qx, F = z['xyz'], z['F'].astype(np.float64)
        else:
            qx, _, F = scan_objects(frame.points, frame.intensity)
        if len(qx) != len(xyz) or (len(qx) and np.abs(qx - xyz).max() > 0):
            raise RuntimeError('query objects differ from the method objects')
        return F

    def localize(self, frame, budget_s=None):
        import torch
        from ellipse_recog.api import Estimate
        from ellipse_recog.core.tuples import query_descriptors, query_pool
        from ellipse_recog.core.types import LandmarkSet
        lm = self.extract(frame)
        F = self.query_features(frame, lm.xyz)
        sets = class_sets(F, self.names, self.key, query=True)
        eng = self.engine
        x = lm.xyz.astype(np.float64)
        if self.mode == 'cos':
            feat = class_vectors(sets)
            orig = eng.localize

            def localize_with_feat(q):
                return orig(LandmarkSet(q.x, feat=feat if len(feat) == len(q.x) else None))
            eng.localize = localize_with_feat
            try:
                est = super().localize(frame, budget_s)
            finally:
                del eng.localize
            return est
        # key: per probe the query objects of its ordering (the engine's own rule, recomputed)
        grid = eng.grid
        if len(x) >= max(int(eng.opt['min_landmarks']), 4):
            pool = query_pool(x, eng.cfg)
            if len(pool):
                xq = torch.as_tensor(x, dtype=torch.float64, device='cuda')
                pl = torch.as_tensor(pool, device='cuda')
                _, _, ti, oi = query_descriptors(xq[pl], eng.cfg)
                pq = pl[ti].gather(1, eng.ord[oi])
                qlo = torch.as_tensor(np.stack([s[0] for s in sets], 1), device='cuda')
                qhi = torch.as_tensor(np.stack([s[1] for s in sets], 1), device='cuda')
                grid.set_query(pq, qlo, qhi)
        try:
            est = super().localize(frame, budget_s)
        finally:
            n_probe = grid.offset
            rin, rout = grid.rows_in, grid.rows_out
            grid.set_query(None, None, None)
        if est.debug is not None:
            est.debug['text'] = est.debug.get('text', '') + f' key_rows_in={rin} key_rows_out={rout} key_probes={n_probe}'
        if isinstance(est, Estimate) and est.timing is not None:
            est.timing['key_rows_in'] = float(rin)
            est.timing['key_rows_out'] = float(rout)
        return est
