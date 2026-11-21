"""The order of the reference grid's layout on the host (docs/scale_limits.md item 3b): numpy's stable argsort of the
cell keys against ``torch.argsort`` on the GPU (the order the load used before), on the engine caches of real maps.

    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python \
        scripts/limits/sort_check.py own:gs own:fw joint:e100 joint:e500
"""
from __future__ import annotations

import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))


def main():
    import torch
    from ellipse_recog.api import make_method
    from ellipse_recog.core.types import EngineConfig
    from ellipse_recog.cross import data as D
    from ellipse_recog.gpu.mapload import grid_keys, npz_mmap
    from ellipse_recog.methods.ours_engine import engine_cache_path
    cfg = tomllib.loads((REPO / 'configs' / 'cross' / 'cross.toml').read_text())['methods']
    kinds = []
    for name in ('v3_quat_nb_q8', 'ours_gpu_tri_comb'):
        p = dict(cfg[name])
        m = make_method(p.pop('method'), p)
        kinds.append((name, m.ecfg if m.triple else EngineConfig(), m._map_select(),
                      float(m.ecfg.hash_radius if m.triple else m.cfg.hash_radius)))
    for spec in sys.argv[1:]:
        kind, name = spec.split(':', 1)
        wd = D.MAPS[name] if kind == 'own' else D.JOINT_MAPS / name
        for meth, ecfg, sel, radius in kinds:
            cache = engine_cache_path(wd, ecfg, sel)
            if not cache.exists():
                continue
            h = npz_mmap(cache, ('hashes',))['hashes']
            t0 = time.perf_counter()
            _, _, key = grid_keys(h, radius, host=True)
            host = np.argsort(key, kind='stable')
            t1 = time.perf_counter()
            k = torch.as_tensor(key, device='cuda')
            dev = torch.argsort(k).cpu().numpy()
            del k
            torch.cuda.empty_cache()
            dup = int(len(key) - len(np.unique(key)))
            print(json.dumps(dict(map=spec, method=meth, tuples=len(key), equal_keys=dup,
                                  same_order=bool(np.array_equal(host, dev)), host_s=round(t1 - t0, 1))), flush=True)


if __name__ == '__main__':
    main()
