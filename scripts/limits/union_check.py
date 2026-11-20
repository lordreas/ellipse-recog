"""The streamed union of the engine caches (docs/scale_limits.md item 4): rebuild the union cache of a joint map into a
scratch folder, report the peak host memory of the process, compare every array with the stored union cache, delete
the rebuilt file.

    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/limits/union_check.py --map e500 \
        --method v3_quat_nb_q8
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
CONFIG = REPO / 'configs' / 'limits' / 'cross_limits.toml'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', default='e500')
    ap.add_argument('--method', default='v3_quat_nb_q8')
    ap.add_argument('--keep', action='store_true', help='keep the rebuilt file')
    a = ap.parse_args()
    from ellipse_recog.api import make_method
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.core.types import EngineConfig
    from ellipse_recog.cross import data as D
    from ellipse_recog.cross import joint as J
    from ellipse_recog.gpu.mapload import CHUNK, npz_mmap, read_rows
    from ellipse_recog.methods.ours_engine import engine_cache_path
    p = json.loads(json.dumps(tomllib.loads(CONFIG.read_text())['methods'][a.method]))
    m = make_method(p.pop('method'), p)
    ecfg, sel = (m.ecfg if m.triple else EngineConfig()), m._map_select()
    out_dir = work_root() / 'demos' / 'limits' / 'union_check'
    out_dir.mkdir(parents=True, exist_ok=True)
    stored = engine_cache_path(D.JOINT_MAPS / a.map, ecfg, sel)
    new = out_dir / stored.name
    if new.exists():
        new.unlink()
    t0 = time.perf_counter()
    J.union_caches(a.map, {a.method: (ecfg, sel)}, out_dir=out_dir)
    build_s = time.perf_counter() - t0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    za, zb = np.load(stored), np.load(new)
    same = {}
    for k in za.files:
        if k in ('tuples', 'hashes'):
            ma, mb = npz_mmap(stored, (k,))[k], npz_mmap(new, (k,))[k]
            ok = ma.shape == mb.shape and ma.dtype == mb.dtype
            for s in range(0, len(ma), CHUNK):
                if not ok:
                    break
                ok = np.array_equal(read_rows(ma, s, s + CHUNK), read_rows(mb, s, s + CHUNK))
            same[k] = bool(ok)
        elif k == 'meta':                     # the source paths name the folder the union was built from
            strip = lambda u: [{kk: vv for kk, vv in e.items() if kk != 'source'} for e in u]  # noqa: E731
            ma, mb = json.loads(str(za[k])), json.loads(str(zb[k]))
            same[k + '_without_paths'] = (strip(ma['union']) == strip(mb['union'])
                                          and ma['map_select'] == mb['map_select'])
        else:
            same[k] = bool(np.array_equal(za[k], zb[k]) and za[k].dtype == zb[k].dtype)
    row = dict(map=a.map, method=a.method, build_s=round(build_s, 1), host_peak_gb=round(peak, 3),
               bytes=new.stat().st_size, same=same)
    print(json.dumps(row), flush=True)
    t = work_root() / 'demos' / 'limits' / 'tables' / 'union_check.jsonl'
    with open(t, 'a') as f:
        f.write(json.dumps(row) + '\n')
    if not a.keep:
        new.unlink()


if __name__ == '__main__':
    main()
