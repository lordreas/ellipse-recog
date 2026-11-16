"""Map size and memory of the frozen methods on the Glen Shields map (``outbound``) and the freeway map.

Each (map split, method) is measured in a fresh process: load the engine of the method's map (the runner's
map folder and the engine cache of ``OursEngine.load_map``, both built by an earlier run), then one warm-up
query. Reported: map objects, map tuples, engine cache bytes, GPU memory allocated after loading (the map's
GPU state), host memory (RSS) increase, load time.

  env -u PYTHONPATH uv run python scripts/boreas/freeway_memory.py
Output: data/work/demos/freeway/memory.csv (and printed)
"""
from __future__ import annotations

import json
import resource
import subprocess
import sys
import time
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
CONFIGS = {'outbound': REPO / 'configs' / 'boreas' / 'engine.toml', 'freeway': REPO / 'configs' / 'boreas' / 'freeway.toml'}
METHODS = ('ours_engine_tri', 'ours_engine')


def one(split: str, name: str) -> dict:
    import numpy as np
    import torch
    from ellipse_recog.api import make_method
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.eval.runner import map_workdir
    p = dict(tomllib.loads(CONFIGS[split].read_text())['methods'][name])
    m = make_method(p.pop('method'), p)
    m.name = name
    wd = map_workdir(m, split, work_root())
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 10
    torch.cuda.init()
    t0 = time.perf_counter()
    m.load_map(wd)                       # loads the engine from its cache and runs one warm-up query
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    e = m.engine
    caches = sorted((wd.parent.parent.parent / 'demos' / 'boreas' / 'engine').glob(
        (wd.name if split == 'outbound' else f'{split}-{wd.name}') + '-*.npz'), key=lambda q: q.stat().st_mtime)
    from ellipse_recog.core.engine import map_key
    import hashlib
    key = hashlib.sha1(json.dumps(map_key(m.ecfg), sort_keys=True).encode()).hexdigest()[:8]
    cache = [c for c in caches if c.stem.endswith(key)]
    mk = json.loads((wd / '.built').read_text()) if (wd / '.built').exists() else {}
    return dict(split=split, method=name, map_objects=int(len(e.map.x)), map_tuples=int(len(e.map_tuples)),
                engine_cache_mb=cache[0].stat().st_size / 2 ** 20 if cache else np.nan,
                map_folder_mb=sum(f.stat().st_size for f in wd.rglob('*') if f.is_file()) / 2 ** 20,
                gpu_map_mb=torch.cuda.memory_allocated() / 2 ** 20,
                gpu_reserved_mb=torch.cuda.memory_reserved() / 2 ** 20,
                host_rss_increase_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 10 - rss0,
                load_s=load_s, map_build_s=mk.get('build_s'))


def main():
    if len(sys.argv) == 3:
        print(json.dumps(one(sys.argv[1], sys.argv[2])))
        return
    import pandas as pd
    from ellipse_recog.boreas.paths import work_root
    rows = []
    for split in CONFIGS:
        for name in METHODS:
            out = subprocess.run([sys.executable, __file__, split, name], capture_output=True, text=True)
            if out.returncode:
                print(out.stderr[-2000:])
                continue
            rows.append(json.loads(out.stdout.strip().splitlines()[-1]))
    t = pd.DataFrame(rows)
    d = work_root() / 'demos' / 'freeway'
    d.mkdir(parents=True, exist_ok=True)
    t.to_csv(d / 'memory.csv', index=False)
    with pd.option_context('display.width', 250, 'display.float_format', '{:.1f}'.format):
        print(t.to_string(index=False))


if __name__ == '__main__':
    main()
