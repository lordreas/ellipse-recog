"""Host and GPU memory of a method's map load (docs/scale_limits.md, item 4): one process per load.

Loads one method of a config (``--config``, the methods table) on a map (``own:<name>`` or ``joint:<name>`` of
scripts/cross) and prints one JSON line (appended to ``--out``): load time, peak host memory of the process
(``ru_maxrss``, resident set incl. mapped file pages), GPU peak during the load (allocated), GPU memory of the map after
the load (allocated, after ``empty_cache``), objects, map tuples, km. Run it through ``mem_run.sh 10`` (the 10 GB rule).

    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/limits/load_mem.py --map joint:e500 \
        --config configs/limits/cross_limits.toml --method v3_quat_nb_q8 --label after
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts' / 'cross'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--method', required=True)
    ap.add_argument('--label', default='')
    ap.add_argument('--gpu-gb', type=float, default=14.0)
    ap.add_argument('--out', default=None)
    ap.add_argument('--no-layout', action='store_true', help='build the lookup at the load (no layout file)')
    a = ap.parse_args()
    import torch
    if a.no_layout:
        from ellipse_recog.methods import ours_gpu
        ours_gpu.LAYOUT_FILES = False
    from ellipse_recog.api import make_method
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.cross import data as D
    from ellipse_recog.cross import joint as J
    kind, name = a.map.split(':', 1)
    wd = D.MAPS[name] if kind == 'own' else D.JOINT_MAPS / name
    p = json.loads(json.dumps(tomllib.loads(Path(a.config).read_text())['methods'][a.method]))
    p['gpu']['gpu_memory_gb'] = float(a.gpu_gb)
    m = make_method(p.pop('method'), p)
    m.name = a.method
    torch.cuda.init()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    t0 = time.perf_counter()
    m.load_map(wd)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 2 ** 20
    torch.cuda.empty_cache()
    km = J.placement(wd)['km'] if kind == 'joint' else D.map_length_km(m.lmap.keyframes)
    be = m.backend
    tuples = getattr(be, 'n_tuples', None) or getattr(be, 'T', None)
    row = dict(label=a.label, map=a.map, method=a.method, km=round(float(km), 2), objects=int(len(m.lmap.xyz)),
               tuples=int(tuples) if tuples else None, load_s=round(load_s, 1),
               host_peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 3),
               host_before_load_gb=round(rss0, 3), gpu_load_peak_mb=round(peak, 1),
               gpu_map_mb=round((torch.cuda.memory_allocated() - before) / 2 ** 20, 1),
               gpu_reserved_mb=round(torch.cuda.memory_reserved() / 2 ** 20, 1))
    row['gpu_map_mb_per_km'] = round(row['gpu_map_mb'] / row['km'], 3)
    row['host_peak_mb_per_km'] = round(1024 * row['host_peak_gb'] / row['km'], 2)
    print(json.dumps(row), flush=True)
    out = Path(a.out) if a.out else work_root() / 'demos' / 'limits' / 'tables' / 'load_mem.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'a') as f:
        f.write(json.dumps(row) + '\n')


if __name__ == '__main__':
    main()
