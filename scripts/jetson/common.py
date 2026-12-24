"""Shared helpers of the Jetson run time bench (docs/jetson_runtime.md): Python 3.10 shim, rows, memory, file log.

Runs on the workstation (reference answers and times) and on the Jetson (no data set, no ground truth: only the map
files and the exported query landmarks under WORK_ROOT).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

if sys.version_info < (3, 11):          # the Jetson: Python 3.10 (the only CUDA torch wheel of JetPack 6); tomli = tomllib
    import tomli
    sys.modules['tomllib'] = tomli
import tomllib  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
WORK = Path(os.environ.get('WORK_ROOT', REPO / 'data' / 'work'))
BENCH = WORK / 'demos' / 'jetson'                        # exported queries and results of this bench

# row -> (config, method, map split or None for the Spires site maps, query file)
# (the processor-engine rows *_cpu and the quad rows of configs/boreas/cpu3d_*.toml were removed on 2026-12-23
# with that engine and those configs; see tag before-cleanup-2026-12-23)
GS = 'configs/boreas/kernels_gs.toml'
FW = 'configs/boreas/freeway_gpu.toml'
SP = 'configs/spires/e2e.toml'
ROWS = {
    'gs_tri': (GS, 'ours_gpu_tri_comb', 'outbound', 'q_gs'),
    'fw_tri': (FW, 'ours_gpu_tri_comb', 'freeway', 'q_fw'),
    'sp_ss_single': (SP, 'ours_gpu_tri_comb', None, 'q_sp_ss_single'),
    'sp_ss_grow': (SP, 'ours_gpu_tri_comb', None, 'q_sp_ss_grow'),
    'sp_obj_single': (SP, 'ours_gpu_tri_comb', None, 'q_sp_obj_single'),
    'sp_obj_grow': (SP, 'ours_gpu_tri_comb', None, 'q_sp_obj_grow'),
}


def method_params(row: str, threads: int | None = None) -> dict:
    cfg, name, _, _ = ROWS[row]
    return json.loads(json.dumps(tomllib.loads((REPO / cfg).read_text())['methods'][name]))


def make(row: str, threads: int | None = None):
    import ellipse_recog.methods  # noqa: F401  (registry)
    from ellipse_recog.api import make_method
    p = method_params(row, threads)
    m = make_method(p.pop('method'), p)
    m.name = ROWS[row][1]
    return m


def boreas_map_dir(m, split: str) -> Path:
    """As eval.runner.map_workdir (not imported: it pulls the Boreas data layer)."""
    key = hashlib.sha1(json.dumps(m.map_key(), sort_keys=True, default=str).encode()).hexdigest()[:12]
    base = getattr(m, 'map_registry_name', None) or getattr(m, 'registry_name', m.name.split('@')[0])
    return WORK / 'maps' / split / f'{base}-{key}'


def proc_mem_mb() -> dict:
    out = {}
    for line in Path('/proc/self/status').read_text().splitlines():
        k = line.split(':')[0]
        if k in ('VmRSS', 'VmHWM'):
            out[k] = int(line.split()[1]) / 1024
    return out


class FileLog:
    """Every file under WORK_ROOT that this process opens (audit hook): the copy list of the Jetson."""

    def __init__(self):
        self.files = set()
        root = os.path.abspath(WORK)

        def hook(event, args):
            if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
                try:
                    p = os.path.abspath(os.fsdecode(args[0]))
                except Exception:
                    return
                if p.startswith(root + os.sep):
                    p = os.path.relpath(p, root)
                    self.files.add(p)
        sys.addaudithook(hook)
