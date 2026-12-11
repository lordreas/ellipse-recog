"""Paths and method values of the saturation study (docs/synth_saturation.md)."""
from __future__ import annotations

import copy
import json
import os
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MAIN = Path('/home/leonard/git/ellipse-recog')               # data and outputs live under the main checkout
OUT = Path(os.environ.get('SYNTH_OUT', str(MAIN / 'data' / 'work' / 'demos' / 'synth_saturation')))
UNIFIED = REPO / 'configs' / 'lidar_benchmarks' / 'unified.toml'
CONFIG = 'ours_uf_car'
QUOTA = 256
FORM = 'f32'
# options of the final design's runtime (docs/runtime_cuda.md sections 10, 11): the same answers, less time
OPTS = ('lmrule_only', 'lm_counts', 'regroup_f32', 'fit_once')


def entry() -> dict:
    return copy.deepcopy(tomllib.loads(UNIFIED.read_text())['methods'][CONFIG])


def params(opts: bool = True, gpu_gb: float = 10.0) -> dict:
    """Method values: the config entry with the quota table of 256 per sub-cell (lookup option quota=256), the GPU memory
    room of the map-size runs (10 GB, as scripts/runtime/scale_chain.py) and the runtime options (same answers)."""
    p = entry()
    p['gpu']['lookup'] = f'inplace:fmt={FORM},sub=1,quota={QUOTA}'
    p['gpu']['gpu_memory_gb'] = float(gpu_gb)
    if opts:
        for o in OPTS:
            p[o] = True
    return p


def ecfg_sel():
    """Engine configuration and map triple selection of the method (as ``OursGpu.__init__`` / ``_map_select``)."""
    from ellipse_recog.core.engine import config_from_dict
    p = entry()
    return config_from_dict(p['engine']), dict(p['map_select'])


def map_dir(R: int, kind: str = 's') -> Path:
    """Work folder of a map: 's' = streamed build, 'stock' = stock path (check 2)."""
    return OUT / 'maps' / f'synth_{kind}{R:03d}' / 'map'


def cache_path(wd: Path) -> Path:
    from ellipse_recog.methods.ours_engine import engine_cache_path
    ecfg, sel = ecfg_sel()
    return engine_cache_path(wd, ecfg, sel)


def layout_file(wd: Path) -> Path:
    from ellipse_recog.gpu.layout_cache import layout_path
    ecfg, _ = ecfg_sel()
    return layout_path(cache_path(wd), ecfg.hash_radius, f'subq{QUOTA}e')


def chance_file(wd: Path) -> Path:
    """The chance table cache that ``OursGpu._prepare_accept`` reads (WORK_ROOT/demos/scale/kernels/chance)."""
    from ellipse_recog.boreas.paths import work_root
    ecfg, _ = ecfg_sel()
    return work_root() / 'demos' / 'scale' / 'kernels' / 'chance' / \
        f'{wd.parent.name}-{wd.name}-r{float(ecfg.count_radius)}.npz'


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(path)
