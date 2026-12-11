"""Paths and method values of the saturation study (docs/synth_saturation.md).

World (environment variable ``SYNTH_WORLD``, world.HEIGHTS): 'plane' (part 1) writes to BASE, a world with heights to
BASE/<world>/ with the same structure (WOUT); its map folders carry the world name (``synth_h1_s009``), so that the
engine caches and the chance files of the method (named after the map folder) differ between worlds.

Quota of the lookup table (environment variable ``SYNTH_QUOTA``, entries per sub-cell; design value 256): the maps
(landmarks, engine cache, chance file, query sets) are those of the world; a quota other than 256 has its own table file
next to the engine cache (``...layout-subq<Q>e-...``), its table statistics in the map folder (``table_q<Q>.json``) and
its runs, cells, figures and checks in WOUT/q<Q>/ (OUT); the design quota writes to WOUT as before."""
from __future__ import annotations

import copy
import json
import os
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MAIN = Path('/home/leonard/git/ellipse-recog')               # data and outputs live under the main checkout
BASE = Path(os.environ.get('SYNTH_OUT', str(MAIN / 'data' / 'work' / 'demos' / 'synth_saturation')))
WORLD = os.environ.get('SYNTH_WORLD', 'plane')
WORLDS = ('plane', 'h1', 'h2')
if WORLD not in WORLDS:
    raise ValueError(f'SYNTH_WORLD must be one of {WORLDS}')
DESIGN_QUOTA = 256
QUOTAS = (128, 256, 512)
QUOTA = int(os.environ.get('SYNTH_QUOTA', DESIGN_QUOTA))
if QUOTA not in QUOTAS:
    raise ValueError(f'SYNTH_QUOTA must be one of {QUOTAS}')
WOUT = BASE if WORLD == 'plane' else BASE / WORLD             # maps and query sets of the world
OUT = WOUT if QUOTA == DESIGN_QUOTA else WOUT / f'q{QUOTA}'   # runs, cells, figures, checks of the quota
PREFIX = '' if WORLD == 'plane' else f'{WORLD}_'
UNIFIED = REPO / 'configs' / 'lidar_benchmarks' / 'unified.toml'
CONFIG = 'ours_uf_car'
FORM = 'f32'
FORMS = ('f32', 'x8')            # table forms: float32 descriptors, or the 8-bit form (docs/scale_lookup.md 14.6)
# options of the final design's runtime (docs/runtime_cuda.md sections 10, 11): the same answers, less time
OPTS = ('lmrule_only', 'lm_counts', 'regroup_f32', 'fit_once')


def out_of(world: str, quota: int = DESIGN_QUOTA) -> Path:
    w = BASE if world == 'plane' else BASE / world
    return w if quota == DESIGN_QUOTA else w / f'q{quota}'


def entry() -> dict:
    return copy.deepcopy(tomllib.loads(UNIFIED.read_text())['methods'][CONFIG])


def params(opts: bool = True, gpu_gb: float = 10.0, form: str = FORM, quota: int | None = None) -> dict:
    """Method values: the config entry with the quota table (lookup option quota=Q; Q = SYNTH_QUOTA, design 256) in the
    table form ``form``, the engine's read cap per sub-cell set to the quota (``engine.extra.cell_cap = Q``; the entry
    holds 256), the GPU memory room of the map-size runs (10 GB, as scripts/runtime/scale_chain.py; more for the large
    maps under the exclusive lock) and the runtime options (same answers)."""
    if form not in FORMS:
        raise ValueError(f'table form must be one of {FORMS}')
    q = QUOTA if quota is None else int(quota)
    p = entry()
    p['gpu']['lookup'] = f'inplace:fmt={form},sub=1,quota={q}'
    p['gpu']['gpu_memory_gb'] = float(gpu_gb)
    if q != DESIGN_QUOTA:
        p['engine'].setdefault('extra', {})['cell_cap'] = q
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
    return WOUT / 'maps' / f'synth_{PREFIX}{kind}{R:03d}' / 'map'


def build_info(R: int, kind: str = 's') -> dict:
    """build.json of a map, with the table statistics of the quota (table_q<Q>.json) for a quota other than 256."""
    d = map_dir(R, kind).parent
    b = json.loads((d / 'build.json').read_text())
    if QUOTA != DESIGN_QUOTA:
        b.update(json.loads((d / f'table_q{QUOTA}.json').read_text()))
    return b


def cache_path(wd: Path) -> Path:
    from ellipse_recog.methods.ours_engine import engine_cache_path
    ecfg, sel = ecfg_sel()
    return engine_cache_path(wd, ecfg, sel)


def layout_file(wd: Path, quota: int | None = None) -> Path:
    from ellipse_recog.gpu.layout_cache import layout_path
    ecfg, _ = ecfg_sel()
    return layout_path(cache_path(wd), ecfg.hash_radius, f'subq{QUOTA if quota is None else int(quota)}e')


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
