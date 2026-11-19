"""Build the map folder and the engine cache of an ``ours_engine`` method on the processor, before a GPU run, so
that the run holds the GPU lock only for the queries (a freeway landmark map takes minutes of scan loading).

The map folder is built by the runner's own ``prepare_map`` (same marker, same files) with the GPU load of the
method skipped; the engine cache by ``methods.ours_engine.build_engine(gpu=False)``. Nothing is built twice: an
existing folder or cache is kept.

  OMP_NUM_THREADS=4 scripts/tools/mem_run.sh 12 env -u PYTHONPATH uv run python scripts/study/map_prebuild.py \
      --config configs/boreas/scale_map_freeway.toml --methods tri_stop_rand20 tri_stop_minobs3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.api import make_method  # noqa: E402
from ellipse_recog.eval.runner import RunConfig, SequenceCache, map_workdir, prepare_map  # noqa: E402
from ellipse_recog.methods.ours_engine import build_engine, engine_cache_path  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--methods', nargs='+', required=True)
    a = ap.parse_args()
    cfg = RunConfig.load(Path(a.config))
    broot, wroot, _ = cfg.roots()
    seqs = SequenceCache(broot)
    for name in a.methods:
        p = dict(cfg.methods[name])
        kind = p.pop('method')
        if kind not in ('ours_engine', 'ours_gpu'):
            raise ValueError(f'{name}: only ours_engine and ours_gpu methods')
        m = make_method(kind, p)
        m.name = name
        m.load_map = lambda wd: None                    # map folder only; no GPU
        info = prepare_map(m, cfg, seqs, print)
        wd = map_workdir(m, cfg.map_split, wroot)
        print(f'[{name}] map folder {wd.name}: {info.get("map_bytes", 0) / 1e6:.0f} MB')
        if kind == 'ours_gpu':                          # engine cache (with the method's stop list) and chance table
            gpu_caches(m, wd)
            continue
        build_engine(wd, m.ecfg, m.params.get('map_select'), cache=True, gpu=False)
        path = engine_cache_path(wd, m.ecfg, m.params.get('map_select'))
        print(f'[{name}] engine cache {path.name}: {path.stat().st_size / 1e6:.0f} MB')


def gpu_caches(m, wd: Path) -> None:
    """The processor-side caches of an ``ours_gpu`` method (``map = 'engine'`` quads or triples): the engine cache of
    its map tuples (``ours_gpu.engine_map``, with the stop list and the tag weight) and the chance table of the decision
    without a line (``OursGpu._prepare_accept``)."""
    from ellipse_recog.core.types import EngineConfig
    from ellipse_recog.landmarks.map import LandmarkMap
    from ellipse_recog.methods.ours_gpu import engine_map
    ecfg = m.ecfg if m.triple else EngineConfig()
    if m.triple or m.params['gpu']['map'] == 'engine':
        _, tuples, _ = engine_map(wd, ecfg, m._map_select())
        print(f'[{m.name}] engine map tuples: {len(tuples)} (selection {m._map_select()})')
    m.lmap = LandmarkMap.load(wd / 'landmarks.npz')
    m._prepare_accept(wd)
    print(f'[{m.name}] chance table ready')


if __name__ == '__main__':
    main()
