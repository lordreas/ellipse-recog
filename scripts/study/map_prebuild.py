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
        if p.pop('method') != 'ours_engine':
            raise ValueError(f'{name}: only ours_engine methods')
        m = make_method('ours_engine', p)
        m.name = name
        m.load_map = lambda wd: None                    # map folder only; no GPU
        info = prepare_map(m, cfg, seqs, print)
        wd = map_workdir(m, cfg.map_split, wroot)
        print(f'[{name}] map folder {wd.name}: {info.get("map_bytes", 0) / 1e6:.0f} MB')
        build_engine(wd, m.ecfg, m.params.get('map_select'), cache=True, gpu=False)
        path = engine_cache_path(wd, m.ecfg, m.params.get('map_select'))
        print(f'[{name}] engine cache {path.name}: {path.stat().st_size / 1e6:.0f} MB')


if __name__ == '__main__':
    main()
