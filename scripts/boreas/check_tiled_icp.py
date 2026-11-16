"""Check that the tiled dense map gives the same ICP as the whole dense map (Glen Shields outbound).

Builds the tiles of the ``outbound`` dense map into a separate work root (the real one is not touched), then
refines the stored estimates of a run with both refiners and compares the after-ICP poses.

  env -u PYTHONPATH uv run python scripts/boreas/check_tiled_icp.py gs-mem-ref <scratch work root>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from ellipse_recog.boreas import splits as splits_mod  # noqa: E402
from ellipse_recog.boreas.paths import boreas_root, work_root  # noqa: E402
from ellipse_recog.eval.refine import Refiner, TiledRefiner, build_dense_tiles, dense_map_dir  # noqa: E402
from ellipse_recog.eval.runner import SequenceCache, load_results  # noqa: E402
from ellipse_recog.geometry import pose_errors  # noqa: E402


def main():
    run_id, scratch = sys.argv[1], Path(sys.argv[2])
    seqs, sdir = SequenceCache(boreas_root()), splits_mod.SPLITS_DIR
    if not (dense_map_dir('outbound', scratch) / 'info.json').exists():
        build_dense_tiles('outbound', scratch, sdir, seqs, log=lambda s: None)
    whole = Refiner.for_split('outbound', work_root(), sdir, seqs, tiled=False)
    tiled = TiledRefiner(dense_map_dir('outbound', scratch))
    df = load_results(work_root() / 'runs' / run_id)
    df = df[df['est'].notna()].sort_values(['sequence', 'lidar_stamp'])
    dt, dr, df1, df2, n = [], [], [], [], 0
    for _, r in df.iterrows():
        rec = seqs(r['sequence']).record(int(r['lidar_stamp']), with_image=False)
        T0 = np.asarray(r['est']).reshape(4, 4)
        Ta, fa, _ = whole.refine(rec.frame, T0)
        Tb, fb, _ = tiled.refine(rec.frame, T0)
        t, a = pose_errors(Tb, Ta)
        dt.append(t), dr.append(a), df1.append(fa), df2.append(fb)
        n += 1
    dt, dr = np.array(dt), np.array(dr)
    print(f'{n} refined estimates; tiled vs whole: translation diff max {dt.max():.4f} m, '
          f'median {np.median(dt):.5f} m, >1 cm: {(dt > 0.01).sum()}; rotation diff max {dr.max():.4f} deg; '
          f'fitness diff max {np.abs(np.array(df1) - np.array(df2)).max():.4f}; '
          f'region builds {tiled.region_builds}, {tiled.region_s:.1f} s')


if __name__ == '__main__':
    main()
