"""Check that the engine forms the map tuples of ``ours_vote`` from the map views by itself.

Builds the Boreas map ``LandmarkSet`` (merged objects, one view per map keyframe: the merged objects that
keyframe saw) and compares the engine's tuples and descriptors with ``index.npz`` of the ``ours`` map folder.
Optionally saves the engine (``--save``) for the method ``ours_engine``.

    env -u PYTHONPATH uv run python scripts/core/engine_map_check.py data/work/maps/outbound/ours-681279b46ff1
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from ellipse_recog.core.types import EngineConfig, LandmarkSet
from ellipse_recog.core.tuples import map_tuples


def boreas_map(folder: Path) -> LandmarkSet:
    """Merged map objects and their views (one per map keyframe), as ``methods/ours.keyframe_index``."""
    z = np.load(folder / 'landmarks.npz')
    kf, owner = z['obs_kf'], z['obs_owner']
    ok = owner >= 0
    kf, owner = kf[ok], owner[ok]
    order = np.argsort(kf, kind='stable')
    kf, owner = kf[order], owner[order]
    keys, start = np.unique(kf, return_index=True)
    views = [np.unique(v) for v in np.split(owner, start[1:])]
    return LandmarkSet(z['xyz'], views=views, meta=dict(source=str(folder), keyframes=keys.tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('folder', type=Path)
    ap.add_argument('--save', type=Path, default=None)
    a = ap.parse_args()
    m = boreas_map(a.folder)
    print(f'{len(m)} landmarks, {len(m.views)} views')
    t0 = time.perf_counter()
    tup, h = map_tuples(m.x, m.views, EngineConfig())
    print(f'engine: {len(tup)} tuples in {time.perf_counter() - t0:.1f} s')
    z = np.load(a.folder / 'index.npz')
    ref_t, ref_h = z['tuples'], z['hashes']
    print(f'index.npz: {len(ref_t)} tuples')
    same_order = len(tup) == len(ref_t) and bool((tup == ref_t).all())
    a_set = {tuple(r) for r in np.sort(tup, 1).tolist()}
    b_set = {tuple(r) for r in np.sort(ref_t, 1).tolist()}
    print(f'same tuple set: {a_set == b_set} (only engine {len(a_set - b_set)}, only index {len(b_set - a_set)})')
    print(f'same rows in the same order (canonical vertex order): {same_order}')
    if same_order:
        print(f'max |descriptor difference|: {np.abs(h - ref_h).max():.3g}')
    if a.save:
        from ellipse_recog.core.engine import Engine
        e = Engine(m, EngineConfig(), tuples=tup, hashes=h)
        e.save(a.save)
        print(f'saved {a.save}')


if __name__ == '__main__':
    main()
