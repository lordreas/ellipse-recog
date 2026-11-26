"""Build the SegMatch segment map of a map split in parallel (method ``segmatch``, src/ellipse_recog/methods/segmatch.py).

Same result as ``SegMatch.build_map`` (the runner's sequential path), split into three stages:

A. every map keyframe: the runner's frame (de-skewed scan) -> input filter -> map frame with the map pose (the map
   builder may read the poses) -> one float32 file per scan under ``--cache`` (reused by later builds);
B. every tile of 200 m: voxel grid, Euclidean clustering, eigenvalue features (process pool);
C. duplicate filter over the whole map; ``segments.npz`` and ``.built`` in the runner's map directory.

  env -u PYTHONPATH uv run python scripts/boreas/sg_build_map.py --split outbound --workers 8
  env -u PYTHONPATH uv run python scripts/boreas/sg_build_map.py --split freeway --workers 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.api import make_method  # noqa: E402
from ellipse_recog.boreas import splits as splits_mod  # noqa: E402
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.boreas.sequence import Sequence  # noqa: E402
from ellipse_recog.methods.segmatch import (SegParams, finish_map, map_tiles, prefilter,  # noqa: E402
                                            tile_scans, tile_segments)

SEG_ROOT = work_root() / 'demos' / 'boreas' / 'baselines' / 'seg'
_SEQS: dict = {}


def prefilter_key(p: SegParams) -> str:
    d = {k: getattr(p, k) for k in ('point_step', 'z_min', 'max_range')}
    return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:10]


def _seq(name):
    if name not in _SEQS:
        _SEQS[name] = Sequence(name, require_complete=False)
    return _SEQS[name]


def _stage_a(job):
    name, stamp, path, prm = job
    if Path(path).exists():
        return 0.0
    t0 = time.perf_counter()
    seq = _seq(name)
    rec = seq.record(int(stamp), with_image=False)
    q = prefilter(rec.frame.points, SegParams(**prm))
    T = rec.T_map_lidar
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + '.tmp.npy'
    np.save(tmp, (q @ T[:3, :3].T + T[:3, 3]).astype(np.float32))
    os.replace(tmp, path)
    return time.perf_counter() - t0


def _stage_b(job):
    ij, paths, prm = job
    t0 = time.perf_counter()
    clouds = [np.load(p) for p in paths]
    t_load = time.perf_counter() - t0
    c, f, n, st = tile_segments(tuple(ij), clouds, SegParams(**prm))
    st['load_s'] = t_load
    st['seg_s'] = time.perf_counter() - t0 - t_load
    return ij, c, f, n, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--params', default='{}', help='JSON overrides of SegParams')
    a = ap.parse_args()
    p = SegParams(**json.loads(a.params))
    prm = p.key()
    method = make_method('segmatch', {'params': json.loads(a.params)})
    from ellipse_recog.eval.runner import map_workdir  # noqa: E402
    wd = map_workdir(method, a.split, work_root())
    wd.mkdir(parents=True, exist_ok=True)
    (SEG_ROOT / 'logs').mkdir(parents=True, exist_ok=True)
    log = open(SEG_ROOT / 'logs' / f'build_{a.split}_{wd.name}.log', 'a')

    def say(msg):
        line = f'{time.strftime("%H:%M:%S")} {msg}'
        print(line, flush=True)
        log.write(line + '\n')
        log.flush()

    mdf = splits_mod.load_map(a.split)
    cache = SEG_ROOT / 'cache' / f'{a.split}-{prefilter_key(p)}'
    jobs, pos, paths = [], [], []
    for _, r in mdf.iterrows():
        path = cache / r['sequence'] / f'{int(r["lidar_stamp"])}.npy'
        jobs.append((r['sequence'], int(r['lidar_stamp']), str(path), prm))
        pos.append([r['x'], r['y'], r['z']])
        paths.append(str(path))
    pos = np.array(pos)
    say(f'{a.split}: {len(jobs)} map keyframes, cache {cache}, map dir {wd}')
    ctx = get_context('fork')
    t0 = time.perf_counter()
    with ctx.Pool(a.workers) as pool:
        busy = 0.0
        for k, s in enumerate(pool.imap_unordered(_stage_a, jobs, chunksize=8)):
            busy += s
            if k % 2000 == 0:
                say(f'stage A {k + 1}/{len(jobs)}')
    t_a = time.perf_counter() - t0
    say(f'stage A done: {t_a:.0f} s wall, {busy:.0f} s summed over workers')
    # the scan positions for the tile lists are the map poses (stored in map.csv; the same poses as above)
    tiles = map_tiles(pos, p)
    tjobs = [(ij, [paths[k] for k in tile_scans(pos, ij, p)], prm) for ij in tiles]
    say(f'stage B: {len(tiles)} tiles')
    t0 = time.perf_counter()
    res = {}
    busy_b = 0.0
    with ctx.Pool(a.workers) as pool:
        for k, (ij, c, f, n, st) in enumerate(pool.imap_unordered(_stage_b, tjobs)):
            res[tuple(ij)] = (c, f, n, st)
            busy_b += st['load_s'] + st['seg_s']
            if k % 25 == 0:
                say(f'stage B {k + 1}/{len(tiles)}: {st}')
    t_b = time.perf_counter() - t0
    t0 = time.perf_counter()
    smap, stats = finish_map([res[tuple(ij)] for ij in tiles], p)
    t_c = time.perf_counter() - t0
    stats.update(stage_a_wall_s=t_a, stage_a_cpu_s=busy, stage_b_wall_s=t_b, stage_b_cpu_s=busy_b, stage_c_s=t_c,
                 workers=a.workers, keyframes=len(jobs), map_bytes_npz=None, params=prm,
                 cache_bytes=int(sum(Path(q).stat().st_size for q in paths)))
    smap.save(wd / 'segments.npz')
    stats['map_bytes_npz'] = (wd / 'segments.npz').stat().st_size
    stats['map_bytes_arrays'] = smap.nbytes()
    (wd / 'segments.json').write_text(json.dumps(stats, indent=1, default=str))
    (wd / '.built').write_text(json.dumps({'build_s': t_a + t_b + t_c, 'config': method.map_key(),
                                           'incomplete_data': False, 'missing_keyframes': 0,
                                           'finished': time.strftime('%Y-%m-%d %H:%M:%S'),
                                           'built_by': 'scripts/boreas/sg_build_map.py'}, indent=1))
    say(f'done: {json.dumps(stats, default=str)}')


if __name__ == '__main__':
    main()
