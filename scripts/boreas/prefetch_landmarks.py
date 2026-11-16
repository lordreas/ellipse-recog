"""Extract and cache the objects of every frame of a map split while its scans arrive (no images needed).

Same extractor and cache as the method (``CachedExtractor`` of ``make_method``), so the runner later reads the
cached objects. Worker ``k`` of ``n`` takes every n-th frame; frames not yet on disk are retried until
``--wait-s`` passes without a new scan.

  env -u PYTHONPATH uv run python scripts/boreas/prefetch_landmarks.py --config configs/boreas/freeway.toml \
      --method ours_engine_tri --worker 0 --workers 3
"""
from __future__ import annotations

import argparse
import sys
import time
import tomllib
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from ellipse_recog.api import make_method  # noqa: E402
from ellipse_recog.boreas import splits as splits_mod  # noqa: E402
from ellipse_recog.boreas.sequence import Sequence, frame_uid  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--method', required=True)
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--wait-s', type=float, default=1800)
    a = ap.parse_args()
    cfg = tomllib.loads(a.config.read_text())
    run = cfg['run']
    p = dict(cfg['methods'][a.method])
    m = make_method(p.pop('method'), p)
    mdf = splits_mod.load_map(run['map_split'])
    q = splits_mod.load_queries(run['map_split'])
    q = q[q['set'].isin(run['sets'])]
    frames = pd.concat([mdf[['sequence', 'lidar_stamp']], q[['sequence', 'lidar_stamp']]]).drop_duplicates()
    frames = frames.iloc[a.worker::a.workers]
    seqs = {}
    todo = list(zip(frames['sequence'], frames['lidar_stamp'].astype(int)))
    done, last_new, t0 = 0, time.time(), time.time()
    while todo:
        rest = []
        for s, t in todo:
            if s not in seqs:
                seqs[s] = Sequence(s, require_complete=False)
            seq = seqs[s]
            if not seq.has_frame(t, image=False):
                rest.append((s, t))
                continue
            if not m.extract.path(frame_uid(s, t)).exists():
                m.extract(seq.record(t, with_image=False).frame)
            done += 1
            last_new = time.time()
            if done % 500 == 0:
                print(f'worker {a.worker}: {done} frames, {len(todo) - len(rest)} this pass, '
                      f'{(time.time() - t0) / 60:.0f} min', flush=True)
        todo = rest
        if todo:
            if time.time() - last_new > a.wait_s:
                print(f'worker {a.worker}: stop, {len(todo)} frames never arrived', flush=True)
                return
            time.sleep(20)
    print(f'worker {a.worker}: finished, {done} frames, {(time.time() - t0) / 60:.0f} min', flush=True)


if __name__ == '__main__':
    main()
