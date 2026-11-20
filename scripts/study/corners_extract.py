"""Fill the landmark cache of today's objects plus corners (``objects_corners``, docs/spires_e2e.md) for every map
keyframe of a map split and every query of a run split, in parallel processes, before the run.

The runner would extract the same landmarks one frame after the other (the same frames: ``Sequence.record``
without image, the same uid); the corner stage costs about 0.9 s per town scan on one core, so it runs here in
parallel processes of one thread. The objects are read from their existing cache. No ground truth is read.

Two modes:

- ``--workers N`` (docs/spires_e2e.md): one pool of N forked processes.
- ``--worker K --log-dir D`` (docs/corners_check.md): one independent worker process; start several (each through
  ``scripts/tools/mem_run.sh``, see ``scripts/study/run_corners_check.sh extract``). The frames are taken in the order
  of the sequences; a worker skips a frame whose cache entry exists and claims a free one with a claim file
  (``D/claims/<uid>``, created exclusively), so workers can be added or stopped at any time. The cache is one file per
  frame: a stopped job resumes where it stopped (``--reset-claims`` first removes the claims of frames without a cache
  entry). Each worker appends one row per extracted frame to ``D/times_w<K>.csv``: load time (scan read and deskew),
  extraction time (object cache read, corner extraction, merge, cache writes), corners, objects.
- ``--bench N``: extract N frames (evenly spread over the frame list) again without any cache read or write and print
  the times per scan (the command for a timing on the idle machine).

    OMP_NUM_THREADS=1 scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/study/corners_extract.py \
        --config configs/boreas/corners_gs.toml --method tri_corners_w1 --workers 8
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):    # one thread per process (before numpy)
    os.environ.setdefault(_v, '1')

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))

_STATE: dict = {}


def _init(params: dict):
    from ellipse_recog.landmarks.base import CachedExtractor, make_extractor
    _STATE['ex'] = CachedExtractor(make_extractor('objects_corners', **params))
    _STATE['seqs'] = {}


def _work(row):
    from ellipse_recog.boreas.sequence import Sequence
    name, stamp = row
    ex = _STATE['ex']
    seqs = _STATE['seqs']
    if name not in seqs:
        seqs[name] = Sequence(name, require_complete=False)
    s = seqs[name]
    try:
        rec = s.record(int(stamp), with_image=False)
        if ex.path(rec.frame.uid).exists():
            return rec.frame.uid, 'cached', -1
        lm = ex(rec.frame)
        return rec.frame.uid, 'ok', int((lm.tag == 1).sum()) if lm.tag is not None else 0
    except Exception as e:                       # report and continue
        return f'{name}/{stamp}', f'error {type(e).__name__}: {e}', -1


def frame_rows(cfg) -> tuple[list[tuple[str, int]], int, int]:
    """Map keyframes and queries of the run, once each, in the order of the sequences (then time)."""
    from ellipse_recog.boreas import splits
    from ellipse_recog.eval.runner import select_queries
    mdf = splits.load_map(cfg.map_split)
    q = select_queries(cfg)
    rows = list(zip(mdf['sequence'], mdf['lidar_stamp'])) + list(zip(q['sequence'], q['lidar_stamp']))
    rows = sorted(dict.fromkeys((str(s), int(t)) for s, t in rows))
    return rows, len(mdf), len(q)


def worker(a, params: dict, rows: list) -> None:
    """One independent worker (claims, resumable cache, one timing row per extracted frame)."""
    from ellipse_recog.boreas.sequence import Sequence, frame_uid
    from ellipse_recog.landmarks.base import CachedExtractor, make_extractor
    ex = CachedExtractor(make_extractor('objects_corners', **params))
    claims = Path(a.log_dir) / 'claims'
    claims.mkdir(parents=True, exist_ok=True)
    out = Path(a.log_dir) / f'times_w{a.worker}.csv'
    new = not out.exists()
    f = out.open('a')
    if new:
        f.write('uid,sequence,lidar_stamp,load_s,extract_s,corners,objects,host_load1\n')
        f.flush()
    seqs: dict = {}
    n_done, t0 = 0, time.time()
    for name, stamp in rows:
        uid = frame_uid(name, stamp)
        if ex.path(uid).exists():
            continue
        try:
            fd = os.open(claims / uid, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        os.write(fd, f'{os.getpid()}\n'.encode())
        os.close(fd)
        if ex.path(uid).exists():                 # finished by another worker between the two tests
            continue
        try:
            if name not in seqs:
                seqs[name] = Sequence(name, require_complete=False)
            ta = time.perf_counter()
            rec = seqs[name].record(int(stamp), with_image=False)
            tb = time.perf_counter()
            lm = ex(rec.frame)
            tc = time.perf_counter()
        except Exception as e:                    # report and continue; the claim stays (no retry in this pass)
            print(f'[w{a.worker}] {name}/{stamp} error {type(e).__name__}: {e}', flush=True)
            continue
        nc = int((lm.tag == 1).sum()) if lm.tag is not None else 0
        f.write(f'{uid},{name},{stamp},{tb - ta:.4f},{tc - tb:.4f},{nc},{len(lm.xyz) - nc},'
                f'{os.getloadavg()[0]:.2f}\n')
        f.flush()
        n_done += 1
        if n_done % 200 == 0:
            print(f'[w{a.worker}] {n_done} frames ({time.time() - t0:.0f} s)', flush=True)
    f.close()
    print(f'[w{a.worker}] done: {n_done} frames extracted in {time.time() - t0:.0f} s', flush=True)


def bench(params: dict, rows: list, n: int) -> None:
    """Extract ``n`` frames spread evenly over the list (every k-th) without any cache (objects and corners) and print
    the times per scan."""
    from ellipse_recog.boreas.sequence import Sequence
    from ellipse_recog.landmarks.objects_corners import ObjectsCorners
    ex = ObjectsCorners(**params, inner_cache=False)
    seqs, tl, tobj, tcor = {}, [], [], []
    for name, stamp in rows[::max(1, len(rows) // n)][:n]:
        if name not in seqs:
            seqs[name] = Sequence(name, require_complete=False)
        ta = time.perf_counter()
        rec = seqs[name].record(int(stamp), with_image=False)
        tb = time.perf_counter()
        ex.obj.extract(rec.frame)
        tc = time.perf_counter()
        ex.cor.extract(rec.frame)
        td = time.perf_counter()
        tl.append(tb - ta)
        tobj.append(tc - tb)
        tcor.append(td - tc)
    for nm, v in (('load (scan read, deskew)', tl), ('objects', tobj), ('corners', tcor)):
        v = np.asarray(v)
        print(f'{nm}: median {np.median(v):.3f} s, mean {v.mean():.3f} s, p90 {np.quantile(v, 0.9):.3f} s '
              f'({len(v)} scans, load average {os.getloadavg()[0]:.1f})')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--method', required=True, help='a method of the config whose landmarks are objects_corners')
    ap.add_argument('--split', choices=['all', 'validation', 'test'], help='override the split of the config')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--worker', type=int, help='independent worker number (with --log-dir)')
    ap.add_argument('--log-dir', help='claims and timing rows of the independent workers')
    ap.add_argument('--reset-claims', action='store_true', help='remove the claims of frames without a cache entry')
    ap.add_argument('--bench', type=int, default=0, help='time N frames without cache')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    from ellipse_recog.eval.runner import RunConfig
    cfg = RunConfig.load(Path(a.config))
    if a.split:
        cfg.split = a.split
    m = cfg.methods[a.method]
    if m.get('landmarks') != 'objects_corners':
        raise SystemExit(f'{a.method} does not use objects_corners')
    params = m.get('landmark_params', {})
    rows, n_map, n_q = frame_rows(cfg)
    if a.limit:
        rows = rows[:a.limit]
    if a.bench:
        bench(params, rows, a.bench)
        return
    if a.reset_claims:
        from ellipse_recog.boreas.sequence import frame_uid
        from ellipse_recog.landmarks.base import CachedExtractor, make_extractor
        ex = CachedExtractor(make_extractor('objects_corners', **params))
        claims = Path(a.log_dir) / 'claims'
        todo = cached = removed = 0
        for name, stamp in rows:
            uid = frame_uid(name, stamp)
            if ex.path(uid).exists():
                cached += 1
                continue
            todo += 1
            if (claims / uid).exists():
                (claims / uid).unlink()
                removed += 1
        print(f'{n_map} map keyframes, {n_q} queries, {len(rows)} frames: {cached} cached, {todo} to do; '
              f'{removed} stale claims removed', flush=True)
        return
    if a.worker is not None:
        if not a.log_dir:
            raise SystemExit('--worker needs --log-dir')
        worker(a, params, rows)
        return
    print(f'{n_map} map keyframes, {n_q} queries, {len(rows)} frames; {a.workers} workers', flush=True)
    t0 = time.time()
    n_corner, n_ok = [], 0
    import multiprocessing as mp
    with mp.get_context('fork').Pool(a.workers, initializer=_init, initargs=(params,)) as pool:
        for i, (uid, st, nc) in enumerate(pool.imap_unordered(_work, rows, chunksize=4)):
            if st == 'ok':
                n_ok += 1
                n_corner.append(nc)
            if st.startswith('error') or i % 100 == 0:
                print(f'  {i}/{len(rows)} {uid} {st} ({time.time() - t0:.0f} s)', flush=True)
    nc = np.asarray(n_corner)
    print(f'done in {time.time() - t0:.0f} s: {n_ok} extracted; corners per frame (new ones): '
          f'median {np.median(nc) if len(nc) else 0}, frames with >= 1: {int((nc > 0).sum())}', flush=True)


if __name__ == '__main__':
    main()
