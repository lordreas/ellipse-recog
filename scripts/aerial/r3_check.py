"""Sameness check before the held-out runs (brief "report3", docs/sat_report3.md): the per-piece arrays of a check run
(the report-capable scripts, a few TUNE queries, a few pieces) against the stored tune run, row by row by frame.
Timing fields (ms*, gpu_peak, q_ms) and the info string are left out; every other array must be equal (NaN = NaN).

    env -u PYTHONPATH uv run python scripts/aerial/r3_check.py <check tag> <stored tune tag> [--strip 0|3]

Also checks that the run directories hold the part they say (meta 'part' and the frames of configs/aerial/split.toml).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import part_frames  # noqa: E402

from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial.data import OUT, Frames  # noqa: E402

SKIP = {'info', 'ms', 'ms_vote', 'ms_choose', 'ms_verify', 'gpu_peak', 'q_ms', 'frame'}


def part_of(frames: np.ndarray) -> str:
    """'tune', 'report' or 'mixed' by the frames of configs/aerial/split.toml."""
    F, cf = Frames(), Q.cached_frames()
    tune, rep = set(part_frames(F, 'tune', cf).tolist()), set(part_frames(F, 'report', cf).tolist())
    fs = set(int(f) for f in frames)
    if fs <= tune:
        return 'tune'
    if fs <= rep:
        return 'report'
    return 'mixed'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('check')
    ap.add_argument('stored')
    ap.add_argument('--strip', type=int, default=0)
    a = ap.parse_args()
    dc, ds = (f'{OUT}/pieces_runs/{t}/s{a.strip}' for t in (a.check, a.stored))
    mc = json.load(open(f'{OUT}/pieces_runs/{a.check}/meta.json'))
    qc = np.load(f'{dc}/queries.npz')['frame']
    print(f'check run {a.check}: meta part {mc.get("part")}, {len(qc)} queries (frames {qc[:3].tolist()} ... '
          f'{qc[-1]}), frames of part {part_of(qc)}')
    files = sorted(f for f in glob.glob(f'{dc}/[0-9]*.npz') if '.tmp' not in f)
    bad = 0
    for f in files:
        p = os.path.basename(f)
        zc, zs = np.load(f), np.load(f'{ds}/{p}')
        rs = [int(np.flatnonzero(zs['frame'] == fr)[0]) for fr in zc['frame']]
        keys = [k for k in zc.files if k not in SKIP]
        miss = [k for k in keys if k not in zs.files]
        diff = []
        for k in keys:
            if k in miss:
                continue
            x, y = zc[k], zs[k][rs]
            if x.shape != y.shape:
                diff.append(f'{k} (shape)')
            elif not np.array_equal(x, y, equal_nan=x.dtype.kind == 'f'):
                eq = (x == y) | ((x != x) & (y != y)) if x.dtype.kind == 'f' else x == y
                rows = np.flatnonzero(~eq.reshape(len(x), -1).all(1))
                diff.append(f'{k} ({len(rows)} queries: frames {zc["frame"][rows][:6].tolist()})')
        bad += len(diff)
        print(f'piece {p[:4]}: {len(zc["frame"])} queries (frames {zc["frame"][:3].tolist()} ... '
              f'{zc["frame"][-1]}), {len(keys) - len(miss)} arrays compared, different: {diff or "none"}, not in the '
              f'stored run: {miss or "none"}; voting candidates median {np.median(zc["candidates_dir"]):.0f}, best '
              f'count median {np.median(zc["g_count"].max(1)):.0f}')
    print(f'RESULT {a.check} against {a.stored}: {len(files)} pieces, {bad} different arrays')


if __name__ == '__main__':
    main()
