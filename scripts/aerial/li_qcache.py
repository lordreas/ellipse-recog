"""Cache of the query count corners of the tune part (agent "litideas"): one file per query type, so that the
studies do not rebuild the strips each time. No truth is read.

    scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/li_qcache.py --strip 0
"""
from __future__ import annotations

import argparse
import os

import numpy as np

import li_common as LC


def path(strip: int) -> str:
    return f'{LC.CACHE}/queries_s{strip}.npz'


def build(strip: int):
    fr = LC.tune_frames(strip)
    Qs = LC.load_queries(fr, strip)
    n = np.array([len(q[0]) for q in Qs])
    off = np.r_[0, np.cumsum(n)]
    os.makedirs(LC.CACHE, exist_ok=True)
    np.savez(path(strip), frame=fr, off=off, q=np.concatenate([q[0] for q in Qs]),
             d=np.concatenate([q[1] for q in Qs]), s=np.concatenate([q[2] for q in Qs]))
    print(f'{len(fr)} queries, corners median {int(np.median(n))} (min {n.min()}, max {n.max()}) -> {path(strip)}')


def load(strip: int = 0):
    """List of (q (n, 2), qd (n,), qs (n,)) per tune query, and the frames."""
    z = np.load(path(strip))
    off = z['off']
    out = [(z['q'][a:b].astype(np.float64), z['d'][a:b].astype(np.float64), z['s'][a:b].astype(np.float64))
           for a, b in zip(off[:-1], off[1:])]
    return z['frame'].astype(int), out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--strip', type=int, default=0)
    build(ap.parse_args().strip)
