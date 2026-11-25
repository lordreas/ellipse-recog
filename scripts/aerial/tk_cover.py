"""ORACLE coverage of hypothesis lists (brief "tuples"; tune part, evaluation only): the true place (10 m, 5 deg) among
the first N hypotheses, for lists of one run's queries; with several lists also the per-query union.

    env -u PYTHONPATH uv run python scripts/aerial/tk_cover.py <tag> <list.npz> [<list.npz> ...] [--n 1 100 300 1000]
    (a list name without a directory is read from data/work/demos/aerial/results/)
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np

OUT = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work') + '/demos/aerial'


def first_true(path, qz):
    z = np.load(path)
    fr = {int(f): k for k, f in enumerate(qz['frame'])}
    out = {}
    for k, f in enumerate(z['frame']):
        j = fr.get(int(f))
        if j is None:
            continue
        h = z['head'][k]
        d = np.hypot(*(z['t'][k, :, :2] - qz['t'][j]).T)
        ht = math.atan2(qz['R'][j][1, 0], qz['R'][j][0, 0])
        a = np.degrees(np.abs((h - ht + np.pi) % (2 * np.pi) - np.pi))
        pos = np.flatnonzero(np.isfinite(h) & (d <= 10.0) & (a <= 5.0))
        out[int(f)] = int(pos[0]) if len(pos) else 10 ** 9
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('lists', nargs='+')
    ap.add_argument('--n', type=int, nargs='+', default=[1, 100, 300, 1000])
    ap.add_argument('--strip', type=int, default=0)
    a = ap.parse_args()
    qz = np.load(f'{OUT}/pieces_runs/{a.tag}/s{a.strip}/queries.npz')
    paths = [p if os.path.dirname(p) else f'{OUT}/results/{p}' for p in a.lists]
    R = [first_true(p, qz) for p in paths]
    frames = sorted(set.intersection(*[set(r) for r in R]))
    for p, r in zip(paths, R):
        print(os.path.basename(p), f'{len(frames)} queries:', ' / '.join(str(sum(r[f] < n for f in frames)) for n in a.n))
    if len(R) > 1:
        print('either list:', ' / '.join(str(sum(min(r[f] for r in R) < n for f in frames)) for n in a.n),
              '| only the first:', ' / '.join(str(sum(R[0][f] < n and all(r[f] >= n for r in R[1:]) for f in frames))
                                              for n in a.n))


if __name__ == '__main__':
    main()
