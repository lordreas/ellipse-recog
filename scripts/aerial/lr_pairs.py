"""Learned-retrieval baseline, B4 step 1: the pairs (query, retrieved tile) to match, from the merged top-K lists of
the nested maps, in-map and control. A pair is (frame, piece, tile) with the heading of the retrieval (the best
rotation of that tile; the same in every map size and in the control). Pairs already in the store are skipped.

    M="scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python"
    $M scripts/aerial/lr_pairs.py --tag test --var megaloc_black_r24 --sizes 1 --K 20 --name k20

Store: data/work/demos/aerial/baselines/lr/match/<tag>_<var>/pairs_<name>.npz (frame, piece, idx, rot, head, t);
the matcher (``lr_match.py``) writes out_<name>.npz next to it. No truth is read.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lr_common as L  # noqa: E402
import lr_query as LQ  # noqa: E402


def store(tag, var):
    return f'{L.LR}/match/{tag}_{var}'


def known(tag, var):
    keys = set()
    for f in glob.glob(f'{store(tag, var)}/pairs_*.npz'):
        z = np.load(f)
        keys |= set(zip(z['frame'].tolist(), z['piece'].tolist(), z['idx'].tolist()))
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--var', required=True)
    ap.add_argument('--sizes', default='1')
    ap.add_argument('--K', type=int, default=20)
    ap.add_argument('--name', required=True)
    ap.add_argument('--no-control', action='store_true')
    ap.add_argument('--every', type=int, default=1, help='every n-th query only (timing subset)')
    ap.add_argument('--out', default='', help='write the pairs here (all, not checked against the store)')
    a = ap.parse_args()
    meta = json.load(open(f'{L.LR}/q/{a.tag}/meta.json'))
    frames = np.array(meta['frames'])
    nrot = meta['nrot']
    have = set() if a.out else known(a.tag, a.var)
    new = {}
    for P in [int(s) for s in a.sizes.split(',')]:
        for ctrl in ([False] if a.no_control else [False, True]):
            Pi, Ii, _, Ri = LQ.merged(a.tag, a.var, L.nested(P), control=ctrl)
            for q in range(0, len(frames), a.every):
                for k in range(a.K):
                    key = (int(frames[q]), int(Pi[q, k]), int(Ii[q, k]))
                    if key not in have:
                        new[key] = int(Ri[q, k])
    os.makedirs(store(a.tag, a.var), exist_ok=True)
    dst = a.out or f'{store(a.tag, a.var)}/pairs_{a.name}.npz'
    assert not os.path.exists(dst), dst
    if not new:
        print('no new pairs')
        return
    keys = sorted(new)
    fr = np.array([k[0] for k in keys])
    pc = np.array([k[1] for k in keys])
    ix = np.array([k[2] for k in keys])
    rot = np.array([new[k] for k in keys])
    t = LQ.centres(pc, ix)
    np.savez(dst, frame=fr, piece=pc, idx=ix, rot=rot, head=rot * 2 * math.pi / nrot, t=t, nrot=nrot)
    print(f'{len(keys)} new pairs ({len(have)} in the store) -> {dst}')


if __name__ == '__main__':
    main()
