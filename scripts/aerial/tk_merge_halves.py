"""Join two query halves of one k-tuple piece run into one run (brief "tuples"; tune part only): per piece the query
rows of both halves (first the rows of <tag A>, then those of <tag B>), the query table likewise; meta.json of A with
every = 1. The result is an ordinary run directory for pc_eval / pc_order / tk_eval.

    env -u PYTHONPATH uv run python scripts/aerial/tk_merge_halves.py <tag A> <tag B> <new tag>
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

from ellipse_recog.aerial.data import OUT


def main():
    ta, tb, tn = sys.argv[1:4]
    da, db, dn = (f'{OUT}/pieces_runs/{t}' for t in (ta, tb, tn))
    meta = json.load(open(f'{da}/meta.json'))
    for st in meta['strips']:
        os.makedirs(f'{dn}/s{st}', exist_ok=True)
        fa = sorted(os.path.basename(f) for f in glob.glob(f'{da}/s{st}/[0-9]*.npz') if '.tmp' not in f)
        fb = sorted(os.path.basename(f) for f in glob.glob(f'{db}/s{st}/[0-9]*.npz') if '.tmp' not in f)
        if fa != fb:
            raise SystemExit(f'the halves have other pieces: {len(fa)} against {len(fb)}')
        for name in fa + ['queries.npz']:
            za, zb = np.load(f'{da}/s{st}/{name}'), np.load(f'{db}/s{st}/{name}')
            na, nb = len(za['frame']), len(zb['frame'])
            out = {}
            for k in za.files:
                if k == 'info' or za[k].ndim == 0:
                    out[k] = za[k]
                elif za[k].shape[0] == na and zb[k].shape[0] == nb:
                    out[k] = np.concatenate([za[k], zb[k]])
                else:
                    raise SystemExit(f'{name}: {k} is not per query')
            np.savez(f'{dn}/s{st}/{name[:-4]}.tmp.npz', **out)
            os.replace(f'{dn}/s{st}/{name[:-4]}.tmp.npz', f'{dn}/s{st}/{name}')
        print(f's{st}: {len(fa)} pieces joined, {na + nb} queries')
    meta.update(tag=tn, every=1, offset=0, joined=[ta, tb])
    json.dump(meta, open(f'{dn}/meta.json', 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
