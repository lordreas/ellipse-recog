"""L1 extra (agent "litideas"): the union of the hash vote list (best 300, tail order) and the scan list (best 300
local maxima) per query, as one list of 600 hypotheses for the second check (``g2_check.py --N 600``); the same for
the controls. No truth.

    scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/li_union.py --tag c1h15 --area a2460
"""
from __future__ import annotations

import argparse
import os

import numpy as np

import li_common as LC

KEYS = ('count', 'votes', 't', 'head', 'piece', 'score')


def union(hash_name, scan_name, out, N=300):
    h = np.load(f'{LC.RES}/{hash_name}.npz')
    s = np.load(f'{LC.RES}/{scan_name}.npz')
    assert np.array_equal(h['frame'], s['frame'])
    o = {k: np.concatenate([h[k][:, :N], s[k][:, :N]], axis=1) for k in KEYS}
    o['score'] = o['score'].astype(np.float64)
    np.savez(out + '.tmp.npz', frame=h['frame'], source=np.r_[np.zeros(N, int), np.ones(N, int)], **o)
    os.replace(out + '.tmp.npz', out)
    print('wrote', out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='c1h15')
    ap.add_argument('--area', default='a2460')
    a = ap.parse_args()
    for kind in ('', '-nim'):
        hname = LC.LIST[0].replace('-s0-', f'-s0{kind}-') if kind else LC.LIST[0]
        union(hname, f'li-scan-{a.tag}-{a.area}-s0{kind}', f'{LC.RES}/li-union-{a.tag}-{a.area}-s0{kind}.npz')


if __name__ == '__main__':
    main()
