"""Check of an error found on 2026-12-07: the map codes of the distractor parts were computed in the frame of each part,
not in the joint-map frame (the part's placement adds a yaw). For chance candidates at a distractor part the map code
is then read turned by that yaw. This script measures on the development pairs of section 2 (ORACLE labels) how much
the code test passes of the chance candidates when every map code is turned by k x 45 deg (exact: a circular shift of
the 8 sectors in each ring and layer), against k = 0. Equal pass rates mean the error does not change the test.

  yaw_check.py [--sets kitti13,nclt,mulran03]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402,F401
import analysis as AN  # noqa: E402
import attrs as A  # noqa: E402,I001


def shift(code, k):
    c = code.astype(np.uint64)
    out = np.zeros_like(c)
    for g in range(4):
        byte = (c >> np.uint64(8 * g)) & np.uint64(255)
        rot = ((byte << np.uint64(k)) | (byte >> np.uint64(8 - k))) & np.uint64(255) if k else byte
        out |= rot << np.uint64(8 * g)
    return out


ap = argparse.ArgumentParser()
ap.add_argument('--sets', default='kitti13,nclt,mulran03')
a = ap.parse_args()
print('| set | k x 45 deg | chance pass (code <= 21, best of 3 banks) | chance pass (code <= 24) | true pass (code <= 24) |')
print('|---|---|---|---|---|')
for s in a.sets.split(','):
    F = AN.features(s)
    t, w = F['true'], F['w']
    for k in (0, 1, 2, 3, 4):
        mc = shift(F['code_m'], k)
        ham = np.minimum(np.minimum(*[A.popcount(np.bitwise_xor(F['_cb'][d], mc)) for d in (0, 1)]),
                         A.popcount(np.bitwise_xor(F['_cb'][2], mc)))
        ok = F['code_ok']
        hs = np.where(ok, ham, 0).sum(1)
        ch = lambda K: float((w[~t] * (hs[~t] <= K)).sum() / w[~t].sum())  # noqa: E731
        print(f'| {s} | {k} | {ch(21):.4f} | {ch(24):.4f} | {float((hs[t] <= 24).mean()):.3f} |')
