"""The dense corner set as the landmarks of the vote (agent "desc", H1(a)): the box landmarks of the 12,000 per km2
map ``big_d_harris05_d12k_ow4_z19`` (``pieces.box_landmarks``, cached in pieces/) and its map codes in that order
(the codes of ``ds_mapdesc.py`` are in the order of the count-set file; matched by exact coordinates). No truth.

    scripts/tools/mem_run.sh 10 env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_box12k.py
Output: desc/map/sp50_m32_h12kbox.npy (int8, one row per box landmark); the query codes of the same points are
desc/query/sp50_m32_R12_h12k.npz (the drone points of the det variant are the same).
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_lib as D  # noqa: E402
from ds_mapdesc import SETS  # noqa: E402

from ellipse_recog.aerial import pieces as PC  # noqa: E402


def main():
    xb = PC.box_landmarks('big_d_harris05_d12k_ow4_z19', 24800.0)
    xc = np.load(SETS['h12k'])['x']
    codes = np.load(f'{D.DESC}/map/sp50_m32_h12k.npy', mmap_mode='r')
    print(f'box landmarks {len(xb)}, count set {len(xc)}', flush=True)
    ob = np.lexsort((xb[:, 1], xb[:, 0]))
    oc = np.lexsort((xc[:, 1], xc[:, 0]))
    kb = xb[ob]
    kc = xc[oc]
    # match sorted coordinate lists (exact equality)
    out = np.zeros((len(xb), codes.shape[1]), np.int8)
    i = j = 0
    hit = 0
    nb, nc = len(kb), len(kc)
    eqx = None
    # vectorised: searchsorted on a structured view
    vb = np.ascontiguousarray(kb).view([('x', np.float64), ('y', np.float64)]).ravel()
    vc = np.ascontiguousarray(kc).view([('x', np.float64), ('y', np.float64)]).ravel()
    pos = np.searchsorted(vc, vb)
    pos = np.clip(pos, 0, nc - 1)
    ok = (kc[pos, 0] == kb[:, 0]) & (kc[pos, 1] == kb[:, 1])
    out[ob[ok]] = np.asarray(codes[oc[pos[ok]]])
    hit = int(ok.sum())
    del i, j, eqx
    print(f'matched {hit} of {nb} box landmarks', flush=True)
    np.save(f'{D.DESC}/map/sp50_m32_h12kbox.npy', out)


if __name__ == '__main__':
    main()
