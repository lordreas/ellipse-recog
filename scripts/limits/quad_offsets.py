"""Offsets of the 8-byte map quads (docs/scale_limits.md, item 2): measure, change nothing.

The 8-byte quad (``lookup_inplace.pack4``) holds the anchor (the first object in the object order of
``ours_gpu.object_order``: by the first map keyframe that saw it) in 25 bits and the three other objects as signed
13-bit offsets from it (|offset| <= 4095); a quad with a larger offset goes to the side table (its row, 8 bytes, and its
four int32 objects, 16 bytes). A wider anchor leaves fewer bits for the offsets: 28-bit anchor and 12-bit offsets
(|offset| <= 2047), 31-bit anchor and 11-bit offsets (|offset| <= 1023). Per map: the share of the map quads (after the
stop list, the method's engine cache) whose largest |offset| exceeds each limit, and the bytes per quad with the side
table.

    env -u PYTHONPATH uv run python scripts/limits/quad_offsets.py --maps own:gs own:fw joint:all5bu joint:e500
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402

LIMITS = {'25+3x13 (today)': 4095, '28+3x12': 2047, '31+3x11': 1023, '34+3x10': 511}


def hilbert_order(xy: np.ndarray, cell: float) -> np.ndarray:
    """Objects sorted along a Hilbert curve over cells of ``cell`` metres (x, y), ties by index: an object order in
    which places, not first sightings, are close (an alternative to ``object_order``; measurement only)."""
    ij = np.floor((xy - xy.min(0)) / cell).astype(np.int64)
    k = max(1, int(ij.max()).bit_length())
    x, y = ij[:, 0].copy(), ij[:, 1].copy()
    d = np.zeros(len(x), np.int64)
    s = 1 << (k - 1)
    while s > 0:                                          # xy2d of the Hilbert curve, vectorised
        rx = (x & s) > 0
        ry = (y & s) > 0
        d += s * s * ((3 * rx) ^ ry)
        swap = ~ry
        flip = swap & rx
        x = np.where(flip, s - 1 - x, x)
        y = np.where(flip, s - 1 - y, y)
        x, y = np.where(swap, y, x), np.where(swap, x, y)
        s >>= 1
    return np.lexsort((np.arange(len(d)), d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--maps', nargs='+', default=['own:gs', 'own:fw', 'joint:all5bu'])
    ap.add_argument('--order', default='keyframe', help="'keyframe' (object_order, today) or 'hilbert:<cell m>'")
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    from ellipse_recog.core.types import EngineConfig
    from ellipse_recog.cross import data as D
    from ellipse_recog.cross import joint as J
    from ellipse_recog.gpu.mapload import npz_mmap, read_rows
    from ellipse_recog.landmarks.map import LandmarkMap
    from ellipse_recog.methods.ours_engine import engine_cache_path
    from ellipse_recog.methods.ours_gpu import object_order
    sel = {'rule': 'cap_random', 'drop': 0.1}                   # the stop list of v3_quat_nb_q (and _q8)
    rows = []
    for spec in a.maps:
        kind, name = spec.split(':', 1)
        wd = D.MAPS[name] if kind == 'own' else D.JOINT_MAPS / name
        lm = LandmarkMap.load(wd / 'landmarks.npz')
        km = J.placement(wd)['km'] if kind == 'joint' else D.map_length_km(lm.keyframes)
        order = object_order(lm) if a.order == 'keyframe' else \
            hilbert_order(np.asarray(lm.xyz, np.float64)[:, :2], float(a.order.split(':')[1]))
        new = np.empty(len(order), np.int64)
        new[order] = np.arange(len(order))
        t = npz_mmap(engine_cache_path(wd, EngineConfig(), sel), ('tuples',))['tuples']
        M = len(t)
        hist = np.zeros(64, np.int64)                           # quads by the bits of their largest |offset|
        for s in range(0, M, 1 << 22):
            nt = new[read_rows(t, s, s + (1 << 22)).astype(np.int64)]
            mx = np.abs(nt[:, 1:] - nt[:, :1]).max(1)
            hist += np.bincount(np.ceil(np.log2(mx + 1)).astype(np.int64), minlength=64)[:64]
        row = dict(map=spec, order=a.order, km=round(float(km), 2), objects=int(len(order)), quads=int(M),
                   quads_per_km=round(M / km))
        for lab, lim in LIMITS.items():
            b = int(np.log2(lim + 1))                           # offsets of b bits magnitude: |off| <= 2^b - 1
            over = int(hist[b + 1:].sum())
            row[lab] = dict(limit=lim, side=over, share=over / M, bytes_per_quad=8 + 24 * over / M,
                            mb_per_km=(8 * M + 24 * over) / km / 2 ** 20)
        rows.append(row)
        print(json.dumps(row), flush=True)
    tag = '' if a.order == 'keyframe' else '_' + a.order.replace(':', '')
    out = Path(a.out) if a.out else work_root() / 'demos' / 'limits' / 'tables' / f'quad_offsets{tag}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    print(out)


if __name__ == '__main__':
    main()
