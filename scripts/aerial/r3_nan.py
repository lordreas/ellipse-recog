"""Corners without a direction and the pair key (brief "report3", lead's step 1 of 2026-11-25; docs/sat_report3.md).

    env -u PYTHONPATH uv run python scripts/aerial/r3_nan.py queries      # query side: tune and report, s0 and s3
    env -u PYTHONPATH uv run python scripts/aerial/r3_nan.py map          # map side: the pieces with NaN directions

Query side, per part and strip mode: queries with at least one corner without direction (NaN), NaN corners, pair
tuples of the form k2-rel01-key with such a corner, and the check that the fix (the tuple is left out) leaves every
other tuple unchanged (ordering, numbers, key, probes; against the same form without the filter, i.e. 'k2-rel01'
whose numbers are the same and which keeps the NaN tuples). Map side, per piece of the 2,460 km2 map: NaN directions,
pair rows with a NaN key before the fix, the cell occupancy of the stop list with and without them, and the minimum
of the key columns (the origin of the lookup grid, gpu/torch_ops.HashGrid: h.min(0) - cell).
"""
from __future__ import annotations

import json
import os
import sys
import tomllib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pc_run import queries  # noqa: E402
from run import REPO, load_config  # noqa: E402

from ellipse_recog.aerial import ktuples as KT  # noqa: E402
from ellipse_recog.aerial import pieces as PC  # noqa: E402
from ellipse_recog.aerial.data import OUT  # noqa: E402
from ellipse_recog.core.tuples import cell_occupancy  # noqa: E402

CFG = 'configs/aerial/ft/c64_h25_f10n10.toml'
STORED = f'{OUT}/pieces_runs/tk_h24800_p5o200_k2-rel01-key-all/s0'
MAPDIR = 'harris05_d5k_ow4'
MAP = 'big_d_harris05_d5k_z19'


def query_counts():
    cfg, run = load_config(CFG)
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    fkey, fnokey = KT.parse_form('k2-rel01-key'), KT.parse_form('k2-rel01')
    radius = float(cfg.hash_radius)
    for part in ('tune', 'report'):
        for st in (0, 3):
            Qs = queries(part, [st], V['d_harris05_d5k_ow4_z19'], float(run.get('height', 80.0)),
                         run.get('height_source', 'nominal'), with_dir=True)[st]
            nq = nc = nt = ntup = 0
            same = True
            for r in Qs:
                nan = ~np.isfinite(r['qdir'])
                a = KT.query_side(r['q'], r['qdir'], fkey, cfg)     # the fixed form
                b = KT.query_side(r['q'], r['qdir'], fnokey, cfg)   # same tuples and numbers, NaN tuples kept
                bad = ~np.isfinite(b['dn']).all(1)
                ntup += len(b['idx'])
                if nan.any():
                    nq += 1
                    nc += int(nan.sum())
                    nt += int(bad.sum())
                k = ~bad
                key_b = KT.key_numbers(b['geo'][k], b['dn'][k], fkey, radius)
                same &= (np.array_equal(a['idx'], b['idx'][k]) and np.array_equal(a['ti'], b['ti'][k])
                         and np.array_equal(a['geo'], b['geo'][k]) and np.array_equal(a['dn'], b['dn'][k], equal_nan=True)
                         and np.array_equal(a['key'][:k.sum()], key_b) and a['sets'] == b['sets'])
                if any(j in set(np.flatnonzero(nan).tolist()) for j in a['idx'].reshape(-1).tolist()):
                    same = False                               # a kept tuple with a NaN corner
            print(f'{part} s{st}: {len(Qs)} queries; {nq} with a corner without direction ({nc} corners); pair tuples '
                  f'{ntup}, with such a corner {nt}; other tuples unchanged by the fix: {same}', flush=True)


def map_counts():
    cfg, _ = load_config(CFG)
    f, fnokey = KT.parse_form('k2-rel01-key'), KT.parse_form('k2-rel01')
    radius = float(cfg.hash_radius)
    md = PC.map_dir(MAP, 24800.0, 5000.0, 400.0, cfg) + '_o200'
    for p in range(100):
        z = np.load(f'{md}/{p:04d}.npz')
        x, ids = z['x'], z['gid']
        mdir = np.asarray(PC.piece_dirs(x, MAP, 24800.0, MAPDIR), np.float64)
        n_nan = int(np.isnan(mdir).sum())
        if not n_nan and p not in (44, 45):
            continue
        ov = float(z['overlap']) if 'overlap' in z.files else 0.0
        own = (np.asarray(z['c0'], np.float64) - ov, np.asarray(z['c1'], np.float64) + ov)
        old = KT.map_side(x, mdir, fnokey, cfg, own=own, ids=ids)            # the tuples before the fix (no stop list)
        key_old = KT.key_numbers(old['geo'].astype(np.float64), old['dn'].astype(np.float64), f, radius)
        bad = ~np.isfinite(key_old).all(1)
        _, n_old = cell_occupancy(key_old, 2 * radius)
        _, n_new = cell_occupancy(key_old[~bad], 2 * radius)
        info = json.loads(str(np.load(f'{STORED}/{p:04d}.npz')['info']))       # the stored tune run (before the fix)
        new = KT.map_side(x, mdir, f, cfg, own=own, ids=ids, select=dict(rule='cap_random', drop=0.2))
        lo = np.min(key_old, 0)
        print(f'piece {p}: {len(x)} corners, {n_nan} without direction; pair rows {len(key_old)} (both orderings, '
              f'no stop list), with a NaN key {int(bad.sum())}; key columns min {np.round(lo, 2).tolist()}; cells of '
              f'the stop list: largest {n_old.max()} with the NaN rows, {n_new.max()} without; stop-list limit before '
              f'the fix {info["select"]["limit"]} (stored run, {info["n_tuples"]} rows), after '
              f'{new["info"]["select"]["limit"]} ({len(new["T"])} rows)', flush=True)


if __name__ == '__main__':
    {'queries': query_counts, 'map': map_counts}[sys.argv[1]]()
