"""Identity check of the map tools with the default map (AMtown, ``aerial/mapdef.py``): the products are made again
into a scratch folder (the stored files are only read) and compared value for value with the stored AMtown files.

    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/aerial/maps_identity.py --out <scratch> \
        [--chunks 40] [--full] [--codes]

1. corner chunks (front-end ``bigmap_frontend.process_chunk``) of harris05_d5k, harris05_d5k_ow4, harris05_d12k_ow4;
2. folder names of the stored piece sets (``pieces.map_dir`` with the default map);
3. box landmarks of the 100 km2 box (h5000) from the stored chunks, and piece 0 of its 4 pieces from them;
4. one piece of the 2,460 km2 pieces with 200 m overlap (5,000 and 12,000 corners per km2) from the stored landmarks;
5. the count set of each such piece (``pieces.piece_count_set``) against the stored count-set file;
6. ``--full``: box landmarks of the 2,460 km2 box (h24800) and the whole count-set file (reads 171,000 chunk files);
7. ``--codes``: the 32-byte codes of two blocks of 512 m (processor, as the stored store) against the stored rows.
Output: <out>/identity.json and the log. Exit 1 if a product differs.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bigmap_frontend as B  # noqa: E402

from ellipse_recog.aerial import mapdef as MD  # noqa: E402
from ellipse_recog.aerial import pieces as PC  # noqa: E402

DETS = ('harris05_d5k', 'harris05_d5k_ow4', 'harris05_d12k_ow4')
LATER = ('pol', 'bis', 'qpol')    # fields that ``orientations`` returns since commit fcff4b7 (2026-11-23 21:00)
P5 = 'big_d_harris05_d5k_z19_h24800_s5000_m400_af3cef3977e6_o200'
P12 = 'big_d_harris05_d12k_ow4_z19_h24800_s5000_m400_2379da567524_o200'
P5_100 = 'big_d_harris05_d5k_z19_h5000_s5000_m400_ee2f36efb729'
CFG = 'configs/aerial/standard/single.toml'


def same_npz(a_path, b_path, allow_missing=()):
    """(equal, note): every array of the stored file b equals the one of a (dtype, shape, values; NaN = NaN); a
    may have the fields ``allow_missing`` that b lacks."""
    a, b = np.load(a_path), np.load(b_path)
    ka, kb = set(a.files), set(b.files)
    extra = ka - kb
    if kb - ka or (extra - set(allow_missing)):
        return False, f'keys differ: new only {sorted(extra)}, stored only {sorted(kb - ka)}'
    for k in sorted(kb):
        x, y = a[k], b[k]
        if x.dtype != y.dtype or x.shape != y.shape:
            return False, f'{k}: {x.dtype}{x.shape} against {y.dtype}{y.shape}'
        eq = np.array_equal(x, y, equal_nan=True) if x.dtype.kind in 'fc' else np.array_equal(x, y)
        if not eq:
            return False, f'{k}: values differ'
    return True, ('stored file lacks ' + ', '.join(sorted(extra))) if extra else ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--chunks', type=int, default=40)
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--codes', action='store_true')
    ap.add_argument('--piece', type=int, default=44, help='piece of the 2,460 km2 sets (44: the flight area)')
    a = ap.parse_args()
    AM = MD.AMTOWN
    sc = a.out
    os.makedirs(sc, exist_ok=True)
    # the AMtown map with the stored chunks as input and every other product folder in the scratch folder
    md_in = dataclasses.replace(AM, pieces=f'{sc}/pieces', g2=f'{sc}/g2', desc=f'{sc}/desc')
    md_fe = AM.with_dirs(sc)                           # front-end output into the scratch folder
    rep, ok_all = {}, True
    t0 = time.time()

    def log(s):
        print(f'[{time.time() - t0:7.1f} s] {s}', flush=True)

    # 1. corner chunks -----------------------------------------------------------------------------------------------
    for d in DETS:
        os.makedirs(f'{md_fe.bigmap}/{d}', exist_ok=True)
    cl = AM.chunk_list(24800.0)
    rng = np.random.default_rng(0)
    pick = [cl[0]] + [cl[k] for k in sorted(rng.choice(len(cl), a.chunks - 1, replace=False))]
    cache = md_fe.cache(size=256)
    res = {d: [0, 0, 0] for d in DETS}                # equal, differ, equal but stored lacks the later fields
    notes = []
    for (i, j) in pick:
        B.process_chunk(md_fe, cache, i, j, DETS, skip_done=False)
        for d in DETS:
            eq, note = same_npz(f'{md_fe.bigmap}/{d}/{i}_{j}.npz', f'{AM.bigmap}/{d}/{i}_{j}.npz', LATER)
            res[d][0 if eq and not note else (2 if eq else 1)] += 1
            if not eq:
                notes.append(f'{d} {i}_{j}: {note}')
    # the stored harris05_d5k_ow4 chunks (2026-11-23 20:07) predate the fields pol, bis, qpol of ``orientations``
    rep['chunks'] = dict(n=len(pick), per_detector={d: dict(equal=v[0], equal_stored_lacks_later_fields=v[2],
                                                            differ=v[1]) for d, v in res.items()}, notes=notes[:20])
    ok_all &= all(v[1] == 0 for v in res.values())
    log(f'1. chunks: {rep["chunks"]["per_detector"]}')

    # 2. names of the stored piece folders ---------------------------------------------------------------------------
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from run import load_config
    cfg, _ = load_config(CFG)
    names = {P5: PC.map_dir('big_d_harris05_d5k_z19', 24800.0, 5000.0, 400.0, cfg) + '_o200',
             P12: PC.map_dir('big_d_harris05_d12k_ow4_z19', 24800.0, 5000.0, 400.0, cfg) + '_o200',
             P5_100: PC.map_dir('big_d_harris05_d5k_z19', 5000.0, 5000.0, 400.0, cfg)}
    rep['names'] = {k: os.path.basename(v) == k and os.path.isdir(v) for k, v in names.items()}
    ok_all &= all(rep['names'].values())
    log(f'2. piece folder names: {rep["names"]}')

    # 3. landmarks of the 100 km2 box and its piece 0 ------------------------------------------------------------------
    x = PC.box_landmarks('big_d_harris05_d5k_z19', 5000.0, md_in)
    y = np.load(f'{AM.pieces}/landmarks_big_d_harris05_d5k_z19_h5000.npy')
    rep['landmarks_h5000'] = dict(n=len(x), equal=bool(x.shape == y.shape and np.array_equal(x, y)))
    ok_all &= rep['landmarks_h5000']['equal']
    lo, hi = PC.box_of('big_d_harris05_d5k_z19', 5000.0)
    grid = PC.PieceGrid(lo, hi, 5000.0)
    x3 = PC.lift(x)
    pid = grid.index(x3)
    os.makedirs(f'{sc}/pieces/p100', exist_ok=True)
    tp = time.time()
    PC.build_piece(x3, grid, pid, 0, cfg, 400.0, f'{sc}/pieces/p100/0000.npz', log=log)
    # the stored file (2026-11-23 20:14) predates the field 'overlap' of the piece files (commit 0726e54, 20:44)
    eq, note = same_npz(f'{sc}/pieces/p100/0000.npz', f'{AM.pieces}/{P5_100}/0000.npz', ('overlap',))
    rep['piece_h5000_0'] = dict(equal=eq, note=note, build_s=round(time.time() - tp, 1))
    ok_all &= eq
    log(f'3. landmarks h5000 {rep["landmarks_h5000"]}, piece 0 of 4: {rep["piece_h5000_0"]}')

    # 4. one piece of each 2,460 km2 set (stored landmarks), 5. its count set ------------------------------------------
    for tag, mname, folder in (('d5k', 'big_d_harris05_d5k_z19', P5), ('d12k', 'big_d_harris05_d12k_ow4_z19', P12)):
        xs = np.load(f'{AM.pieces}/landmarks_{mname}_h24800.npy')
        lo, hi = PC.box_of(mname, 24800.0)
        grid = PC.PieceGrid(lo, hi, 5000.0)
        x3 = PC.lift(xs)
        pid = grid.index(x3)
        os.makedirs(f'{sc}/pieces/{tag}', exist_ok=True)
        dst = f'{sc}/pieces/{tag}/{a.piece:04d}.npz'
        tp = time.time()
        PC.build_piece(x3, grid, pid, a.piece, cfg, 400.0, dst, log=log, overlap=200.0)
        eq, note = same_npz(dst, f'{AM.pieces}/{folder}/{a.piece:04d}.npz')
        rep[f'piece_h24800_o200_{tag}_{a.piece}'] = dict(equal=eq, note=note, build_s=round(time.time() - tp, 1))
        ok_all &= eq
        log(f'4. piece {a.piece} of {folder}: {eq} {note}')
        del xs, x3, pid
    z = np.load(f'{AM.pieces}/{P5}/{a.piece:04d}.npz')
    cnt = PC.piece_count_set(z['c0'], z['c1'], 400.0, 24800.0, 'd_harris05_d12k_ow4_z19')
    cs = np.load(f'{AM.g2}/countset_harris05_d12k_ow4_h24800.npz')
    w0, w1 = z['c0'] - 400.0, z['c1'] + 400.0
    k = (cs['x'][:, 0] >= w0[0]) & (cs['x'][:, 0] < w1[0]) & (cs['x'][:, 1] >= w0[1]) & (cs['x'][:, 1] < w1[1])
    o1 = np.lexsort((cnt[0][:, 1], cnt[0][:, 0]))
    o2 = np.lexsort((cs['x'][k][:, 1], cs['x'][k][:, 0]))
    eq = bool(len(o1) == len(o2) and np.array_equal(cnt[0][o1], cs['x'][k][o2]) and
              np.array_equal(cnt[1][o1].astype(np.float32), cs['d'][k][o2], equal_nan=True))
    rep[f'count_set_piece_{a.piece}'] = dict(n=len(o1), equal_to_stored_count_set=eq)
    ok_all &= eq
    log(f'5. count set of piece {a.piece}: {rep[f"count_set_piece_{a.piece}"]}')

    # 6. full box ----------------------------------------------------------------------------------------------------------
    if a.full:
        from ellipse_recog.aerial.check2 import build_count_set
        x = PC.box_landmarks('big_d_harris05_d5k_z19', 24800.0, md_in)
        y = np.load(f'{AM.pieces}/landmarks_big_d_harris05_d5k_z19_h24800.npy')
        rep['landmarks_h24800'] = dict(n=len(x), equal=bool(x.shape == y.shape and np.array_equal(x, y)))
        ok_all &= rep['landmarks_h24800']['equal']
        log(f'6. landmarks h24800: {rep["landmarks_h24800"]}')
        os.makedirs(md_in.g2, exist_ok=True)
        p = build_count_set('harris05_d12k_ow4', 24800.0, f'{md_in.g2}/countset_harris05_d12k_ow4_h24800.npz',
                            threads=4, area=md_in)
        eq, note = same_npz(p, f'{AM.g2}/countset_harris05_d12k_ow4_h24800.npz')
        rep['count_set_h24800'] = dict(equal=eq, note=note)
        ok_all &= eq
        log(f'6. count set h24800: {rep["count_set_h24800"]}')

    # 7. codes of two blocks -----------------------------------------------------------------------------------------------
    if a.codes:
        import ds_mapdesc as DM
        blocks = [(48, 48), (20, 70)]                  # the flight area and a block 14 km away
        g = DM.build_map(24800.0, 1, md_in, blocks=blocks)
        for name in g.sets:
            xs = np.asarray(g.landmarks(name), np.float64)
            ij = np.floor((xs - g.glo) / DM.BLOCK).astype(np.int64)
            rows = np.flatnonzero(np.any([(ij[:, 0] == b[0]) & (ij[:, 1] == b[1]) for b in blocks], 0))
            new = np.load(g.out[name], mmap_mode='r')[rows]
            old = np.load(f'{AM.desc}/map/sp50_m32_{name}.npy', mmap_mode='r')[rows]
            nd = int((new != old).any(1).sum())
            rep[f'codes_{name}'] = dict(rows=len(rows), rows_differ=nd, max_abs=int(np.abs(
                new.astype(int) - old.astype(int)).max()) if len(rows) else 0)
            ok_all &= nd == 0
            log(f'7. codes {name}: {rep[f"codes_{name}"]}')
    rep['all_equal'] = bool(ok_all)
    json.dump(rep, open(f'{sc}/identity.json', 'w'), indent=1)
    log(f'identity: {"ALL EQUAL" if ok_all else "DIFFERENCES"} -> {sc}/identity.json')
    sys.exit(0 if ok_all else 1)


if __name__ == '__main__':
    main()
