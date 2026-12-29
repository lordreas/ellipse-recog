"""Key ablation with the final design (docs/key_ablation_final.md): queries and map-only steps on the key engine of
scripts/key_ablation (PyTorch path) with the object count o of the third test, and the astrometry quad keys.
Ground truth: only in the evaluation hook after each call (right candidates); it never reaches ``KeyMethod.localize``.

  run_final.py kappa  --qset Q                          scale of the astrometry keys (rule: median span of own quads)
  run_final.py null   --qset Q --variant V              map-only step of the own map (every view; obj stored)
  run_final.py run    --qset Q --steps own,100,x100 --variant V
  run_final.py oracle --qset Q --variant V              share of query tuples whose true partner tuple is in the table

Variant: <key>_t<take>_r<radius>_c<read cap>, key in pair, tri3, tri5, sides, quad, astro4, astro5.
Outputs (C.BIG = KA_BIG): runs/<qset>/<step>/<variant>.jsonl (+ .meta.json), null/<qset>_<variant>.npz, kappa.json,
keep/ (rows that the stop list keeps, per joint-map part, for the 4-point keys whose part tables are not stored).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'key_ablation'))
import common as C  # noqa: E402
import keys as KY  # noqa: E402
import maps as MP  # noqa: E402

KEYS = '|'.join(KY.KEYS)


def parse_variant(v):
    m = re.fullmatch(rf'({KEYS})_t(\d+)_r([0-9.]+)_c(\d+)', v)
    if not m:
        raise ValueError(v)
    return m.group(1), int(m.group(2)), float(m.group(3)), int(m.group(4))


# ---- scale of the astrometry keys -----------------------------------------------------------------------------------
def kappa(qs, take=8):
    """kappa = L_med / sqrt(2): L_med = median horizontal |AB| (largest pair) of the 4-point tuples of the own map
    (the enumeration of the map views, before the stop list). Fixed per query set before any astrometry run; the joint
    maps of the set use the same value."""
    f = C.BIG / 'kappa.json'
    d = json.loads(f.read_text()) if f.exists() else {}
    if qs not in d:
        from ellipse_recog.landmarks.map import LandmarkMap
        ecfg = C.ecfg_and_rule(qs)[0]
        wd = C.map_dir(qs, 'own')
        e = np.asarray(MP.enumerate_map(wd, 4, take, ecfg))
        x = np.asarray(LandmarkMap.load(wd / 'landmarks.npz').xyz, np.float64)
        L = []
        for a in range(0, len(e), 1 << 20):
            P = x[e[a:a + (1 << 20)].astype(np.int64)][..., :2]
            L.append(np.sqrt(((P[:, :, None] - P[:, None]) ** 2).sum(-1)).max((1, 2)))
        L = np.concatenate(L)
        d[qs] = dict(L_med=float(np.median(L)), kappa=float(np.median(L) / math.sqrt(2)), quads=int(len(L)))
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(d, indent=1))
    return d[qs]['kappa']


def setup(qs, key):
    if key.startswith('astro'):
        KY.ASTRO_KAPPA['value'] = kappa(qs)


# ---- map tables ------------------------------------------------------------------------------------------------------
def keep_path(wd, key, take, radius):
    k = f'_k{KY.ASTRO_KAPPA["value"]:.4f}' if key.startswith('astro') else ''
    return C.BIG / 'keep' / f'{MP.name_of(wd)}_{key}{k}_t{take}_r{radius:g}.npz'


def part_table(wd, key, take, radius, ecfg, chunk=1 << 21):
    """Table of one joint-map part for a 4-point key without writing the table: the enumeration (cached) and the rows
    the stop list keeps (cached, 4 bytes per kept tuple); canonical order and descriptor computed at each load (the
    same values as ``maps.build_table``)."""
    from ellipse_recog.core.tuples import select_map_tuples
    from ellipse_recog.landmarks.map import LandmarkMap
    n = KY.npoints(key)
    pool = MP.enumerate_map(wd, n, take, ecfg)
    x = np.asarray(LandmarkMap.load(wd / 'landmarks.npz').xyz, np.float64)
    kp = keep_path(wd, key, take, radius)

    def canon(rows):
        hs, ts = [], []
        for s in range(0, len(rows), chunk):
            tt = np.asarray(pool[rows[s:s + chunk]], np.int64)
            h, order, valid = KY.canonical(key, x[tt])
            assert valid.all()
            hs.append(h.astype(np.float32))
            ts.append(np.take_along_axis(tt, order, axis=1).astype(np.int32))
        if not hs:
            return np.zeros((0, n), np.int32), np.zeros((0, KY.width(key)), np.float32)
        return np.concatenate(ts), np.concatenate(hs)
    if kp.exists():
        return canon(read_keep(kp))
    hs, ts, idx = [], [], []
    for s in range(0, len(pool), chunk):
        tt = np.asarray(pool[s:s + chunk], np.int64)
        h, order, valid = KY.canonical(key, x[tt])
        hs.append(h[valid])
        ts.append(np.take_along_axis(tt, order, axis=1)[valid])
        idx.append(np.flatnonzero(valid) + s)
    tup, h, idx = np.concatenate(ts), np.concatenate(hs), np.concatenate(idx)
    rows, _ = select_map_tuples(tup, h, dict(rule='cap_random', drop=0.2), radius)
    keep = idx[rows].astype(np.int64)
    kp.parent.mkdir(parents=True, exist_ok=True)
    mask = np.zeros(len(pool), bool)
    mask[keep] = True
    assert np.all(np.diff(keep) > 0)          # the stop list returns sorted rows: the mask gives the same order
    tmp = kp.with_name(kp.stem + '.tmp.npz')
    np.savez(tmp, bits=np.packbits(mask), n=len(pool), kept=len(keep))
    tmp.replace(kp)
    return tup[rows].astype(np.int32), h[rows].astype(np.float32)


def read_keep(kp):
    """Rows of the enumeration that the stop list keeps (stored as one bit per enumerated tuple)."""
    z = np.load(kp)
    return np.flatnonzero(np.unpackbits(z['bits'], count=int(z['n'])).astype(bool))


def load(qs, step, variant, log=print):
    """KeyMethod of a variant on the map of a step (own map, own + parts, or parts only). 4-point keys: the table is
    put together on the host and the GPU holds one sorted copy (as docs/key_ablation.md 4.5)."""
    import torch
    from ellipse_recog.landmarks.map import LandmarkMap
    from engine import KeyEngine, KeyMethod
    key, take, radius, cap = parse_variant(variant)
    setup(qs, key)
    ecfg, rule, _ = C.ecfg_and_rule(qs)
    t0 = time.perf_counter()
    bl = MP.blocks(qs, step)
    own = C.map_dir(qs, 'own')
    lm = LandmarkMap.load(C.map_dir(qs, step) / 'landmarks.npz')
    n, w = KY.KEYS[key]
    host = n == 4
    parts, off, M = [], 0, 0
    for wd in bl:                                    # pass 1: sizes (tables built where missing)
        nl = len(np.load(wd / 'landmarks.npz', mmap_mode='r')['xyz'])
        stored = n < 4 or wd == own
        if stored:
            if not MP.table_path(wd, key, take, radius).exists():
                MP.build_table(wd, key, take, radius, ecfg)
            kept = json.loads(str(np.load(MP.table_path(wd, key, take, radius))['info']))['kept']
        else:
            if not keep_path(wd, key, take, radius).exists():
                part_table(wd, key, take, radius, ecfg)
            kept = int(np.load(keep_path(wd, key, take, radius))['kept'])
        parts.append((off, wd, kept, stored))
        off += nl
        M += kept
    if off != len(lm.xyz):
        raise SystemExit(f'blocks hold {off} landmarks, the map {len(lm.xyz)}')
    if host:
        tup = np.empty((M, n), np.int32)
        h32 = np.empty((M, w), np.float32)
    else:
        tup = torch.empty((M, n), dtype=torch.int32, device='cuda')
        h32 = torch.empty((M, w), dtype=torch.float32, device='cuda')
    a = 0
    for o, wd, kept, stored in parts:                # pass 2: one block in memory at a time
        if stored:
            z = np.load(MP.table_path(wd, key, take, radius))
            t, h = z['tuples'], z['h']
        else:
            t, h = part_table(wd, key, take, radius, ecfg)
        assert len(t) == kept, (wd, len(t), kept)
        for c0 in range(0, len(t), 1 << 22):
            tt = t[c0:c0 + (1 << 22)]
            hh = np.asarray(h[c0:c0 + (1 << 22)], np.float32)
            if host:
                tup[a + c0:a + c0 + len(tt)] = tt.astype(np.int64) + o
                h32[a + c0:a + c0 + len(tt)] = hh
            else:
                tup[a + c0:a + c0 + len(tt)] = torch.as_tensor(tt.astype(np.int64) + o, device='cuda').int()
                h32[a + c0:a + c0 + len(tt)] = torch.as_tensor(hh, device='cuda')
        a += len(t)
        del t, h
    t1 = time.perf_counter()
    eng = KeyEngine(lm.xyz, tup, h32, key, ecfg, radius, cap, take)
    del h32, tup
    torch.cuda.empty_cache()
    info = dict(qset=qs, step=step, variant=variant, key=key, take=take, radius=radius, cap=cap, map_tuples=int(M),
                landmarks=int(len(lm.xyz)), blocks=len(bl), sub_cells=int(eng.grid.nsub),
                table_bytes=int(eng.table_bytes()), bytes_per_tuple=eng.table_bytes() / max(M, 1),
                load_s=t1 - t0, grid_s=eng.grid_s, gpu_alloc_gb=torch.cuda.memory_allocated() / 1e9,
                kappa=KY.ASTRO_KAPPA['value'] if key.startswith('astro') else None)
    log(json.dumps(info))
    return KeyMethod(eng, lm, rule), info


# ---- queries ---------------------------------------------------------------------------------------------------------
def yaw_of(R):
    return math.atan2(R[1, 0], R[0, 0])


def row_of(f, o, truth=None, eng=None):
    res = o['res']
    r = dict(frame=int(f), wall_s=o['wall_s'],
             counts={k: int(res.get(k, 0)) for k in ('tuples', 'probes', 'candidates', 'fits', 'groups', 'capped')},
             est=None if 'est' not in o else [float(v) for v in o['est'].ravel()],
             lm_score=o.get('lm_score'), lm_pick=o.get('lm_pick'), lm_margin=o.get('lm_margin'),
             lm_obj=o.get('lm_obj'))
    if res.get('groups'):
        od = np.asarray(o['lm_order'])
        r['g_count'] = res['count'][od].astype(int).tolist()
        r['g_votes'] = res['votes'][od].astype(int).tolist()
    if truth is not None and eng is not None and eng.last is not None:     # evaluation, after the call
        import torch
        T = truth
        tt = torch.as_tensor(T[:3, 3], dtype=torch.float32, device='cuda')
        dy = torch.remainder(eng.last['yaw'] - float(yaw_of(T[:3, :3])) + math.pi, 2 * math.pi) - math.pi
        ok = ((eng.last['t'] - tt).norm(dim=1) <= 2.0) & (dy.abs() <= math.radians(5.0))
        r['right'] = dict(cand=int(ok.sum()), cand_gate=int((ok & eng.last['gate']).sum()))
    return r


def cmd_run(a):
    import gc
    import torch
    frames, lms = C.queries(a.qset)
    T, dist = C.truth(a.qset)                            # evaluation only (after each call)
    for step in a.steps.split(','):
        out = C.BIG / 'runs' / a.qset / step / f'{a.variant}.jsonl'
        if out.exists():
            print(f'{out} exists')
            continue
        meth, info = load(a.qset, step, a.variant)
        meth.e.keep_last = not step.startswith('x')
        x0 = np.asarray(lms[0].xyz, np.float64)
        meth.localize(x0, getattr(lms[0], 'tag', None))  # warm-up
        torch.cuda.reset_peak_memory_stats()
        rows = []
        t0 = time.perf_counter()
        for k, (f, lm) in enumerate(zip(frames, lms)):
            x = np.asarray(lm.xyz, np.float64)
            o = meth.localize(x, getattr(lm, 'tag', None))
            rows.append(row_of(f, o, None if step.startswith('x') else T[k], meth.e))
            if (k + 1) % 250 == 0:
                print(f'  {k + 1} queries, {time.perf_counter() - t0:.0f} s', flush=True)
        info.update(queries=len(rows), run_s=time.perf_counter() - t0,
                    gpu_peak_gb=torch.cuda.max_memory_allocated() / 1e9)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix('.tmp')
        tmp.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        tmp.replace(out)
        out.with_suffix('.meta.json').write_text(json.dumps(info))
        print(f'{a.qset} {step} {a.variant}: {len(rows)} queries, median '
              f'{1e3 * np.median([r["wall_s"] for r in rows]):.1f} ms, {time.perf_counter() - t0:.0f} s', flush=True)
        del meth
        gc.collect()
        torch.cuda.empty_cache()


def cmd_null(a):
    """Map-only step (frozen form: every view of the own map with >= 10 landmarks as a query; the first 50 hypotheses
    in decision order with their count and object count)."""
    import place_bg as PB
    out = C.BIG / 'null' / f'{a.qset}_{a.variant}.npz'
    if out.exists():
        print(f'{out} exists')
        return
    wd = C.map_dir(a.qset, 'own')
    meth, info = load(a.qset, 'own', a.variant)
    z, V = PB.views(wd)
    rows = []
    t0 = time.perf_counter()
    for j, (idx, T) in enumerate(V):
        if len(idx) < 10:
            continue
        x = ((z['xyz'][idx].astype(np.float64) - T[:3, 3]) @ T[:3, :3]).astype(np.float32).astype(np.float64)
        tg = z['tag'][idx].astype(np.int8) if 'tag' in z.files else None
        o = meth.localize(x, tg, all_scores=True)
        if 'all_score' not in o:
            continue
        od = o['all_order'][:50]
        rows.append(dict(view=j, n=len(idx), pos=T[:3, 3].copy(), score=np.asarray(o['all_score'][:50], float),
                         obj=np.asarray(o['all_obj'][:50], float), t=o['res']['t'][od]))
    dt = time.perf_counter() - t0
    k = 50

    def pad(key):
        return np.array([np.pad(r[key], (0, k - len(r[key])), constant_values=np.nan) for r in rows]).reshape(-1, k)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, n_views=len(V), view=np.array([r['view'] for r in rows], int),
             n=np.array([r['n'] for r in rows], int), pos=np.array([r['pos'] for r in rows]).reshape(-1, 3),
             score=pad('score'), obj=pad('obj'),
             t=np.array([np.pad(r['t'], ((0, k - len(r['t'])), (0, 0)), constant_values=np.nan)
                         for r in rows]).reshape(-1, k, 3),
             kf=z['keyframes'][:, :3, 3], seconds=dt, info=json.dumps(info))
    print(f'null {a.qset} {a.variant}: {len(rows)} views in {dt:.0f} s', flush=True)


def cmd_oracle(a):
    """ORACLE (ground truth; evaluation only): the stored oracle of scripts/key_ablation/run.py for any key."""
    import run as R0
    key = parse_variant(a.variant)[0]
    setup(a.qset, key)
    R0.parse_variant = parse_variant
    R0.cmd_oracle(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['kappa', 'run', 'null', 'oracle'])
    ap.add_argument('--qset', default='k13')
    ap.add_argument('--steps', default='own')
    ap.add_argument('--variant', default='tri5_t8_r0.8_c256')
    a = ap.parse_args()
    if a.cmd == 'kappa':
        print(a.qset, kappa(a.qset))
        return
    {'run': cmd_run, 'null': cmd_null, 'oracle': cmd_oracle}[a.cmd](a)


if __name__ == '__main__':
    main()
