"""Runs of the key ablation (docs/key_ablation.md). Ground truth: only in the evaluation hook after each call
(right candidates) and in ``oracle``; it never reaches ``KeyMethod.localize``.

  run.py null   --qset Q --variant V            map-only step of the own map (all views; thresholds of the map rule)
  run.py run    --qset Q --step S --variant V   queries (S = own, 100, x100); full rows with every hypothesis
  run.py oracle --qset Q --variant V            share of query tuples with a right map tuple, q per data set

Variant name: <key>_t<take>_r<radius>_c<read cap> (read cap 0 = none), e.g. tri5_t8_r0.8_c256 (the final design).
Outputs: rows on C.BIG/runs/<qset>/<step>/<variant>.jsonl, map-only files on C.BIG/null/<qset>_<variant>.npz.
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
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import keys as KY  # noqa: E402
import maps as MP  # noqa: E402


def parse_variant(v):
    m = re.fullmatch(r'(pair|tri3|tri5|sides|quad)_t(\d+)_r([0-9.]+)_c(\d+)', v)
    if not m:
        raise ValueError(v)
    return m.group(1), int(m.group(2)), float(m.group(3)), int(m.group(4))


def load(qs, step, variant, log=print):
    """KeyMethod of a variant on the map of a step (own map, or own + parts, or parts only)."""
    import torch
    from ellipse_recog.landmarks.map import LandmarkMap
    from engine import KeyEngine, KeyMethod
    key, take, radius, cap = parse_variant(variant)
    ecfg, rule, _ = C.ecfg_and_rule(qs)
    t0 = time.perf_counter()
    bl = MP.blocks(qs, step)
    lm = LandmarkMap.load(C.map_dir(qs, step) / 'landmarks.npz')
    blocks, off, M = [], 0, 0
    for wd in bl:                         # pass 1: build missing tables, count (the arrays are not kept)
        nl = len(np.load(wd / 'landmarks.npz', mmap_mode='r')['xyz'])
        if not MP.table_path(wd, key, take, radius).exists():
            MP.build_table(wd, key, take, radius, ecfg)
        kept = json.loads(str(np.load(MP.table_path(wd, key, take, radius))['info']))['kept']
        blocks.append((off, wd, kept))
        off += nl
        M += kept
    if off != len(lm.xyz):
        raise SystemExit(f'blocks hold {off} landmarks, the map {len(lm.xyz)}')
    n, w = KY.KEYS[key]
    host = key == 'quad'          # quads: the table is put together on the host, the GPU holds only the sorted copy
    if host:
        tup = np.empty((M, n), np.int32)
        h32 = np.empty((M, w), np.float32)
    else:
        tup = torch.empty((M, n), dtype=torch.int32, device='cuda')
        h32 = torch.empty((M, w), dtype=torch.float32, device='cuda')
    a = 0
    for o, wd, kept in blocks:            # pass 2: one block in memory at a time
        z = np.load(MP.table_path(wd, key, take, radius))
        t, h = z['tuples'], z['h']
        assert len(t) == kept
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
        del z, t, h
    t1 = time.perf_counter()
    eng = KeyEngine(lm.xyz, tup, h32, key, ecfg, radius, cap, take)
    del h32, tup
    torch.cuda.empty_cache()
    info = dict(qset=qs, step=step, variant=variant, key=key, take=take, radius=radius, cap=cap, map_tuples=int(M),
                landmarks=int(len(lm.xyz)), blocks=len(bl), sub_cells=int(eng.grid.nsub),
                table_bytes=int(eng.table_bytes()), bytes_per_tuple=eng.table_bytes() / max(M, 1),
                load_s=t1 - t0, grid_s=eng.grid_s, gpu_alloc_gb=torch.cuda.memory_allocated() / 1e9)
    log(json.dumps(info))
    return KeyMethod(eng, lm, rule), info


def yaw_of(R):
    return math.atan2(R[1, 0], R[0, 0])


def row_of(f, o, truth=None, eng=None):
    """Stored row of one query (all hypotheses in decision order, excess counts of all of them)."""
    res = o['res']
    r = dict(frame=int(f), wall_s=o['wall_s'],
             counts={k: int(res.get(k, 0)) for k in ('tuples', 'probes', 'candidates', 'fits', 'groups', 'capped')},
             est=None if 'est' not in o else [float(v) for v in o['est'].ravel()],
             lm_score=o.get('lm_score'), lm_pick=o.get('lm_pick'), lm_margin=o.get('lm_margin'))
    if res.get('groups'):
        od = o['all_order']
        r['hyp'] = dict(t=np.round(res['t'][od], 3).tolist(),
                        yaw=[round(yaw_of(R), 5) for R in res['R'][od]],
                        votes=res['votes'][od].tolist(), count=res['count'][od].tolist(),
                        excess=[round(float(v), 4) for v in o['all_score']])
    if truth is not None and eng is not None and eng.last is not None:
        import torch
        T = truth
        tt = torch.as_tensor(T[:3, 3], dtype=torch.float32, device='cuda')
        dy = torch.remainder(eng.last['yaw'] - float(yaw_of(T[:3, :3])) + math.pi, 2 * math.pi) - math.pi
        ok = ((eng.last['t'] - tt).norm(dim=1) <= 2.0) & (dy.abs() <= math.radians(5.0))
        r['right'] = dict(cand=int(ok.sum()), cand_gate=int((ok & eng.last['gate']).sum()),
                          qtuples=int(torch.unique(eng.last['qtuple'][ok]).numel()) if bool(ok.any()) else 0)
    return r


def cmd_run(a):
    import torch
    out = C.BIG / 'runs' / a.qset / a.step / f'{a.variant}.jsonl'
    if out.exists():
        print(f'{out} exists')
        return
    frames, lms = C.queries(a.qset)
    T, dist = C.truth(a.qset)                           # evaluation only (after each call)
    meth, info = load(a.qset, a.step, a.variant)
    meth.e.keep_last = True
    x0 = np.asarray(lms[0].xyz, np.float64)
    meth.localize(x0, getattr(lms[0], 'tag', None))     # warm-up
    torch.cuda.reset_peak_memory_stats()
    rows = []
    t0 = time.perf_counter()
    for k, (f, lm) in enumerate(zip(frames, lms)):
        x = np.asarray(lm.xyz, np.float64)
        o = meth.localize(x, getattr(lm, 'tag', None), all_scores=True)
        rows.append(row_of(f, o, None if a.step.startswith('x') else T[k], meth.e))
        if (k + 1) % 250 == 0:
            print(f'  {k + 1} queries, {time.perf_counter() - t0:.0f} s', flush=True)
    info.update(queries=len(rows), run_s=time.perf_counter() - t0, gpu_peak_gb=torch.cuda.max_memory_allocated() / 1e9)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    with open(tmp, 'w') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')
    tmp.replace(out)
    out.with_suffix('.meta.json').write_text(json.dumps(info))
    print(f'{a.qset} {a.step} {a.variant}: {len(rows)} queries, median {1e3 * np.median([r["wall_s"] for r in rows]):.1f} '
          f'ms, {time.perf_counter() - t0:.0f} s', flush=True)


def cmd_null(a):
    """Map-only step (frozen form: every view of the own map with >= 10 landmarks as a query, all hypotheses scored)."""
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
        od = o['all_order'][:50]                    # the first 50 hypotheses in decision order (frozen top 50)
        rows.append(dict(view=j, n=len(idx), pos=T[:3, 3].copy(), score=np.asarray(o['all_score'][:50], float),
                         t=o['res']['t'][od]))
    dt = time.perf_counter() - t0
    k = 50
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, n_views=len(V), view=np.array([r['view'] for r in rows], int),
             n=np.array([r['n'] for r in rows], int), pos=np.array([r['pos'] for r in rows]).reshape(-1, 3),
             score=np.array([np.pad(r['score'], (0, k - len(r['score'])), constant_values=np.nan)
                             for r in rows]).reshape(-1, k),
             t=np.array([np.pad(r['t'], ((0, k - len(r['t'])), (0, 0)), constant_values=np.nan)
                         for r in rows]).reshape(-1, k, 3),
             kf=z['keyframes'][:, :3, 3], seconds=dt, info=json.dumps(info))
    print(f'null {a.qset} {a.variant}: {len(rows)} views in {dt:.0f} s', flush=True)


def cmd_oracle(a):
    """ORACLE (ground truth): q = share of the query landmarks with a map landmark within 1 m at the true pose (the
    landmark is found again); per query tuple: all n landmarks found again (against q^n), and the tuple of their
    partners is in the map table of the variant (formed in a map view and kept by the stop list). Positives only
    (a map keyframe within 5 m). Own map."""
    from scipy.spatial import cKDTree
    from ellipse_recog.landmarks.map import LandmarkMap
    from engine import KeyEngine
    key, take, radius, cap = parse_variant(a.variant)
    out = C.SMALL / 'oracle' / f'{a.qset}_{a.variant}.json'
    if out.exists():
        print(f'{out} exists')
        return
    ecfg, rule, _ = C.ecfg_and_rule(a.qset)
    wd = C.map_dir(a.qset, 'own')
    lm = LandmarkMap.load(wd / 'landmarks.npz')
    tab, _, _ = MP.build_table(wd, key, take, radius, ecfg)
    n = KY.npoints(key)
    srt = np.sort(np.asarray(tab, np.int64), axis=1)
    B = np.int64(len(lm.xyz) + 1)
    tk = np.zeros(len(srt), np.int64)
    for j in range(n):
        tk = tk * B + srt[:, j]
    tk = np.sort(tk)
    tree = cKDTree(lm.xyz)
    frames, lms = C.queries(a.qset)
    T, dist = C.truth(a.qset)
    pseudo = KeyEngine.__new__(KeyEngine)
    pseudo.n, pseudo.take, pseudo.cfg = n, take, ecfg
    pseudo.cpu_pool = True                             # processor rule (no GPU job; differs only in ties)
    found_lm = all_lm = 0
    tup_all = tup_rep = tup_tab = 0
    per_q = []
    for k, (f, l) in enumerate(zip(frames, lms)):
        if dist[k] >= 5.0:
            continue
        x = np.asarray(l.xyz, np.float64)
        if len(x) < 8:
            continue
        pm = x @ T[k][:3, :3].T + T[k][:3, 3]
        d, nb = tree.query(pm, distance_upper_bound=1.0)
        fl = np.isfinite(d)
        found_lm += int(fl.sum())
        all_lm += len(x)
        pool = np.asarray(KeyEngine.pool(pseudo, x), np.int64)
        if not len(pool):
            continue
        rep = fl[pool].all(1)
        ps = np.sort(nb[pool[rep]].astype(np.int64), axis=1)
        kk = np.zeros(len(ps), np.int64)
        for j in range(n):
            kk = kk * B + ps[:, j]
        distinct = np.array([len(set(r)) == n for r in ps.tolist()], bool) if len(ps) else np.zeros(0, bool)
        i = np.searchsorted(tk, kk).clip(max=max(len(tk) - 1, 0))
        intab = (tk[i] == kk) & distinct if len(tk) else np.zeros(len(kk), bool)
        tup_all += len(pool)
        tup_rep += int(rep.sum())
        tup_tab += int(intab.sum())
        per_q.append((float(fl.mean()), float(rep.mean()), float(intab.sum() / len(pool))))
    q = found_lm / max(all_lm, 1)
    pq = np.array(per_q)
    res = dict(qset=a.qset, variant=a.variant, n=n, positives=len(per_q), q=q, q_n=q ** n,
               share_repeat=tup_rep / max(tup_all, 1), share_in_table=tup_tab / max(tup_all, 1),
               mean_q_n_per_query=float(np.mean(pq[:, 0] ** n)) if len(pq) else None,
               share_repeat_median=float(np.median(pq[:, 1])) if len(pq) else None,
               share_in_table_median=float(np.median(pq[:, 2])) if len(pq) else None,
               query_tuples=tup_all, map_tuples=int(len(tk)))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'null', 'oracle'])
    ap.add_argument('--qset', default='k13')
    ap.add_argument('--step', default='own')
    ap.add_argument('--variant', default='tri5_t8_r0.8_c256')
    a = ap.parse_args()
    {'run': cmd_run, 'null': cmd_null, 'oracle': cmd_oracle}[a.cmd](a)


if __name__ == '__main__':
    main()
