"""GPU pass of the freeway opposite-direction study (agent "fwopp", docs/lidar_fw_opposite.md).

Per scan of a query set: the reference with the object check (the method's own ``localize``; its 8 chosen bins by
``run_compact(keep=True)``), the B-bin list without a candidate cap (the satellite work's verification, stable choose
order), the shift counts of the local term for the top group of every list prefix in count and tail order, and the
object counts (object check) of every group. ORACLE numbers (evaluation only) where the scan is in the map. With
``--control``: the not-in-map control of the tuning scans (the map objects within 300 m of the true place removed:
candidates holding one are dropped, the count grid and the object check have none; every answer is false).

Output: ``<OUT>/runs/<tag>-<set>.csv`` (one row per scan) and ``<tag>-<set>.npz`` (the group lists), in parts of
``--chunk`` scans (resumable), merged at the end.

    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python \\
        scripts/limits/fo_run.py --set tune --tag l512
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fo_lib as L  # noqa: E402


def ref_row(F, q, est, rc, in_map: bool) -> dict:
    """Reference numbers of one scan: answer, class, decision terms, the 8 chosen bins (ORACLE ranks)."""
    import torch
    from ellipse_recog.aerial.pieces import bin_centres
    from ellipse_recog.core.decision import chance_at, log10_nfa
    T = est.T_map_lidar
    d = est.debug
    row = dict(ref_cls=L.classify(T, q['T'], in_map), ref_te=np.nan, ref_re=np.nan,
               ref_obj_answered=int(est.timing.get('level2_answered', 0)), ref_backend_ms=1e3 * est.timing['backend_s'])
    if T is not None and in_map:
        row['ref_te'], row['ref_re'] = L.errors(T, q['T'])
    if T is not None:
        row['ref_x'], row['ref_y'], row['ref_z'] = (float(v) for v in np.asarray(T)[:3, 3])
        row['ref_yaw'] = float(math.atan2(T[1, 0], T[0, 0]))
    gc = np.asarray(d.get('group_count', np.zeros(0)), np.int64)
    row.update(ref_groups=len(gc), ref_fits=int(d.get('vote_total', 0)), ref_n=int(d.get('n', len(q['x']))))
    if len(gc):
        row.update(ref_count=int(gc[0]), ref_count_far=int(d['count_far']), ref_lnfa=float(d['log10_nfa']),
                   ref_local=float(d.get('log10_local', np.nan)), ref_p=float(d['chance_p']))
        H = max(int(d['vote_total']), F.n_views)
        row['ref_base'] = log10_nfa(int(gc[0]), int(d['n']), float(d['chance_p']), H)
        row['ref_ratio_ok'] = int(gc[0] >= 3 * max(int(d['count_far']), 1))
        row['ref_bound_ok'] = int(float(d['log10_nfa']) < -2.0)
    # identity of the keep-run with the method's groups (decision order of the method: the accepted first)
    if rc.get('groups'):
        order = np.lexsort((-rc['votes'], -rc['count']))
        row['ref_keep_same'] = int(np.array_equal(np.sort(rc['count']), np.sort(gc)))
        row['ref_cands'] = int(rc['candidates'])
        if in_map:
            Tt = np.asarray(q['T'], np.float64)
            ht = math.atan2(Tt[1, 0], Tt[0, 0])
            gk = rc['_t']['gkey'][:int(rc['_t']['ng'].item())]
            nr = L.near_bins(bin_centres(gk, float(F.be.cfg.vote_cell), F.be.ang_step), Tt[:3, 3], ht,
                             float(F.be.cfg.vote_cell), F.be.ang_step)
            row['ref_bin_true'] = int(torch.nonzero(nr)[0, 0].item()) if bool(nr.any()) else -1
            tg = L.true_groups(rc['R'][order], rc['t'][order], Tt)
            row['ref_group_true'] = int(np.flatnonzero(tg)[0]) if tg.any() else -1
            if tg.any():
                g = order[np.flatnonzero(tg)[0]]
                row['ref_true_count'] = int(rc['count'][g])
        row['ref_p_top'] = float(chance_at(F.m.chance, rc['t'][order[0]]))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True, choices=['tune', 'same', 'gse', 'ho', 'sameall', 'fn'])
    ap.add_argument('--tag', default='l512')
    ap.add_argument('--B', type=int, default=512)
    ap.add_argument('--control', action='store_true', help='not-in-map control: objects within --remove-m removed')
    ap.add_argument('--remove-m', type=float, default=300.0)
    ap.add_argument('--chunk', type=int, default=100)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--no-objcount', action='store_true')
    ap.add_argument('--no-ref', action='store_true', help='skip the reference (variants of the lists only)')
    ap.add_argument('--ref-only', action='store_true', help='the reference only (no lists)')
    ap.add_argument('--keep-parts', action='store_true', help='keep the chunk files after the merge')
    ap.add_argument('--cap', type=int, default=0, help='candidate cap of the lists (0: none)')
    ap.add_argument('--tweak', default='', help='JSON: method values to override (dotted keys), a variant')
    a = ap.parse_args()
    if a.control and a.set not in ('tune', 'ho', 'sameall'):
        raise SystemExit('the control is defined for the tuning scans')
    out_dir = L.OUT / 'runs'
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f'{a.tag}-{a.set}' + ('-ctl' if a.control else '')
    Q = L.queries(a.set)
    if a.limit:
        Q = Q[:a.limit]
    in_map = a.set != 'gse' and not a.control
    tweak = None
    if a.tweak:
        tw = json.loads(a.tweak)

        def tweak(p):
            for k, v in tw.items():
                d = p
                ks = k.split('.')
                for kk in ks[:-1]:
                    d = d.setdefault(kk, {})
                d[ks[-1]] = v
    F = L.Fw(tweak=tweak)
    print(f'{name}: map loaded in {F.load_s:.1f} s; {len(Q)} scans; {len(F.xm)} map objects; views {F.n_views}',
          flush=True)
    levels = F.m.levels
    lev_xy = np.asarray(levels.otree.data, np.float64)[:, :2]
    parts = []
    for c0 in range(0, len(Q), a.chunk):
        part = out_dir / f'{name}.part{c0:05d}.npz'
        parts.append(part)
        if part.exists():
            continue
        rows, G = [], []
        t_chunk = time.time()
        for q in Q[c0:c0 + a.chunk]:
            x, T = q['x'], q['T']
            row = dict(uid=q['uid'], set=q['set'], s=q['s'], near_map_m=q['near_map_m'], n=len(x))
            removed = rem_lev = None
            if a.control:
                removed = np.hypot(F.xm[:, 0] - T[0, 3], F.xm[:, 1] - T[1, 3]) <= a.remove_m
                rem_lev = np.hypot(lev_xy[:, 0] - T[0, 3], lev_xy[:, 1] - T[1, 3]) <= a.remove_m
                row['removed'] = int(removed.sum())
            elif not a.no_ref:
                est = F.reference(q['uid'], x)
                rc = F.be.run_compact(np.asarray(x, np.float64), keep=True)
                row.update(ref_row(F, q, est, rc, in_map))
                del rc
            Ls = {} if a.ref_only else F.lists(x, a.B, T_true=T if in_map else None, removed=removed,
                                                cap=a.cap or None)
            for k in ('candidates', 'candidates_kept', 'fits', 'bins', 'chosen', 'ms', 'ms_lookup', 'ms_vote',
                      'ms_choose', 'ms_verify', 'votes_true', 'n_more', 'rank_chosen', 'oc_pairs', 'oc_count'):
                if k in Ls:
                    row[k] = Ls[k]
            if in_map:                                             # ---- ORACLE numbers (evaluation only)
                Tt = np.asarray(T, np.float64)
                p = x @ Tt[:3, :3].T + Tt[:3, 3]
                dd, _ = F.tree.query(p, distance_upper_bound=1.0)
                row['rep08'], row['rep10'] = int((dd <= 0.8).sum()), int(np.isfinite(dd).sum())
                rng = np.hypot(x[:, 0], x[:, 1])
                row['rep10_near40'] = int((np.isfinite(dd) & (rng < 40)).sum())
                row['n_near40'] = int((rng < 40).sum())
                row['count_true'] = int(F.shift_counts(Tt[:3, :3], Tt[:3, 3], x, np.zeros((1, 2)))[0])
                if 'oc_t' in Ls and Ls.get('oc_count', 0) > 0:
                    row['oc_te'] = float(np.linalg.norm(Ls['oc_t'] - Tt[:3, 3]))
                    dh = Ls['oc_head'] - math.atan2(Tt[1, 0], Tt[0, 0])
                    row['oc_he'] = float(abs(math.degrees((dh + math.pi) % (2 * math.pi) - math.pi)))
                from ellipse_recog.core.decision import chance_at
                row['p_true'] = float(chance_at(F.m.chance, Tt[:3, 3]))
                shc = F.shift_counts(Tt[:3, :3], Tt[:3, 3], x)
                row['shc_true_max'] = int(shc.max())
                row['shc_true'] = ' '.join(str(int(v)) for v in shc)
            g = {}
            if Ls.get('chosen', 0):
                n = len(x)
                tops = set()
                for order in ('count', 'tail'):
                    for b in L.PREFIXES:
                        m = min(b, Ls['chosen'])
                        tops.add(L.top_of(Ls['g_count'][:m], Ls['g_votes'][:m], Ls['g_t'][:m], n, F.m.chance, order))
                tops = sorted(tops)
                grid = F.control_grid(removed) if a.control else None
                shc = np.array([F.shift_counts(Ls['g_R_pool'][k], Ls['g_t_pool'][k], x, grid=grid) for k in tops])
                t_oc = time.perf_counter()
                oc = (np.full(Ls['chosen'], -1, np.int64) if a.no_objcount else
                      L.object_counts(levels, x, list(zip(Ls['g_R_pool'], Ls['g_t_pool'])), rem_lev))
                row['ms_objcount'] = (time.perf_counter() - t_oc) * 1e3
                if in_map:
                    tg = L.true_groups(Ls['g_R'], Ls['g_t'], T)
                    row['list_true'] = int(np.flatnonzero(tg)[0]) if tg.any() else -1
                g = dict(count=Ls['g_count'], votes=Ls['g_votes'], bvotes=Ls['g_bvotes'], pairs=Ls['g_pairs'],
                         t=Ls['g_t'], R=Ls['g_R'], t_pool=Ls['g_t_pool'], R_pool=Ls['g_R_pool'], oc=oc,
                         tops=np.asarray(tops, np.int64), shc=shc.astype(np.int64))
            rows.append(row)
            G.append(g)
        keys = ('count', 'votes', 'bvotes', 'pairs', 't', 'R', 't_pool', 'R_pool', 'oc')
        ng = np.array([len(g.get('count', ())) for g in G], np.int64)
        nt = np.array([len(g.get('tops', ())) for g in G], np.int64)
        arr = {}
        for k in keys:
            vals = [g[k] for g in G if len(g.get('count', ()))]
            arr[k] = np.concatenate(vals) if vals else np.zeros(0)
        tops = [g['tops'] for g in G if len(g.get('tops', ()))]
        shcs = [g['shc'] for g in G if len(g.get('tops', ()))]
        np.savez(str(part) + '.tmp.npz', rows=json.dumps(rows, default=float), g_off=np.r_[0, np.cumsum(ng)],
                 t_off=np.r_[0, np.cumsum(nt)], tops=np.concatenate(tops) if tops else np.zeros(0, np.int64),
                 shc=np.concatenate(shcs) if shcs else np.zeros((0, 32), np.int64), **{f'g_{k}': v for k, v in arr.items()})
        Path(str(part) + '.tmp.npz').replace(part)
        done = c0 + len(rows)
        ms = np.median([r.get('ms', 0) for r in rows])
        print(f'{name}: {done}/{len(Q)} scans, chunk {time.time() - t_chunk:.0f} s, lists median {ms:.0f} ms',
              flush=True)
    merge(name, parts)
    if not a.keep_parts:                               # the merged files hold everything
        for p in parts:
            p.unlink(missing_ok=True)


def merge(name: str, parts) -> None:
    import pandas as pd
    out_dir = L.OUT / 'runs'
    rows, arrs, g_off, t_off = [], {}, [0], [0]
    for p in parts:
        z = np.load(p)
        rows += json.loads(str(z['rows']))
        for k in z.files:
            if k.startswith('g_') and k != 'g_off':
                arrs.setdefault(k, []).append(z[k])
        g_off += list(z['g_off'][1:] + g_off[-1])
        t_off += list(z['t_off'][1:] + t_off[-1])
        arrs.setdefault('tops', []).append(z['tops'])
        arrs.setdefault('shc', []).append(z['shc'].reshape(-1, 32))
    cat = {}
    for k, v in arrs.items():
        v = [a for a in v if a.size]
        cat[k] = np.concatenate(v) if v else np.zeros(0)
    pd.DataFrame(rows).to_csv(out_dir / f'{name}.csv', index=False)
    np.savez(out_dir / f'{name}.npz', uid=np.array([r['uid'] for r in rows]), g_off=np.asarray(g_off, np.int64),
             t_off=np.asarray(t_off, np.int64), **cat)
    print(f'{name}: {len(rows)} scans -> {out_dir / name}.csv / .npz', flush=True)


if __name__ == '__main__':
    main()
