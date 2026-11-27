"""Global step of the piece method and per-query result files (brief "pieces", docs/sat_pieces.md).

    env -u PYTHONPATH uv run python scripts/aerial/pc_eval.py --tag t5km_p5 --run pc-tune-B5km-P5 --B 8 32 128 512
        [--strips 0 3] [--drop-flight]

Per query and B (bins verified per piece): the first B groups of every piece, sorted by count (ties: votes); the
decision of ``aerial/tri_gpu.TriGpuEngine.localize`` (``core.decision.decide_nfa``: ratio rule, bound with the
number of tests = the fits of all pieces, chance and local term of the top group from its piece). Writes
results/<run>-g<B>-s<strip>.csv (columns of scripts/aerial/run.py plus the oracle columns), .json, the per-piece best
wrong count (pc-pw-<run>...npz) and the 100 best hypotheses (pc-hyp-<run>...npz).
``--drop-flight``: the pieces that touch the flight area (+-150 m) are left out: every query is then not in the map
(not-in-map control). Ground truth is used for the evaluation and the oracle columns only.
"""
from __future__ import annotations

import argparse
import fcntl
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import errors, load_config  # noqa: E402

from ellipse_recog.aerial.data import OUT  # noqa: E402
from ellipse_recog.core.decision import decide_nfa  # noqa: E402


def heading(R):
    return math.atan2(R[1, 0], R[0, 0])


def ang_diff(a, b):
    d = np.abs((np.asarray(a) - b + np.pi) % (2 * np.pi) - np.pi)
    return np.degrees(d)


def flight_pieces(meta) -> set:
    from ellipse_recog.aerial import queries as Q
    from ellipse_recog.aerial.data import Frames
    from ellipse_recog.aerial.pieces import PieceGrid
    F = Frames()
    fl = F.enu[Q.cached_frames(), :2]
    lo, hi = fl.min(0) - 150, fl.max(0) + 150
    g = PieceGrid(meta['lo'], meta['hi'], meta['size'] if not meta['single'] else 2 * meta['half'] + 1)
    out = set()
    for p in range(len(g)):
        c0, c1 = g.box(p)
        if c0[0] < hi[0] and c1[0] > lo[0] and c0[1] < hi[1] and c1[1] > lo[1]:
            out.add(p)
    return out


def evaluate(rdir: str, st: int, B: int, cfg, run: dict, run_id: str, drop: set, nhyp: int = 100, gc: bool = False,
             only_hyp: bool = False):
    """``gc`` (global choose): only the B bins with the most votes over all pieces are kept (votes descending, grid 0
    first, then the bin key: the order of each piece's list, so the kept bins are a prefix of every list); the top of
    a prefix is one of the stored running tops of its piece (chance and local term)."""
    meta = json.load(open(f'{rdir}/meta.json'))
    qz = np.load(f'{rdir}/s{st}/queries.npz')
    files = sorted(f for f in glob.glob(f'{rdir}/s{st}/[0-9]*.npz') if '.tmp' not in f)
    P = [np.load(f) for f in files]
    pids = [int(os.path.basename(f)[:4]) for f in files]
    keep = [k for k, p in enumerate(pids) if p not in drop]
    P = [P[k] for k in keep]
    pids = [pids[k] for k in keep]
    prefixes = list(meta['prefixes'])
    if B not in prefixes or B > meta['B']:
        raise ValueError(f'B={B} must be one of {prefixes} and at most {meta["B"]}')
    kB = prefixes.index(B)
    found_m, found_deg, wrong_m = float(run.get('found_m', 10)), float(run.get('found_deg', 5)), float(run.get('wrong_m', 50))
    in_map = len(drop) == 0 and not meta.get('exclude_flight', False)   # control: every answer is false
    Qn = len(qz['frame'])
    for z in P:
        assert np.array_equal(z['frame'], qz['frame'])
    pw = np.full((Qn, len(P)), -1, np.int32)            # best count of a group beyond wrong_m in every piece
    pt = np.full((Qn, len(P)), -1, np.int32)            # best count of a true group (within found_m, found_deg)
    hyp = dict(count=np.full((Qn, nhyp), -1, np.int32), votes=np.zeros((Qn, nhyp), np.int32),
               t=np.full((Qn, nhyp, 3), np.nan), head=np.full((Qn, nhyp), np.nan), piece=np.full((Qn, nhyp), -1, np.int32))
    rows = []
    for k in range(Qn):
        R_true, t_true = qz['R'][k], qz['t'][k]
        h_true = heading(R_true)
        n = int(qz['n_count'][k]) if 'n_count' in qz.files else int(qz['n'][k])   # landmarks that count
        C, Vt, T, Hd, Pc, Ix, BV, BK = [], [], [], [], [], [], [], []
        fits = cand = cand_dir = 0
        ms = ms_vote = ms_choose = ms_verify = 0.0
        gpu = 0.0
        votes_true, rank_chosen, n_more, oc_count, oc_pairs, cat = 0, -1, -1, -1, -1, -1
        for j, z in enumerate(P):
            c = z['g_count'][k, :B].astype(np.int64)
            m = c >= 0
            C.append(c[m])
            Vt.append(z['g_votes'][k, :B][m].astype(np.int64))
            T.append(z['g_t'][k, :B][m])
            Hd.append(z['g_head'][k, :B][m].astype(np.float64))
            Pc.append(np.full(m.sum(), j))
            Ix.append(np.flatnonzero(m))
            BV.append(z['g_bvotes'][k, :B][m].astype(np.int64))
            BK.append(z['g_key'][k, :B][m].astype(np.int64))
            fits += int(z['fits'][k])
            cand += int(z['candidates'][k])
            cand_dir += int(z['candidates_dir'][k]) if 'candidates_dir' in z.files else -1
            ms += float(z['ms'][k])
            ms_vote += float(z['ms_vote'][k])
            ms_choose += float(z['ms_choose'][k])
            ms_verify += float(z['ms_verify'][k])
            gpu = max(gpu, float(z['gpu_peak'][k]))
            if m.any():
                d = np.hypot(*(T[-1][:, :2] - t_true).T)
                a = ang_diff(Hd[-1], h_true)
                wr = d > wrong_m
                tr = (d <= found_m) & (a <= found_deg)
                pw[k, j] = int(C[-1][wr].max()) if wr.any() else 0
                pt[k, j] = int(C[-1][tr].max()) if tr.any() else -1
            vt = int(z['votes_true'][k])
            if vt > votes_true:
                votes_true, n_more = vt, int(z['n_more'][k])
            rc = int(z['rank_chosen'][k])
            if rc >= 0 and (rank_chosen < 0 or rc < rank_chosen):
                rank_chosen = rc
            if int(z['oc_count'][k]) >= 0:
                oc_count, oc_pairs = int(z['oc_count'][k]), int(z['oc_pairs'][k])
            cat = max(cat, int(z['count_at_true'][k]))
        cnt, vts = np.concatenate(C), np.concatenate(Vt)
        tt = np.concatenate(T).reshape(-1, 3)
        hd, pc, ix = np.concatenate(Hd), np.concatenate(Pc), np.concatenate(Ix)
        if gc and len(cnt):                            # the B bins with the most votes over all pieces
            bv, bk = np.concatenate(BV), np.concatenate(BK)
            o = np.lexsort((np.arange(len(bk)), -bv, bk))  # a bin of two overlapping pieces: the copy with more votes
            u = o[np.r_[True, bk[o][1:] != bk[o][:-1]]]
            sel = np.sort(u[np.lexsort((bk[u] & ~(1 << 62), (bk[u] >> 62) & 1, -bv[u]))][:B])
            cnt, vts, tt, hd, pc, ix = cnt[sel], vts[sel], tt[sel], hd[sel], pc[sel], ix[sel]
        row = dict(run=run_id, frame=int(qz['frame'][k]), part=meta.get('part', 'tune'), in_map=in_map, n=n, frames=int(qz['frames'][k]),
                   answered=False, te=np.nan, re=np.nan, s_est=np.nan, s_true=float(qz['s'][k]), found=False,
                   found_5=False, found_25=False, wrong_place=False, count=0, score=-np.inf, count_other=np.nan,
                   candidates=cand, fits=fits, groups=len(cnt), true_rank=-1, best_count=0, log10_nfa=np.nan,
                   engine_ms=ms, front_ms=np.nan, e=float(qz['e'][k]), n_=float(qz['n_'][k]), near=False,
                   pieces=len(P), candidates_dir=cand_dir, ms_vote=ms_vote, ms_choose=ms_choose, ms_verify=ms_verify, gpu_peak_mb=gpu,
                   true_count=-1, true_votes=-1, true_rank_votes=-1, true_rank_merged=-1, best_wrong=0,
                   votes_true_bin=votes_true, bins_more=n_more, rank_chosen=rank_chosen, oc_count=oc_count,
                   oc_pairs=oc_pairs, count_at_true=cat, top_piece=-1)
        if len(cnt):
            order = np.lexsort((-vts, -cnt))
            top = int(order[0])
            j = int(pc[top])
            z = P[j]
            if gc:                                     # the top of a prefix: one of the running tops of its piece
                r = np.flatnonzero(z['rt_idx'][k] == int(ix[top]))
                if not len(r):                         # a duplicate bin left out of this piece (overlap): the last
                    r = np.flatnonzero((z['rt_idx'][k] >= 0) & (z['rt_idx'][k] <= int(ix[top])))[-1:]   # earlier top
                    row['approx_top'] = 1
                p = float(z['rt_p'][k, r[0]])
                shc = z['rt_shc'][k, r[0]] if bool(cfg.extra.get('nfa_local', False)) and cnt[top] > 0 else None
            else:
                assert int(z['top'][k, kB]) == int(ix[top]), 'the global top is the top of its piece'
                p = float(z['top_p'][k, kB])
                shc = z['top_shc'][k, kB] if bool(cfg.extra.get('nfa_local', False)) and cnt[top] > 0 else None
            best, score, det = decide_nfa(cnt, vts, tt, n, fits, p, cfg.extra, min_tests=0, shift_counts=shc)
            far = np.hypot(*(tt[:, :2] - tt[top, :2]).T) > 5.0
            d = np.hypot(*(tt[:, :2] - t_true).T)
            a = ang_diff(hd, h_true)
            istrue = (d <= found_m) & (a <= found_deg)
            row.update(count=int(cnt[top]), score=float(score), count_other=int(cnt[far].max()) if far.any() else 0,
                       best_count=int(cnt[top]), log10_nfa=det['log10_nfa'], top_piece=pids[j],
                       best_wrong=int(cnt[d > wrong_m].max()) if (d > wrong_m).any() else 0)
            pos = np.flatnonzero(istrue[order])
            if len(pos):
                row['true_rank'] = int(pos[0])
                row['true_count'] = int(cnt[order[pos[0]]])
                row['true_votes'] = int(vts[order[pos[0]]])
                ov = np.lexsort((-cnt, -vts))
                row['true_rank_votes'] = int(np.flatnonzero(istrue[ov])[0])
            # merged ranks: a group within 5 m and 10 deg of a better one is the same place (border of two pieces)
            kept = []
            for g in order:
                if kept:
                    kk = np.array(kept)
                    if ((np.hypot(*(tt[kk, :2] - tt[g, :2]).T) <= 5.0) & (ang_diff(hd[kk], hd[g]) <= 10.0)).any():
                        continue
                kept.append(int(g))
                if len(kept) >= max(nhyp, 1000):
                    break
            kept = np.array(kept)
            pos = np.flatnonzero(istrue[kept])
            if len(pos):
                row['true_rank_merged'] = int(pos[0])
            hk = kept[:nhyp]
            hyp['count'][k, :len(hk)] = cnt[hk]
            hyp['votes'][k, :len(hk)] = vts[hk]
            hyp['t'][k, :len(hk)] = tt[hk]
            hyp['head'][k, :len(hk)] = hd[hk]
            hyp['piece'][k, :len(hk)] = np.asarray(pids)[pc[hk]]
            if best is not None:
                Rb = np.array([[math.cos(hd[best]), -math.sin(hd[best])], [math.sin(hd[best]), math.cos(hd[best])]])
                te, re = errors(Rb, tt[best], R_true, t_true)
                row.update(answered=True, te=te, re=re, s_est=1.0,
                           found=bool(in_map and te <= found_m and re <= found_deg),
                           found_5=bool(in_map and te <= 5 and re <= found_deg),
                           found_25=bool(in_map and te <= 25 and re <= found_deg),
                           wrong_place=bool(not in_map or te > wrong_m))
                row['near'] = bool(in_map and not row['found'] and not row['wrong_place'])
        rows.append(row)
    df = pd.DataFrame(rows)
    os.makedirs(f'{OUT}/results', exist_ok=True)
    hname = 'pc-hyp' if nhyp == 100 else f'pc-hyp{nhyp}'         # the lists of 100 keep their name and shape
    np.savez(f'{OUT}/results/{hname}-{run_id}.tmp.npz', frame=qz['frame'], **hyp)   # written, then renamed
    os.replace(f'{OUT}/results/{hname}-{run_id}.tmp.npz', f'{OUT}/results/{hname}-{run_id}.npz')
    if only_hyp:
        return df, dict(found=int(df.found.sum()), near=int(df.near.sum()), wrong_place=int(df.wrong_place.sum()),
                        answered=int(df.answered.sum()), true_group_top=int((df.true_rank == 0).sum()),
                        true_group_any=int((df.true_rank >= 0).sum()), candidates_median=float(df.candidates.median()),
                        engine_ms_median=float(df.engine_ms.median()))
    df.to_csv(f'{OUT}/results/{run_id}.csv.tmp', index=False)
    os.replace(f'{OUT}/results/{run_id}.csv.tmp', f'{OUT}/results/{run_id}.csv')
    np.savez(f'{OUT}/results/pc-pw-{run_id}.npz', frame=qz['frame'], pieces=np.array(pids), best_wrong=pw, best_true=pt)
    s = dict(run=run_id, tag=meta['tag'], map=meta['map'], half_m=meta['half'], km2=(2 * meta['half'] / 1000) ** 2 if meta['half'] else
             float(np.prod(np.subtract(meta['hi'], meta['lo']))) / 1e6,
             pieces=len(P), dropped=sorted(drop), size_m=meta['size'], single=meta['single'], B=B, order=meta['order'],
             backend='cuda_tri pieces', config=os.path.basename(meta['config']), map_select=meta['map_select'],
             part=meta.get('part', 'tune'), strip=st, in_map=in_map, queries=len(df), found=int(df.found.sum()), found_5=int(df.found_5.sum()),
             found_25=int(df.found_25.sum()), near=int(df.near.sum()), wrong_place=int(df.wrong_place.sum()),
             answered=int(df.answered.sum()), refused=int((~df.answered).sum()), landmarks_median=float(df.n.median()),
             candidates_median=float(df.candidates.median()), engine_ms_median=float(df.engine_ms.median()),
             true_group_top=int((df.true_rank == 0).sum()), true_group_any=int((df.true_rank >= 0).sum()),
             te_median_found=float(df.te[df.found].median()) if df.found.any() else None, timing='under load',
             gpu_peak_mb=float(df.gpu_peak_mb.max()))
    json.dump(s, open(f'{OUT}/results/{run_id}.json', 'w'), indent=1)
    sp = f'{OUT}/results/summary.json'
    with open(f'{OUT}/results/summary.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        allsum = json.load(open(sp)) if os.path.exists(sp) else {}
        allsum[run_id] = s
        json.dump(allsum, open(sp + '.tmp', 'w'), indent=1)
        os.replace(sp + '.tmp', sp)
    return df, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--run', required=True, help='run-id prefix (pc-...)')
    ap.add_argument('--B', type=int, nargs='+', default=[8, 32, 128, 512])
    ap.add_argument('--strips', type=int, nargs='+', default=None)
    ap.add_argument('--drop-flight', action='store_true')
    ap.add_argument('--global-choose', action='store_true', help='only the B bins with the most votes over all pieces')
    ap.add_argument('--nhyp', type=int, default=100, help='length of the hypothesis list (file pc-hyp<n>-<run>.npz '
                                                         'unless 100)')
    ap.add_argument('--only-hyp', action='store_true', help='do not write the CSV, the summary and pc-pw')
    a = ap.parse_args()
    if not a.run.startswith(('pc-', 'ky-')):           # ky-: agent key (2026-11-24)
        raise SystemExit('run ids start with pc- or ky-')
    rdir = f'{OUT}/pieces_runs/{a.tag}'
    meta = json.load(open(f'{rdir}/meta.json'))
    cfg, run = load_config(meta['config'])
    drop = flight_pieces(meta) if a.drop_flight else set()
    for st in a.strips if a.strips is not None else meta['strips']:
        for B in a.B:
            if B > meta['B']:
                continue
            rid = f'{a.run}-g{B}' + ('gc' if a.global_choose else '') + f'-s{st}' + ('-nim' if a.drop_flight else '')
            df, s = evaluate(rdir, st, B, cfg, run, rid, drop, gc=a.global_choose, nhyp=a.nhyp, only_hyp=a.only_hyp)
            print(f"{rid}: found {s['found']} near {s['near']} wrong {s['wrong_place']} answered {s['answered']} "
                  f"true top {s['true_group_top']} any {s['true_group_any']} cand med {s['candidates_median']:.3g} "
                  f"ms med {s['engine_ms_median']:.0f}", flush=True)


if __name__ == '__main__':
    main()
