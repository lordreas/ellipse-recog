"""Agreement of consecutive queries as a decision without images (brief "seq", docs/sat_seq.md; tune part only).

    env -u PYTHONPATH uv run python scripts/aerial/sq_eval.py --list pc-hyp1000-pc-tk2460-t12-g512-s0-ordnfa.npz \
        --name s0-2460 --motion oracle --mode pair --gaps 1 2 4 8 --N 100 300 1000 --tol 5 10 20

Input: a hypothesis list file (keys frame, count, votes, t, head, piece, score; any list of this form) and its
not-in-map control (``--nim``; default: the same name with ``-nim`` before the order suffix). ``--score-key``: the
score that orders the list and enters the joint score (e.g. ``score2`` of re-scored lists); the list is re-sorted by
it (descending) before the first N are taken.

Motion between two queries: ``oracle`` (ORACLE: from the truth, an upper bound) or ``image`` (the chained image
motion table and the measured height; no truth). Modes:
- ``pair``: query b is answered with the earlier query a = b - gap of the same block (causal: the drone has a's
  list when b arrives). Among the first N x N hypotheses, the agreeing pairs (a moved by the motion lands within
  tol metres and tol-deg degrees of b); the answer is b's hypothesis of the agreeing pair with the best joint score
  (sum of the two scores).
- ``window``: the current query q and the n - 1 earlier queries of its block (``--windows n[:step]``); the support
  of a hypothesis of q = 1 + the number of earlier queries with an agreeing hypothesis; for every k <= n the answer
  is the hypothesis of q with support >= k and the best joint score.
Rules (both reported): no threshold (accept every agreement); a threshold on the joint score, calibrated on one half
of the queries (even / odd query index) as the largest joint score of a wrong-place answer of the list and of any
answer of the control on that half, and counted on the other half (and the reverse).
Ground truth: the evaluation columns and the ORACLE motion and footprint overlap only.
Writes results/sq-<name>-<motion>-<mode>[-<tag>].csv and the control -nim.csv (one row per query and setting), and a
summary .json; prints one line per setting.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sq_motion import HEIGHT, blocks_of, motion_inputs  # noqa: E402

from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial import seqcheck as SC  # noqa: E402
from ellipse_recog.aerial.data import OUT, Frames, Mount  # noqa: E402

RES = f'{OUT}/results'
FOUND_M, FOUND_DEG, WRONG_M = 10.0, 5.0, 50.0


def nim_name(path: str) -> str:
    for suf in ('-ordnfa.npz', '.npz'):
        if path.endswith(suf):
            return path[:-len(suf)] + '-nim' + suf
    raise ValueError(path)


def load_list(path: str, score_key: str, nmax: int):
    z = np.load(path if os.path.isabs(path) else f'{RES}/{path}')
    sc = z[score_key].astype(np.float64)
    head, t = z['head'].astype(np.float64), z['t'][..., :2].astype(np.float64)
    if score_key != 'score':                           # re-order by the given score (descending; NaN last)
        o = np.argsort(-np.where(np.isfinite(sc), sc, -np.inf), axis=1, kind='stable')
        sc = np.take_along_axis(sc, o, 1)
        head = np.take_along_axis(head, o, 1)
        t = np.take_along_axis(t, o[..., None], 1)
    valid = np.isfinite(sc) & np.isfinite(head) & np.isfinite(t).all(-1)
    head = np.where(valid, head, np.nan)
    return dict(frame=z['frame'].astype(int), head=head[:, :nmax], t=t[:, :nmax], score=np.where(valid, sc, -np.inf)[:, :nmax])


# ---------------------------------------------------------------- footprints (ORACLE diagnosis)
def _clip(poly, a, b):
    out = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        sp = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        sq = (b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0])
        if sp >= 0:
            out.append(p)
        if (sp >= 0) != (sq >= 0):
            r = sp / (sp - sq)
            out.append(p + r * (q - p))
    return out


def _area(poly):
    if len(poly) < 3:
        return 0.0
    P = np.asarray(poly)
    return 0.5 * abs(np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1)))


def overlap(pa, pb) -> float:
    """Intersection area / area of the first of two convex polygons (counter-clockwise)."""
    poly = list(pa)
    for i in range(len(pb)):
        poly = _clip(poly, pb[i], pb[(i + 1) % len(pb)])
        if not poly:
            return 0.0
    return _area(poly) / _area(pa)


def footprint(f: int, truth, scale):
    """The levelled image rectangle of frame f in the map (truth pose; ORACLE)."""
    d = Q._load(int(f))
    h, w = d['shape']
    g = float(d['gsd'])
    px = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
    q = (px - d['nadir']) * np.array([1.0, -1.0]) * g * scale[int(f)]
    R, t, _ = truth[int(f)]
    P = q @ R.T + t
    u, v = P[1] - P[0], P[2] - P[1]
    if u[0] * v[1] - u[1] * v[0] < 0:
        P = P[::-1]
    return P


# ---------------------------------------------------------------- labels (evaluation)
def labels(head, t, truth_pose):
    """te (m), re (deg) of hypotheses against the truth."""
    R, tt, _ = truth_pose
    te = np.hypot(*(t - tt).T) if t.ndim == 2 else float(np.hypot(*(t - tt)))
    re = np.degrees(np.abs(SC.wrap(head - math.atan2(R[1, 0], R[0, 0]))))
    return te, re


def first_true(te, re, n):
    ok = (te[:n] <= FOUND_M) & (re[:n] <= FOUND_DEG)
    return int(np.argmax(ok)) if ok.any() else -1


# ---------------------------------------------------------------- settings
def pair_rows(L, frames, blocks, motions, truth, foot, N_list, tols, tol_deg, gaps, control: bool):
    idx = {int(f): k for k, f in enumerate(frames)}
    rows = []
    for g in gaps:
        for blk in blocks:
            for k in range(g, len(blk)):
                fa, fb = int(blk[k - g]), int(blk[k])
                mo = motions.get((fa, fb))
                ia_, ib_ = idx[fa], idx[fb]
                te_a, re_a = labels(L['head'][ia_], L['t'][ia_], truth[fa])
                te_b, re_b = labels(L['head'][ib_], L['t'][ib_], truth[fb])
                ov = overlap(foot[fa], foot[fb])
                for N in N_list:
                    ha, ta, sa = L['head'][ia_, :N], L['t'][ia_, :N], L['score'][ia_, :N]
                    hb, tb, sb = L['head'][ib_, :N], L['t'][ib_, :N], L['score'][ib_, :N]
                    tra = -1 if control else first_true(te_a, re_a, N)
                    trb = -1 if control else first_true(te_b, re_b, N)
                    for tol in tols:
                        row = dict(frame=fb, partners=str(fa), gap=g, N=N, tol_m=tol, tol_deg=tol_deg, qidx=ib_,
                                   half=ib_ % 2, overlap=ov, true_rank=trb, true_rank_partner=tra, chain_ok=mo is not None,
                                   n_agree=0, n_agree_tt=0, n_agree_false=0, true_pair_agrees=False, accepted=False,
                                   hyp=-1, hyp_partner=-1, joint=np.nan, score=np.nan, score_partner=np.nan,
                                   te=np.nan, re=np.nan, te_partner=np.nan, re_partner=np.nan, n_places=0)
                        if mo is not None:
                            phi, d = mo
                            ia, ib = SC.agreeing(ha, ta, hb, tb, phi, d, tol, tol_deg)
                            if len(ia):
                                ta_ok = (te_a[ia] <= FOUND_M) & (re_a[ia] <= FOUND_DEG)
                                tb_ok = (te_b[ib] <= FOUND_M) & (re_b[ib] <= FOUND_DEG)
                                wrong = (te_a[ia] > WRONG_M) | (te_b[ib] > WRONG_M) if not control else np.ones(len(ia), bool)
                                if control:
                                    ta_ok = tb_ok = np.zeros(len(ia), bool)
                                bp = SC.best_pair(ia, ib, sa, sb)
                                # distinct places among the agreeing answers of b (greedy, 50 m)
                                pl = []
                                for j in np.unique(ib):
                                    if all(np.hypot(*(tb[j] - tb[p])) > WRONG_M for p in pl):
                                        pl.append(j)
                                row.update(n_agree=len(ia), n_agree_tt=int((ta_ok & tb_ok).sum()),
                                           n_agree_false=int(wrong.sum()), true_pair_agrees=bool((ta_ok & tb_ok).any()),
                                           accepted=True, hyp=bp[1], hyp_partner=bp[0], joint=bp[2],
                                           score=float(sb[bp[1]]), score_partner=float(sa[bp[0]]),
                                           te=float(te_b[bp[1]]), re=float(re_b[bp[1]]),
                                           te_partner=float(te_a[bp[0]]), re_partner=float(re_a[bp[0]]), n_places=len(pl))
                        rows.append(row)
    return rows


def window_rows(L, frames, blocks, motions, truth, N_list, tols, tol_deg, windows, control: bool):
    idx = {int(f): k for k, f in enumerate(frames)}
    rows = []
    for (n, step) in windows:
        for blk in blocks:
            for k in range(step * (n - 1), len(blk)):
                fq = int(blk[k])
                fw = [int(blk[k - step * m]) for m in range(n - 1, 0, -1)]      # earlier members, oldest first
                iq = idx[fq]
                te_q, re_q = labels(L['head'][iq], L['t'][iq], truth[fq])
                lab_w = [labels(L['head'][idx[w]], L['t'][idx[w]], truth[w]) for w in fw]
                for N in N_list:
                    trq = -1 if control else first_true(te_q, re_q, N)
                    n_true_members = int(trq >= 0) + (0 if control else sum(first_true(te, re, N) >= 0 for te, re in lab_w))
                    for tol in tols:
                        others = []
                        for w in fw:
                            mo = motions.get((fq, w))
                            if mo is None:
                                continue
                            iw = idx[w]
                            others.append((L['head'][iw, :N], L['t'][iw, :N], L['score'][iw, :N], mo[0], mo[1]))
                        sup, joint, part = SC.window_support(L['head'][iq, :N], L['t'][iq, :N], L['score'][iq, :N],
                                                             others, tol, tol_deg)
                        istrue = np.zeros(N, bool) if control else ((te_q[:N] <= FOUND_M) & (re_q[:N] <= FOUND_DEG))
                        for kk in range(2, n + 1):
                            ok = (sup >= kk) & np.isfinite(joint)
                            row = dict(frame=fq, partners=';'.join(map(str, fw)), n=n, step=step, k=kk, N=N, tol_m=tol,
                                       tol_deg=tol_deg, qidx=iq, half=iq % 2, true_rank=trq, true_members=n_true_members,
                                       links=len(others), n_support=int(ok.sum()), n_support_true=int((ok & istrue).sum()),
                                       true_supported=bool((ok & istrue).any()), accepted=False, hyp=-1, hyp_partner='',
                                       joint=np.nan, support=0, score=np.nan, te=np.nan, re=np.nan)
                            if ok.any():
                                c = np.flatnonzero(ok)
                                b = int(c[np.lexsort((c, -joint[c]))[0]])
                                row.update(accepted=True, hyp=b, joint=float(joint[b]), support=int(sup[b]),
                                           hyp_partner=';'.join(map(str, part[b])), score=float(L['score'][iq, b]),
                                           te=float(te_q[b]), re=float(re_q[b]))
                            rows.append(row)
    return rows


def finish(df: pd.DataFrame, control: bool) -> pd.DataFrame:
    df['found'] = (~control) & df.accepted & (df.te <= FOUND_M) & (df.re <= FOUND_DEG)
    df['wrong_place'] = df.accepted & ((df.te > WRONG_M) | control)
    df['near'] = df.accepted & ~df.found & ~df.wrong_place
    return df


def threshold_counts(d: pd.DataFrame, c: pd.DataFrame):
    """Threshold on the joint score from one half (largest joint of a wrong-place answer and of any control answer),
    counted on the other half; both directions summed. Returns (found, near, wrong, control, thr even, thr odd)."""
    out = np.zeros(4, int)
    thr = {}
    for h in (0, 1):
        cal_d, cal_c = d[d.half == h], c[c.half == h]
        bad = np.r_[cal_d.joint[cal_d.wrong_place].to_numpy(), cal_c.joint[cal_c.accepted].to_numpy()]
        t = float(bad.max()) if len(bad) else -np.inf
        thr[h] = t
        ev_d, ev_c = d[(d.half != h) & d.accepted & (d.joint > t)], c[(c.half != h) & c.accepted & (c.joint > t)]
        out += [int(ev_d.found.sum()), int(ev_d.near.sum()), int(ev_d.wrong_place.sum()), len(ev_c)]
    return (*out.tolist(), thr[0], thr[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', required=True, help='hypothesis list (results/ name or path)')
    ap.add_argument('--nim', default=None, help='its not-in-map control (default: -nim before the order suffix)')
    ap.add_argument('--name', required=True, help='short name of the list for the run id (e.g. s0-2460)')
    ap.add_argument('--score-key', default='score')
    ap.add_argument('--motion', choices=['oracle', 'image'], default='oracle')
    ap.add_argument('--mode', choices=['pair', 'window'], default='pair')
    ap.add_argument('--gaps', type=int, nargs='+', default=[1, 2, 4, 8])
    ap.add_argument('--windows', nargs='+', default=['3', '5', '9'], help='n[:step] (queries, step in query steps)')
    ap.add_argument('--N', type=int, nargs='+', default=[100, 300, 1000])
    ap.add_argument('--tol', type=float, nargs='+', default=[5.0, 10.0, 20.0])
    ap.add_argument('--tol-deg', type=float, default=5.0)
    ap.add_argument('--tag', default='', help='suffix of the run id')
    a = ap.parse_args()
    t0 = time.time()
    nmax = max(a.N)
    Ld = load_list(a.list, a.score_key, nmax)
    Lc = load_list(a.nim or nim_name(a.list), a.score_key, nmax)
    assert np.array_equal(Ld['frame'], Lc['frame'])
    frames = Ld['frame']
    cached = Q.cached_frames()
    blocks = blocks_of(frames, cached)
    F, M = Frames(), Mount.load()
    truth = {int(f): F.true_similarity(int(f), M, HEIGHT) for f in frames}     # evaluation and ORACLE only
    nad, scl, gsd = motion_inputs(cached)
    foot = {int(f): footprint(int(f), truth, scl) for f in frames}
    windows = [tuple(int(x) for x in (w.split(':') + ['1'])[:2]) for w in a.windows]
    need = set()                                       # (from, to) frame pairs whose motion is needed
    for blk in blocks:
        for i in range(len(blk)):
            for j in range(len(blk)):
                if i != j and abs(i - j) <= max(max(a.gaps), max(n * s for n, s in windows)):
                    need.add((int(blk[i]), int(blk[j])))
    motion_tab = Q.motion_table() if a.motion == 'image' else None
    pos = {int(f): k for k, f in enumerate(cached)}
    motions = {}
    for fa, fb in need:                                # motion of fb in the frame of fa
        if a.motion == 'oracle':
            Ra, ta, _ = truth[fa]
            Rb, tb, _ = truth[fb]
            motions[(fa, fb)] = SC.oracle_motion(Ra, ta, Rb, tb)
        else:
            lo, hi = sorted((pos[fa], pos[fb]))
            im = SC.image_motion([int(x) for x in cached[lo:hi + 1]], fa, fb, motion_tab, nad, scl, gsd)
            motions[(fa, fb)] = None if im is None else (im[0], im[1])
    rid = f'sq-{a.name}-{a.motion}-{a.mode}' + (f'-{a.tag}' if a.tag else '')
    dfs = {}
    for control, L in ((False, Ld), (True, Lc)):
        if a.mode == 'pair':
            rows = pair_rows(L, frames, blocks, motions, truth, foot, a.N, a.tol, a.tol_deg, a.gaps, control)
        else:
            rows = window_rows(L, frames, blocks, motions, truth, a.N, a.tol, a.tol_deg, windows, control)
        df = finish(pd.DataFrame(rows), control)
        df.insert(0, 'run', rid + ('-nim' if control else ''))
        df.insert(1, 'list', os.path.basename(a.nim or nim_name(a.list)) if control else os.path.basename(a.list))
        df.insert(2, 'motion', a.motion)
        df.insert(3, 'score_key', a.score_key)
        out = f'{RES}/{rid}{"-nim" if control else ""}.csv'
        df.to_csv(out + '.tmp', index=False)
        os.replace(out + '.tmp', out)
        dfs[control] = df
        print('wrote', out, len(df), 'rows', flush=True)
    keys = ['gap', 'N', 'tol_m'] if a.mode == 'pair' else ['n', 'step', 'k', 'N', 'tol_m']
    summ = []
    d_all, c_all = dfs[False], dfs[True]
    for kv, d in d_all.groupby(keys):
        c = c_all
        for kk, v in zip(keys, kv):
            c = c[c[kk] == v]
        s = dict(zip(keys, [float(x) if isinstance(x, float) else int(x) for x in kv]))
        s.update(queries=len(d), true_in_list=int((d.true_rank >= 0).sum()))
        if a.mode == 'pair':
            s.update(both_true_in_list=int(((d.true_rank >= 0) & (d.true_rank_partner >= 0)).sum()),
                     true_pair_agrees=int(d.true_pair_agrees.sum()),
                     queries_with_false_agreement=int((d.n_agree_false > 0).sum()),
                     false_agreeing_pairs=int(d.n_agree_false.sum()),
                     control_queries_with_agreement=int((c.n_agree > 0).sum()),
                     control_agreeing_pairs=int(c.n_agree.sum()))
        else:
            s.update(true_supported=int(d.true_supported.sum()), control_supported=int(c.accepted.sum()))
        s.update(found=int(d.found.sum()), near=int(d.near.sum()), wrong_place=int(d.wrong_place.sum()),
                 control_accepted=int(c.accepted.sum()))
        f_, n_, w_, c_, t0_, t1_ = threshold_counts(d, c)
        s.update(thr_found=f_, thr_near=n_, thr_wrong=w_, thr_control=c_, thr_even=t0_, thr_odd=t1_)
        summ.append(s)
        line = ' '.join(f'{k}={s[k]:g}' for k in keys)
        if a.mode == 'pair':
            line += (f": q {s['queries']} true in N {s['true_in_list']} both {s['both_true_in_list']} true pair agrees "
                     f"{s['true_pair_agrees']} | false pairs: queries {s['queries_with_false_agreement']} pairs "
                     f"{s['false_agreeing_pairs']} control queries {s['control_queries_with_agreement']} pairs "
                     f"{s['control_agreeing_pairs']}")
        else:
            line += f": q {s['queries']} true in N {s['true_in_list']} true supported {s['true_supported']}"
        line += (f" | no threshold: found {s['found']} near {s['near']} wrong {s['wrong_place']} control "
                 f"{s['control_accepted']} | halves: found {f_} near {n_} wrong {w_} control {c_} "
                 f"(thr {t0_:.1f}/{t1_:.1f})")
        print(line, flush=True)
    json.dump(dict(run=rid, list=a.list, nim=a.nim or nim_name(a.list), motion=a.motion, mode=a.mode,
                   score_key=a.score_key, tol_deg=a.tol_deg, rows=summ, seconds=time.time() - t0),
              open(f'{RES}/{rid}.json', 'w'), indent=1)
    print(f'{time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
