"""Agreement of consecutive queries as a decision without images (brief "seq", docs/sat_seq.md; tune part only).

    env -u PYTHONPATH uv run python scripts/aerial/sq_eval.py --list pc-hyp1000-pc-tk2460-t12-g512-s0-ordnfa.npz \
        --name s0-2460 --motion oracle --mode pair --gaps 1 2 4 8 --N 100 300 1000 --tol 5 10 20

Input: a hypothesis list file (keys frame, count, votes, t, head, piece, score; any list of this form) and its
not-in-map control (``--nim``; default: the same name with ``-nim`` before the order suffix). ``--score-key``: the
score that orders the list and enters the joint score (e.g. ``score2`` of re-scored lists); the list is re-sorted by
it (descending) before the first N are taken. ``--strip s``: the queries are strips of 2 s + 1 images (their
footprint for the overlap is that of all member images).

Motion between two queries: ``oracle`` (ORACLE: from the truth, an upper bound), ``image`` (the chained image
motion table and the measured height; no truth) or ``noisy`` (ORACLE plus a drift model: errors that grow with the
distance, ``--noise``; the drift budget of an odometry such as visual-inertial odometry). The tolerance is ``tol + tol_rel * distance`` metres (the drift of
the motion grows with the distance) and ``tol_deg`` degrees. Modes (the current query q is answered with earlier
queries of its block only: the drone has their lists when q arrives):
- ``pair``: q with the query q - gap. Among the first N x N hypotheses, the agreeing pairs; the answer is q's
  hypothesis of the agreeing pair with the best joint score (sum of the two scores).
- ``window``: q and the n - 1 earlier queries at a fixed step (``--windows n[:step]``).
- ``indep``: q and m earlier queries chosen without truth as independent views: going back from q (at most
  ``--max-gap`` query steps), a query is taken if its footprint overlap (from the motion) with q and with every query
  already taken is at most ``--ov-max``; ``--members m``. ``--direction both``: later queries are candidates too
  (nearest in time first): the answer of q is then given with a delay (column ``delay``, query steps).
In ``window`` and ``indep`` the support of a hypothesis of q = 1 + the number of members with an agreeing
hypothesis; for every k the answer is the hypothesis of q with support >= k and the best joint score.
Rules (both reported): no threshold (accept every agreement); a threshold on the joint score, calibrated on one half
of the queries (even / odd query index) as the largest joint score of a wrong-place answer of the list and of any
answer of the control on that half, and counted on the other half (and the reverse).
Ground truth: the evaluation columns, the ORACLE motion and the ORACLE footprint overlap column only.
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
    for suf in ('-ordnfa.npz', '-rts.npz', '.npz'):
        if path.endswith(suf):
            return path[:-len(suf)] + '-nim' + suf
    raise ValueError(path)


def load_list(path: str, score_key: str, nmax: int):
    """The first ``nmax`` hypotheses ordered by ``score_key``; ``scale``: the fitted scale of each pose (refined lists
    of the agent "geo2", ``p_map = s R q + t``), 1 if the list has none."""
    z = np.load(path if os.path.isabs(path) else f'{RES}/{path}')
    sc = z[score_key].astype(np.float64)
    head, t = z['head'].astype(np.float64), z['t'][..., :2].astype(np.float64)
    scale = z['scale'].astype(np.float64) if 'scale' in z.files else np.ones_like(sc)
    if score_key != 'score':                           # re-order by the given score (descending; NaN last)
        o = np.argsort(-np.where(np.isfinite(sc), sc, -np.inf), axis=1, kind='stable')
        sc = np.take_along_axis(sc, o, 1)
        head = np.take_along_axis(head, o, 1)
        t = np.take_along_axis(t, o[..., None], 1)
        scale = np.take_along_axis(scale, o, 1)
    valid = np.isfinite(sc) & np.isfinite(head) & np.isfinite(t).all(-1)
    head = np.where(valid, head, np.nan)
    scale = np.where(np.isfinite(scale), scale, 1.0)
    return dict(frame=z['frame'].astype(int), head=head[:, :nmax], t=t[:, :nmax],
                score=np.where(valid, sc, -np.inf)[:, :nmax], scale=scale[:, :nmax])


class Motions:
    """Motion of frame b in the frame of frame a for processed frames: ORACLE (truth) or the image chain."""

    def __init__(self, kind: str, cached: np.ndarray, truth_of, nad, scl, gsd, noise=(0.0, 0.0)):
        self.kind, self.cached = kind, [int(x) for x in cached]
        self.pos = {f: k for k, f in enumerate(self.cached)}
        self.truth_of, self.nad, self.scl, self.gsd = truth_of, nad, scl, gsd
        self.tab = Q.motion_table() if kind == 'image' else None
        self.noise = noise
        self.query_units = kind == 'image'             # d in metres of the query frame: times the pose scale
        self.memo = {}

    def __call__(self, fa: int, fb: int):
        key = (int(fa), int(fb))
        if key not in self.memo:
            if self.kind in ('oracle', 'noisy'):
                Ra, ta, _ = self.truth_of(fa)
                Rb, tb, _ = self.truth_of(fb)
                phi, d = SC.oracle_motion(Ra, ta, Rb, tb)
                if self.kind == 'noisy':                # ORACLE + a drift model: errors grow with the distance
                    rng = np.random.default_rng(key[0] * 100003 + key[1])
                    dist = float(np.hypot(*d))
                    d = d + rng.normal(0.0, self.noise[0] * dist, 2)
                    phi = phi + math.radians(rng.normal(0.0, self.noise[1] * dist / 100.0))
                self.memo[key] = (phi, d)
            else:
                lo, hi = sorted((self.pos[int(fa)], self.pos[int(fb)]))
                im = SC.image_motion(self.cached[lo:hi + 1], int(fa), int(fb), self.tab, self.nad, self.scl, self.gsd)
                self.memo[key] = None if im is None else (im[0], im[1])
        return self.memo[key]


class Units:
    """Member frames and footprints of the query units (single images or strips of 2 s + 1 images)."""

    def __init__(self, cached, strip: int, nad, scl, gsd):
        self.cached = [int(x) for x in cached]
        self.pos = {f: k for k, f in enumerate(self.cached)}
        self.strip = strip
        self.fp = {f: SC.footprint_local(Q._load(f)['shape'], nad[f], gsd, scl[f]) for f in self.cached}
        self.memo = {}

    def members(self, f: int):
        k = self.pos[int(f)]
        return self.cached[max(0, k - self.strip):k + self.strip + 1]

    def overlap(self, fa: int, fb: int, motion) -> float:
        """Largest footprint overlap of a member of unit b with a member of unit a (share of the member of a), in
        the frame of each member of a with the given motion; NaN if a motion is missing."""
        key = (int(fa), int(fb), id(motion))
        if key in self.memo:
            return self.memo[key]
        self.memo[key] = self._overlap(fa, fb, motion)
        return self.memo[key]

    def _overlap(self, fa: int, fb: int, motion) -> float:
        best = 0.0
        for ma in self.members(fa):
            for mb in self.members(fb):
                mo = motion(ma, mb)
                if mo is None:
                    return float('nan')
                best = max(best, SC.overlap_motion(self.fp[ma], self.fp[mb], mo[0], mo[1]))
        return best


# ---------------------------------------------------------------- labels (evaluation)
def labels(head, t, truth_pose):
    """te (m), re (deg) of hypotheses against the truth."""
    R, tt, _ = truth_pose
    te = np.hypot(*(t - tt).T)
    re = np.degrees(np.abs(SC.wrap(head - math.atan2(R[1, 0], R[0, 0]))))
    return te, re


def first_true(te, re, n):
    ok = (te[:n] <= FOUND_M) & (re[:n] <= FOUND_DEG)
    return int(np.argmax(ok)) if ok.any() else -1


# ---------------------------------------------------------------- settings
def pair_rows(L, frames, blocks, motion, truth, ov_true, N_list, tols, tol_rel, tol_deg, gaps, control: bool):
    idx = {int(f): k for k, f in enumerate(frames)}
    rows = []
    for g in gaps:
        for blk in blocks:
            for k in range(g, len(blk)):
                fa, fb = int(blk[k - g]), int(blk[k])
                mo = motion(fa, fb)
                ia_, ib_ = idx[fa], idx[fb]
                te_a, re_a = labels(L['head'][ia_], L['t'][ia_], truth[fa])
                te_b, re_b = labels(L['head'][ib_], L['t'][ib_], truth[fb])
                for N in N_list:
                    ha, ta, sa = L['head'][ia_, :N], L['t'][ia_, :N], L['score'][ia_, :N]
                    hb, tb, sb = L['head'][ib_, :N], L['t'][ib_, :N], L['score'][ib_, :N]
                    tra = -1 if control else first_true(te_a, re_a, N)
                    trb = -1 if control else first_true(te_b, re_b, N)
                    for tol in tols:
                        row = dict(frame=fb, partners=str(fa), gap=g, N=N, tol_m=tol, tol_rel=tol_rel, tol_deg=tol_deg,
                                   qidx=ib_, half=ib_ % 2, overlap_oracle=ov_true(fa, fb), true_rank=trb,
                                   true_rank_partner=tra, chain_ok=mo is not None, n_agree=0, n_agree_tt=0,
                                   n_agree_false=0, true_pair_agrees=False, accepted=False, hyp=-1, hyp_partner=-1,
                                   joint=np.nan, score=np.nan, score_partner=np.nan, te=np.nan, re=np.nan,
                                   te_partner=np.nan, re_partner=np.nan)
                        if mo is not None:
                            phi, d = mo
                            ia, ib = SC.agreeing(ha, ta, hb, tb, phi, d, tol + tol_rel * float(np.hypot(*d)), tol_deg,
                                                 L['scale'][ia_, :N] if motion.query_units else None)
                            if len(ia):
                                if control:
                                    ta_ok = tb_ok = np.zeros(len(ia), bool)
                                    wrong = np.ones(len(ia), bool)
                                else:
                                    ta_ok = (te_a[ia] <= FOUND_M) & (re_a[ia] <= FOUND_DEG)
                                    tb_ok = (te_b[ib] <= FOUND_M) & (re_b[ib] <= FOUND_DEG)
                                    wrong = (te_a[ia] > WRONG_M) | (te_b[ib] > WRONG_M)
                                bp = SC.best_pair(ia, ib, sa, sb)
                                row.update(n_agree=len(ia), n_agree_tt=int((ta_ok & tb_ok).sum()),
                                           n_agree_false=int(wrong.sum()), true_pair_agrees=bool((ta_ok & tb_ok).any()),
                                           accepted=True, hyp=bp[1], hyp_partner=bp[0], joint=bp[2],
                                           score=float(sb[bp[1]]), score_partner=float(sa[bp[0]]),
                                           te=float(te_b[bp[1]]), re=float(re_b[bp[1]]),
                                           te_partner=float(te_a[bp[0]]), re_partner=float(re_a[bp[0]]))
                        rows.append(row)
    return rows


def support_rows(L, frames, blocks, motion, truth, member_sets, N_list, tols, tol_rel, tol_deg, control: bool,
                 extra_cols):
    """Rows of the window and indep modes. ``member_sets``: dict q -> (list of earlier member frames, dict of
    columns); a query absent from it has no member set (not answered)."""
    idx = {int(f): k for k, f in enumerate(frames)}
    rows = []
    for blk in blocks:
        for fq in (int(x) for x in blk):
            if fq not in member_sets:
                continue
            fw, cols = member_sets[fq]
            n = len(fw) + 1
            iq = idx[fq]
            te_q, re_q = labels(L['head'][iq], L['t'][iq], truth[fq])
            lab_w = [labels(L['head'][idx[w]], L['t'][idx[w]], truth[w]) for w in fw]
            for N in N_list:
                trq = -1 if control else first_true(te_q, re_q, N)
                n_true_members = int(trq >= 0) + (0 if control else sum(first_true(te, re, N) >= 0 for te, re in lab_w))
                istrue = np.zeros(N, bool) if control else ((te_q[:N] <= FOUND_M) & (re_q[:N] <= FOUND_DEG))
                for tol in tols:
                    others = []
                    for w in fw:
                        mo = motion(fq, w)
                        if mo is None:
                            continue
                        iw = idx[w]
                        others.append((L['head'][iw, :N], L['t'][iw, :N], L['score'][iw, :N], mo[0], mo[1]))
                    sup = np.ones(N, np.int64)
                    joint = L['score'][iq, :N].astype(np.float64).copy()
                    part = np.full((N, len(fw)), -1, np.int64)
                    for j, o in enumerate(others):
                        s1, j1, p1 = SC.window_support(L['head'][iq, :N], L['t'][iq, :N], np.zeros(N), [o],
                                                       tol + tol_rel * float(np.hypot(*o[4])), tol_deg,
                                                       L['scale'][iq, :N] if motion.query_units else None)
                        sup += s1 - 1
                        joint += j1
                        part[:, j] = p1[:, 0]
                    for kk in range(2, n + 1):
                        ok = (sup >= kk) & np.isfinite(joint)
                        row = dict(frame=fq, partners=';'.join(map(str, fw)), n=n, k=kk, N=N, tol_m=tol,
                                   tol_rel=tol_rel, tol_deg=tol_deg, qidx=iq, half=iq % 2, true_rank=trq,
                                   true_members=n_true_members, links=len(others), n_support=int(ok.sum()),
                                   n_support_true=int((ok & istrue).sum()), true_supported=bool((ok & istrue).any()),
                                   accepted=False, hyp=-1, hyp_partner='', joint=np.nan, support=0, score=np.nan,
                                   te=np.nan, re=np.nan, **cols, **extra_cols)
                        if ok.any():
                            c = np.flatnonzero(ok)
                            b = int(c[np.lexsort((c, -joint[c]))[0]])
                            row.update(accepted=True, hyp=b, joint=float(joint[b]), support=int(sup[b]),
                                       hyp_partner=';'.join(map(str, part[b])), score=float(L['score'][iq, b]),
                                       te=float(te_q[b]), re=float(re_q[b]))
                        rows.append(row)
    return rows


def indep_members(blocks, units, motion, m: int, ovm: float, max_gap: int = 40, direction: str = 'past',
                  ov_true=None) -> dict:
    """Independent views of every query (no truth): going back from q (``direction='both'``: also forward, nearest
    in time first, the earlier one first) at most ``max_gap`` query steps of its block, a query is taken if its
    footprint overlap (from ``motion``) with q and with every query already taken is at most ``ovm``, until ``m``
    are taken. Returns {q: (sorted member frames, columns)}; a query with fewer than ``m`` members is absent.
    ``ov_true`` (ORACLE overlap): optional diagnosis column ``overlap_oracle``."""
    ms = {}
    for blk in blocks:
        blk = [int(x) for x in blk]
        for k, fq in enumerate(blk):
            taken, ovs = [], []
            offs = [s * g for g in range(1, max_gap + 1) for s in ((-1,) if direction == 'past' else (-1, 1))]
            for off in offs:
                if not 0 <= k + off < len(blk):
                    continue
                fw = blk[k + off]
                o = units.overlap(fq, fw, motion)
                if not (o <= ovm):
                    continue
                if all(units.overlap(t_, fw, motion) <= ovm for t_ in taken):
                    taken.append(fw)
                    ovs.append(o)
                    if len(taken) == m:
                        break
            if len(taken) == m:
                taken.sort()
                gaps = [blk.index(fq) - blk.index(t_) for t_ in taken]   # > 0: earlier member
                cols = dict(members=m, ov_max=ovm, first_gap=max(abs(g_) for g_ in gaps), delay=max(0, -min(gaps)),
                            gaps=';'.join(map(str, gaps)))
                if ov_true is not None:
                    cols['overlap_oracle'] = max(ov_true(fq, t_) for t_ in taken)
                ms[fq] = (taken, cols)
    return ms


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
    ap.add_argument('--strip', type=int, default=0, help='half length of the strips of the list (0: single images)')
    ap.add_argument('--motion', choices=['oracle', 'image', 'noisy'], default='oracle',
                    help='noisy: ORACLE motion plus Gaussian errors that grow with the distance (--noise)')
    ap.add_argument('--noise', type=float, nargs=2, default=[0.0, 0.0],
                    help='noisy: position error (share of the distance, 1 sigma per axis), heading error (deg per '
                         '100 m, 1 sigma)')
    ap.add_argument('--mode', choices=['pair', 'window', 'indep'], default='pair')
    ap.add_argument('--gaps', type=int, nargs='+', default=[1, 2, 4, 8])
    ap.add_argument('--windows', nargs='+', default=['3', '5', '9'], help='n[:step] (queries, step in query steps)')
    ap.add_argument('--members', type=int, nargs='+', default=[1, 2], help='indep: earlier independent views')
    ap.add_argument('--ov-max', type=float, nargs='+', default=[0.0], help='indep: largest footprint overlap')
    ap.add_argument('--max-gap', type=int, default=40, help='indep: query steps back at most')
    ap.add_argument('--direction', choices=['past', 'both'], default='past',
                    help='indep: members among earlier queries only (causal) or also later ones (a delayed answer)')
    ap.add_argument('--N', type=int, nargs='+', default=[100, 300, 1000])
    ap.add_argument('--tol', type=float, nargs='+', default=[5.0, 10.0, 20.0])
    ap.add_argument('--tol-rel', type=float, nargs='+', default=[0.0],
                    help='the tolerance grows by this share of the distance')
    ap.add_argument('--tol-deg', type=float, nargs='+', default=[5.0])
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
    tcache = {}

    def truth_of(f):                                   # evaluation and ORACLE only
        if int(f) not in tcache:
            tcache[int(f)] = F.true_similarity(int(f), M, HEIGHT)
        return tcache[int(f)]
    truth = {int(f): truth_of(f) for f in frames}
    nad, scl, gsd = motion_inputs(cached)
    units = Units(cached, a.strip, nad, scl, gsd)
    motion = Motions(a.motion, cached, truth_of, nad, scl, gsd, noise=tuple(a.noise))
    oracle = motion if a.motion == 'oracle' else Motions('oracle', cached, truth_of, nad, scl, gsd)

    def ov_true(fa, fb):                               # ORACLE overlap (truth poses), a diagnosis column
        return units.overlap(fa, fb, oracle)
    mname = a.motion + (f'{a.noise[0]:g}-{a.noise[1]:g}' if a.motion == 'noisy' else '')
    rid = f'sq-{a.name}-{mname}-{a.mode}' + ('-both' if a.mode == 'indep' and a.direction == 'both' else '') \
        + (f'-{a.tag}' if a.tag else '')
    member_sets = {}                                   # setting key -> {q: (members, columns)}
    if a.mode == 'window':
        for w in a.windows:
            n, step = (int(x) for x in (w.split(':') + ['1'])[:2])
            ms = {}
            for blk in blocks:
                for k in range(step * (n - 1), len(blk)):
                    fw = [int(blk[k - step * m]) for m in range(n - 1, 0, -1)]
                    ms[int(blk[k])] = (fw, dict(step=step, first_gap=step * (n - 1)))
            member_sets[('n', n, step)] = ms
    elif a.mode == 'indep':
        for m in a.members:
            for ovm in a.ov_max:
                member_sets[('m', m, ovm)] = indep_members(blocks, units, motion, m, ovm, a.max_gap, a.direction,
                                                           ov_true)
    dfs = {}
    for control, L in ((False, Ld), (True, Lc)):
        rows = []
        for tol_rel in a.tol_rel:
            for tol_deg in a.tol_deg:
                if a.mode == 'pair':
                    rows += pair_rows(L, frames, blocks, motion, truth, ov_true, a.N, a.tol, tol_rel, tol_deg, a.gaps,
                                      control)
                else:
                    for key, ms in member_sets.items():
                        rows += support_rows(L, frames, blocks, motion, truth, ms, a.N, a.tol, tol_rel, tol_deg,
                                             control, {})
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
    keys = {'pair': ['gap'], 'window': ['n', 'step', 'k'], 'indep': ['members', 'ov_max', 'k']}[a.mode]
    keys = keys + ['N', 'tol_m', 'tol_rel', 'tol_deg']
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
            s.update(true_supported=int(d.true_supported.sum()), control_supported=int(c.accepted.sum()),
                     first_gap_median=float(d.first_gap.median()),
                     delay_median=float(d.delay.median()) if 'delay' in d else 0.0)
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
            line += (f": q {s['queries']} (gap med {s['first_gap_median']:g}, delay med {s['delay_median']:g}) "
                     f"true in N {s['true_in_list']} true supported {s['true_supported']}")
        line += (f" | no threshold: found {s['found']} near {s['near']} wrong {s['wrong_place']} control "
                 f"{s['control_accepted']} | halves: found {f_} near {n_} wrong {w_} control {c_} "
                 f"(thr {t0_:.1f}/{t1_:.1f})")
        print(line, flush=True)
    json.dump(dict(run=rid, list=a.list, nim=a.nim or nim_name(a.list), motion=a.motion, mode=a.mode,
                   score_key=a.score_key, strip=a.strip, direction=a.direction, noise=a.noise,
                   max_gap=a.max_gap, rows=summ, seconds=time.time() - t0),
              open(f'{RES}/{rid}.json', 'w'), indent=1)
    print(f'{time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
