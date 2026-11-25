"""Decision without images on the re-scored hypothesis lists (agent "noimg", docs/sat_noimg_report.md; the variant
is declared in docs/scale_plan.md section 10.24).

    M="scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python"
    # the threshold of the rule of one view from ALL tune queries and their control (frozen before the report run)
    $M scripts/aerial/ni_decide.py freeze --stats tk2460-t12-s0-rts tk2460s-t12-s3-rts --out ni-thresholds
    # the image motion chain and the flight blocks of a part (no result file is read)
    $M scripts/aerial/ni_decide.py chain --part report
    # the decision (tune validation: --thr-halves; held-out part: --thr <frozen value>)
    $M scripts/aerial/ni_decide.py decide --list pc-hyp1000-g2-tk2460-t12-s0-rts.npz --strip 0 \
        --source pc-hyp1000-pc-tk2460-t12-g512-s0-ordnfa.npz --thr-halves tk2460-t12-s0-rts --tag tune-s0

Input: a re-scored list (``g2_eval.py --write-list``: the best 300 hypotheses of the vote after the second
geometric check, sorted by ``score2``, refined poses and scale) and its not-in-map control (``-nim``).
Rules (all on the first hypothesis of each list; the answer is always the first hypothesis of the query itself):
- one view: accepted if its ``score2`` is above the threshold of the tail rule 1e-3 (``g2_eval.tail_threshold``);
- two views: accepted if the first hypothesis of the query and that of its partner agree (``seqcheck``: image
  motion chain, 10 m + 10% of the distance, 5 deg). The partner is the nearest query of the same flight block whose
  footprint overlaps that of the query by at most 0.1 (from the image motion), at most 40 query steps away
  (``sq_eval.indep_members``): earlier queries only (``past``), or earlier and later ones (``both``, a delayed
  answer). A query without such a partner is not answered by this rule;
- union: one view or two views.
The control runs the same decision on the control lists (same partners); every acceptance there is false.
No image, no tile and no truth enters the decision. The truth enters only in ``label`` (the evaluation columns);
the half-split thresholds of the tune validation (``--thr-halves``) are calibrated on the tune truth as in
``g2_eval.evaluate``. Writes results/ni-<tag>-{past,both}.csv and the control's -nim.csv (one row per query) and
results/ni-<tag>.json (the counts).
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
import g2_eval as G  # noqa: E402
import sq_eval as SE  # noqa: E402
from sq_motion import HEIGHT, blocks_of, motion_inputs  # noqa: E402

from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial import seqcheck as SC  # noqa: E402
from ellipse_recog.aerial.data import OUT  # noqa: E402

RES = f'{OUT}/results'
N_CHECK = 300                                         # hypotheses re-scored by the second check
P_QUERY = 1e-3                                        # tail rule: false acceptances per query
SCORE = 'lsd'                                         # score2 expression of the tune lists (g2_eval.SCORES)
TWO = dict(members=1, ov_max=0.1, max_gap=40, tol_m=10.0, tol_rel=0.1, tol_deg=5.0)
FOUND_M, FOUND_DEG, WRONG_M = SE.FOUND_M, SE.FOUND_DEG, SE.WRONG_M


def control_name(stats_name: str) -> str:
    return stats_name.replace('-s0-', '-s0-nim-').replace('-s3-', '-s3-nim-')


# ---------------------------------------------------------------- thresholds of the rule of one view
def frozen_threshold(stats_name: str, N: int = N_CHECK, p_query: float = P_QUERY) -> dict:
    """Tail threshold from ALL queries of a (tune) statistics file and of its control; the larger value is used."""
    d, c = G.load(stats_name), G.load(control_name(stats_name))
    rows = np.arange(len(d['frame']))
    t_in = G.tail_threshold(G.score_of(d, SCORE), d, rows, N, p_query)
    t_c = G.tail_threshold(G.score_of(c, SCORE), c, rows, N, p_query)
    return dict(stats=stats_name, control=control_name(stats_name), score=SCORE, score_expr=G.SCORES[SCORE], N=N,
                p_query=p_query, queries=len(rows), thr_in_map=t_in, thr_control=t_c, thr=max(t_in, t_c))


def half_thresholds(stats_name: str, frames, N: int = N_CHECK):
    """Tune validation: the threshold of each query from the other half (``g2_eval.evaluate``, rule ``tail``)."""
    d, c = G.load(stats_name), G.load(control_name(stats_name))
    df, cf, thr = G.evaluate(d, c, SCORE, N, 'tail')
    assert np.array_equal(df.frame.to_numpy(), frames)
    return df.thr.to_numpy(), (df, cf, thr)


# ---------------------------------------------------------------- the decision (no truth)
def one_view(L, thr):
    s = L['score'][:, 0]
    return s, np.isfinite(s) & (s > thr)


class Flight:
    """Processed frames, footprints and the image motion chain (no truth)."""

    def __init__(self, strip: int):
        self.cached = Q.cached_frames()
        nad, scl, gsd = motion_inputs(self.cached)
        self.units = SE.Units(self.cached, strip, nad, scl, gsd)
        self.motion = SE.Motions('image', self.cached, None, nad, scl, gsd)


def two_views(L, frames, flight: Flight, direction: str):
    """Partner, its signed gap (> 0: earlier) and the agreement of the first hypotheses, per query."""
    blocks = blocks_of(frames, flight.cached)
    ms = SE.indep_members(blocks, flight.units, flight.motion, TWO['members'], TWO['ov_max'], TWO['max_gap'],
                          direction)
    idx = {int(f): k for k, f in enumerate(frames)}
    n = len(frames)
    partner, gap, acc = np.full(n, -1), np.zeros(n, int), np.zeros(n, bool)
    for fq, (fw, cols) in ms.items():
        q, w = idx[fq], int(fw[0])
        partner[q], gap[q] = w, int(cols['gaps'])
        mo = flight.motion(fq, w)                       # w in the frame of q
        if mo is None:
            continue
        iw = idx[w]
        tol = TWO['tol_m'] + TWO['tol_rel'] * float(np.hypot(*mo[1]))
        sup, joint, _ = SC.window_support(L['head'][q, :1], L['t'][q, :1], L['score'][q, :1],
                                          [(L['head'][iw, :1], L['t'][iw, :1], L['score'][iw, :1], mo[0], mo[1])],
                                          tol, TWO['tol_deg'], L['scale'][q, :1] if flight.motion.query_units else None)
        acc[q] = bool(sup[0] >= 2 and np.isfinite(joint[0]))
    block = np.zeros(n, int)
    for b, blk in enumerate(blocks):
        block[[idx[int(f)] for f in blk]] = b
    return partner, gap, acc, block


# ---------------------------------------------------------------- labels (the only place of the truth)
def label(frames, L, source: str, control: bool, N: int = N_CHECK):
    """te, re of the first hypothesis (refined pose) against the truth (``Frames.true_similarity``, as
    ``sq_eval``); the true place among the best N of the source list (list pose, as ``g2_eval``)."""
    from ellipse_recog.aerial.data import Frames, Mount
    F, M = Frames(), Mount.load()
    src = np.load(source if os.path.isabs(source) else f'{RES}/{source}')
    assert np.array_equal(src['frame'].astype(int), frames)
    te, re, tin = np.full(len(frames), np.nan), np.full(len(frames), np.nan), np.zeros(len(frames), bool)
    for q, f in enumerate(frames):
        tp = F.true_similarity(int(f), M, HEIGHT)
        a, b = SE.labels(L['head'][q, :1], L['t'][q, :1], tp)
        te[q], re[q] = a[0], b[0]
        sa, sb = SE.labels(src['head'][q, :N].astype(np.float64), src['t'][q, :N, :2].astype(np.float64), tp)
        tin[q] = bool(((sa <= FOUND_M) & (sb <= FOUND_DEG)).any())
    if control:
        assert not tin.any(), 'the control holds a true hypothesis'
    return te, re, tin


def outcome_columns(df: pd.DataFrame, control: bool) -> pd.DataFrame:
    first = (df.te <= FOUND_M) & (df.re <= FOUND_DEG) & np.isfinite(df.score2)
    df['true_first'] = first & (not control)
    df['found'] = df.accepted & df.true_first
    df['wrong_place'] = df.accepted & ((df.te > WRONG_M) | control)
    df['near'] = df.accepted & ~df.found & ~df.wrong_place
    return df


def counts(df, cf, acc: str, answerable=None) -> dict:
    ok = df[acc] if answerable is None else df[acc] & answerable
    r = dict(found=int((ok & df.true_first).sum()), near=int((ok & ~df.true_first & (df.te <= WRONG_M)).sum()),
             wrong=int((ok & (df.te > WRONG_M)).sum()), control=int(cf[acc].sum()))
    if answerable is not None:
        r['answerable'] = int(answerable.sum())
    return r


# ---------------------------------------------------------------- commands
def cmd_freeze(a):
    out = {}
    for s in a.stats:
        r = frozen_threshold(s, a.N)
        out[s] = r
        print(f"{s}: tail {r['p_query']:g}, N {r['N']}, {r['queries']} queries: in-map {r['thr_in_map']:.4f}, "
              f"control {r['thr_control']:.4f} -> threshold {r['thr']:.4f}", flush=True)
    path = f'{RES}/{a.out}.json'
    json.dump(dict(out, written=time.strftime('%Y-%m-%d %H:%M:%S')), open(path, 'w'), indent=1)
    print('wrote', path)


def cmd_chain(a):
    """Blocks of a part and the image motion links between its consecutive frames (and the strip members)."""
    from run import part_frames
    from ellipse_recog.aerial.data import Frames
    cached = Q.cached_frames()
    frames = part_frames(Frames(), a.part, cached)
    tab = Q.motion_table()
    pos = np.searchsorted(cached, frames)
    print(f'{a.part}: {len(frames)} frames, all processed: {bool((cached[pos] == frames).all())}; '
          f'processed frames {len(cached)} ({cached[0]}-{cached[-1]}); motion links {len(tab)}')
    for b, blk in enumerate(blocks_of(frames, cached)):
        k0, k1 = np.searchsorted(cached, [blk[0], blk[-1]])
        span = cached[max(0, k0 - a.strip):k1 + a.strip + 1]
        links = [(int(x), int(y)) for x, y in zip(span[:-1], span[1:])]
        bad = [lk for lk in links if lk not in tab or not np.isfinite(tab[lk][0]).all() or tab[lk][1] < 15]
        inl = [tab[lk][1] for lk in links if lk in tab]
        print(f'block {b}: frames {blk[0]}-{blk[-1]}, {len(blk)} queries ({2.5 * (len(blk) - 1):.0f} s); links with '
              f'the strip members ({span[0]}-{span[-1]}) {len(links)}, missing or below 15 inliers {len(bad)} {bad}; '
              f'inliers min {min(inl) if inl else 0}')


def cmd_decide(a):
    t0 = time.time()
    Ld = SE.load_list(a.list, 'score2', 1)
    Lc = SE.load_list(a.nim or SE.nim_name(a.list), 'score2', 1)
    frames = Ld['frame']
    assert np.array_equal(frames, Lc['frame'])
    if a.thr_halves:
        thr, (gdf, gcf, gthr) = half_thresholds(a.thr_halves, frames)
        thr_txt = f"halves (even cal {gthr['even']:.4f}, odd cal {gthr['odd']:.4f})"
    else:
        thr = np.full(len(frames), float(a.thr))
        thr_txt = f'frozen {a.thr:.4f}'
    flight = Flight(a.strip)
    dec = {}
    for control, L in ((False, Ld), (True, Lc)):
        s1, acc1 = one_view(L, thr)
        for direction in ('past', 'both'):
            partner, gap, acc2, block = two_views(L, frames, flight, direction)
            dec[control, direction] = pd.DataFrame(dict(
                frame=frames, block=block, qidx=np.arange(len(frames)), half=np.where(np.arange(len(frames)) % 2,
                                                                                     'odd', 'even'),
                score2=s1, thr=thr, one_view=acc1, partner=partner, partner_gap=gap, two_views=acc2,
                accepted=acc1 | acc2))
    t_dec = time.time() - t0
    # ---- labels: the truth from here on
    summ = dict(list=a.list, nim=a.nim or SE.nim_name(a.list), source=a.source, strip=a.strip, thr=thr_txt,
                two_views=TWO, decision_seconds=t_dec)
    for control, L in ((False, Ld), (True, Lc)):
        src = SE.nim_name(a.source) if control else a.source
        te, re, tin = label(frames, L, src, control)
        for direction in ('past', 'both'):
            df = dec[control, direction]
            df['te'], df['re'], df['true_in_300'] = te, re, tin
            dec[control, direction] = outcome_columns(df, control)
    for direction in ('past', 'both'):
        df, cf = dec[False, direction], dec[True, direction]
        for control, x in ((False, df), (True, cf)):
            out = f'{RES}/ni-{a.tag}-{direction}{"-nim" if control else ""}.csv'
            x.to_csv(out + '.tmp', index=False)
            os.replace(out + '.tmp', out)
            print('wrote', out, len(x), 'rows')
        r = dict(queries=len(df), true_in_300=int(df.true_in_300.sum()), true_first=int(df.true_first.sum()),
                 one_view=counts(df, cf, 'one_view'),
                 two_views=counts(df, cf, 'two_views', df.partner >= 0),
                 union=counts(df, cf, 'accepted'))
        r['two_views']['answerable_control'] = int((cf.partner >= 0).sum())
        summ[direction] = r
        if a.thr_halves and direction == 'past':     # the rule of one view equals g2_eval's per query
            assert np.array_equal(gdf.accepted.to_numpy(), df.one_view.to_numpy())
            assert np.array_equal(gcf.accepted.to_numpy(), cf.one_view.to_numpy())
        fmt = lambda c: f"{c['found']} / {c['near']} / {c['wrong']} / {c['control']}"  # noqa: E731
        print(f"{a.tag} {direction}: {r['queries']} queries, true in 300 {r['true_in_300']}, true first "
              f"{r['true_first']} | one view {fmt(r['one_view'])} | two views {fmt(r['two_views'])} of "
              f"{r['two_views']['answerable']} answerable | union {fmt(r['union'])}  (found / near / wrong / control)",
              flush=True)
    json.dump(summ, open(f'{RES}/ni-{a.tag}.json', 'w'), indent=1, default=float)
    print(f'decision {t_dec:.1f} s, total {time.time() - t0:.1f} s')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('freeze')
    f.add_argument('--stats', nargs='+', required=True, help='g2-stats-<name>.npz of the tune part (control: -nim)')
    f.add_argument('--N', type=int, default=N_CHECK)
    f.add_argument('--out', default='ni-thresholds')
    c = sub.add_parser('chain')
    c.add_argument('--part', default='report', choices=['tune', 'report'])
    c.add_argument('--strip', type=int, default=3, help='half length of the strips (links of their members)')
    d = sub.add_parser('decide')
    d.add_argument('--list', required=True, help='re-scored list pc-hyp1000-g2-*.npz (results/ name or path)')
    d.add_argument('--nim', default=None, help='its control (default: -nim before the order suffix)')
    d.add_argument('--strip', type=int, default=0)
    d.add_argument('--source', required=True, help='the list before the check (labels: true place in the best 300)')
    g = d.add_mutually_exclusive_group(required=True)
    g.add_argument('--thr', type=float, help='frozen threshold of the rule of one view')
    g.add_argument('--thr-halves', help='tune validation: stats name; threshold of each query from the other half')
    d.add_argument('--tag', required=True, help='run id: results/ni-<tag>-{past,both}.csv')
    a = ap.parse_args()
    {'freeze': cmd_freeze, 'chain': cmd_chain, 'decide': cmd_decide}[a.cmd](a)


if __name__ == '__main__':
    main()
