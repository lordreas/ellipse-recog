"""The frozen descriptor variant on development flights (agent "desc", docs/sat_desc.md section 8 "New flights").

Steps (``--seq AMtown02 | AMvalley01``; ``AMtown01-tune`` for identity checks):

- ``codes``   query codes: SuperPoint dense descriptors at 0.5 m on 12 rotation banks of the levelled query image
              (the devrun agent's ``img025`` cache), sampled at the flight's Harris corners (``harris05_d12k_ow4``, and
              ``harris05_d5k_ow4`` for the transfer check), 32-byte codes of the map PCA of AMtown01
              (``desc/pca_sp50_m32.npz``) -> ``desc/dev/<seq>/query_R12_<det>.npz``;
- ``lists``   the groups of a vote run (``pieces_runs/<tag>``) with the tail score of ``sc_groups.py`` (density of the
              dense count corners within 40 m, 2 m, direction share 20/90, n = the query's dense corners), merged in
              tail order (``pc_order.merged_rank``, 1,000 kept) over all 100 pieces, and the control (the same without
              the pieces of the flight area, ``ds_devio.flight_pieces``) -> ``results/ds-dev-hyp1000-<run>[-nim].npz``;
- ``rescore`` the descriptor count of every hypothesis (``ds_rescore.py`` rule: dense corners, 2 m, one-to-one,
              direction 10 deg, code cosine >= the 1/64 threshold of AMtown01, bank of the hypothesis heading; tail at
              p / 64) -> ``results/ds-dev-rs-<run>[-nim].npz``;
- ``decide``  the list re-ordered by the descriptor tail (best 300) and ``ni_decide.cmd_decide`` unchanged with the
              FROZEN threshold, the flight's image motion chain and its truth (labels only) ->
              ``results/ni-ds-dev-<run>-{past,both}[-nim].csv``;
- ``table``   per-query table ``results/ds-dev-<run>-queries.csv`` and the summary (with AGL bands).

    M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH .venv/bin/python"
    $M scripts/aerial/ds_dev.py codes --seq AMtown02
    $M scripts/aerial/ds_dev.py lists --seq AMtown02 --tag ds-dev-AMtown02-d12f8 --run AMtown02-d12f8
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import bdtrc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_devio as DV  # noqa: E402
import ds_lib as D  # noqa: E402

FROZEN_THR = 74.75394213623343        # one-view threshold of d12f8 + descriptor count, 2,460 km2 tune (ds-decide json)
KEEP_COUNT = 64
R_BANKS = 12
REACH, R_COUNT, F_DIR, TOL = 40.0, 2.0, 2 * 10.0 / 90.0, math.radians(10.0)
BANDS = [(0, 60), (60, 90), (90, 120), (120, 150), (150, 1e9)]


def qfile(seq, det):
    return f'{DV.DSDEV}/{seq}/query_R12_{det}.npz'


# ------------------------------------------------------------------------------------------------ codes
def cmd_codes(a):
    from ds_mapdesc import Coder
    seq = DV.make_seq(a.seq)
    dsc = D.Describer('sp')
    cod = Coder(dsc.dev)
    os.makedirs(f'{DV.DSDEV}/{a.seq}', exist_ok=True)
    out = {det: {} for det in a.dets}
    t0 = time.time()
    for k, fr in enumerate(seq.frames):
        img, valid, nad = _load_img(seq, fr)
        S = D.canvas_size(valid, nad, 0.5)
        angs = [2 * math.pi * b / R_BANKS for b in range(R_BANKS)]
        h = float(np.load(f'{seq.img}/{int(fr):06d}.npz')['height'])
        qs = {det: seq.points(fr, det)[0] * h / 80.0 for det in a.dets}
        codes = {det: [] for det in a.dets}
        for b0 in range(0, R_BANKS, a.batch):          # banks in batches (memory of the processor run)
            ab = angs[b0:b0 + a.batch]
            f = dsc.dense(np.stack([D.rotated_canvas(img, valid, nad, th, 0.5, S)[0] for th in ab]))
            for det in a.dets:
                smp = dsc.sample(f, [D.canvas_pixels(qs[det], th, 0.5, S) for th in ab], (S, S))
                codes[det] += [cod(d).cpu().numpy() for d in smp]
            del f
        for det in a.dets:
            out[det][f'f{int(fr)}'] = np.stack(codes[det])
        if k % 50 == 0:
            print(f'{a.seq} codes: {k}/{len(seq.frames)} {time.time() - t0:.0f} s', flush=True)
    for det in a.dets:
        np.savez(qfile(a.seq, det), **out[det])
    print(f'{a.seq}: codes of {len(seq.frames)} queries, {time.time() - t0:.0f} s', flush=True)


def _load_img(seq, fr):
    import cv2
    img = cv2.imread(f'{seq.img}/{int(fr):06d}.png', cv2.IMREAD_COLOR)[..., ::-1]
    z = np.load(f'{seq.img}/{int(fr):06d}.npz')
    return np.ascontiguousarray(img), z['valid'].astype(bool), np.asarray(z['nadir'], float)


# ------------------------------------------------------------------------------------------------ lists
def run_dir(tag):
    for root in (f'{D.OUT}/pieces_runs', f'{DV.DEV}/pieces_runs'):
        if os.path.exists(f'{root}/{tag}/meta.json'):
            return f'{root}/{tag}'
    raise SystemExit(f'no run {tag}')


COUNT_DET = 'harris05_d12k_ow4'                        # the count corners of the query (round 3 sets it)


def ncount(seq):
    return np.array([len(seq.points(f, COUNT_DET)[0]) for f in seq.frames])


def piece_groups(rdir, p, ncnt, cache):
    """Groups of piece p with the tail score (``ds_eval.groups`` with the flight's count-corner numbers)."""
    from ellipse_recog.aerial import pieces as PC
    meta = json.load(open(f'{rdir}/meta.json'))
    z = np.load(f'{rdir}/s0/{p:04d}.npz')
    if cache.get('p') != p:
        z0 = np.load(f'{meta["map_dir_pieces"]}/{p:04d}.npz')
        cx, _ = PC.piece_count_set(z0['c0'], z0['c1'], meta['margin'], meta['half'], meta['count_variant'],
                                   meta.get('area'))
        cache['tree'], cache['p'] = cKDTree(cx[:, :2]), p
    c = z['g_count'].astype(np.int64)
    ok = c >= 0
    pos = z['g_t'][:, :, :2][ok]
    dens = cache['tree'].query_ball_point(pos, REACH, return_length=True) / (math.pi * REACH ** 2)
    pp = np.clip((1 - np.exp(-dens * math.pi * R_COUNT ** 2)) * F_DIR, 1e-4, 1 - 1e-9)
    n = np.broadcast_to(ncnt[:, None], c.shape)
    tail = np.zeros(c.shape)
    tail[ok] = -np.log10(np.maximum(bdtrc(np.maximum(c[ok] - 1, 0), n[ok], pp), 1e-300))
    tail[ok & (c <= 0)] = 0.0
    out = dict(count=z['g_count'], votes=z['g_votes'], t=z['g_t'][:, :, :2], head=z['g_head'], tail=tail,
               frame=z['frame'])
    for k in ('candidates', 'candidates_dir', 'cand_dironly', 'cand_desc', 'ms', 'ms_desc', 'votes_true',
              'rank_chosen'):
        if k in z.files:
            out[k] = z[k]
    return out


def cmd_lists(a):
    from ds_eval import merged
    from pc_order import merged_rank
    seq = DV.make_seq(a.seq)
    rdir = run_dir(a.tag)
    meta = json.load(open(f'{rdir}/meta.json'))
    files = sorted(f for f in glob.glob(f'{rdir}/s0/[0-9]*.npz') if '.tmp' not in f)
    pieces = [int(os.path.basename(f)[:4]) for f in files]
    if getattr(a, 'npieces', 100) and len(pieces) != getattr(a, 'npieces', 100):
        raise SystemExit(f'{a.tag}: {len(pieces)} pieces, not {getattr(a, "npieces", 100)}')
    drop = DV.flight_pieces(seq, meta)
    print(f'{a.seq}: control = pieces {sorted(drop)} left out', flush=True)
    ncnt = ncount(seq)
    cache = {}
    G = {}
    t0 = time.time()
    for p in pieces:
        G[p] = piece_groups(rdir, p, ncnt, cache)
        assert np.array_equal(G[p]['frame'], seq.frames)
    print(f'groups read and scored: {time.time() - t0:.0f} s', flush=True)
    nq = len(seq.frames)
    per = {'': [], '-nim': []}
    rows = []
    for q, fr in enumerate(seq.frames):
        R, tt, _ = seq.truth(int(fr))
        hq = DV.heading(R)
        for suf, dr in (('', set()), ('-nim', drop[q] if isinstance(drop, dict) else drop)):
            g = merged(G, pieces, q, 512, drop=dr)
            ist = np.zeros(len(g['count']), bool) if suf else \
                (np.hypot(*(g['t'] - tt).T) <= 10.0) & (np.degrees(np.abs((g['head'] - hq + np.pi) % (2 * np.pi) - np.pi)) <= 5.0)
            rk, kept = merged_rank(g['tail'], g['count'], g['votes'], g['t'], g['head'], ist)
            per[suf].append((kept[:1000], g))
            if not suf:
                row = dict(frame=int(fr), agl=seq.agl(fr), rank_tail=rk, true_verified=int(ist.any()))
                fp = [p for p in pieces if 'votes_true' in G[p]]
                vt = [int(G[p]['votes_true'][q]) for p in fp]
                row['votes_true'] = max(vt) if vt else -1
                row['rank_chosen'] = max(int(G[p]['rank_chosen'][q]) for p in fp) if fp else -1
                for k in ('candidates', 'candidates_dir', 'cand_dironly', 'cand_desc', 'ms', 'ms_desc'):
                    if k in G[pieces[0]]:
                        row[k] = float(sum(G[p][k][q] for p in pieces))
                rows.append(row)
    for suf, lst in per.items():
        out = dict(count=np.full((nq, 1000), -1, np.int32), votes=np.zeros((nq, 1000), np.int32),
                   t=np.full((nq, 1000, 3), np.nan), head=np.full((nq, 1000), np.nan),
                   piece=np.full((nq, 1000), -1, np.int32), score=np.full((nq, 1000), np.nan))
        for q, (kept, g) in enumerate(lst):
            out['count'][q, :len(kept)] = g['count'][kept]
            out['votes'][q, :len(kept)] = g['votes'][kept]
            out['t'][q, :len(kept), :2] = g['t'][kept]
            out['t'][q, :len(kept), 2] = 0.0
            out['head'][q, :len(kept)] = g['head'][kept]
            out['piece'][q, :len(kept)] = g['piece'][kept]
            out['score'][q, :len(kept)] = g['tail'][kept]
        np.savez(f'{D.RES}/ds-dev-hyp1000-{a.run}{suf}.npz', frame=seq.frames, **out)
    df = pd.DataFrame(rows)
    df.to_csv(f'{D.RES}/ds-dev-{a.run}-vote.csv', index=False)
    rk = df.rank_tail
    print(f'{a.run}: true in the list {int((rk >= 0).sum())}, first {int((rk == 0).sum())}, in 20 '
          f'{int(((rk >= 0) & (rk < 20)).sum())}, in 300 {int(((rk >= 0) & (rk < 300)).sum())}; true bin verified '
          f'{int((df.rank_chosen >= 0).sum())}', flush=True)


# ------------------------------------------------------------------------------------------------ rescore
def cmd_rescore(a):
    from ds_mapdesc import SETS
    from ds_rescore import tail, unit
    seq = DV.make_seq(a.seq)
    thr = json.load(open(f'{D.DESC}/thr_sp50_m32.json'))[f'h12k/1/{KEEP_COUNT}']
    tau, s_c = thr['thr'], thr['chance_keep']
    z = np.load(SETS['h12k'])
    mx, md = z['x'], z['d'].astype(np.float64)
    mcode, mok = unit(np.load(f'{D.DESC}/map/sp50_m32_h12k.npy', mmap_mode='r')[:])
    tree = cKDTree(mx)
    qc = np.load(qfile(a.seq, 'harris05_d12k_ow4')) if a.seq != 'AMtown01-tune' else \
        np.load(f'{D.DESC}/query/sp50_m32_R12_h12k.npz')
    for suf in ('', '-nim'):
        L = np.load(f'{D.RES}/ds-dev-hyp1000-{a.run}{suf}.npz')
        nh = L['t'].shape[1]
        out = {k: np.full((len(L['frame']), nh), np.nan) for k in ('c_geo', 'c_desc', 'p', 'tail_geo', 'tail_desc')}
        nq = np.zeros(len(L['frame']), int)
        t0 = time.time()
        for k, fr in enumerate(L['frame']):
            q80, qd = seq.points(int(fr), 'harris05_d12k_ow4')
            q = q80 * seq.agl(int(fr)) / 80.0
            qcode, _ = unit(qc[f'f{int(fr)}'])
            nq[k] = len(q)
            t, hd = L['t'][k, :, :2], L['head'][k]
            for h in np.flatnonzero(np.isfinite(hd) & (L['count'][k] >= 0)):
                c, s = math.cos(hd[h]), math.sin(hd[h])
                P = q @ np.array([[c, -s], [s, c]]).T + t[h]
                dd, jj = tree.query(P, distance_upper_bound=R_COUNT)
                hit = np.isfinite(dd)
                qi, mj, dj = np.flatnonzero(hit), jj[hit], dd[hit]
                if len(qi):
                    o = np.lexsort((dj, mj))
                    first = np.r_[True, mj[o][1:] != mj[o][:-1]]
                    qi, mj = qi[o][first], mj[o][first]
                dok = D.angdiff(qd[qi] + hd[h], md[mj], np.pi / 2) <= TOL
                dok |= ~np.isfinite(qd[qi]) | ~np.isfinite(md[mj])
                qi, mj = qi[dok], mj[dok]
                b = int(np.floor(hd[h] / (2 * np.pi / R_BANKS) + 0.5)) % R_BANKS
                sim = (qcode[b, qi] * mcode[mj]).sum(1)
                pas = (sim >= tau) | ~mok[mj]
                rho = tree.query_ball_point(t[h], REACH, return_length=True) / (math.pi * REACH ** 2)
                p = float(np.clip((1 - math.exp(-rho * math.pi * R_COUNT ** 2)) * F_DIR, 1e-4, 1 - 1e-9))
                out['c_geo'][k, h], out['c_desc'][k, h], out['p'][k, h] = len(qi), int(pas.sum()), p
            m = np.isfinite(out['p'][k])
            out['tail_geo'][k, m] = tail(out['c_geo'][k, m], nq[k], out['p'][k, m])
            out['tail_desc'][k, m] = tail(out['c_desc'][k, m], nq[k], out['p'][k, m] * s_c)
        np.savez_compressed(f'{D.RES}/ds-dev-rs-{a.run}{suf}.npz', frame=L['frame'], n=nq, thr=tau, s_c=s_c, **out)
        print(f'{a.run}{suf}: descriptor count of {len(L["frame"])} x {nh} hypotheses, {time.time() - t0:.0f} s',
              flush=True)


# ------------------------------------------------------------------------------------------------ decide
def cmd_decide(a):
    import ni_decide as ND
    import sq_eval as SE
    seq = DV.make_seq(a.seq)
    ND.RES = D.RES
    SE.RES = D.RES
    ND.Flight = DV.flight(seq) if a.seq != 'AMtown01-tune' else ND.Flight
    ND.label = DV.labeller(seq) if a.seq != 'AMtown01-tune' else ND.label
    if hasattr(seq, 'blocks'):                          # VPAIR: one flight block per even segment (as dv_chain)
        ND.blocks_of = lambda frames, cached: seq.blocks(frames)
    for suf in ('', '-nim'):
        L = np.load(f'{D.RES}/ds-dev-hyp1000-{a.run}{suf}.npz')
        S = np.load(f'{D.RES}/ds-dev-rs-{a.run}{suf}.npz')
        sc = np.where(np.isfinite(S['tail_desc']), S['tail_desc'], -np.inf)
        o = np.argsort(-sc, axis=1, kind='stable')[:, :300]
        out = dict(frame=L['frame'])
        for k in ('count', 'votes', 'head', 'piece'):
            out[k] = np.take_along_axis(L[k], o, 1)
        out['t'] = np.take_along_axis(L['t'], o[..., None], 1)
        out['score'] = np.take_along_axis(sc, o, 1)
        out['score2'] = out['score']
        out['c_desc'] = np.take_along_axis(S['c_desc'], o, 1)
        out['c_geo'] = np.take_along_axis(S['c_geo'], o, 1)
        np.savez(f'{D.RES}/ds-dev-ord-{a.run}{suf}-rts.npz', **out)
    ns = argparse.Namespace(list=f'{D.RES}/ds-dev-ord-{a.run}-rts.npz', nim=f'{D.RES}/ds-dev-ord-{a.run}-nim-rts.npz',
                            strip=0, source=f'{D.RES}/ds-dev-ord-{a.run}-rts.npz', thr=a.thr, thr_halves=None,
                            tag=f'ds-dev-{a.run}{getattr(a, "dtag", "")}')
    ND.cmd_decide(ns)


# ------------------------------------------------------------------------------------------------ table
def cmd_table(a):
    seq = DV.make_seq(a.seq)
    v = pd.read_csv(f'{D.RES}/ds-dev-{a.run}-vote.csv')
    S = np.load(f'{D.RES}/ds-dev-rs-{a.run}.npz')
    L = np.load(f'{D.RES}/ds-dev-hyp1000-{a.run}.npz')
    rk_desc = []
    for q, fr in enumerate(L['frame']):
        R, tt, _ = seq.truth(int(fr))
        hq = DV.heading(R)
        ist = (np.hypot(*(L['t'][q, :, :2] - tt).T) <= 10.0) & \
            (np.degrees(np.abs((L['head'][q] - hq + np.pi) % (2 * np.pi) - np.pi)) <= 5.0)
        sc = np.nan_to_num(S['tail_desc'][q], nan=-1)
        o = np.lexsort((np.arange(len(sc)), -sc))
        pos = np.flatnonzero(ist[o])
        rk_desc.append(int(pos[0]) if len(pos) else -1)
    v['rank_desc'] = rk_desc
    dec = {}
    for d in ('past', 'both'):
        x = pd.read_csv(f'{D.RES}/ni-ds-dev-{a.run}-{d}.csv')
        c = pd.read_csv(f'{D.RES}/ni-ds-dev-{a.run}-{d}-nim.csv')
        assert np.array_equal(x.frame.to_numpy(), v.frame.to_numpy())
        dec[d] = (x, c)
    x, c = dec['past']
    v['score'], v['te'], v['re'] = x.score2, x.te, x.re
    v['one_view'] = x.one_view.astype(bool)
    v['causal'] = x.accepted.astype(bool)
    v['later'] = dec['both'][0].accepted.astype(bool)
    v['true_first'] = x.true_first.astype(bool)
    v['ctrl_one_view'] = c.one_view.astype(bool)
    v['ctrl_causal'] = c.accepted.astype(bool)
    v['ctrl_later'] = dec['both'][1].accepted.astype(bool)
    v['ctrl_score'] = c.score2
    v.to_csv(f'{D.RES}/ds-dev-{a.run}-queries.csv', index=False)

    def counts(sel, rule):
        acc = v[rule] & sel
        found = acc & v.true_first
        wrong = acc & (v.te > 50.0)
        near = acc & ~found & ~wrong
        return f'{int(found.sum())} / {int(near.sum())} / {int(wrong.sum())} / {int((sel & ~v[rule]).sum())}'
    rows = []
    sels = [('all', np.ones(len(v), bool))]
    if a.seq == 'AMvalley01':
        sels += [(f'AGL {lo:.0f}-{hi:.0f} m' if hi < 1e8 else f'AGL {lo:.0f} m and more',
                  ((v.agl >= lo) & (v.agl < hi)).to_numpy()) for lo, hi in BANDS]
    for name, sel in sels:
        sel = pd.Series(sel)
        r = dict(run=a.run, part=name, queries=int(sel.sum()), true_in_list=int(((v.rank_tail >= 0) & sel).sum()),
                 first_tail=int(((v.rank_tail == 0) & sel).sum()), first_desc=int(((v.rank_desc == 0) & sel).sum()),
                 one_view=counts(sel, 'one_view'), causal=counts(sel, 'causal'), later=counts(sel, 'later'),
                 control_one_view=int((v.ctrl_one_view & sel).sum()), control_causal=int((v.ctrl_causal & sel).sum()),
                 control_later=int((v.ctrl_later & sel).sum()))
        rows.append(r)
    df = pd.DataFrame(rows)
    p = f'{D.RES}/ds-dev-summary.csv'
    if os.path.exists(p):
        old = pd.read_csv(p)
        df = pd.concat([old[old.run != a.run], df], ignore_index=True)
    df.to_csv(p, index=False)
    pd.set_option('display.width', 250)
    print(df[df.run == a.run].to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['codes', 'lists', 'rescore', 'decide', 'table'])
    ap.add_argument('--seq', required=True)
    ap.add_argument('--tag', default='')
    ap.add_argument('--run', default='')
    ap.add_argument('--dets', nargs='+', default=['harris05_d12k_ow4', 'harris05_d5k_ow4'])
    ap.add_argument('--thr', type=float, default=FROZEN_THR)
    ap.add_argument('--batch', type=int, default=4, help='codes: rotation banks per forward pass')
    a = ap.parse_args()
    globals()[f'cmd_{a.cmd}'](a)


if __name__ == '__main__':
    main()
