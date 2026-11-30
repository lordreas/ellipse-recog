"""Round 3 of the agent "desc" (docs/sat_desc.md section 10): the vote with denser corners and the 8-byte binary code
(S2), and decision rules without a flight-specific control (S3).

Commands (the map folders and detectors of ``ds_r3_reg``):
  mapcodes --map M --half H           packed 64-bit codes (bin64) of the box landmarks of map M (GPU)
  qcodes --seq S --det DET            packed 64-bit query codes of the 12 heading banks (GPU)
  lists --seq S --tag T --run R --det DET --npieces N
                                      merged lists (``ds_dev.cmd_lists``; DET = the query count corners)
  rescore --seq S --run R --code {pca32,bin64} [--det DET --map M --half H] [--local]
                                      code count of every hypothesis at 1/64; --local: the threshold of 1/64 from
                                      chance pairs of this query at random poses in the piece of the hypothesis
  decide --seq S --run R --rule {fixed,perq} [--thr X] [--dtag D]
                                      ``ni_decide`` on the list ordered by the code count; one view by the fixed
                                      threshold or by the per-query tail rule (the 1e-3 tail fitted on the rest of
                                      the list itself: no truth, no control flight)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_r3_reg  # noqa: E402

ds_r3_reg.register()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

import ds_dev as DS  # noqa: E402
import ds_devio as DV  # noqa: E402
import ds_lib as D  # noqa: E402
import ds_size as SZ  # noqa: E402

POP = np.array([bin(i).count('1') for i in range(256)], np.uint8)
N_LOCAL_POSES = 40


def code_path(map_name, half, area='amtown'):
    tag = f'h{int(half)}' if half else 'box'
    return f'{ds_r3_reg.BASE}/{area}/desc/bin64_{map_name}_{tag}.npy'


def qcode_path(seq, det):
    return f'{DV.DSDEV}/{seq}/qbin64_{det}.npz'


# ------------------------------------------------------------------------------------------------ codes
def _packer():
    import torch
    m = SZ.model()
    mu = torch.as_tensor(m['mu'], dtype=torch.float32, device='cuda')
    V = torch.as_tensor(m['V'][:, :64], dtype=torch.float32, device='cuda')
    w = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.int32, device='cuda')

    def pack(d):
        bits = (((d.float() - mu) @ V) > 0).to(torch.int32).view(-1, 8, 8)
        return (bits * w).sum(-1).to(torch.uint8)
    return pack


def cmd_mapcodes(a):
    from ellipse_recog.aerial import pieces as PC
    p = code_path(a.map, a.half, a.area)
    if os.path.exists(p):
        print(f'{p} exists', flush=True)
        return
    x = np.asarray(PC.box_landmarks(a.map, a.half, a.area))[:, :2]
    t0 = time.time()
    log = lambda s0, n: print(f'  {s0}/{n} {time.time() - t0:.0f} s', flush=True) if s0 % 2_000_000 < 2000 else None  # noqa: E731
    out = D.map_descriptors(D.Describer('sp'), D.Rasterizer(0.5, area=None if a.area == 'amtown' else a.area), x,
                            out_dtype=np.uint8, transform=_packer(), log=log)
    np.save(p, out)
    print(f'{a.area} {a.map}: codes of {len(x)} landmarks, '
          f'{time.time() - t0:.0f} s, {out.nbytes / 1e6:.0f} MB', flush=True)


def cmd_qcodes(a):
    import cv2
    p = qcode_path(a.seq, a.det)
    if os.path.exists(p):
        print(f'{p} exists', flush=True)
        return
    seq = DV.make_seq(a.seq)
    dsc = D.Describer('sp')
    pack = _packer()
    out = {}
    t0 = time.time()
    angs = [2 * math.pi * b / 12 for b in range(12)]
    for fr in seq.frames:
        img = np.ascontiguousarray(cv2.imread(f'{seq.img}/{int(fr):06d}.png', cv2.IMREAD_COLOR)[..., ::-1])
        z = np.load(f'{seq.img}/{int(fr):06d}.npz')
        valid, nad = z['valid'].astype(bool), np.asarray(z['nadir'], float)
        q = seq.points(fr, a.det)[0] * float(z['height']) / 80.0
        S = D.canvas_size(valid, nad, 0.5)
        cs = []
        for b0 in range(0, 12, 4):
            f = dsc.dense(np.stack([D.rotated_canvas(img, valid, nad, th, 0.5, S)[0] for th in angs[b0:b0 + 4]]))
            cs += [pack(d).cpu().numpy() for d in dsc.sample(f, [D.canvas_pixels(q, th, 0.5, S)
                                                                  for th in angs[b0:b0 + 4]], (S, S))]
            del f
        out[f'f{int(fr)}'] = np.stack(cs)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez(p, **out)
    print(f'{a.seq} {a.det}: query codes of {len(out)} frames, {time.time() - t0:.0f} s', flush=True)


def _qdet_one(job):
    import cv2
    from ellipse_recog.aerial.detectors import corners
    from ds_r3_density import hkw
    cv2.setNumThreads(1)
    img_dir, out_dir, f, dens, cap = job
    if os.path.exists(f'{out_dir}/{f:06d}.npz'):
        return 0
    bgr = cv2.imread(f'{img_dir}/{f:06d}.png', cv2.IMREAD_COLOR)
    z = np.load(f'{img_dir}/{f:06d}.npz')
    nad, g0 = np.asarray(z['nadir'], float), float(z['gsd'])
    r = corners(bgr, z['valid'].astype(bool), g0, **hkw(dens))
    if cap and len(r['xy']) > cap:                     # the strongest ``cap`` (the detector's own selection, same NMS)
        kw = hkw(dens)
        kw['density'] = float(dens) * 0.98 * cap / len(r['xy'])
        r = corners(bgr, z['valid'].astype(bool), g0, **kw)
    q = np.c_[r['xy'][:, 0] - nad[0], -(r['xy'][:, 1] - nad[1])] * g0 * 80.0 / float(z['height'])
    np.savez(f'{out_dir}/{f:06d}.npz', q=q, dir1=r['dir1'], score=r['score'], height=80.0)
    return len(q)


def cmd_qdet(a):
    """Harris corners at --dens per km2 (the settings of ``ds_r3_density``) on the flight's levelled 0.25 m images;
    format of the flight caches (q in metres at the assumed 80 m)."""
    from concurrent.futures import ProcessPoolExecutor
    seq = DV.make_seq(a.seq)
    out = f'{DV.DSDEV}/{a.seq}/det/{a.name or f"harris05_d{a.dens // 1000}k_ow4"}'
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(6) as ex:
        n = list(ex.map(_qdet_one, [(seq.img, out, int(f), a.dens, a.max_corners) for f in seq.frames], chunksize=4))
    print(f'{a.seq}: corners of {len(n)} queries, median {int(np.median(n))} per image, {time.time() - t0:.0f} s',
          flush=True)


# ------------------------------------------------------------------------------------------------ lists
def cmd_lists(a):
    DS.COUNT_DET = a.qdet or a.det
    DS.cmd_lists(argparse.Namespace(seq=a.seq, tag=a.tag, run=a.run, npieces=a.npieces))


# ------------------------------------------------------------------------------------------------ code count
class Codes:
    """Map points, directions and codes, query codes and the similarity of one code kind."""

    def __init__(self, a, seq):
        self.kind = a.code
        if a.code == 'pca32':
            from ds_mapdesc import SETS
            from ds_rescore import unit
            z = np.load(SETS['h12k'])
            self.mx, self.md = z['x'], z['d'].astype(np.float64)
            self.mc, self.mok = unit(np.load(f'{D.DESC}/map/sp50_m32_h12k.npy', mmap_mode='r')[:])
            self.qc = np.load(DS.qfile(a.seq, 'harris05_d12k_ow4')) if a.seq != 'AMtown01-tune' else \
                np.load(f'{D.DESC}/query/sp50_m32_R12_h12k.npz')
            thr = json.load(open(f'{D.DESC}/thr_sp50_m32.json'))[f'h12k/1/{DS.KEEP_COUNT}']
            self.tau, self.s_c = thr['thr'], thr['chance_keep']
            self.det = 'harris05_d12k_ow4'
        else:
            from ellipse_recog.aerial import pieces as PC
            self.mx = np.asarray(PC.box_landmarks(a.map, a.half, a.area))[:, :2]
            self.md = np.asarray(PC.box_dirs(a.map, a.half, a.det, a.area), np.float64)
            self.mc = np.load(code_path(a.map, a.half, a.area), mmap_mode='r')[:]
            self.mok = np.ones(len(self.mx), bool)
            self.qc = np.load(qcode_path(a.seq, a.qdet or a.det))
            thr = json.load(open(f'{SZ.SIZE}/thr.json'))['bin64']
            self.tau, self.s_c = thr['thr64'], thr['chance_kept64']
            self.det = a.qdet or a.det                 # the query corners (map directions: --det)
        self.tree = cKDTree(self.mx)

    def qcodes(self, fr):
        c = self.qc[f'f{int(fr)}']
        if self.kind == 'pca32':
            from ds_rescore import unit
            return unit(c)[0]
        return c

    def sim(self, qc, qi, mj):
        if self.kind == 'pca32':
            return (qc[qi] * self.mc[mj]).sum(1)
        return 1.0 - 2.0 * POP[qc[qi] ^ self.mc[mj]].sum(1) / 64.0

    def pairs(self, P, qd, rot):
        dd, jj = self.tree.query(P, distance_upper_bound=DS.R_COUNT)
        hit = np.isfinite(dd)
        qi, mj, dj = np.flatnonzero(hit), jj[hit], dd[hit]
        if len(qi):
            o = np.lexsort((dj, mj))
            first = np.r_[True, mj[o][1:] != mj[o][:-1]]
            qi, mj = qi[o][first], mj[o][first]
        dok = D.angdiff(qd[qi] + rot, self.md[mj], np.pi / 2) <= DS.TOL
        dok |= ~np.isfinite(qd[qi]) | ~np.isfinite(self.md[mj])
        return qi[dok], mj[dok]


def bank(h):
    return int(np.floor(h / (2 * np.pi / 12) + 0.5)) % 12


def local_threshold(C, q, qd, qc, box, rng, keep=1 / 64):
    """(threshold, realised share) of the code from chance pairs of this query at random poses in the piece box."""
    (e0, n0), (e1, n1) = box
    sims = []
    for _ in range(N_LOCAL_POSES):
        psi = rng.uniform(0, 2 * np.pi)
        c, s = math.cos(psi), math.sin(psi)
        t = np.array([rng.uniform(e0, e1), rng.uniform(n0, n1)])
        qi, mj = C.pairs((q - q.mean(0)) @ np.array([[c, -s], [s, c]]).T + t, qd, psi)
        ok = C.mok[mj]
        sims.append(C.sim(qc[bank(psi)], qi[ok], mj[ok]))
    v = np.concatenate(sims)
    if len(v) < 256:
        return C.tau, C.s_c, len(v)
    tau, share = SZ.threshold(v, keep)
    return tau, share, len(v)


def cmd_rescore(a):
    if a.rcount:                                       # round 8: count radius (default 2 m)
        DS.R_COUNT = a.rcount
    from ds_rescore import tail
    from ellipse_recog.aerial.pieces import PieceGrid
    seq = DV.make_seq(a.seq)
    C = Codes(a, seq)
    rdir = DS.run_dir(a.tag) if a.tag else None
    grid = None
    if a.local:
        meta = json.load(open(f'{rdir}/meta.json'))
        grid = PieceGrid(meta['lo'], meta['hi'], meta['size'])
    rn = a.run + ('-loc' if a.local else '')
    for suf in ('', '-nim'):
        L = np.load(f'{D.RES}/ds-dev-hyp1000-{a.run}{suf}.npz')
        nh = L['t'].shape[1]
        out = {k: np.full((len(L['frame']), nh), np.nan) for k in ('c_geo', 'c_desc', 'p', 'tail_desc', 'tau', 's_c')}
        nq = np.zeros(len(L['frame']), int)
        t0 = time.time()
        for k, fr in enumerate(L['frame']):
            q80, qd = seq.points(int(fr), C.det)
            q = q80 * seq.agl(int(fr)) / 80.0
            qc = C.qcodes(fr)
            nq[k] = len(q)
            t, hd = L['t'][k, :, :2], L['head'][k]
            thr = {}
            rng = np.random.default_rng(int(fr) * 7 + (1 if suf else 0))
            for h in np.flatnonzero(np.isfinite(hd) & (L['count'][k] >= 0)):
                pc = int(L['piece'][k, h])
                if pc not in thr:
                    thr[pc] = local_threshold(C, q, qd, qc, grid.box(pc), rng)[:2] if a.local else (C.tau, C.s_c)
                tau, s_c = thr[pc]
                qi, mj = C.pairs(q @ np.array([[math.cos(hd[h]), -math.sin(hd[h])],
                                               [math.sin(hd[h]), math.cos(hd[h])]]).T + t[h], qd, hd[h])
                sim = C.sim(qc[bank(hd[h])], qi, mj)
                pas = (sim >= tau) | ~C.mok[mj]
                rho = C.tree.query_ball_point(t[h], DS.REACH, return_length=True) / (math.pi * DS.REACH ** 2)
                p = float(np.clip((1 - math.exp(-rho * math.pi * DS.R_COUNT ** 2)) * DS.F_DIR, 1e-4, 1 - 1e-9))
                out['c_geo'][k, h], out['c_desc'][k, h], out['p'][k, h] = len(qi), int(pas.sum()), p
                out['tau'][k, h], out['s_c'][k, h] = tau, s_c
            m = np.isfinite(out['p'][k])
            out['tail_desc'][k, m] = tail(out['c_desc'][k, m], nq[k], out['p'][k, m] * out['s_c'][k, m])
            if k % 100 == 0:
                print(f'  {rn}{suf} {k}/{len(L["frame"])} {time.time() - t0:.0f} s', flush=True)
        if rn != a.run:                                # the list of the local variant (same hypotheses)
            np.savez(f'{D.RES}/ds-dev-hyp1000-{rn}{suf}.npz', **dict(L))
        np.savez_compressed(f'{D.RES}/ds-dev-rs-{rn}{suf}.npz', frame=L['frame'], n=nq, thr=C.tau, **out)
        print(f'{rn}{suf}: code count {time.time() - t0:.0f} s', flush=True)


# ------------------------------------------------------------------------------------------------ decision
def perq_threshold(score, t, N=300, q_u=0.9, p=1e-3, away=50.0):
    """Per query: the 1e-3 tail of the list's own other hypotheses (more than ``away`` m from the first)."""
    thr = np.full(len(score), np.inf)
    for k in range(len(score)):
        s = score[k, :N]
        far = np.hypot(*(t[k, :N] - t[k, 0]).T) > away
        v = s[1:][np.isfinite(s[1:]) & far[1:]]
        if len(v) < 20:
            continue
        u = float(np.quantile(v, q_u))
        beta = max(float((v[v > u] - u).mean()) if (v > u).any() else 0.0, 1e-6)
        thr[k] = u + beta * math.log(len(v) * (1 - q_u) / p)
    return thr


def cmd_decide(a):
    import ni_decide as ND
    if a.rule == 'fixed':
        DS.cmd_decide(argparse.Namespace(seq=a.seq, run=a.run, thr=a.thr, dtag=a.dtag))
        return
    th = []
    for suf in ('', '-nim'):                           # thresholds of each list from the list itself
        z = np.load(f'{D.RES}/ds-dev-hyp1000-{a.run}{suf}.npz')
        S = np.load(f'{D.RES}/ds-dev-rs-{a.run}{suf}.npz')
        sc = np.where(np.isfinite(S['tail_desc']), S['tail_desc'], -np.inf)
        o = np.argsort(-sc, axis=1, kind='stable')[:, :300]
        th.append(perq_threshold(np.take_along_axis(sc, o, 1), np.take_along_axis(z['t'][..., :2], o[..., None], 1)))
    queue = list(th)
    orig = ND.one_view

    def one_view(L, thr):
        return orig(L, queue.pop(0))
    ND.one_view = one_view
    DS.cmd_decide(argparse.Namespace(seq=a.seq, run=a.run, thr=0.0, dtag=a.dtag))
    assert not queue


def cmd_table(a):
    """Per-query table results/ds-r3-<run>-queries.csv: vote ranks, the first hypothesis, and the decision of the
    per-query tail rule at --level (one view; causal = one view or two views with an earlier partner)."""
    from ds_r3_rules import pstar
    v = pd.read_csv(f'{D.RES}/ds-dev-{a.run.removesuffix("-loc")}-vote.csv')     # the vote of the local variant: its base
    z = np.load(f'{D.RES}/ds-dev-ord-{a.run}-rts.npz')
    zc = np.load(f'{D.RES}/ds-dev-ord-{a.run}-nim-rts.npz')
    df = pd.read_csv(f'{D.RES}/ni-ds-dev-{a.run}-perq-past.csv')
    cf = pd.read_csv(f'{D.RES}/ni-ds-dev-{a.run}-perq-past-nim.csv')
    ps, pc = pstar(z['score'], z['t'][..., :2]), pstar(zc['score'], zc['t'][..., :2])
    out = pd.DataFrame(dict(frame=df.frame, agl=v.agl, rank_tail=v.rank_tail, true_in_300=df.true_in_300,
                            true_first=df.true_first, te=df.te, re=df.re, p_first=ps, one_view=ps < a.level,
                            causal=(ps < a.level) | df.two_views, control_p_first=pc,
                            control_causal=(pc < a.level) | cf.two_views))
    for c in ('one_view', 'causal'):
        out[f'{c}_outcome'] = np.where(~out[c], 'no answer', np.where(out.true_first, 'found',
                                                                       np.where(out.te > 15.0, 'wrong', 'near')))
    name = f'ds-r9-{a.run}' if a.run.startswith('r9') else f'ds-r8-{a.run}' if a.run.startswith('r8') else f'ds-r6-{a.run}' if a.run.startswith('r6') else f'ds-r4-{a.run[3:]}' if a.run.startswith('r4-') else f'ds-r3-{a.run[3:] if a.run.startswith("r3-") else a.run}'
    out.to_csv(f'{D.RES}/{name}-queries.csv', index=False)
    print(a.run, out.one_view_outcome.value_counts().to_dict(), out.causal_outcome.value_counts().to_dict(),
          'control', int(out.control_causal.sum()), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['mapcodes', 'qcodes', 'qdet', 'lists', 'rescore', 'decide', 'table'])
    ap.add_argument('--area', default='amtown')
    ap.add_argument('--dens', type=int, default=30000)
    ap.add_argument('--rcount', type=float, default=0.0, help='rescore: count radius (m); 0 = 2 m')
    ap.add_argument('--qdet', default=None, help='query corners when they differ from the map detector --det')
    ap.add_argument('--name', default=None, help='qdet: name of the query corner set')
    ap.add_argument('--max-corners', type=int, default=0, help='qdet: at most this many corners per image')
    ap.add_argument('--level', type=float, default=1e-6)
    ap.add_argument('--seq')
    ap.add_argument('--map')
    ap.add_argument('--half', type=float)
    ap.add_argument('--det')
    ap.add_argument('--tag')
    ap.add_argument('--run')
    ap.add_argument('--npieces', type=int, default=25)
    ap.add_argument('--code', default='bin64')
    ap.add_argument('--local', action='store_true')
    ap.add_argument('--rule', default='perq', choices=['fixed', 'perq'])
    ap.add_argument('--thr', type=float, default=DS.FROZEN_THR)
    ap.add_argument('--dtag', default='')
    a = ap.parse_args()
    globals()[f'cmd_{a.cmd}'](a)


if __name__ == '__main__':
    main()
