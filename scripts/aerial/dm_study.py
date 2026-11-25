"""Hash dimensionality study, part A (brief "dims", night 2026-11-24; docs/sat_dims.md). Statistics, no engine change.

Two passes over the tune queries (single images; truth only for the ORACLE columns and to place the windows):

``--pass true``: per query, variant and tolerance, the ORACLE funnel (query tuples formed / kept by the cap of 1,024
  (largest span first); all corners found again (nearest map corner within 3 m at the true pose); the map built the
  same tuple; the numbers within the tolerance, in the map tuple's order) and the votes of the true bin: every query
  tuple (all orderings of the slack rule) against every map tuple near the true place, the fit, the bins of the
  engine, the best bin within one cell and one heading step of the truth (as ``aerial/pieces.run_piece``).
``--pass chance``: per sample block of 1 km2 far from the flight, every query against the map tuples of the block
  (core plus 150 m, so every bin with its translation in the core gets all its votes): candidates per variant and
  tolerance (map tuples whose first point lies in the core), and per query the votes of the bins in the core
  (histogram, and the engine's choice with suppression on the best 300 bins).

``--source engine`` (validation, triples only): the map triples of the engine's pieces (+-24.8 km, 5 km, overlap
200 m) after the stop list (cap_random 20%), instead of the triples built here without a stop list.

    scripts/tools/mem_run.sh 10 /home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh shared \
        env -u PYTHONPATH uv run python scripts/aerial/dm_study.py --pass true --source engine --fams k3 --tag val
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import tomllib

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dm_levels as L2  # noqa: E402
import dm_lib as D  # noqa: E402

from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial.data import OUT, Frames, Mount  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REF = 'pc-tune-B24.8km-P5o200-dircd12k-h25-g512-s0'
PIECES = f'{OUT}/pieces/big_d_harris05_d5k_z19_h24800_s5000_m400_af3cef3977e6_o200'
MAP, HALF, DET = 'big_d_harris05_d5k_z19', 24800.0, 'harris05_d5k_ow4'
LO = np.array([-24514.6, -24565.4])               # piece grid of the reference run (meta.json)
SIZE = 5000.0
FOUND_M = 3.0
SLACK = 0.6                                       # cfg.order_slack of the engine
FIT_R = 3.0
CAP = 1024
OPT = dict(cap=CAP, take=8, map_take=0, votes=True, sim=False, qscale=1.0, rules=[])
RULES = ('a', 'b', 'c')       # bin value: distinct query corners / distinct (query corner, map corner) / distinct A corners
SCALE_RANGE = (0.45, 2.2)                         # scale gate of the unknown-height option (prior 0.5-2)                     # query cap and neighbours per anchor (options --cap, --take)
RMAX = 3.0

FAMS = {'k2': (2, 'm'), 'k3': (3, 'm'), 'k3s': (3, 's'), 'k4': (4, 'm'), 'k4s': (4, 's'), 'k4drop': (4, 'drop'),
        'k5': (5, 'm')}
GROUP = {'k2': 4, 'k3': 1, 'k3s': 1, 'k4': 1, 'k4s': 2, 'k4drop': 2, 'k5': 2}
# name: (family, angle rule, numbers in the key)
VARIANTS = {
    'k2_d2': ('k2', 'rel', 3), 'k3': ('k3', None, 3), 'k3_dd1': ('k3', 'dd1', 4), 'k3_dd2': ('k3', 'dd', 5),
    'k3_fit': ('k3', 'fit', 6), 'k3_d3': ('k3', 'rel', 6), 'k3s': ('k3s', None, 2), 'k3s_d3': ('k3s', 'rel', 5),
    'k4s': ('k4s', None, 4), 'k4drop': ('k4drop', None, 4), 'k4': ('k4', None, 5), 'k4_dd1': ('k4', 'dd1', 6),
    'k4_dd3': ('k4', 'dd', 8), 'k4s_d4': ('k4s', 'rel', 8), 'k4_d4': ('k4', 'rel', 9), 'k5': ('k5', None, 7),
    'k5_dd4': ('k5', 'dd', 11)}
TOLS = [(1.5, 10.0), (2.0, 10.0), (2.5, 10.0), (3.0, 10.0), (2.0, 7.5), (2.5, 7.5), (2.5, 15.0), (3.0, 15.0)]
VOTE_TOLS = [(2.0, 10.0), (2.5, 10.0), (1.5, 7.5), (3.0, 15.0)]
# part B: hash levels (dm_levels.py); family: (object rule, form: 5 / 6 corners of two objects, 3 = three objects)
LEVELS = {'l2s5': ('sparse', 5), 'l2s6': ('sparse', 6), 'l2d5': ('dense', 5), 'l2d6': ('dense', 6),
          'l2s3': ('sparse', 3)}
for _f, (_r, _form) in LEVELS.items():
    FAMS[_f] = (9 if _form == 3 else 6, 'm')
    GROUP[_f] = 8
    VARIANTS[_f] = (_f, None, {5: 7, 6: 9, 3: 15}[_form])
    VARIANTS[_f + '_dd'] = (_f, 'dd', {5: 7, 6: 9, 3: 15}[_form] + (5 if _form == 5 else 5 if _form == 6 else 8))
# wider tolerances for keys with more numbers (the Euclidean distance of a true tuple grows with the numbers)
TOLS_WIDE = [(3.5, 10.0), (4.0, 10.0), (4.0, 15.0)]
VOTE_WIDE = [(4.0, 10.0)]


def tols_of(fam, wide):
    extra = [t for t in OPT.get('vote_tols', []) if t not in TOLS]
    if not wide:
        return TOLS + extra
    k = FAMS[fam][0]
    return TOLS + extra + [t for t in ([(3.5, 10.0), (3.5, 15.0)] if k <= 3 else TOLS_WIDE) if t not in extra]


def vote_tols_of(fam, wide):
    if OPT.get('vote_tols'):
        return OPT['vote_tols']
    return VOTE_TOLS + (VOTE_WIDE if wide else [])


def angle_dev(rule, relq, relm, dq=None, dm=None, th=None):
    """Largest angle deviation of a pair under the rule (numpy or torch arrays (n, k)); NaN directions agree."""
    if rule == 'rel':
        a = relq - relm
    elif rule == 'dd1':
        a = ((relq[:, 1] - relq[:, 0]) - (relm[:, 1] - relm[:, 0]))[:, None]
    elif rule == 'dd':
        a = (relq[:, 1:] - relq[:, :1]) - (relm[:, 1:] - relm[:, :1])
    elif rule == 'fit':
        a = dq + th[:, None] - dm
    else:
        raise ValueError(rule)
    if isinstance(a, np.ndarray):
        w = np.abs(np.mod(a + D.P90 / 2, D.P90) - D.P90 / 2)
        return np.where(np.isnan(w), 0.0, w).max(1)
    import torch
    w = torch.abs(torch.remainder(a + D.P90 / 2, D.P90) - D.P90 / 2)
    return torch.nan_to_num(w, nan=0.0).max(1).values


# ---- data ----------------------------------------------------------------------------------------------------------
def load_queries(strip: int = 0):
    """strip > 0: strips of 2 strip + 1 images in the frame of the middle one (``queries.strip_points``, the image
    motion; directions turned by it); the found / lost split stays that of the single images."""
    ref = pd.read_csv(f'{OUT}/results/{REF}.csv')
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    var = V['d_harris05_d5k_ow4_z19']
    F, M = Frames(), Mount.load()
    z = np.load(f'{OUT}/results/pc-hyp1000-{REF}-ordnfa.npz')
    out = []
    allf = list(Q.cached_frames())
    motion = Q.motion_table() if strip else None
    for fr in ref.frame.astype(int):
        if strip:
            j = allf.index(fr)
            fs = allf[max(0, j - strip):j + strip + 1]
            q, _, _, _, qd = Q.strip_points(fs, fr, var, motion, with_dir=True)
            qd = np.asarray(qd, np.float64)
        else:
            q, _, _ = Q.frame_points(fr, var)
            qd = np.asarray(Q.frame_dirs(fr, var), np.float64)
        R, t, s = F.true_similarity(fr, M, 80.0)
        qm = q * float(F.agl[fr]) / 80.0                  # metres as the engine sees the query (measured height)
        p = s * q @ R.T + t                               # true map positions
        h = math.atan2(R[1, 0], R[0, 0])
        i = int(np.flatnonzero(z['frame'] == fr)[0])
        d = np.hypot(*(z['t'][i][:300, :2] - t).T)
        a = np.degrees(np.abs(np.mod(z['head'][i][:300] - h + np.pi, 2 * np.pi) - np.pi))
        out.append(dict(frame=fr, qm=qm, qd=qd, p=p, R=R, t=t, h=h, in300=bool(np.any((d <= 10.0) & (a <= 5.0)))))
    return out


class MapSource:
    """Map landmarks of the +-24.8 km box with directions (read per window from the detector chunks)."""

    def __init__(self):
        self.x = np.load(f'{OUT}/pieces/landmarks_{MAP}_h{int(HALF)}.npy')
        self.glo = self.x.min(0)
        ij = np.floor((self.x - self.glo) / 1000.0).astype(np.int64)
        self.ncell = ij.max(0) + 1
        cid = ij[:, 0] * self.ncell[1] + ij[:, 1]
        self.order = np.argsort(cid, kind='stable')
        self.starts = np.searchsorted(cid[self.order], np.arange(self.ncell[0] * self.ncell[1] + 1))
        self._d = {}

    def window(self, lo, hi):
        i0 = np.floor((np.asarray(lo) - self.glo) / 1000.0).astype(int)
        i1 = np.floor((np.asarray(hi) - self.glo) / 1000.0).astype(int)
        rows = []
        for i in range(max(i0[0], 0), min(i1[0], self.ncell[0] - 1) + 1):
            for j in range(max(i0[1], 0), min(i1[1], self.ncell[1] - 1) + 1):
                c = i * self.ncell[1] + j
                rows.append(self.order[self.starts[c]:self.starts[c + 1]])
        r = np.concatenate(rows) if rows else np.zeros(0, np.int64)
        xx = self.x[r]
        m = (xx[:, 0] >= lo[0]) & (xx[:, 0] < hi[0]) & (xx[:, 1] >= lo[1]) & (xx[:, 1] < hi[1])
        return np.sort(r[m])

    def dirs(self, rows):
        from ellipse_recog.aerial.pieces import piece_dirs
        rows = np.asarray(rows, np.int64)
        miss = np.array([r for r in rows.tolist() if r not in self._d], np.int64)
        if len(miss):
            d = piece_dirs(self.x[miss], MAP, HALF, DET)
            if d is None:
                raise RuntimeError('direction chunks missing')
            self._d.update(zip(miss.tolist(), np.asarray(d, np.float64).tolist()))
        return np.array([self._d[r] for r in rows.tolist()], np.float64)


def piece_of(t):
    ij = np.clip(np.floor((np.asarray(t) - LO) / SIZE).astype(int), 0, 9)
    return int(ij[0] * 10 + ij[1])


_ENGINE = {}


def engine_triples(p: int):
    """Stop-listed map triples (global landmark rows, canonical order) of piece p of the reference run."""
    if p not in _ENGINE:
        from ellipse_recog.core.tuples import select_map_tuples
        z = np.load(f'{PIECES}/{p:04d}.npz')
        tu, hs = z['tuples'], z['hashes']
        rows, info = select_map_tuples(tu, hs, dict(rule='cap_random', drop=0.2), 2.5)
        if len(_ENGINE) >= 3:
            _ENGINE.clear()
        _ENGINE[p] = tu[rows].astype(np.int64)
        print(f'piece {p}: {len(tu)} triples, the stop list keeps {len(rows)} (K={info.get("limit")})', flush=True)
    return _ENGINE[p]


def map_tuples(ms: MapSource, k: int, lo, hi, margin: float, source: str, fam: str = ''):
    """Map tuples (global rows, canonical order) whose first point (engine, levels) or anchor (own build) lies in
    [lo - margin, hi + margin]."""
    a0, a1 = np.asarray(lo) - margin, np.asarray(hi) + margin
    if fam in LEVELS:
        rows = ms.window(a0 - 150.0, a1 + 150.0)
        xw = ms.x[rows]
        inside = (xw[:, 0] >= a0[0]) & (xw[:, 0] < a1[0]) & (xw[:, 1] >= a0[1]) & (xw[:, 1] < a1[1])
        T = L2.map_level(xw, *LEVELS[fam], anchors_mask=inside)
        return rows[T] if len(T) else np.zeros((0, k), np.int64)
    if source == 'engine':
        if k != 3:
            raise ValueError('engine source: triples only')
        tu = engine_triples(piece_of((a0 + a1) / 2))
        f = ms.x[tu[:, 0]]
        m = (f[:, 0] >= a0[0]) & (f[:, 0] < a1[0]) & (f[:, 1] >= a0[1]) & (f[:, 1] < a1[1])
        return tu[m]
    rows = ms.window(a0 - 100.0, a1 + 100.0)
    xw = ms.x[rows]
    anc = np.flatnonzero((xw[:, 0] >= a0[0]) & (xw[:, 0] < a1[0]) & (xw[:, 1] >= a0[1]) & (xw[:, 1] < a1[1]))
    T = D.tuples_k(xw, k, anchors=anc, take=OPT['map_take'] or OPT['take'])
    if not len(T):
        return np.zeros((0, k), np.int64)
    o = D.canonical_order(xw[T])
    return rows[np.take_along_axis(T, o, 1)]


# ---- descriptors ---------------------------------------------------------------------------------------------------
def describe(P, d, kind):
    L, xs, ys, ang, rel = D.frame_numbers(P, d)
    return D.metric_key(L, xs, ys, kind), L, rel


def query_set(qm, qd, k, kind, cap=None, fam: str = ''):
    """Query tuples (capped), their orderings (slack rule) and numbers."""
    if fam in LEVELS:
        T, ti, Tord = L2.query_level(qm, *LEVELS[fam], SLACK)
        out = dict(T=T, nform=len(T))
        if len(T):
            key, L, rel = describe(qm[Tord], qd[Tord], kind)
            out.update(ti=ti, P=qm[Tord], d=qd[Tord], key=key, rel=rel, C=Tord)
        return out
    T = D.tuples_k(qm, k, take=OPT['take'])
    nform = len(T)
    T = D.cap_largest_span(T, qm, OPT['cap'] if cap is None else cap)
    out = dict(T=T, nform=nform)
    if len(T):
        ti, perm = D.query_orderings(qm[T], SLACK)
        Tord = np.take_along_axis(T[ti], perm, 1)
        key, L, rel = describe(qm[Tord], qd[Tord], kind)
        out.update(ti=ti, P=qm[Tord], d=qd[Tord], key=key, rel=rel, C=Tord)
    return out


class MapSet:
    """Map tuples of one window on the GPU, sorted by the first number. ``fcore``: per map tuple, its first point lies
    in the core of the block (candidates per km2); ``box``: (lo, hi) of the core for the translations of the bins."""

    def __init__(self, map_rows_local, xl, dl, kind, fcore=None, box=None):
        import torch
        dev = 'cuda'
        Pm = xl[map_rows_local]
        Dm = dl[map_rows_local]
        km, Lm, relm = describe(Pm, Dm, kind)
        o = np.argsort(km[:, 0], kind='stable')
        self.km = torch.as_tensor(km[o], dtype=torch.float32, device=dev)
        self.Lm = torch.as_tensor(Lm[o], dtype=torch.float32, device=dev) if kind == 's' else None
        self.o_t = torch.as_tensor(o, device=dev)
        self.Pm = torch.as_tensor(Pm, dtype=torch.float64, device=dev)
        self.Dm = torch.as_tensor(Dm, dtype=torch.float32, device=dev)
        self.relm = torch.as_tensor(relm, dtype=torch.float32, device=dev)
        self.fcore = None if fcore is None else torch.as_tensor(fcore, device=dev)
        self.box = box
        self.M = len(map_rows_local)
        self.Mr = torch.as_tensor(np.asarray(map_rows_local), dtype=torch.int32, device=dev)


MAX_PAIRS = [6_000_000]                           # per lookup call (about 200 bytes of GPU memory per pair)


def gpu_query(qs):
    import torch
    if 'P_t' not in qs and 'key' in qs:
        qs['P_t'] = torch.as_tensor(qs['P'], dtype=torch.float64, device='cuda')
        qs['d_t'] = torch.as_tensor(qs['d'], dtype=torch.float32, device='cuda')
        qs['rel_t'] = torch.as_tensor(qs['rel'], dtype=torch.float32, device='cuda')
        qs['C_t'] = torch.as_tensor(qs['C'], dtype=torch.int32, device='cuda')
    return qs


def candidates(qs_list, ms_: MapSet, rmax=RMAX, max_pairs=None):
    """All candidates of several query sets against one map set (torch on the GPU): one per (query tuple, map tuple)
    (the ordering with the smallest distance). Returns compact tensors: query index in qs_list, distance, the fit
    gate, the angle deviations of every rule, the bin keys of both grids, the first map point in the core, the
    translation in the core."""
    import torch
    dev = 'cuda'
    parts = [(i, gpu_query(qs)) for i, qs in enumerate(qs_list) if 'key' in qs]
    if not parts:
        return None
    kq = np.concatenate([qs['key'] for _, qs in parts])
    qid = np.concatenate([np.full(len(qs['key']), i) for i, qs in parts])
    offs = np.cumsum([0] + [len(qs['T']) for _, qs in parts])[:-1]
    tid = np.concatenate([qs['ti'] + o for (_, qs), o in zip(parts, offs)])
    oq = np.argsort(kq[:, 0], kind='stable')
    kq_t = torch.as_tensor(kq[oq], dtype=torch.float32, device=dev)
    I, J, Dd = D.lookup(kq_t, ms_.km, rmax, ms_.Lm, max_pairs=max_pairs or MAX_PAIRS[0])
    del kq_t
    if not len(I):
        return None
    I = torch.as_tensor(oq, device=dev)[I]
    J = ms_.o_t[J]
    comb = torch.as_tensor(tid, device=dev)[I] * ms_.M + J
    ordd = torch.argsort(Dd, stable=True)
    u, inv = torch.unique(comb[ordd], return_inverse=True)
    first = torch.full((len(u),), len(ordd), dtype=torch.long, device=dev).scatter_reduce(
        0, inv, torch.arange(len(ordd), device=dev), 'amin')
    sel = ordd[first]
    I, J, Dd = I[sel], J[sel], Dd[sel]
    del comb, ordd, u, inv, first, sel
    P_all = torch.cat([qs['P_t'] for _, qs in parts]) if len(parts) > 1 else parts[0][1]['P_t']
    d_all = torch.cat([qs['d_t'] for _, qs in parts]) if len(parts) > 1 else parts[0][1]['d_t']
    r_all = torch.cat([qs['rel_t'] for _, qs in parts]) if len(parts) > 1 else parts[0][1]['rel_t']
    out = dict(qid=torch.as_tensor(qid, device=dev, dtype=torch.int32)[I], dist=Dd.half())
    if OPT['rules']:                                   # corners of every candidate (vote rules of the corners)
        C_all = torch.cat([qs['C_t'] for _, qs in parts]) if len(parts) > 1 else parts[0][1]['C_t']
        out['qc'] = C_all[I]
        out['mc'] = ms_.Mr[J]
    if OPT['sim']:                                     # unknown height: similarity fit, scale gate, scale bins
        th, t, rms, sc = D.fit2d(P_all[I], ms_.Pm[J], similarity=True)
        out['gate'] = (rms <= FIT_R) & (sc >= SCALE_RANGE[0]) & (sc <= SCALE_RANGE[1])
    else:
        Pq_, Pm_ = P_all[I], ms_.Pm[J]
        if OPT.get('abb') and Pq_.shape[1] == 2:          # option: the engine's pair fit on (A, B, B) (ktuples.py)
            Pq_, Pm_ = Pq_[:, [0, 1, 1]], Pm_[:, [0, 1, 1]]
        th, t, rms = D.fit2d(Pq_, Pm_)
        out['gate'] = rms <= FIT_R
    del rms
    relq, relm = r_all[I], ms_.relm[J]
    for rule in ('rel', 'dd1', 'dd'):
        out['dev_' + rule] = angle_dev(rule, relq, relm).half()
    del relq, relm
    out['dev_fit'] = angle_dev('fit', None, None, d_all[I].double(), ms_.Dm[J].double(), th).half()
    out['k0'] = D.bin_keys(th, t, 0)
    out['k1'] = D.bin_keys(th, t, 1)
    if OPT['sim']:                                     # the scale bin above the grid bit (bits 35-40)
        out['k0'] = out['k0'] | (D.scale_bin(sc, 0) << 35)
        out['k1'] = out['k1'] | (D.scale_bin(sc, 1) << 35)
    out['fc'] = ms_.fcore[J] if ms_.fcore is not None else torch.ones(len(J), dtype=torch.bool, device=dev)
    if ms_.box is not None:
        lo, hi = ms_.box
        out['tin'] = (t[:, 0] >= lo[0]) & (t[:, 0] < hi[0]) & (t[:, 1] >= lo[1]) & (t[:, 1] < hi[1])
    else:
        out['tin'] = torch.ones(len(J), dtype=torch.bool, device=dev)
    del th, t, I, J
    return out


def candidates_iter(qs_list, ms_: MapSet, rmax=RMAX, off: int = 0):
    """``candidates`` in parts: the query sets (then the query tuples of one set) are split until the pairs fit; each
    part is yielded (query index + ``off``) and can be reduced and freed before the next one is computed."""
    import torch
    ok = False
    for attempt in range(40):
        try:
            c = candidates(qs_list, ms_, rmax)
            ok = True
            break
        except (MemoryError, torch.cuda.OutOfMemoryError) as e:
            oom = isinstance(e, torch.cuda.OutOfMemoryError)
        torch.cuda.empty_cache()
        if oom and torch.cuda.mem_get_info()[0] < 2 ** 30:       # the card is full (other jobs): wait, same call
            time.sleep(30)
            continue
        break
    if ok:
        if c is not None:
            c['qid'] = c['qid'] + off
            yield c
        return
    if len(qs_list) > 1:
        h = len(qs_list) // 2
        yield from candidates_iter(qs_list[:h], ms_, rmax, off)
        yield from candidates_iter(qs_list[h:], ms_, rmax, off + h)
        return
    qs = qs_list[0]
    n = len(qs['key'])
    if n < 2:
        raise MemoryError('one query tuple gives too many pairs')
    ti = qs['ti']                                      # split between query tuples (all orderings stay together)
    h = int(np.searchsorted(ti, ti[n // 2]))
    if h == 0:
        h = int(np.searchsorted(ti, ti[n // 2], side='right'))
    if h >= n:
        raise MemoryError('one query tuple gives too many pairs')
    for s in (slice(0, h), slice(h, n)):
        sub = dict(T=qs['T'], ti=qs['ti'][s], P=qs['P'][s], d=qs['d'][s], key=qs['key'][s], rel=qs['rel'][s],
                   C=qs['C'][s])
        yield from candidates_iter([sub], ms_, rmax, off)


def candidates_split(qs_list, ms_: MapSet, rmax=RMAX):
    return list(candidates_iter(qs_list, ms_, rmax))


def rule_items(c, m, rule):
    """(n_entries,) int64 items of the candidates m of part c for a corner vote rule, and the candidate of each."""
    import torch
    idx = torch.nonzero(m)[:, 0]
    qc, mc = c['qc'][idx].long(), c['mc'][idx].long()
    if rule == 'a':
        return qc.reshape(-1), idx.repeat_interleave(qc.shape[1])
    if rule == 'b':
        return ((qc << 20) | mc).reshape(-1), idx.repeat_interleave(qc.shape[1])
    if rule == 'c':
        return qc[:, 0], idx
    raise ValueError(rule)


def distinct_pairs(bins, items):
    """Unique (bin, item) pairs (torch, int64)."""
    import torch
    o = torch.argsort(items, stable=True)
    o = o[torch.argsort(bins[o], stable=True)]
    b, it = bins[o], items[o]
    keep = torch.ones(len(b), dtype=torch.bool, device=b.device)
    keep[1:] = (b[1:] != b[:-1]) | (it[1:] != it[:-1])
    return b[keep], it[keep]


def rule_votes(pairs_list):
    """Distinct items per bin from (bin, item) parts (numpy): (bins, counts)."""
    if not pairs_list:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    b = np.concatenate([p_[0] for p_ in pairs_list])
    it = np.concatenate([p_[1] for p_ in pairs_list])
    o = np.lexsort((it, b))
    b, it = b[o], it[o]
    keep = np.ones(len(b), bool)
    keep[1:] = (b[1:] != b[:-1]) | (it[1:] != it[:-1])
    return np.unique(b[keep], return_counts=True)


def variant_mask(c, vname, r, a, gate=True):
    rule = VARIANTS[vname][1]
    m = c['dist'] <= r
    if gate:
        m = m & c['gate']
    if rule is not None:
        m = m & (c['dev_' + rule] <= math.radians(a))
    return m


# ---- pass: true ----------------------------------------------------------------------------------------------------
def pass_true(a, qs_all, ms):
    import torch
    rows = []
    for fam in a.fams:
        k, kind = FAMS[fam]
        vnames = [v for v in VARIANTS if VARIANTS[v][0] == fam and v in a.variants]
        if not vnames:
            continue
        t0 = time.time()
        tols = tols_of(fam, a.wide)
        rmax = max(r for r, _ in tols)
        for qi, qd in enumerate(qs_all):
            lo, hi = qd['p'].min(0) - 30.0, qd['p'].max(0) + 30.0
            mt = map_tuples(ms, k, lo, hi, 0.0, a.source, fam)
            loc = np.unique(mt)
            if not len(loc):
                continue
            allw = ms.window(lo, hi)                     # every map corner near the place (found again)
            tree = cKDTree(ms.x[allw])
            dd, jn = tree.query(qd['p'], distance_upper_bound=FOUND_M)
            mq = np.where(np.isfinite(dd), allw[np.minimum(jn, len(allw) - 1)], -1)
            loc = np.union1d(loc, mq[mq >= 0])
            dl = ms.dirs(loc)
            dmap = dict(zip(loc.tolist(), dl.tolist()))
            qs = query_set(qd['qm'], qd['qd'], k, kind, fam=fam)
            T = qs['T']
            found = np.zeros(len(T), bool)
            pidx = np.full(len(T), -1)
            if len(T):
                pool = {tuple(sorted(r)): i for i, r in enumerate(mt.tolist())}
                m3 = mq[T]
                nd = np.array([len(set(r)) for r in T.tolist()])           # distinct corners of the query tuple
                found = (m3 >= 0).all(1) & (np.array([len(set(r)) for r in m3.tolist()]) == nd)
                for i in np.flatnonzero(found):
                    pidx[i] = pool.get(tuple(sorted(m3[i].tolist())), -1)
            inpool = pidx >= 0
            res = {}
            ip = np.flatnonzero(inpool)
            if len(ip):
                mtup = mt[pidx[ip]]
                qord = np.array([[int(np.flatnonzero(mq[T[i]] == u)[0]) for u in mtup[n]] for n, i in enumerate(ip)])
                Tq = np.take_along_axis(T[ip], qord, 1)
                Pq, dqq = qd['qm'][Tq], qd['qd'][Tq]
                Pm = ms.x[mtup]
                dmm = np.array([[dmap[r] for r in row] for row in mtup.tolist()])
                kq_, _, relq = describe(Pq, dqq, kind)
                km_, Lm, relm = describe(Pm, dmm, kind)
                dist = np.linalg.norm(kq_ - km_, axis=1) * (Lm if kind == 's' else 1.0)
                th = D.fit2d(torch.as_tensor(Pq), torch.as_tensor(Pm))[0].numpy()
                for v in vnames:
                    rule = VARIANTS[v][1]
                    dev = angle_dev(rule, relq, relm, dqq, dmm, th) if rule else np.zeros(len(ip))
                    for (r, an) in tols:
                        res[(v, r, an)] = int(np.sum((dist <= r) & (dev <= math.radians(an) + 1e-12)))
            mset = MapSet(np.searchsorted(loc, mt), ms.x[loc], dl, kind)
            cl = candidates_split([qs], mset, rmax)
            for v in vnames:
                for (r, an) in tols:
                    tv, ncand = 0, 0
                    for c in cl:
                        m = variant_mask(c, v, r, an)
                        ncand += int(m.sum().item())
                    if ncand:
                        for g in (0, 1):
                            kk = torch.cat([c[f'k{g}'][variant_mask(c, v, r, an)] for c in cl])
                            u, cnt = torch.unique(kk, return_counts=True)
                            nt = D.near_truth(D.key_centres(u.cpu().numpy()), qd['t'], qd['h'])
                            if nt.any():
                                tv = max(tv, int(cnt.cpu().numpy()[nt].max()))
                    rv = {}
                    if (v, r, an) in OPT['rules']:              # corner vote rules: value of the best bin near the truth
                        for rule in RULES:
                            prs = []
                            for c in cl:
                                m = variant_mask(c, v, r, an)
                                items, ci = rule_items(c, m, rule)
                                for g in (0, 1):
                                    pb, pi = distinct_pairs(c[f'k{g}'][ci], items)
                                    prs.append((pb.cpu().numpy(), pi.cpu().numpy()))
                            u, cnt = rule_votes(prs)
                            nt = D.near_truth(D.key_centres(u), qd['t'], qd['h']) if len(u) else np.zeros(0, bool)
                            rv['votes_' + rule] = int(cnt[nt].max()) if nt.any() else 0
                    rows.append(dict(frame=qd['frame'], in300=qd['in300'], variant=v, fam=fam, k=k,
                                     numbers=VARIANTS[v][2], r=r, a=an, n=len(qd['qm']),
                                     found_again=float(np.mean(mq >= 0)), formed=qs['nform'], capped=len(T),
                                     found=int(found.sum()), in_pool=int(inpool.sum()),
                                     in_tol=res.get((v, r, an), 0), votes_true=tv, cand_window=ncand, **rv))
            if qi % 50 == 0:
                print(f'{fam} query {qi}/{len(qs_all)} {time.time() - t0:.0f} s', flush=True)
        df = pd.DataFrame(rows)
        out = f'{OUT}/diag/dm_true_{a.tag}.csv'
        df.to_csv(out, index=False)
        print(out, flush=True)


# ---- pass: chance --------------------------------------------------------------------------------------------------
def sample_blocks(n_side: int = 5, flight=None):
    """Block centres (1 km2 each): the centres of n_side x n_side pieces spread over the 10 x 10 pieces of the box; a
    piece within 2 km of the flight is replaced by the piece two columns away."""
    idx = np.linspace(0, 9, n_side).round().astype(int)
    out = []
    for i in idx:
        for j in idx:
            c = LO + (np.array([i, j]) + 0.5) * SIZE
            if flight is not None and np.any(np.all(np.abs(flight - c) < SIZE / 2 + 2000.0, axis=1)):
                c = c + np.array([2 * SIZE, 0.0]) if i < 5 else c - np.array([2 * SIZE, 0.0])
            out.append(c)
    return np.array(out)


def pass_chance(a, qs_all, ms):
    import torch
    flight = np.concatenate([q['p'] for q in qs_all])
    blocks = sample_blocks(5, flight)
    bids = a.blocks if a.blocks else list(range(len(blocks)))
    qsel = np.arange(len(qs_all))[::a.qstep]
    odir = f'{OUT}/diag/dm_chance_{a.tag}'
    os.makedirs(odir, exist_ok=True)
    qcache = {}
    for bi in bids:
        c = blocks[bi]
        lo, hi = c - 500.0, c + 500.0
        res = {}
        t0 = time.time()
        for fam in a.fams:
            k, kind = FAMS[fam]
            vnames = [v for v in VARIANTS if VARIANTS[v][0] == fam and v in a.variants]
            if not vnames:
                continue
            mt = map_tuples(ms, k, lo, hi, 150.0, a.source, fam)
            loc = np.unique(mt)
            dl = ms.dirs(loc)
            fcore = np.all((ms.x[mt[:, 0]] >= lo) & (ms.x[mt[:, 0]] < hi), 1)
            mset = MapSet(np.searchsorted(loc, mt), ms.x[loc], dl, kind, fcore=fcore, box=(lo, hi))
            res[('ntup', fam)] = len(mt)
            res[('ntup_core', fam)] = int(fcore.sum())
            if fam not in qcache:
                qcache.clear()
                qcache[fam] = {qi: query_set(qs_all[qi]['qm'], qs_all[qi]['qd'], k, kind, fam=fam) for qi in qsel}
            qsets = qcache[fam]
            for qi in qsel:
                res[('nq', fam, qi)] = len(qsets[qi]['T'])
            G = a.group or GROUP[fam]
            tols = tols_of(fam, a.wide)
            vtols = vote_tols_of(fam, a.wide)
            rmax = max(r for r, _ in tols)
            for g0 in range(0, len(qsel), G):
                grp = qsel[g0:g0 + G]
                cq = {}                                    # candidates per (variant, tolerance): per query
                vk = {}                                    # vote bins per (variant, tolerance): (keys, counts) parts
                for cc in candidates_iter([qsets[i] for i in grp], mset, rmax):
                    for v in vnames:
                        for (r, an) in tols:
                            mm = variant_mask(cc, v, r, an, gate=False) & cc['fc']
                            cq[(v, r, an)] = cq.get((v, r, an), 0) + \
                                torch.bincount(cc['qid'][mm], minlength=len(grp)).cpu().numpy()
                            if (r, an) not in vtols or not OPT['votes']:
                                continue
                            mv = variant_mask(cc, v, r, an) & cc['tin']
                            if (v, r, an) in OPT['rules']:
                                for rule in RULES:
                                    items, ci = rule_items(cc, mv, rule)
                                    for g in (0, 1):
                                        bb = (cc['qid'][ci].long() << 42) | cc[f'k{g}'][ci]
                                        pb, pi = distinct_pairs(bb, items)
                                        vk.setdefault((v, r, an, rule), []).append((pb.cpu().numpy(), pi.cpu().numpy()))
                            for g in (0, 1):               # the grids have disjoint keys (grid bit)
                                u, cnt = torch.unique((cc['qid'][mv].long() << 42) | cc[f'k{g}'][mv],
                                                      return_counts=True)
                                vk.setdefault((v, r, an), []).append((u.cpu().numpy(), cnt.cpu().numpy()))
                    del cc
                    torch.cuda.empty_cache()
                for (v, r, an), c_ in cq.items():
                    for n, qi in enumerate(grp):
                        res[('cand', v, r, an, qi)] = int(c_[n])
                for kk_, parts in vk.items():
                    if len(kk_) == 4:                      # a corner vote rule: distinct items per bin
                        v, r, an, rule = kk_
                        u, cnt = rule_votes(parts)
                        cname = 'chosen_' + rule
                    else:
                        v, r, an = kk_
                        cname = 'chosen'
                        u = np.concatenate([p_[0] for p_ in parts])
                        cnt = np.concatenate([p_[1] for p_ in parts])
                        u, inv = np.unique(u, return_inverse=True)  # a bin cut in several parts: add its counts
                        cnt = np.bincount(inv, weights=cnt).astype(np.int64)
                    qq = u >> 42
                    for n, qi in enumerate(grp):
                        s_ = qq == n
                        ks, vs = u[s_] & ((1 << 42) - 1), cnt[s_]
                        if cname == 'chosen':
                            res[('hist', v, r, an, qi)] = np.bincount(vs) if len(vs) else np.zeros(1, np.int64)
                        vcut = int(np.partition(vs, len(vs) - 300)[len(vs) - 300]) if len(vs) > 300 else 0
                        res[(cname, v, r, an, qi)] = (D.choose_greedy(ks, vs, vcut + 1 if vcut > 0 else 1), vcut)
                for qi in grp:                             # queries without any candidate
                    for v in vnames:
                        for (r, an) in tols:
                            res.setdefault(('cand', v, r, an, qi), 0)
                            if (r, an) in vtols and OPT['votes'] and ('chosen', v, r, an, qi) not in res:
                                res[('hist', v, r, an, qi)] = np.zeros(1, np.int64)
                                res[('chosen', v, r, an, qi)] = (np.zeros(0, np.int64), 0)
                                if (v, r, an) in OPT['rules']:
                                    for rule in RULES:
                                        res[('chosen_' + rule, v, r, an, qi)] = (np.zeros(0, np.int64), 0)
                torch.cuda.empty_cache()
            print(f'block {bi} {fam}: {len(mt)} map tuples ({int(fcore.sum())} in the core), '
                  f'{time.time() - t0:.0f} s', flush=True)
            del mset
        out = f'{odir}/b{bi:02d}.npz'
        np.savez_compressed(out, res=np.array([res], dtype=object), centre=c, lo=lo, hi=hi)
        print(out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pass', dest='pss', choices=['true', 'chance'], required=True)
    ap.add_argument('--source', choices=['own', 'engine'], default='own')
    ap.add_argument('--fams', nargs='+', default=list(FAMS))
    ap.add_argument('--variants', nargs='+', default=list(VARIANTS))
    ap.add_argument('--tag', required=True)
    ap.add_argument('--blocks', type=int, nargs='*', default=None)
    ap.add_argument('--qstep', type=int, default=1)
    ap.add_argument('--group', type=int, default=0)
    ap.add_argument('--queries', type=int, default=0, help='first n queries only (test)')
    ap.add_argument('--gpu-gb', type=float, default=3.0)
    ap.add_argument('--wide', action='store_true', help='also the wider tolerances 3.5-5 m')
    ap.add_argument('--cap', type=int, default=CAP, help='query cap (0 = every formed tuple)')
    ap.add_argument('--take', type=int, default=8, help='neighbours per anchor (query and map)')
    ap.add_argument('--map-take', type=int, default=0, help='neighbours per anchor on the map side (0 = --take)')
    ap.add_argument('--no-votes', action='store_true', help='chance pass: candidates only')
    ap.add_argument('--qscale', type=float, default=1.0, help='query coordinates times this factor (wrong height)')
    ap.add_argument('--sim', action='store_true', help='similarity fit, scale gate 0.45-2.2 and scale bins (10%%)')
    ap.add_argument('--abb', action='store_true', help='pairs fitted on (A, B, B) as the engine does')
    ap.add_argument('--vote-tols', nargs='*', default=[], help='r:a pairs with votes (replaces the default list)')
    ap.add_argument('--rules', nargs='*', default=[], help='variant:r:a with the corner vote rules a, b, c')
    ap.add_argument('--strip', type=int, default=0, help='strips of 2 n + 1 images (query cap: pass --cap 4096)')
    a = ap.parse_args()
    OPT['abb'] = a.abb
    OPT.update(cap=a.cap, take=a.take, map_take=a.map_take, votes=not a.no_votes, sim=a.sim, qscale=a.qscale,
               rules=[(x.split(':')[0], float(x.split(':')[1]), float(x.split(':')[2])) for x in a.rules],
               vote_tols=[(float(x.split(':')[0]), float(x.split(':')[1])) for x in a.vote_tols])
    import torch
    torch.cuda.set_per_process_memory_fraction(a.gpu_gb / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    MAX_PAIRS[0] = int(a.gpu_gb * 2_000_000)
    torch.set_num_threads(3)
    qs_all = load_queries(a.strip)
    for q in qs_all:                                  # option: the height is wrong by this factor
        q['qm'] = q['qm'] * a.qscale
    if a.queries:
        qs_all = qs_all[:a.queries]
    print(f'{len(qs_all)} queries, {sum(q["in300"] for q in qs_all)} in the best 300 of {REF} (ordnfa)', flush=True)
    ms = MapSource()
    json.dump(vars(a), open(f'{OUT}/diag/dm_{a.pss}_{a.tag}.args.json', 'w'))
    if a.pss == 'true':
        pass_true(a, qs_all, ms)
    else:
        pass_chance(a, qs_all, ms)


if __name__ == '__main__':
    main()
