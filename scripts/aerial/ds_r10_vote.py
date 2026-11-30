"""Round 10 (docs/sat_corner_cost.md): cheaper single-corner vote. The vote of ``ds_r6_s.py`` (round 6, part S) with
options that are all off by default (no option = the same algorithm as ``ds_r6_s.py``, with timers):

  --fused        match by one Triton kernel (XOR, popcount, Hamming test, 4 headings, bank from the geometry) that
                 writes only the matches; the vote is unchanged (exact, except bank ties in rounding)
  --f32          with --fused: the bank of a pair in float32, once per pair (heading k adds 3k banks); differs
                 from float64 only within about 1e-6 rad of a bank border
  --dense        vote counts by bincount in a dense array per tile and topk, no sort (ties at place 40 may differ)
  --ctl-reuse    control list from the matches of the full map with the flight-piece corners removed (exact),
                 not from a second match of those tiles
  --qtop N       only the N strongest query corners (Harris score) in all stages
  --qrare N      only the N query corners with the rarest codes (fewest of 65,536 sampled map codes within the
                 Hamming radius, mean over the 12 banks) in all stages
  --coarse K     two stages: stage 1 counts the matches per coarse cell (--ccell m) and heading bank of t, keeps
                 the best K (cell, bank); stage 2 runs the full pose vote only with map corners near those cells and
                 keeps only votes in those cells (top 40 bins per 2.5 km tile as before)
  --hfilter      stage 2 keeps only votes whose (cell, bank) or neighbouring bank was kept (else: cell only)
  --thin F       stage 1 uses only the strongest fraction F of the map corners (Harris score of the map)
  --q1top N      stage 1 uses only the N strongest query corners (stage 2 all, or --qtop)

No ground truth in the vote; the rank of the true place (ORACLE, evaluation only) is written beside the timers.

    gpu_lock.sh exclusive scripts/tools/mem_run.sh 10 env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_r10_vote.py \
        --seq AMvalley01 --every 5 --name r10-x --fused --ctl-reuse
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
import torch  # noqa: E402

import ds_devio as DV  # noqa: E402
import ds_lib as D  # noqa: E402
import ds_r3 as R3  # noqa: E402
from ds_r6_s import CELL, HAM, HEAD, KEEP, NLIST, OVER, TILE, popcount  # noqa: E402

DET, MAP, HALF = 'harris05_d30k_ow4', 'big_d_harris05_d30k_ow4_z19', 12500.0
CAP = 1 << 26


# ------------------------------------------------------------------------------------------------ matching
def _kernel():
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def k_match(qd_ptr, qc_ptr, md_ptr, mc_ptr, nq, nm, ham, out_ptr, cnt_ptr, cap,
                BQ: tl.constexpr, BM: tl.constexpr, F32: tl.constexpr):
        iq = tl.program_id(0) * BQ + tl.arange(0, BQ)
        jm = tl.program_id(1) * BM + tl.arange(0, BM)
        vq, vm = iq < nq, jm < nm
        qd = tl.load(qd_ptr + iq, mask=vq, other=0.0)
        md = tl.load(md_ptr + jm, mask=vm, other=0.0)
        mc = tl.load(mc_ptr + jm, mask=vm, other=0)
        v2 = vq[:, None] & vm[None, :]
        two_pi = 6.283185307179586
        if F32:                                        # one bank per pair in float32; heading k adds 3k banks
            b0 = libdevice.rint((md[None, :].to(tl.float32) - qd[:, None].to(tl.float32)) * 1.909859317102744
                                ).to(tl.int32) + 24
        else:
            psi0 = md[None, :] - qd[:, None]
        for k in tl.static_range(4):
            if F32:
                b = ((b0 + 3 * k) % 12).to(tl.int64)
            else:
                psi = psi0 + k * 1.5707963267948966
                psi = psi - tl.floor(psi / two_pi) * two_pi
                b = libdevice.rint(psi / 0.5235987755982988).to(tl.int64) % 12
            c = tl.load(qc_ptr + b * nq + iq[:, None], mask=v2, other=0)
            h = libdevice.popc(c ^ mc[None, :])
            hit = (h <= ham) & v2
            hv = tl.reshape(hit.to(tl.int32), (BQ * BM,))
            n = tl.sum(hv, 0)
            if n > 0:
                base = tl.atomic_add(cnt_ptr, n)
                pos = base + tl.cumsum(hv, 0) - 1
                code = (tl.reshape(jm[None, :].to(tl.int64) + 0 * iq[:, None], (BQ * BM,)) * nq
                        + tl.reshape(iq[:, None].to(tl.int64) + 0 * jm[None, :], (BQ * BM,))) * 4 + k
                tl.store(out_ptr + pos, code, mask=(hv > 0) & (pos < cap))
    return k_match


_K = None
_BUF = {}


F32 = False


def match_fused(QD, QC, MD, MC):
    """(i, j, k) of all pairs with Hamming <= HAM in the bank of heading k (one kernel)."""
    global _K
    import triton
    if _K is None:
        _K = _kernel()
    nq, nm = len(QD), len(MD)
    dev = QD.device
    if 'out' not in _BUF:
        _BUF['out'] = torch.empty(CAP, dtype=torch.int64, device=dev)
        _BUF['cnt'] = torch.zeros(1, dtype=torch.int32, device=dev)
    out, cnt = _BUF['out'], _BUF['cnt']
    cnt.zero_()
    BQ, BM = 32, 128
    _K[(triton.cdiv(nq, BQ), triton.cdiv(nm, BM))](QD, QC, MD, MC, nq, nm, HAM, out, cnt, CAP, BQ=BQ, BM=BM,
                                                    F32=F32, num_warps=4)
    n = int(cnt.item())
    if n > CAP:
        raise RuntimeError(f'{n} matches > buffer {CAP}')
    c = out[:n]
    k = c % 4
    ij = c // 4
    return ij % nq, ij // nq, k


def match_torch(QD, QC, MD, MC):
    """(i, j, k) as ``ds_r6_s.tile_bins`` computes them (chunks of 2^24 pairs, torch element-wise)."""
    nq, nm = len(QD), len(MD)
    step = max(1, (1 << 24) // max(nq, 1))
    I, Jj, K = [], [], []
    ar = torch.arange(nq, device=QD.device)[:, None]
    for s in range(0, nm, step):
        J = slice(s, min(nm, s + step))
        psi0 = MD[None, J] - QD[:, None]
        for k in range(4):
            psi = torch.remainder(psi0 + k * math.pi / 2, 2 * math.pi)
            b = torch.remainder(torch.round(psi / (math.pi / 6)).long(), 12)
            h = popcount(QC[b, ar] ^ MC[None, J])
            i, j = torch.nonzero(h <= HAM, as_tuple=True)
            I.append(i)
            Jj.append(j + s)
            K.append(torch.full_like(i, k))
    if not I:
        z = torch.zeros(0, dtype=torch.long, device=QD.device)
        return z, z, z
    return torch.cat(I), torch.cat(Jj), torch.cat(K)


def votes(Q, QD, MX, MD, i, j, k):
    psi = torch.remainder(MD[j] - QD[i] + k * (math.pi / 2), 2 * math.pi)
    c, s = torch.cos(psi), torch.sin(psi)
    q = Q[i]
    t = MX[j] - torch.stack([c * q[:, 0] - s * q[:, 1], s * q[:, 0] + c * q[:, 1]], 1)
    return t, psi


# ------------------------------------------------------------------------------------------------ vote
def bins_tile(t, ps, core):
    """The bins of ``ds_r6_s.tile_bins`` from given votes: core filter, two grids, best KEEP per grid."""
    out = []
    if not len(t):
        return out
    inc = (t[:, 0] >= core[0]) & (t[:, 0] < core[0] + TILE) & (t[:, 1] >= core[1]) & (t[:, 1] < core[1] + TILE)
    t, ps = t[inc], ps[inc]
    for off in (0.0, 0.5):
        ix = torch.floor(t[:, 0] / CELL + off).long()
        iy = torch.floor(t[:, 1] / CELL + off).long()
        ih = torch.remainder(torch.floor(ps / HEAD + off).long(), 36)
        key = (ix * 20000 + iy) * 64 + ih
        u, inv, cnt = torch.unique(key, return_inverse=True, return_counts=True)
        top = torch.argsort(cnt, descending=True)[:KEEP]
        top = top[cnt[top] >= 2]
        if not len(top):
            continue
        sel = torch.isin(inv, top)
        invs = inv[sel]
        sx = torch.zeros(len(u), device=t.device, dtype=t.dtype).index_add_(0, invs, t[sel, 0])
        sy = torch.zeros(len(u), device=t.device, dtype=t.dtype).index_add_(0, invs, t[sel, 1])
        sc = torch.zeros(len(u), device=t.device, dtype=t.dtype).index_add_(0, invs, torch.cos(ps[sel]))
        ss = torch.zeros(len(u), device=t.device, dtype=t.dtype).index_add_(0, invs, torch.sin(ps[sel]))
        n = cnt[top].to(t.dtype)
        out.append(torch.stack([n, sx[top] / n, sy[top] / n, torch.atan2(ss[top], sc[top])], 1))
    return out


def bins_tile_dense(t, ps, core):
    """As ``bins_tile`` without sorting: counts in a dense array of the tile's bins (bincount), best KEEP by topk
    (ties at the KEEP-th place may resolve differently)."""
    out = []
    if not len(t):
        return out
    inc = (t[:, 0] >= core[0]) & (t[:, 0] < core[0] + TILE) & (t[:, 1] >= core[1]) & (t[:, 1] < core[1] + TILE)
    t, ps = t[inc], ps[inc]
    if not len(t):
        return out
    n_side = int(TILE / CELL) + 3
    size = n_side * n_side * 36
    for off in (0.0, 0.5):
        ix = torch.floor(t[:, 0] / CELL + off).long() - (math.floor(core[0] / CELL) - 1)
        iy = torch.floor(t[:, 1] / CELL + off).long() - (math.floor(core[1] / CELL) - 1)
        ih = torch.remainder(torch.floor(ps / HEAD + off).long(), 36)
        idx = (ix * n_side + iy) * 36 + ih
        cnt = torch.bincount(idx, minlength=size)
        v, top = torch.topk(cnt, KEEP)
        top = top[v >= 2]
        if not len(top):
            continue
        lut = torch.full((size,), -1, dtype=torch.long, device=t.device)
        lut[top] = torch.arange(len(top), device=t.device)
        r = lut[idx]
        sel = r >= 0
        rs = r[sel]
        z = lambda v: torch.zeros(len(top), device=t.device, dtype=t.dtype).index_add_(0, rs, v)  # noqa: E731
        sx, sy, sc, ss = z(t[sel, 0]), z(t[sel, 1]), z(torch.cos(ps[sel])), z(torch.sin(ps[sel]))
        n = cnt[top].to(t.dtype)
        out.append(torch.stack([n, sx / n, sy / n, torch.atan2(ss, sc)], 1))
    return out


class Vote:
    def __init__(self, a, dev='cuda'):
        from ellipse_recog.aerial import pieces as PC
        from ellipse_recog.aerial.pieces import PieceGrid
        self.a = a
        seq = self.seq = DV.make_seq(a.seq)
        mx = np.asarray(PC.box_landmarks(MAP, HALF))[:, :2]
        md = np.asarray(PC.box_dirs(MAP, HALF, DET), np.float64)
        mc = np.load(R3.code_path(MAP, HALF)).view(np.int64)[:, 0]
        meta = json.load(open(f'{D.OUT}/pieces_runs/ds-r3-{a.seq}-30k-h12500/meta.json'))
        g = PieceGrid(meta['lo'], meta['hi'], meta['size'])
        excl = np.zeros(len(mx), bool)
        for p in DV.flight_pieces(seq, meta):
            c0, c1 = g.box(p)
            excl |= np.all((mx >= np.asarray(c0) - 400.0) & (mx < np.asarray(c1) + 400.0), 1)
        ok = np.isfinite(md)
        self.lo = lo = mx.min(0)
        self.tiles = [(e, n) for e in np.arange(lo[0], mx[:, 0].max(), TILE)
                      for n in np.arange(lo[1], mx[:, 1].max(), TILE)]
        self.tix = []
        for core in self.tiles:
            m = ok & np.all((mx >= np.asarray(core) - OVER) & (mx < np.asarray(core) + TILE + OVER), 1)
            J = np.flatnonzero(m)
            self.tix.append((core, J, J[~excl[J]], bool(excl[J].any())))
        self.MX, self.MD, self.MC = (torch.as_tensor(v, device=dev) for v in (mx, md, mc))
        self.EX = torch.as_tensor(excl, device=dev)
        self.ok, self.mx, self.excl = ok, mx, excl
        self.qcf = np.load(R3.qcode_path(a.seq, DET))
        self.match = match_fused if a.fused else match_torch
        self.bins = bins_tile_dense if a.dense else bins_tile
        self.dev = dev
        if a.thin:
            sc = map_scores(mx)
            thr = np.nanquantile(sc[ok], 1.0 - a.thin)
            self.S1 = torch.as_tensor(np.flatnonzero(ok & (sc >= thr)), device=dev)
        else:
            self.S1 = torch.as_tensor(np.flatnonzero(ok), device=dev)
        if a.coarse:
            C = a.ccell
            self.cxy = np.floor((mx - lo) / C).astype(np.int64)
            self.ncy = int(self.cxy[:, 1].max()) + 1
            cid = self.cxy[:, 0] * self.ncy + self.cxy[:, 1]
            o = np.argsort(cid[ok], kind='stable')
            self.c_idx = np.flatnonzero(ok)[o]
            self.c_key = cid[ok][o]
        if a.qrare:
            rng = np.random.default_rng(10)
            self.samp = self.MC[torch.as_tensor(rng.integers(len(mc), size=65536), device=dev)]

    # ---- per query
    def query(self, f):
        a, seq = self.a, self.seq
        q80, qd = seq.points(int(f), DET)
        q = q80 * seq.agl(int(f)) / 80.0
        good = np.isfinite(qd)
        qc = self.qcf[f'f{int(f)}'][:, good].copy().view(np.int64)[..., 0]
        q, qd = q[good], qd[good]
        sel = np.arange(len(q))
        sc = None
        if a.qtop or a.q1top:
            z = np.load(DV.own_det(seq.name, DET + 's', f))
            assert np.allclose(z['q'][good], q80[good])
            sc = z['score'][good]
        if a.qtop and len(q) > a.qtop:
            sel = np.sort(np.argsort(-sc, kind='stable')[:a.qtop])
        if a.qrare and len(sel) > a.qrare:
            C = torch.as_tensor(qc[:, sel], device=self.dev)
            r = torch.zeros(len(sel), device=self.dev)
            for b in range(12):
                r += (popcount(C[b][:, None] ^ self.samp[None]) <= HAM).sum(1).float()
            sel = np.sort(sel[torch.argsort(r, stable=True)[:a.qrare].cpu().numpy()])
        T = lambda v: torch.as_tensor(np.ascontiguousarray(v), device=self.dev)  # noqa: E731
        Q, QD, QC = T(q[sel]), T(qd[sel].astype(np.float64)), T(qc[:, sel])
        s1 = sel
        if a.q1top and len(sel) > a.q1top:
            s1 = np.sort(np.argsort(-sc[sel], kind='stable')[:a.q1top])
        return Q, QD, QC, s1

    def run(self, f):
        """{'': bins, '-nim': bins}, ms match, ms vote, number of matches."""
        a = self.a
        Q, QD, QC, s1 = self.query(f)
        tm = tv = 0.0
        nmatch = 0
        sync = torch.cuda.synchronize
        res = {'': [], '-nim': []}
        if not a.coarse:
            for core, J, Jc, has_ex in self.tix:
                if not len(J):
                    continue
                sync()
                t0 = time.perf_counter()
                Jt = torch.as_tensor(J, device=self.dev)
                i, j, k = self.match(QD, QC, self.MD[Jt], self.MC[Jt])
                sync()
                t1 = time.perf_counter()
                nmatch += len(i)
                t, ps = votes(Q, QD, self.MX[Jt], self.MD[Jt], i, j, k)
                b = self.bins(t, ps, core)
                res[''] += b
                sync()
                t2 = time.perf_counter()
                tm += t1 - t0
                tv += t2 - t1
                if not has_ex:
                    res['-nim'] += b
                elif a.ctl_reuse:
                    keep = ~self.EX[Jt][j]
                    res['-nim'] += self.bins(t[keep], ps[keep], core)
                    sync()
                    tv += time.perf_counter() - t2
                elif len(Jc):
                    Jt = torch.as_tensor(Jc, device=self.dev)
                    i, j, k = self.match(QD, QC, self.MD[Jt], self.MC[Jt])
                    sync()
                    t3 = time.perf_counter()
                    t, ps = votes(Q, QD, self.MX[Jt], self.MD[Jt], i, j, k)
                    res['-nim'] += self.bins(t, ps, core)
                    sync()
                    tm += t3 - t2
                    tv += time.perf_counter() - t3
            return res, tm * 1e3, tv * 1e3, nmatch
        # ---- two stages
        sync()
        t0 = time.perf_counter()
        S1 = self.S1
        s1t = torch.as_tensor(s1, device=self.dev)
        CH = 1 << 21
        T1, P1, E1 = [], [], []
        for s in range(0, len(S1), CH):
            J = S1[s:s + CH]
            i, j, k = self.match(QD[s1t], QC[:, s1t].contiguous(), self.MD[J], self.MC[J])
            nmatch += len(i)
            T1.append((i, J[j], k))
        sync()
        t1 = time.perf_counter()
        tm += t1 - t0
        i = torch.cat([x[0] for x in T1])
        j = torch.cat([x[1] for x in T1])
        k = torch.cat([x[2] for x in T1])
        t, ps = votes(Q[s1t], QD[s1t], self.MX, self.MD, i, j, k)
        lo = torch.as_tensor(self.lo, device=self.dev)
        cx = torch.floor((t - lo) / a.ccell).long()
        bk = torch.remainder(torch.round(ps / (math.pi / 6)).long(), 12)
        ckey = (cx[:, 0] * 1000003 + cx[:, 1]) * 12 + bk
        exj = self.EX[j]
        kept = {}
        for suf, m in (('', None), ('-nim', ~exj)):
            kk = ckey if m is None else ckey[m]
            u, cnt = torch.unique(kk, return_counts=True)
            kept[suf] = u[torch.argsort(cnt, descending=True, stable=True)[:a.coarse]]
        sync()
        t2 = time.perf_counter()
        tv += t2 - t1
        # stage 2: map corners within OVER of the kept cells, all stage-2 query corners
        nb = int(math.ceil(OVER / a.ccell))
        for suf, u in kept.items():
            sync()
            t2 = time.perf_counter()
            cells = torch.unique(u // 12).cpu().numpy()
            cxk, cyk = cells // 1000003, cells % 1000003
            want = set()
            for dx in range(-nb, nb + 1):
                for dy in range(-nb, nb + 1):
                    want.update(((cxk + dx) * self.ncy + (cyk + dy)).tolist())
            want = np.fromiter(want, np.int64)
            a0 = np.searchsorted(self.c_key, want, 'left')
            a1 = np.searchsorted(self.c_key, want, 'right')
            J = np.concatenate([self.c_idx[x:y] for x, y in zip(a0, a1)] + [np.zeros(0, np.int64)])
            if suf == '-nim':
                J = J[~self.excl[J]]
            Jt = torch.as_tensor(np.sort(J), device=self.dev)
            i, j, k = self.match(QD, QC, self.MD[Jt], self.MC[Jt])
            nmatch += len(i)
            sync()
            t3 = time.perf_counter()
            tm += t3 - t2
            t, ps = votes(Q, QD, self.MX[Jt], self.MD[Jt], i, j, k)
            cx = torch.floor((t - lo) / a.ccell).long()
            ck = cx[:, 0] * 1000003 + cx[:, 1]
            if a.hfilter:
                bk = torch.remainder(torch.round(ps / (math.pi / 6)).long(), 12)
                m = torch.zeros(len(t), dtype=torch.bool, device=self.dev)
                for d in (-1, 0, 1):
                    m |= torch.isin(ck * 12 + torch.remainder(bk + d, 12), u)
            else:
                m = torch.isin(ck, torch.unique(u // 12))
            t, ps = t[m], ps[m]
            # tiles that hold the kept votes
            ti = torch.floor((t - lo) / TILE).long()
            tk = ti[:, 0] * 100000 + ti[:, 1]
            for key in torch.unique(tk).tolist():
                mm = tk == key
                core = (self.lo[0] + (key // 100000) * TILE, self.lo[1] + (key % 100000) * TILE)
                res[suf] += self.bins(t[mm], ps[mm], core)
            sync()
            tv += time.perf_counter() - t3
        return res, tm * 1e3, tv * 1e3, nmatch


def map_scores(mx):
    """Harris score of every map corner (cached; ``ds_r6_t.map_scores``)."""
    path = f'{D.DESC}/r10_mapscore_{MAP}_h{int(HALF)}.npy'
    if os.path.exists(path):
        return np.load(path)
    import ds_r6_t as R6T
    s = R6T.map_scores('amtown', DET, mx)
    np.save(path, s)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    ap.add_argument('--every', type=int, default=1, help='every n-th query (time)')
    ap.add_argument('--first', type=int, default=0, help='at most this many queries (0: all; profile)')
    ap.add_argument('--name', required=True)
    ap.add_argument('--fused', action='store_true')
    ap.add_argument('--ctl-reuse', action='store_true')
    ap.add_argument('--qtop', type=int, default=0)
    ap.add_argument('--qrare', type=int, default=0)
    ap.add_argument('--coarse', type=int, default=0)
    ap.add_argument('--ccell', type=float, default=150.0)
    ap.add_argument('--hfilter', action='store_true')
    ap.add_argument('--thin', type=float, default=0.0)
    ap.add_argument('--q1top', type=int, default=0)
    ap.add_argument('--f32', action='store_true', help='--fused: bank of the pair in float32, once per pair')
    ap.add_argument('--dense', action='store_true', help='vote by bincount and topk (no sort)')
    a = ap.parse_args()
    global F32
    F32 = a.f32
    assert a.name.startswith('r10'), 'run names of this round start with r10'
    if a.seq not in ('AMvalley01', 'AMtown02'):
        raise SystemExit('round 10 runs on AMvalley01 and AMtown02 only')
    V = Vote(a)
    seq = V.seq
    frames = seq.frames[::a.every]
    if a.first:
        frames = frames[:a.first]
    nq = len(frames)
    L = {suf: dict(count=np.full((nq, NLIST), -1, np.int32), votes=np.zeros((nq, NLIST), np.int32),
                   t=np.full((nq, NLIST, 3), np.nan), head=np.full((nq, NLIST), np.nan),
                   piece=np.zeros((nq, NLIST), np.int32), score=np.full((nq, NLIST), np.nan)) for suf in ('', '-nim')}
    rows, t0 = [], time.time()
    V.run(frames[0])                                   # warm-up (kernel compile), not timed
    for k, f in enumerate(frames):
        tq = time.time()
        res, ms_m, ms_v, nmatch = V.run(f)
        torch.cuda.synchronize()
        ms = (time.time() - tq) * 1e3
        R, tt, _ = seq.truth(int(f))                   # ORACLE: evaluation only
        hq = DV.heading(np.asarray(R))
        rank = -1
        for suf, lst in res.items():
            B = torch.cat(lst).cpu().numpy() if lst else np.zeros((0, 4))
            B = B[np.argsort(-B[:, 0], kind='stable')[:NLIST]]
            n = len(B)
            L[suf]['count'][k, :n] = B[:, 0]
            L[suf]['votes'][k, :n] = B[:, 0]
            L[suf]['t'][k, :n, :2] = B[:, 1:3]
            L[suf]['t'][k, :n, 2] = 0.0
            L[suf]['head'][k, :n] = B[:, 3]
            L[suf]['score'][k, :n] = B[:, 0]
            if not suf and n:
                ist = (np.hypot(*(B[:, 1:3] - np.asarray(tt)[:2]).T) <= 10.0) & \
                    (np.degrees(np.abs((B[:, 3] - hq + np.pi) % (2 * np.pi) - np.pi)) <= 5.0)
                rank = int(np.flatnonzero(ist)[0]) if ist.any() else -1
        rows.append(dict(frame=int(f), agl=seq.agl(int(f)), rank_tail=rank, ms=ms, ms_match=ms_m, ms_vote=ms_v,
                         n_match=nmatch, n_q=len(V.query(f)[0])))
        if k % 25 == 0:
            print(f'  {a.seq} {k}/{nq} {time.time() - t0:.0f} s, {ms:.0f} ms ({ms_m:.0f} match, {ms_v:.0f} vote, '
                  f'{nmatch / 1e6:.1f} M matches)', flush=True)
    for suf in ('', '-nim'):
        np.savez(f'{D.RES}/ds-dev-hyp1000-{a.name}-{a.seq}{suf}.npz', frame=frames, **L[suf])
    df = pd.DataFrame(rows)
    df.to_csv(f'{D.RES}/ds-dev-{a.name}-{a.seq}-vote.csv', index=False)
    print(f'{a.name}-{a.seq}: true in the list {int((df.rank_tail >= 0).sum())}, first {int((df.rank_tail == 0).sum())}, '
          f'median {df.ms.median():.0f} ms per query (match {df.ms_match.median():.0f}, vote {df.ms_vote.median():.0f}), '
          f'{df.n_match.median() / 1e6:.1f} M matches', flush=True)


if __name__ == '__main__':
    main()
