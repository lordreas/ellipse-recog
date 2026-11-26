"""Scaling of the satellite piece pipeline with the map size (agent "scaling", docs/sat_scaling.md; TUNE PART ONLY).

One process loads the pieces of the 2,460 km2 map (100 pieces of 5 km, 200 m overlap; the stored piece files) one
at a time and runs the tune queries on each with synchronised stage timers. A nested map of P pieces is a set of
pieces; its cost per query is the sum over its pieces (the pieces are independent), so one pass over the 100 pieces
gives every map size. The method steps are those of ``aerial/pieces.run_piece`` (copied here with more timers; the
output groups are checked against the stored run ``ky_h24800_p5o200_dircd12k_h25_kbL_t12q4k_b512``).

    LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
    $LOCK exclusive scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/aerial/sc_run.py \
        --tag sc-time --pieces 44,45,54,55 [--every 4 --reps 3] [--batch 64]

Per piece and query (file data/work/demos/aerial/scaling/<tag>/<piece>.npz):
- pass A (all 204 tune queries, one run): counts (query triples, probes, map entries read by the lookup, candidates
  kept by the lookup, after the direction test, fits, occupied bins, chosen bins, member lists), stage times,
  working GPU memory, the allocator's reserved memory before and after, and the vote histograms (all occupied bins of
  both grids; the chosen bins up to 2,048 with the engine's suppression rule, not verified);
- pass B (every ``--every``-th query, ``--reps`` - 1 more timed runs), so these queries have ``--reps`` timed runs;
- pass C (the same queries): the unchanged ``pieces.run_piece`` (its own three timers; the total time without the
  extra synchronisations of this script).
ORACLE numbers (evaluation only, computed after the method's timers stop): the votes of the true bin in this piece
(the best bin within one cell and one heading step of the truth, as ``run_piece``), the bins with more / equal votes,
the rank of the first chosen bin near the truth among 2,048 chosen bins, and per query triple whether one of its
candidates lies in a bin near the truth. The truth never enters a step of the method.
Per piece the load is timed by part (read, directions, count set, stop list, layout, direction key, chance table,
count grid) and the GPU memory of every map structure is recorded.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import subprocess
import sys
import time
import tomllib

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pc_run import PREFIXES, load_config, queries  # noqa: E402

from ellipse_recog.aerial import pieces as PC  # noqa: E402
from ellipse_recog.aerial.data import OUT  # noqa: E402
from ellipse_recog.core.decision import NFA_SHIFTS, chance_at, chance_table  # noqa: E402
from ellipse_recog.core.engine import limit_gpu_memory  # noqa: E402
from ellipse_recog.core.tuples import select_map_tuples  # noqa: E402
from ellipse_recog.gpu import kernels_scale as KS  # noqa: E402
from ellipse_recog.gpu import kernels_tri as KT  # noqa: E402

MAP = 'big_d_harris05_d5k_z19'
REF = 'ky_h24800_p5o200_dircd12k_h25_kbL_t12q4k_b512'          # stored tune run of the current best variant
STAGES = ('pool', 'desc', 'ranges', 'lookup', 'cupload', 'dirfilter', 'vote0', 'vote1', 'choose', 'memlist',
          'v_members', 'v_select', 'v_regroup', 'v_solve', 'count', 'tops')
HMAX = 256                                                     # vote histograms: votes 0..255 (255 = 255 or more)


def sync():
    torch.cuda.synchronize()


# ---- the lookup kernel that counts the map entries it reads (a copy of cuda/lookup_key.cu, one line changed) ----
_EXAM = []


def examined_fn(D: int, fmt: int, sub: int, K: int):
    """``ak_count`` of the keyed lookup with ``n_hit`` counting every entry read (instead of every hit)."""
    if not _EXAM:
        import cupy as cp
        from ellipse_recog.gpu import attr_key as AK
        code = AK._CODE.replace('n_hit += __popc(msk);', 'n_hit += min(32, n - e0);')
        assert code != AK._CODE
        name = f'ak_count<{D}, {fmt}, {sub}, {K}>'
        m = cp.RawModule(code=code, options=('--std=c++17', '--fmad=false'), name_expressions=[name])
        _EXAM.append(m.get_function(name))
    return _EXAM[0]


def examined(be, h, good, ranges) -> int:
    from ellipse_recog.gpu.attr_key import _launch
    from ellipse_recog.gpu.kernels import _blocks, i32
    from ellipse_recog.gpu.lookup_inplace import MAX_WARPS
    lk = be.akey
    g = lk.grid
    P = len(good)
    nb = P << g.D
    counts = torch.empty(nb, dtype=torch.int32, device=h.device)
    warps = min(max(nb, 1), MAX_WARPS)
    common = (h, i32(g.D), good, i32(P), None, g.store, np.int64(g.M), g.dpar, g.ukeys, g.cstart, lk.sub2,
              i32(lk.nkc), g.lo, *g.scal, g.xm, *g.tup, lk.words, i32(lk.key.K), ranges)
    _launch(examined_fn(g.D, lk.fmt, int(lk.sub), lk.key.K), _blocks(32 * warps, 256), 256, *common, counts)
    return int(counts.long().sum().item())


# ---- piece load with timers (the steps of pieces.PieceEngine.__init__ for a piece file) -------------------------
def tensor_bytes(*ts) -> int:
    return int(sum(t.numel() * t.element_size() for t in ts if torch.is_tensor(t)))


def load_piece(d: str, p: int, cfg, sel: dict, half: float, warm: bool, chance: bool = True):
    from ellipse_recog.gpu.backend_tri import TripleBackend
    from ellipse_recog.gpu.lookup_inplace import parse_spec
    L = {}
    t = time.perf_counter()
    z = np.load(f'{d}/{p:04d}.npz')
    x, tuples, hashes, gid = z['x'], z['tuples'], z['hashes'], z['gid']
    c0, c1 = z['c0'], z['c1']
    L['read_s'] = time.perf_counter() - t
    t = time.perf_counter()
    md = PC.piece_dirs(x, MAP, half, 'harris05_d5k_ow4')
    L['dirs_s'] = time.perf_counter() - t
    t = time.perf_counter()
    cx, cd = PC.piece_count_set(c0, c1, 400.0, half, 'd_harris05_d12k_ow4_z19')
    L['countset_read_s'] = time.perf_counter() - t
    L['n_landmarks'], L['n_count_points'], L['n_tuples_file'] = len(x), len(cx), len(tuples)
    L['disk_bytes'] = os.path.getsize(f'{d}/{p:04d}.npz')
    sync()
    torch.cuda.empty_cache()
    m0 = torch.cuda.memory_allocated()
    pe = PC.PieceEngine.__new__(PC.PieceEngine)
    pe.cfg = cfg
    t = time.perf_counter()
    rows, pe.select = select_map_tuples(tuples, hashes, sel, cfg.hash_radius)
    tuples, hashes = tuples[rows], hashes[rows]
    tuples = np.searchsorted(gid, tuples).astype(np.int32)
    L['stoplist_s'] = time.perf_counter() - t
    pe.gid = gid
    pe.n_tuples = len(tuples)
    pe.xm = PC.lift(x)
    sync()
    t = time.perf_counter()
    pe.backend = TripleBackend(pe.xm, tuples, hashes, cfg, lookup=parse_spec(str(cfg.extra.get('lookup'))))
    sync()
    L['layout_s'] = time.perf_counter() - t
    pe.map_bytes = int(pe.xm.nbytes + 12 * len(tuples))
    pe.count_set = True
    cxl = PC.lift(cx)
    t = time.perf_counter()
    pe.chance = chance_table(cxl, float(cfg.count_radius)) if chance else None
    L['chance_s'] = time.perf_counter() - t
    t = time.perf_counter()
    pe.fcell = 20.0
    pe.flo = pe.xm[:, :2].min(0) - 1.0
    ij = np.floor((pe.xm[:, :2] - pe.flo) / pe.fcell).astype(np.int64)
    pe.fn = ij.max(0) + 1
    pe.objcell = torch.as_tensor((ij[:, 0] * pe.fn[1] + ij[:, 1]).astype(np.int32), device='cuda')
    ex = cfg.extra
    pe.dir_period = math.radians(float(ex.get('dir_period_deg', 180.0)))
    pe.dir_filter = float(ex.get('dir_filter_deg', 0.0) or 0.0)
    pe.dir_count = float(ex.get('dir_count_deg', 0.0) or 0.0)
    pe.backend.set_directions(md, pe.dir_filter, math.degrees(pe.dir_period))
    pe.backend.set_dir_key(str(ex['dir_key']), float(ex.get('dir_key_deg', 0.0) or 0.0))
    sync()
    L['dirkey_s'] = time.perf_counter() - t
    t = time.perf_counter()
    pe.counter = PC.GpuCount(cxl, cd, float(cfg.count_radius), pe.dir_period)
    sync()
    L['countgrid_s'] = time.perf_counter() - t
    if warm:
        t = time.perf_counter()
        pe.backend.warmup(compact=True)
        sync()
        L['warmup_s'] = time.perf_counter() - t
    torch.cuda.empty_cache()
    sync()
    L['gpu_alloc_bytes'] = int(torch.cuda.memory_allocated() - m0)
    be, g = pe.backend, pe.backend.grid
    lk = be.akey
    obj = be.objects
    L['bytes'] = dict(
        triples=tensor_bytes(g.mtup), descriptors=tensor_bytes(g.store), cell_table=tensor_bytes(g.ukeys, g.cstart),
        subcells=tensor_bytes(g.substart), key_codes=tensor_bytes(lk.words), key_subcells=tensor_bytes(lk.sub2),
        orig_rows=tensor_bytes(g.orig), landmarks=tensor_bytes(be.xm), map_dirs=tensor_bytes(be.mdir),
        count_grid_5k=tensor_bytes(*[getattr(obj, k) for k in ('ox', 'ids', 'start', 'count', 'okeys')
                                     if hasattr(obj, k)]),
        count_set_12k=tensor_bytes(pe.counter.obj, pe.counter.start, pe.counter.cnt, pe.counter.xy, pe.counter.mdir),
        filter_cells=tensor_bytes(pe.objcell))
    L['n_tuples'] = pe.n_tuples
    L['select'] = pe.select
    L['chance_cells'] = int(len(pe.chance['key'])) if chance else 0
    pe.c0, pe.c1, pe.p = c0, c1, p
    return pe, L


# ---- one query on one piece: pieces.run_piece with more synchronised timers --------------------------------------
def verify_timed(pe, x, pool, cand, ok, gk, N, mem, cid, D, T, C):
    """pieces._verify with timers (same calls, same results)."""
    be = pe.backend
    cfg, opt = be.cfg, be.opt
    G = len(gk)
    ng = torch.tensor([G], dtype=torch.int32, device=x.device)
    inv_cell, inv_ang = 1.0 / float(cfg.vote_cell), 1.0 / be.ang_step
    t = time.perf_counter()
    cm, om = cand[mem], ok[mem]
    mcap = max(1, min(len(cm), be.member_cap))
    while True:
        pairs, cnt1 = KS.members(cm, om, pool, x, be.grid.tup, be.xm, inv_cell, inv_ang, be.n_ang, gk, ng, mcap)
        bestq, bestm = KT.best(pairs, G, N, len(be.xm))
        gpose = KT.group_pool(pairs, bestq, bestm, ng, G, x, be.xm, be.radii)
        c1 = int(cnt1.item())
        if c1 > 3 * mcap:
            mcap = c1 // 3 + 1
            C['regrow_members'] += 1
            continue
        break
    sync()
    t2 = time.perf_counter()
    T['v_members'] += t2 - t
    gp = gpose.cpu().numpy()
    use = gp[:, 0] >= 3
    sel = pe.cell_mask(gp[use][:, 10:12], D)[cid] if use.any() else torch.zeros(len(cand), dtype=torch.bool,
                                                                                     device=cand.device)
    cr, orr = cand[sel], ok[sel]
    sync()
    t3 = time.perf_counter()
    T['v_select'] += t3 - t2
    rcap = max(1, min(len(cr), be.member_cap))
    while True:
        pairs, gvotes, cnt2 = KS.regroup(cr, orr, pool, x, be.grid.tup, be.xm, gpose, ng, float(opt['regroup']), be.T,
                                         G, rcap)
        c2 = int(cnt2.item())
        if c2 > rcap:
            rcap = c2 + 1
            C['regrow_regroup'] += 1
            continue
        break
    sync()
    t4 = time.perf_counter()
    T['v_regroup'] += t4 - t3
    bestq, bestm = KT.best(pairs, G, N, len(be.xm))
    gout, matches = KT.group_solve(pairs, bestq, bestm, ng, G, x, be.xm, be.objects, be.radii,
                                   float(cfg.final_radius or 0.0))
    o = gout.cpu().numpy()
    T['v_solve'] += time.perf_counter() - t4
    return o, gvotes.cpu().numpy(), len(cm), len(cr)


def timed_piece(pe, r, B: int, batch: int, prefixes=(8, 32, 128, 512), n_running=32, oracle=False, chooseL=2048,
                shared=None):
    """One query on one piece. Returns (T stage seconds, C counts, groups dict, oracle dict or None). ``shared``
    (``sc_resident.SharedQuery``): the query side computed once for all pieces (its stages then take 0 here)."""
    be = pe.backend
    cfg, opt = be.cfg, be.opt
    x_np = PC.lift(r['q'])
    N = len(x_np)
    T = dict.fromkeys(STAGES, 0.0)
    C = dict(n=N, ntup=0, probes=0, examined=-1, kept=0, voting=0, fits=0, bins=0, bins0=0, chosen=0, members_list=0,
             regroup_list=0, regrow_members=0, regrow_regroup=0, gpu_work_mb=0.0, reserved0_mb=0.0, reserved1_mb=0.0,
             top_count=-1)
    gr = None
    if N < max(int(opt['min_landmarks']), 4) or be.T == 0:
        return T, C, gr, None
    sync()
    C['reserved0_mb'] = torch.cuda.memory_reserved() / 2 ** 20
    torch.cuda.reset_peak_memory_stats()
    a0 = torch.cuda.memory_allocated()
    t = time.perf_counter()

    def tick(name, t0):
        sync()
        t1 = time.perf_counter()
        T[name] += t1 - t0
        return t1
    tol = math.radians(pe.dir_count)
    if shared is None:
        x = be.upload(x_np)
        pool, ntup = be.pool(x)
        t = tick('pool', t)
        h, good = be.descriptors(x, pool, ntup)
        t = tick('desc', t)
        qd = torch.as_tensor(np.asarray(r['qdir'], np.float64), device=x.device)
        be.qdir = qd.float().contiguous()
        rng = be.akey.key.probe_ranges(x, pool[:(len(good) + 5) // 6], be.qdir.reshape(-1, 1))[:len(good)]
        t = tick('ranges', t)
    else:
        x, pool, ntup, h, good, rng = shared.x, shared.pool, shared.ntup, shared.h, shared.good, shared.rng
        be.qdir = shared.qdir
    cand, n_all = be.akey.candidates(h, good, rng, None, nper=6)
    t = tick('lookup', t)
    C['kept'] = int(n_all)
    if shared is None:
        xcnt = torch.as_tensor(PC.lift(r['cq']), device=x.device)
        qcnt = torch.as_tensor(np.asarray(r['cqd'], np.float64), device=x.device)
        t = tick('cupload', t)
    else:
        xcnt, qcnt = shared.xcnt, shared.qcnt
    kept_cand = cand if oracle else None
    cand = KS.dir_filter(cand, pool, x, be.grid.tup, be.xm, be.qdir, be.mdir, be.dir_period, be.dir_tol)
    t = tick('dirfilter', t)
    n = len(cand)
    C['voting'] = n
    if not n:
        return T, C, gr, None
    ok = torch.empty(n, dtype=torch.int32, device=x.device)
    nfits = torch.zeros(1, dtype=torch.int64, device=x.device)
    inv_cell, inv_ang = 1.0 / float(cfg.vote_cell), 1.0 / be.ang_step
    ub0, v0 = KS.grid_votes(cand, ok, nfits, 0, False, pool, x, be.grid.tup, be.xm, float(cfg.fit_radius), inv_cell,
                            inv_ang, be.n_ang)
    t = tick('vote0', t)
    ub1, v1 = KS.grid_votes(cand, ok, nfits, 1, True, pool, x, be.grid.tup, be.xm, float(cfg.fit_radius), inv_cell,
                            inv_ang, be.n_ang)
    t = tick('vote1', t)
    C['fits'] = int(nfits.item())
    C['bins'], C['bins0'] = len(ub0) + len(ub1), len(ub0)
    if not len(ub0):
        return T, C, gr, None
    gkey, gv = PC.choose_lattice(ub0, v0, ub1, v1, B, be.n_ang, 'stable')
    t = tick('choose', t)
    G = len(gkey)
    D = float(np.sqrt((x_np ** 2).sum(1)).max()) + float(opt['regroup']) + 1e-6
    k0, k1, m0 = PC.cand_keys(be, cand, pool, x)
    gs = torch.sort(gkey).values
    mem = torch.nonzero(PC._member(k0, gs) | PC._member(k1, gs))[:, 0]
    if not oracle:
        del k0, k1
    cid = pe.objcell[m0.long()]
    del m0
    t = tick('memlist', t)
    outs, vts = [], []
    for s in range(0, G, batch):
        o, v, a_, b_ = verify_timed(pe, x, pool, cand, ok, gkey[s:s + batch].contiguous(), N, mem, cid, D, T, C)
        C['members_list'] += a_
        C['regroup_list'] += b_
        outs.append(o)
        vts.append(v)
    go = np.concatenate(outs)
    vts = np.concatenate(vts).astype(np.int64)
    t = time.perf_counter()
    cnt = pe.counter.count(go[:, 3:12].reshape(-1, 3, 3), go[:, 12:15], xcnt, qcnt, tol).astype(np.int64)
    t = tick('count', t)
    pfac = min(1.0, 2 * tol / pe.dir_period)

    def local_term(top):
        if cnt[top] <= 0:
            return np.zeros(len(NFA_SHIFTS), np.int64)
        Rp = np.repeat(go[top, 3:12].reshape(1, 3, 3), len(NFA_SHIFTS), 0)
        tp = go[top, 12:15][None] + np.c_[NFA_SHIFTS, np.zeros(len(NFA_SHIFTS))]
        return pe.counter.count(Rp, tp, xcnt, qcnt, tol)
    tops = []
    for k, b in enumerate(prefixes):
        m = min(b, G)
        top = int(np.lexsort((-vts[:m], -cnt[:m]))[0])
        tops.append((top, chance_at(pe.chance, go[top, 24:27]) * pfac, local_term(top)))
    best, rr = None, 0
    for gi in range(G):
        if best is None or cnt[gi] > cnt[best] or (cnt[gi] == cnt[best] and vts[gi] > vts[best]):
            best = gi
            if rr < n_running:
                chance_at(pe.chance, go[gi, 24:27])
                if not any(tp[0] == gi for tp in tops):
                    local_term(gi)
            rr += 1
    t = tick('tops', t)
    C['chosen'] = G
    C['top_count'] = int(cnt[tops[-1][0]])
    C['gpu_work_mb'] = (torch.cuda.max_memory_allocated() - a0) / 2 ** 20
    C['reserved1_mb'] = torch.cuda.memory_reserved() / 2 ** 20
    C['ntup'] = int(ntup.item())
    C['probes'] = int(good.sum().item())
    R = go[:, 15:24].reshape(-1, 3, 3)
    gr = dict(g_count=cnt, g_votes=vts, g_key=gkey.cpu().numpy(), g_bvotes=gv.cpu().numpy(), g_t=go[:, 24:27].copy(),
              g_head=np.arctan2(R[:, 1, 0], R[:, 0, 0]))
    orc = None
    if oracle:                                           # ---- not timed: measurements and ORACLE numbers
        orc = {}
        C['examined'] = examined(be, h, good, rng)
        vall = torch.cat([v0, v1])
        orc['hist_bins'] = torch.bincount(vall.clamp(max=HMAX - 1), minlength=HMAX).cpu().numpy().astype(np.int32)
        k2, g2 = PC.choose_lattice(ub0, v0, ub1, v1, chooseL, be.n_ang, 'stable')
        g2n = g2.cpu().numpy()
        orc['hist_chosen'] = np.bincount(np.minimum(g2n, HMAX - 1), minlength=HMAX).astype(np.int32)
        orc['n_chosenL'] = len(g2n)
        orc['same_prefix'] = bool(np.array_equal(k2[:G].cpu().numpy(), gr['g_key']))
        # per query triple: kept candidates and voting candidates (rarity)
        nt = C['ntup']
        orc['tri_kept'] = torch.bincount(((kept_cand >> 32) & 0xffff) // 6, minlength=nt)[:nt].cpu().numpy() \
            .astype(np.int32)
        orc['tri_voting'] = torch.bincount(((cand >> 32) & 0xffff) // 6, minlength=nt)[:nt].cpu().numpy() \
            .astype(np.int32)
        # ORACLE: votes of the true bin (as run_piece), bins above it, rank among the 2,048 chosen bins
        Rt, tt = r['R'], r['t']
        ht = float(math.atan2(Rt[1, 0], Rt[0, 0]))
        cell, ang = float(cfg.vote_cell), be.ang_step
        vt = 0
        for ub, v in ((ub0, v0), (ub1, v1)):
            nr = PC.near_truth(PC.bin_centres(ub, cell, ang), tt, ht, cell, ang)
            if bool(nr.any()):
                vt = max(vt, int(v[nr].max().item()))
        orc['votes_true'] = vt
        orc['n_more'] = int((vall > vt).sum().item()) if vt > 0 else -1
        orc['n_equal'] = int((vall == vt).sum().item()) if vt > 0 else -1
        orc['rank_chosenL'] = -1
        if vt > 0:
            nr = PC.near_truth(PC.bin_centres(k2, cell, ang), tt, ht, cell, ang)
            if bool(nr.any()):
                orc['rank_chosenL'] = int(torch.nonzero(nr)[0, 0].item())
        # ORACLE: query triples with a candidate in a bin near the truth (either grid)
        tri_true = np.zeros(nt, bool)
        if vt > 0:
            for kk in (k0, k1):                          # bin keys with the grid bit; S2_SENT = failed the gate
                okk = kk != np.iinfo(np.int64).max
                if not bool(okk.any()):
                    continue
                nr = PC.near_truth(PC.bin_centres(kk[okk], cell, ang), tt, ht, cell, ang)
                if bool(nr.any()):
                    tri = ((cand[okk][nr] >> 32) & 0xffff) // 6
                    tri_true[np.unique(tri.cpu().numpy())] = True
        orc['tri_true'] = tri_true
        del k0, k1, k2, g2, vall
    del cand, ok, ub0, v0, ub1, v1, pool, x, cid, mem
    return T, C, gr, orc


def gpu_util() -> str:
    try:
        return subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:                                   # noqa: BLE001
        return ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--config', default='configs/aerial/standard/single.toml')
    ap.add_argument('--pieces', default='', help='comma list (default: all 100)')
    ap.add_argument('--every', type=int, default=4, help='timing subset: every n-th tune query')
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--B', type=int, default=512)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--chooseL', type=int, default=2048)
    ap.add_argument('--no-orig', action='store_true', help='skip pass C (the unchanged run_piece)')
    ap.add_argument('--counts-only', action='store_true', help='pass A only')
    ap.add_argument('--gpu-gb', type=float, default=6.0)
    a = ap.parse_args()
    cfg, run = load_config(a.config)
    meta_ref = json.load(open(f'{OUT}/pieces_runs/{REF}/meta.json'))
    d = meta_ref['map_dir_pieces']
    half = float(meta_ref['half'])
    sel = dict(rule='cap_random', drop=0.2)
    limit_gpu_memory(a.gpu_gb)
    V = tomllib.load(open('configs/aerial/variants.toml', 'rb'))
    t_start = time.time()
    log = lambda s: print(f'[{time.time() - t_start:7.1f} s] {s}', flush=True)  # noqa: E731
    Qs = queries('tune', [0], V['d_harris05_d5k_ow4_z19'], float(run.get('height', 80.0)), run['height_source'],
                 with_dir=True, cvar=V['d_harris05_d12k_ow4_z19'])[0]
    nq = len(Qs)
    sub = list(range(0, nq, a.every))
    pieces = [int(p) for p in a.pieces.split(',')] if a.pieces else list(range(100))
    odir = f'{OUT}/scaling/{a.tag}'
    os.makedirs(odir, exist_ok=True)
    json.dump(dict(vars(a), map_dir_pieces=d, half=half, frames=[int(r['frame']) for r in Qs], subset=sub,
                   config_text=open(a.config).read()), open(f'{odir}/meta.json', 'w'), indent=1)
    np.savez(f'{odir}/queries.npz', frame=np.array([r['frame'] for r in Qs]), n=np.array([len(r['q']) for r in Qs]),
             n_count=np.array([len(r['cq']) for r in Qs]), R=np.stack([r['R'] for r in Qs]),
             t=np.stack([r['t'] for r in Qs]))
    log(f'{nq} tune queries ({len(sub)} in the timing subset), {len(pieces)} pieces, config {a.config}')
    first = True
    for p in pieces:
        if os.path.exists(f'{odir}/{p:04d}.npz'):
            continue
        la0 = os.getloadavg()
        gu0 = gpu_util()
        pe, L = load_piece(d, p, cfg, sel, half, warm=first)
        L['loadavg'] = la0
        L['gpu_util_before'] = gu0
        if first:                                          # one query to compile the kernels of this script
            timed_piece(pe, Qs[0], a.B, a.batch, oracle=True, chooseL=a.chooseL)
            first = False
        ref = np.load(f'{OUT}/pieces_runs/{REF}/s0/{p:04d}.npz')
        assert np.array_equal(ref['frame'], [r['frame'] for r in Qs])
        reps = a.reps if not a.counts_only else 1
        TA = np.full((nq, reps, len(STAGES)), np.nan)
        CA = {}
        ORC = {}
        same = np.zeros(nq, np.int8)
        order = np.zeros((nq, reps), np.int32)          # call index within the piece (first call = 0)
        k = 0
        tA = time.perf_counter()
        for qi, r in enumerate(Qs):                        # pass A: all queries, counts and the ORACLE numbers
            T, C, gr, orc = timed_piece(pe, r, a.B, a.batch, oracle=True, chooseL=a.chooseL)
            TA[qi, 0] = [T[s] for s in STAGES]
            order[qi, 0] = k
            k += 1
            for kk, v in C.items():
                CA.setdefault(kk, np.zeros(nq))[qi] = v
            for kk, v in (orc or {}).items():
                ORC.setdefault(kk, [None] * nq)[qi] = v
            if gr is not None:                            # identity with the stored run (first B groups)
                G = len(gr['g_count'])
                same[qi] = int(np.array_equal(ref['g_key'][qi, :G], gr['g_key']) and
                               np.array_equal(ref['g_count'][qi, :G], gr['g_count']) and
                               np.array_equal(ref['g_votes'][qi, :G], gr['g_votes']) and
                               (G == a.B or ref['g_count'][qi, G] == -1))
            else:
                same[qi] = int(ref['chosen'][qi] == 0)
        tA = time.perf_counter() - tA
        for rep in range(1, reps):                         # pass B: the timing subset again
            for qi in sub:
                T, C, gr, _ = timed_piece(pe, Qs[qi], a.B, a.batch)
                TA[qi, rep] = [T[s] for s in STAGES]
                order[qi, rep] = k
                k += 1
        orig = np.full(nq, np.nan)
        orig_parts = np.full((nq, 3), np.nan)
        if not a.no_orig and not a.counts_only:            # pass C: the unchanged run_piece (total time)
            for qi in sub:
                r = Qs[qi]
                o = PC.run_piece(pe, PC.lift(r['q']), a.B, 'stable', tuple(b for b in PREFIXES if b <= a.B),
                                 truth=None, qdir=r['qdir'], count_q=(r['cq'], r['cqd']), batch=a.batch)
                orig[qi] = o['ms']
                orig_parts[qi] = (o['ms_vote'], o['ms_choose'], o['ms_verify'])
        out = dict(stages=np.array(STAGES), T=TA, order=order, same=same, orig_ms=orig, orig_parts_ms=orig_parts,
                   load=json.dumps(L, default=float), loadavg_after=np.array(os.getloadavg()), gpu_util_after=gpu_util(),
                   passA_s=tA)
        for kk, v in CA.items():
            out['c_' + kk] = v
        for kk in ('hist_bins', 'hist_chosen'):
            out[kk] = np.stack([v if v is not None else np.zeros(HMAX, np.int32) for v in ORC[kk]])
        for kk in ('votes_true', 'n_more', 'n_equal', 'rank_chosenL', 'n_chosenL', 'same_prefix'):
            out['o_' + kk] = np.array([v if v is not None else -1 for v in ORC[kk]])
        ntmax = int(CA['ntup'].max()) if len(CA['ntup']) else 0
        for kk in ('tri_kept', 'tri_voting', 'tri_true'):
            m = np.zeros((nq, max(ntmax, 1)), np.int32 if kk != 'tri_true' else bool)
            for qi, v in enumerate(ORC[kk]):
                if v is not None:
                    m[qi, :len(v)] = v
            out[kk] = m
        np.savez_compressed(f'{odir}/{p:04d}.tmp.npz', **out)
        os.replace(f'{odir}/{p:04d}.tmp.npz', f'{odir}/{p:04d}.npz')
        tot = TA[:, 0].sum(1) * 1e3
        log(f'piece {p}: load {sum(v for kk, v in L.items() if kk.endswith("_s")):.1f} s '
            f'({", ".join(f"{kk} {v:.1f}" for kk, v in L.items() if kk.endswith("_s"))}), GPU '
            f'{L["gpu_alloc_bytes"] / 2 ** 20:.0f} MB; pass A {tA:.1f} s, ms median {np.median(tot):.1f}, same as stored '
            f'{int(same.sum())}/{nq}, kept median {np.median(CA["kept"]):.3g}, examined median '
            f'{np.median(CA["examined"]):.3g}, load avg {la0[0]:.2f}, gpu [{gu0}], host peak '
            f'{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} GB')
        pe.free()
        del pe
        torch.cuda.empty_cache()
    log('done')


if __name__ == '__main__':
    main()
