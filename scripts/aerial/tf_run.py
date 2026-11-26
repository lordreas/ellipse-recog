"""Terlizzi-Fathian baseline on our corners: the tune queries on the nested maps (agent "tfbase",
docs/sat_baseline_tf.md; TUNE PART ONLY).

For every nested map (sc_global.nested: 1 to 100 pieces of 5 km around piece 44) the map stars whose six vertices lie
in its pieces are put on the GPU, and every tune query (single images, the corners ``d_harris05_d5k_ow4_z19`` of the
engine runs) is matched (baseline_tf.match), voted, selected, rescored and refined. With ``--control`` the same
query also runs against the map without the corners within 300 m of its true position (stars with one of their six
vertices there are left out; the rescoring and the refinement do not see those corners). The truth enters only the
control mask (which corners to remove, as the control of the engine) and the ORACLE / evaluation columns, computed
after the timers stop.

A grid of the values the paper does not give (``--k-top``, ``--m-min``, ``--tau``) is evaluated in one pass: the
matches are made once with the largest k, the smaller k are the best k of those (exact).

Options: ``--landmarks buildings`` (their landmark type: map = Microsoft footprint centroids, ``tf_map.py --landmarks
buildings``; query = the drone building patches of the processed frames within ``--strip`` of the query frame, joined
with the image motion chain; control radius 300 m + the strip radius); ``--synth KEEP SIGMA`` (ORACLE diagnosis: the
query replaced by the map corners inside the true footprint, a share KEEP kept, the rest random, noise SIGMA);
``--every 4 --reps 3`` (timing: the fastest of 3 runs per query).

    LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
    $LOCK exclusive scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/aerial/tf_run.py \
        --tag grid --sizes 1 4 25 100 --k-top 1 10 100 0 --m-min 1 2 3 --tau 2 5 10 [--control] [--every 1]

Output: data/work/demos/aerial/baselines/tf/runs/<tag>/s<P>[-nim].npz (per query and grid point) and meta.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys
import time
import tomllib

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pc_run import queries  # noqa: E402
from sc_global import SIZES  # noqa: E402

from ellipse_recog.aerial import baseline_tf as TF  # noqa: E402
from ellipse_recog.aerial import pieces as PC  # noqa: E402
from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial import seqcheck as SC  # noqa: E402
from ellipse_recog.aerial.data import OUT, Frames  # noqa: E402
from ellipse_recog.core.engine import limit_gpu_memory  # noqa: E402

BASE = f'{OUT}/baselines/tf'
MAP, HALF = 'big_d_harris05_d5k_z19', 24800.0
HEIGHT = 80.0
NIM_R = 300.0
NLIST = 300


def footprints(frames):
    F = Frames()
    out = {}
    for f in frames:
        d = Q._load(int(f))
        out[int(f)] = SC.footprint_local(d['shape'], np.asarray(d['nadir'], np.float64), float(d['gsd']),
                                         float(F.agl[int(f)]) / HEIGHT)
    return out


def ang_diff_deg(a, b):
    return np.degrees(np.abs((np.asarray(a) - b + np.pi) % (2 * np.pi) - np.pi))


class MapData:
    def __init__(self, name: str = 'map'):
        z = np.load(f'{BASE}/{name}/stars.npz')
        self.desc, self.cv, self.ov = z['desc'], z['cv'], z['ov']
        self.cen, self.prange = z['cen'], z['prange']
        self.x = PC.box_landmarks(MAP, HALF) if name == 'map' else np.load(f'{BASE}/{name}/x.npy')
        lo, hi = PC.box_of(MAP, HALF)
        self.grid = PC.PieceGrid(lo, hi, 5000.0)
        pid = self.grid.index(self.x)
        self.pi, self.pj = pid // self.grid.n[1], pid % self.grid.n[1]
        self.mc = TF.MapCorners(self.x)
        from scipy.spatial import cKDTree
        self.ctree = cKDTree(self.cen)                   # star centroids (ORACLE lookup and the control mask)

    def nested(self, P):
        a, b = SIZES[P]
        pr = self.prange
        sel = np.flatnonzero((pr[:, 0] >= a) & (pr[:, 1] <= b) & (pr[:, 2] >= a) & (pr[:, 3] <= b))
        corner_in = (self.pi >= a) & (self.pi <= b) & (self.pj >= a) & (self.pj <= b)
        return sel, corner_in


def run_query(r, foot, md, mxy, nested_mask, sel, M: MapData, a, control: bool, dev, oq=None):
    """One query on one map. Returns (method record, ORACLE record)."""
    tm = TF.Timer(torch)
    tm.start()
    q = r['q']
    qs = TF.query_stars(q)
    rec = dict(n_corners=len(q), n_qstars=0 if qs is None else len(qs['tid']))
    if qs is None or not len(qs['tid']):
        return rec, {}, {}
    qd = torch.as_tensor(qs['desc'], device=dev)
    qv = torch.as_tensor(q[qs['cv']], dtype=torch.float64, device=dev)
    qper = torch.as_tensor(qs['desc'][:, 3], dtype=torch.float64, device=dev)
    tm.lap('query')
    # control: the map without the corners within NIM_R of the true position (truth used for the mask only)
    star_mask, allowed_c = None, nested_mask
    if control:
        tt = r['t'][:2]
        nim_r = float(r.get('nim_r', NIM_R))
        near = np.asarray(M.ctree.query_ball_point(tt, nim_r + 3000.0), np.int64)
        six = np.concatenate([M.cv[near], M.ov[near]], 1)
        gone = near[(np.linalg.norm(M.x[six] - tt, axis=-1) <= nim_r).any(1)]
        loc = M.pos_in_sel[gone]
        loc = loc[loc >= 0]
        star_mask = torch.ones(len(sel), dtype=torch.bool, device=dev)
        star_mask[torch.as_tensor(loc, device=dev)] = False
        xc = M.x

        def allowed_c(idx, _n=nested_mask, _t=tt, _r=nim_r):
            return _n(idx) & (np.hypot(xc[idx, 0] - _t[0], xc[idx, 1] - _t[1]) > _r)
    tm.lap('control_mask')
    kmax = max(a.k_top) if min(a.k_top) > 0 else 0
    qi, mi, sc, n_pass = TF.match(torch, qd, md, kmax, chunk=a.chunk, mask=star_mask)
    tm.lap('match')
    rec.update(n_pass=int(n_pass), n_kept=int(len(qi)))
    out, orc = {}, {}
    for k in sorted(a.k_top, key=lambda v: -v if v > 0 else -1e9):
        if k > 0 and kmax == 0 or (k > 0 and k < kmax):
            qk, mk, sk = TF.top_per_query(torch, qi, mi, sc, k)
        else:
            qk, mk, sk = qi, mi, sc
        tm.start()
        if len(qk):
            mv = mxy[mk].double()
            pos, th, s = TF.poses(torch, qv[qk], qper[qk], mv, md[mk, 3].double())
        else:
            pos = torch.zeros((0, 2), dtype=torch.float64, device=dev)
            th = s = torch.zeros(0, dtype=torch.float64, device=dev)
        tm.lap(f'pose_k{k}')
        for m_min in a.m_min:
            tm.start()
            if len(qk):
                C, (bk, V) = TF.candidates(torch, pos, th, s, sk, m_min, a.sector)
                C = {kk: v[:max(NLIST, TF.K_RESCORE)].cpu().numpy() for kk, v in C.items()}
            else:
                C = dict(pos=np.zeros((0, 2)), head=np.zeros(0), scale=np.zeros(0), weight=np.zeros(0),
                         n=np.zeros(0), bin_weight=np.zeros(0), key=np.zeros((0, 2)))
                bk, V = None, None
            tm.lap(f'cand_k{k}_m{m_min}')
            for tau in a.tau:
                tm.start()
                J, Mn, nR = TF.rescore(q, foot, C, M.mc, allowed_c, tau)
                if len(J):
                    best = int(np.argmax(J))
                    h0, t0_ = float(C['head'][best]), C['pos'][best]
                    h1, t1, npair = TF.refine(q, h0, t0_, M.mc, allowed_c)
                else:
                    best, h0, t0_, h1, t1, npair = -1, np.nan, np.full(2, np.nan), np.nan, np.full(2, np.nan), 0
                tm.lap(f'rescore_k{k}_m{m_min}_t{tau}')
                order = np.r_[np.argsort(-J, kind='stable'), np.arange(len(J), len(C['head']))][:NLIST]
                out[(k, m_min, tau)] = dict(best=best, J=J, M=Mn, nR=nR, head0=h0, t0=np.asarray(t0_), head1=h1,
                                            t1=np.asarray(t1), npair=npair, list_pos=C['pos'][order],
                                            list_head=C['head'][order], list_w=C['weight'][order],
                                            list_n=C['n'][order], list_J=np.r_[J, np.full(len(C['head']) - len(J),
                                                                                              np.nan)][order],
                                            n_cands=len(C['head']))
            # ORACLE (after the timers): votes of the true bin against all bins
            if bk is not None:
                tb = torch.round(torch.as_tensor(r['t'][:2], device=dev) / TF.BIN).to(torch.int64)
                hit = (bk == tb).all(1)
                Vt = float(V[hit].sum()) if hit.any() else 0.0
                nb3 = ((bk - tb).abs().max(1).values <= 1)
                Vt3 = float(V[nb3].max()) if nb3.any() else 0.0
                orc[(k, m_min)] = dict(V_true=Vt, V_true3=Vt3, bins=int(len(V)), V_max=float(V.max()),
                                       rank_true_bin=int((V > Vt).sum()) + 1 if Vt > 0 else -1,
                                       rank_true_bin3=int((V > Vt3).sum()) + 1 if Vt3 > 0 else -1,
                                       V_mean=float(V.mean()), H=int(len(qk)))
        # ORACLE (after the timers): kept hypotheses that are true matches / within 10 m and 5 deg of the truth
        tq = torch.as_tensor(r['t'][:2], device=dev)
        hq = math.atan2(r['R'][1, 0], r['R'][0, 0])
        good = ((pos - tq).norm(dim=1) <= 10.0) & (torch.remainder(th - hq + math.pi, 2 * math.pi) - math.pi).abs().le(
            math.radians(5.0)) if len(qk) else torch.zeros(0, dtype=torch.bool, device=dev)
        o = dict(true_hyp_good=int(good.sum()))
        if oq is not None and len(qk):
            tl = torch.as_tensor(oq['true_local'], device=dev)[qk]
            fl = torch.as_tensor(oq['full'], device=dev)[qk]
            tru = (tl >= 0) & (tl == mk)
            o.update(true_hyp=int(tru.sum()), true_hyp_full=int((tru & fl).sum()),
                     true_hyp_good_true=int((tru & good).sum()))
        orc[('hyp', k)] = o
    rec['times'] = tm.t
    return rec, out, orc


def oracle_query(r, qs, M: MapData, r_match=2.0):
    """ORACLE: repeated corners, query stars whose central triangle / whole star exists in the map (global star id)."""
    q = r['q']
    p = r['s'] * (q @ np.asarray(r['R']).T) + r['t'][:2]
    d, j = M.mc.tree.query(p, k=1, distance_upper_bound=r_match)
    rep = np.isfinite(d)
    near = np.asarray(M.ctree.query_ball_point(r['t'][:2], 400.0), np.int64)
    key = {tuple(sorted(M.cv[s].tolist())): s for s in near}
    true_c = np.full(len(qs['tid']), -1, np.int64)
    full = np.zeros(len(qs['tid']), bool)
    for i, cv in enumerate(qs['cv']):
        if rep[cv].all():
            s = key.get(tuple(sorted(int(j[c]) for c in cv)), -1)
            true_c[i] = s
            ov = qs['ov'][i]
            if s >= 0 and rep[ov].all():
                full[i] = set(int(j[o]) for o in ov) == set(M.ov[s].tolist())
    true_local = np.where(true_c >= 0, M.pos_in_sel[np.maximum(true_c, 0)], -1)
    return dict(rep=rep, true_c=true_c, true_local=true_local, full=full)


def building_queries(Qs, k: int, merge: float):
    """Their landmark type on our data: the building patches of the drone images (``d_ob_bb_lv5``, agent
    "objects"; tune frames only) of the processed frames within +-k of each query frame (the contiguous run of frames
    with patches), joined into the query frame with the image motion chain (queries.strip_points, duplicates within
    ``merge`` metres merged), at the rangefinder scale. The footprint = convex hull of the chained image rectangles.
    The control radius = 300 m + the largest distance of a query landmark from the nadir point."""
    import glob
    from scipy.spatial import ConvexHull
    F = Frames()
    V = tomllib.load(open('configs/aerial/variants.toml', 'rb'))
    var = V['d_ob_bb_lv5']
    have = {int(os.path.basename(f)[:6]) for f in glob.glob(f"{Q.DET}/drone/{var['det']}/*.npz")}
    cf = [int(f) for f in Q.cached_frames()]
    motion = Q.motion_table()
    out, feet = [], {}
    for r in Qs:
        i = int(r['frame'])
        j = cf.index(i)
        lo = j
        while lo - 1 >= max(0, j - k) and cf[lo - 1] in have:
            lo -= 1
        hi = j
        while hi + 1 <= min(len(cf) - 1, j + k) and cf[hi + 1] in have:
            hi += 1
        fs = cf[lo:hi + 1]
        q, _, _, nf = Q.strip_points(fs, i, var, motion, merge_m=merge)
        fsc = float(F.agl[i]) / HEIGHT
        d0 = Q._load(i)
        g, nad = float(d0['gsd']), d0['nadir']
        T = Q.chain_to(fs, i, motion, g)
        corners = []
        for f in T:
            h, w = Q._load(f)['shape']
            px = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
            corners.append(Q.pixels_to_query(px @ T[f][:, :2].T + T[f][:, 2], nad, g))
        corners = np.concatenate(corners) * fsc
        hull = corners[ConvexHull(corners).vertices]
        q = np.asarray(q, np.float64).reshape(-1, 2) * fsc
        rr = float(np.max(np.linalg.norm(q, axis=1))) if len(q) else 0.0
        out.append(dict(r, q=q, nim_r=NIM_R + rr, n_frames=int(nf)))
        feet[i] = hull
    return out, feet


def synth_query(r, foot, M: MapData, keep: float, sigma: float):
    """ORACLE (diagnosis only): replace the query corners by the map corners inside the true footprint, in the query
    frame; each kept with probability ``keep`` (else replaced by a uniform random point of the footprint), plus
    Gaussian noise ``sigma``. Seeded by the frame."""
    rng = np.random.default_rng(int(r['frame']))
    R, t, s = np.asarray(r['R']), r['t'][:2], float(r['s'])
    poly = s * foot @ R.T + t
    idx = M.mc.footprint_points(poly, lambda i: np.ones(len(i), bool))
    q = ((M.x[idx] - t) @ R) / s
    n = len(q)
    k = rng.random(n) < keep
    lo, hi = foot.min(0), foot.max(0)
    rnd = []
    while len(rnd) < n - k.sum():
        c = rng.uniform(lo, hi, (4 * n + 8, 2))
        rnd.extend(c[TF.in_convex(c, foot)].tolist())
    q = np.r_[q[k], np.asarray(rnd[:n - int(k.sum())]).reshape(-1, 2)]
    q = q + rng.normal(0.0, sigma, q.shape)
    return dict(r, q=q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--sizes', type=int, nargs='+', default=[1, 4, 9, 16, 25, 49, 100])
    ap.add_argument('--k-top', type=int, nargs='+', default=[0], help='best matches kept per query star (0 = all)')
    ap.add_argument('--m-min', type=int, nargs='+', default=[2])
    ap.add_argument('--tau', type=float, nargs='+', default=[5.0])
    ap.add_argument('--sector', type=float, default=10.0)
    ap.add_argument('--control', action='store_true')
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--reps', type=int, default=1, help='timed runs per query (the minimum is kept)')
    ap.add_argument('--chunk', type=int, default=1 << 18)
    ap.add_argument('--landmarks', default='corners', choices=['corners', 'buildings'],
                    help='buildings: map = Microsoft footprint centroids, query = drone building patches of a strip')
    ap.add_argument('--strip', type=int, default=10, help='buildings: processed frames on each side')
    ap.add_argument('--merge', type=float, default=6.0, help='buildings: merge radius of repeated patches (m)')
    ap.add_argument('--oracle-r', type=float, default=2.0, help='ORACLE: radius of a repeated landmark (m)')
    ap.add_argument('--gpu-gb', type=float, default=4.0, help='cap of the PyTorch allocator (shared GPU)')
    ap.add_argument('--synth', type=float, nargs=2, default=None, metavar=('KEEP', 'SIGMA'),
                    help='ORACLE diagnosis: the query = the map corners inside the true footprint, each kept with '
                         'probability KEEP (the others replaced by random points in the footprint), noise SIGMA m')
    a = ap.parse_args()
    t_start = time.time()
    log = lambda s: print(f'[{time.time() - t_start:7.1f} s] {s}', flush=True)  # noqa: E731
    odir = f'{BASE}/runs/{a.tag}'
    os.makedirs(odir, exist_ok=True)
    V = tomllib.load(open('configs/aerial/variants.toml', 'rb'))
    Qs = queries('tune', [0], V['d_harris05_d5k_ow4_z19'], HEIGHT, 'rangefinder')[0][::a.every]
    foot = footprints([r['frame'] for r in Qs])
    M = MapData('map_buildings' if a.landmarks == 'buildings' else 'map')
    if a.landmarks == 'buildings':
        Qs, foot = building_queries(Qs, a.strip, a.merge)
    if a.synth is not None:
        Qs = [synth_query(r, foot[r['frame']], M, *a.synth) for r in Qs]
    log(f'{len(Qs)} tune queries, {len(M.desc)} map stars')
    json.dump(dict(vars(a), frames=[int(r['frame']) for r in Qs]), open(f'{odir}/meta.json', 'w'), indent=1)
    np.savez(f'{odir}/queries.npz', frame=np.array([r['frame'] for r in Qs]), R=np.stack([r['R'] for r in Qs]),
             t=np.stack([r['t'] for r in Qs]), s=np.array([r['s'] for r in Qs]),
             n_q=np.array([len(r['q']) for r in Qs]), n_frames=np.array([r.get('n_frames', 1) for r in Qs]))
    dev = torch.device('cuda')
    limit_gpu_memory(a.gpu_gb)
    qstars = [TF.query_stars(r['q']) for r in Qs]
    for P in a.sizes:
        for control in ([False, True] if a.control else [False]):
            path = f'{odir}/s{P}{"-nim" if control else ""}.npz'
            if os.path.exists(path):
                continue
            sel, corner_in = M.nested(P)
            M.pos_in_sel = np.full(len(M.desc), -1, np.int64)
            M.pos_in_sel[sel] = np.arange(len(sel))
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            md = torch.as_tensor(M.desc[sel], device=dev)
            mxy = torch.as_tensor(M.x[M.cv[sel]].astype(np.float32), device=dev)
            torch.cuda.synchronize()
            t_upload = time.perf_counter() - t0
            nested_mask = lambda idx, _c=corner_in: _c[idx]  # noqa: E731
            recs, outs, orcs, oqs = [], [], [], []
            for iq, r in enumerate(Qs):
                oq = oracle_query(r, qstars[iq], M, a.oracle_r) if qstars[iq] is not None and not control else None
                best_t = None
                for rep in range(a.reps):
                    rec, out, orc = run_query(r, foot[r['frame']], md, mxy, nested_mask, sel, M, a, control, dev, oq)
                    tot = sum(rec.get('times', {}).values())
                    if best_t is None or tot < best_t[0]:
                        best_t = (tot, rec['times'] if 'times' in rec else {})
                rec['times'] = best_t[1]
                rec['time_total'] = best_t[0]
                recs.append(rec)
                outs.append(out)
                orcs.append(orc)
                oqs.append(oq)
                if iq % 50 == 0:
                    log(f'P={P} control={control} query {iq}: {json.dumps({k: v for k, v in rec.items() if k != "times"})}'
                        f' {rec["time_total"]:.3f} s')
            peak = torch.cuda.max_memory_allocated()
            res = pack(recs, outs, orcs, oqs, Qs, a, P, control)
            res.update(t_upload=t_upload, gpu_peak=peak, n_stars=len(sel), map_bytes=int(md.numel() * 4 + mxy.numel() * 4),
                       host_peak_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
            np.savez(path, **{k: np.asarray(v) for k, v in res.items()}, allow_pickle=True)
            log(f'P={P} control={control}: {len(sel)} stars, upload {t_upload:.1f} s, GPU peak {peak / 1e9:.2f} GB')
            del md, mxy
            torch.cuda.empty_cache()


def pack(recs, outs, orcs, oqs, Qs, a, P, control):
    """Per query and grid point: answer (coarse, refined), J, the list of NLIST candidates; the ORACLE columns."""
    nq = len(Qs)
    res = dict(n_corners=np.array([r['n_corners'] for r in recs]), n_qstars=np.array([r['n_qstars'] for r in recs]),
               n_pass=np.array([r.get('n_pass', 0) for r in recs]), n_kept=np.array([r.get('n_kept', 0) for r in recs]),
               time_total=np.array([r.get('time_total', 0.0) for r in recs]))
    stages = sorted({k for r in recs for k in r.get('times', {})})
    res['stage_names'] = np.array(stages)
    res['stage_times'] = np.array([[r.get('times', {}).get(k, 0.0) for k in stages] for r in recs])
    grid = [(k, m, t) for k in a.k_top for m in a.m_min for t in a.tau]
    res['grid'] = np.array(grid, np.float64)
    G = len(grid)
    res['best'] = np.full((nq, G), -1)
    res['J1'] = np.full((nq, G), np.nan)
    res['M1'] = np.zeros((nq, G), np.int64)
    res['nR1'] = np.zeros((nq, G), np.int64)
    for nm in ('head0', 'head1'):
        res[nm] = np.full((nq, G), np.nan)
    for nm in ('t0', 't1'):
        res[nm] = np.full((nq, G, 2), np.nan)
    res['npair'] = np.zeros((nq, G), np.int64)
    res['n_cands'] = np.zeros((nq, G), np.int64)
    res['list_pos'] = np.full((nq, G, NLIST, 2), np.nan, np.float32)
    res['list_head'] = np.full((nq, G, NLIST), np.nan, np.float32)
    res['list_w'] = np.full((nq, G, NLIST), np.nan, np.float32)
    res['list_J'] = np.full((nq, G, NLIST), np.nan, np.float32)
    res['list_n'] = np.zeros((nq, G, NLIST), np.int32)
    for i, out in enumerate(outs):
        for g, key in enumerate(grid):
            o = out.get((key[0], key[1], key[2]))
            if o is None:
                continue
            res['best'][i, g] = o['best']
            if o['best'] >= 0:
                res['J1'][i, g], res['M1'][i, g], res['nR1'][i, g] = o['J'][o['best']], o['M'][o['best']], o['nR'][o['best']]
            res['head0'][i, g], res['head1'][i, g] = o['head0'], o['head1']
            res['t0'][i, g], res['t1'][i, g] = o['t0'][:2], o['t1'][:2]
            res['npair'][i, g], res['n_cands'][i, g] = o['npair'], o['n_cands']
            L = len(o['list_head'])
            res['list_pos'][i, g, :L] = o['list_pos']
            res['list_head'][i, g, :L] = o['list_head']
            res['list_w'][i, g, :L] = o['list_w']
            res['list_J'][i, g, :L] = o['list_J']
            res['list_n'][i, g, :L] = o['list_n']
    # ORACLE columns
    km = [(k, m) for k in a.k_top for m in a.m_min]
    res['grid_km'] = np.array(km)
    for nm in ('V_true', 'V_true3', 'V_max', 'V_mean'):
        res[nm] = np.full((nq, len(km)), np.nan)
    for nm in ('bins', 'rank_true_bin', 'rank_true_bin3', 'H'):
        res[nm] = np.full((nq, len(km)), -1, np.int64)
    for i, orc in enumerate(orcs):
        for g, key in enumerate(km):
            o = orc.get(key)
            if o:
                for nm in o:
                    res[nm][i, g] = o[nm]
    # hypotheses of the true counterpart stars (ORACLE): per k, how many kept hypotheses are true matches
    for nm in ('true_hyp', 'true_hyp_full', 'true_hyp_good', 'true_hyp_good_true'):
        res[nm] = np.full((nq, len(a.k_top)), -1, np.int64)
    for nm in ('q_true_central', 'q_true_full', 'q_true_in_map', 'rep_corners'):
        res[nm] = np.full(nq, -1, np.int64)
    for i, (orc, oq) in enumerate(zip(orcs, oqs)):
        if oq is not None:
            res['q_true_central'][i] = int((oq['true_c'] >= 0).sum())
            res['q_true_in_map'][i] = int((oq['true_local'] >= 0).sum())
            res['q_true_full'][i] = int(oq['full'].sum())
            res['rep_corners'][i] = int(oq['rep'].sum())
        for j, k in enumerate(a.k_top):
            for nm, v in orc.get(('hyp', k), {}).items():
                res[nm][i, j] = v
    return res


if __name__ == '__main__':
    main()
