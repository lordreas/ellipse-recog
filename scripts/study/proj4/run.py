"""Experiments of the 4-tuple lookup from image bearings (see proj4.py). Synthetic data only.

  env -u PYTHONPATH uv run python run.py coverage
  env -u PYTHONPATH uv run python run.py sweep
  env -u PYTHONPATH uv run python run.py size
  env -u PYTHONPATH uv run python run.py noise

Outputs: data/work/demos/proj4/<experiment>.csv (one row per image and setting) and a printed summary.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import proj4 as M

OUT = Path(__file__).resolve().parents[3] / 'data' / 'work' / 'demos' / 'proj4'
DEV = M.DEV


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def rotvec(R):
    tr = (R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]).clamp(-1, 3)
    ang = torch.arccos(((tr - 1) / 2).clamp(-1, 1))
    w = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = torch.sin(ang)
    return w * (ang / (2 * torch.where(s.abs() > 1e-9, s, torch.ones_like(s))))[..., None]


def verify(index, fq, cosq, vq, vr, vis, tup, sb, sp, eps_deg, kfac, perm_tol, depth=(0.5, 25.0)):
    """Consistent (query, tuple, assignment, pose) among the candidates. vis: visit index, tup: map tuple."""
    q = vq[vis]
    r = vr[vis].double()
    ri, rj = r[:, [i for i, _ in M.PAIRS]], r[:, [j for _, j in M.PAIRS]]
    ds = (ri ** 2 + rj ** 2 - 2 * ri * rj * cosq[q]).clamp_min(0).sqrt()
    ds = ds / ds.amax(1, keepdim=True)
    dm = index.d[tup]
    dm = dm / dm.amax(1, keepdim=True)
    pp = torch.as_tensor(M.PAIR_PERM, device=DEV)
    disc = (ds[:, None, :] - dm[:, pp]).abs().amax(-1)                 # (C, 24)
    ci, pi = torch.nonzero(disc <= perm_tol, as_tuple=True)
    if not len(ci):
        return None
    perm = torch.as_tensor(M.PERM4, device=DEV)[pi]                    # (K, 4)
    qq, tt = q[ci], tup[ci]
    f = fq[qq]                                                         # (K, 4, 3)
    Xw = index.P[index.T[tt].gather(1, perm)]                          # (K, 4, 3) map points in query order
    R, t, val = M.p3p(f[:, :3], Xw[:, :3])                             # (K, 4, ...)
    Xc = (R[:, :, None] @ Xw[:, None, :, :, None]).squeeze(-1) + t[:, :, None]   # (K, 4 sols, 4 pts, 3)
    lam = Xc.norm(dim=-1)
    cosang = (Xc[..., 3, :] / lam[..., 3:4] * f[:, None, 3]).sum(-1).clamp(-1, 1)
    ang = torch.rad2deg(torch.arccos(cosang))
    if sb == 0 and sp == 0:
        tol = torch.full_like(ang, eps_deg)
    else:                                                              # angular sd of the 4th point and the base
        sig = torch.sqrt(math.radians(sb) ** 2 + (sp / lam) ** 2)      # (K, 4, 4)
        tol = torch.rad2deg(kfac * sig.pow(2).mean(-1).sqrt())
    ok = val & (ang <= tol) & (lam >= depth[0]).all(-1) & (lam <= depth[1]).all(-1)
    k, s = torch.nonzero(ok, as_tuple=True)
    return dict(q=qq[k], tup=tt[k], perm=pi[k], R=R[k, s], t=t[k, s], ang=ang[k, s])


def brute(index, fq, sb, sp, eps_deg, kfac, rows=2_000_000, depth=(0.5, 25.0)):
    """Exact lookup by brute force: every map tuple under all 24 assignments, P3P on the first 3 query bearings,
    then the 4th bearing and the depth limits. Returns the consistent (query, tuple, assignment, pose)."""
    D = len(index.T)
    perm_all = torch.as_tensor(M.PERM4, device=DEV)
    out = []
    per = max(1, rows // 24)
    for qi in range(len(fq)):
        for a in range(0, D, per):
            tt = torch.arange(a, min(D, a + per), device=DEV).repeat_interleave(24)
            pi = torch.arange(24, device=DEV).repeat(len(tt) // 24)
            f = fq[qi].expand(len(tt), 4, 3)
            Xw = index.P[index.T[tt].gather(1, perm_all[pi])]
            R, t, val = M.p3p(f[:, :3], Xw[:, :3])
            Xc = (R[:, :, None] @ Xw[:, None, :, :, None]).squeeze(-1) + t[:, :, None]
            lam = Xc.norm(dim=-1)
            ang = torch.rad2deg(torch.arccos((Xc[..., 3, :] / lam[..., 3:4] * f[:, None, 3]).sum(-1).clamp(-1, 1)))
            if sb == 0 and sp == 0:
                ok = val & (ang <= eps_deg) & (lam >= depth[0]).all(-1) & (lam <= depth[1]).all(-1)
                k, s_ = torch.nonzero(ok, as_tuple=True)
                if len(k):
                    out.append(dict(q=torch.full((len(k),), qi, device=DEV), tup=tt[k], perm=pi[k], R=R[k, s_],
                                    t=t[k, s_], ang=ang[k, s_]))
                continue
            # noise: loose test on the 4th bearing, then refinement on all 4 bearings and a chi-square test
            sig = torch.sqrt(math.radians(sb) ** 2 + (sp / lam) ** 2)                     # (n, 4 sols, 4 pts)
            loose = torch.rad2deg(LOOSE * sig.pow(2).mean(-1).sqrt())
            ok = val & (ang <= loose) & (lam >= depth[0]).all(-1) & (lam <= depth[1]).all(-1)
            k, s_ = torch.nonzero(ok, as_tuple=True)
            if not len(k):
                continue
            Rr, tr, chi2 = M.refine(f[k], Xw[k], R[k, s_], t[k, s_], sig[k, s_])
            Xr = (Rr[:, None] @ Xw[k][..., None]).squeeze(-1) + tr[:, None]
            lr = Xr.norm(dim=-1)
            good = (chi2 <= kfac) & (lr >= depth[0]).all(-1) & (lr <= depth[1]).all(-1)
            if good.any():
                out.append(dict(q=torch.full((int(good.sum()),), qi, device=DEV), tup=tt[k][good], perm=pi[k][good],
                                R=Rr[good], t=tr[good], ang=chi2[good]))
    if not out:
        return None
    return {k: torch.cat([o[k] for o in out]) for k in out[0]}


def true_residuals(index, fq, tstar, wid, sb, sp):
    """Normalised 4th-bearing residual of the true matches (calibration of kfac): residual / combined sd."""
    ok = tstar >= 0
    if not ok.any():
        return np.zeros(0)
    q = torch.as_tensor(np.flatnonzero(ok), device=DEV)
    T = index.T[torch.as_tensor(tstar[ok], device=DEV)]
    w = torch.as_tensor(wid[ok], device=DEV)
    perm = (w[:, :, None] == T[:, None, :]).float().argmax(-1)           # query point a -> tuple slot
    Xw = index.P[T.gather(1, perm)]
    f = fq[q]
    R, t, val = M.p3p(f[:, :3], Xw[:, :3])
    Xc = (R[:, :, None] @ Xw[:, None, :, :, None]).squeeze(-1) + t[:, :, None]
    lam = Xc.norm(dim=-1)
    ang = torch.arccos((Xc[..., 3, :] / lam[..., 3:4] * f[:, None, 3]).sum(-1).clamp(-1, 1))
    sig = torch.sqrt(math.radians(sb) ** 2 + (sp / lam) ** 2)                          # (n, 4, 4)
    best = (ang / sig.pow(2).mean(-1).sqrt()).masked_fill(~val, float('inf')).argmin(1)
    i = torch.arange(len(q), device=DEV)
    _, _, chi2 = M.refine(f, Xw, R[i, best], t[i, best], sig[i, best])
    return chi2.cpu().numpy()


def vote(res, n_query, cell=1.0, rot_deg=10.0):
    """Distinct query tuples per pose cell (camera centre 1 m, rotation vector 10 deg)."""
    R, t, q = res['R'], res['t'], res['q']
    C = -(R.transpose(1, 2) @ t[..., None]).squeeze(-1)
    rv = rotvec(R)
    k = torch.cat([torch.floor(C / cell), torch.floor(rv / math.radians(rot_deg))], 1).long()
    k = k - k.min(0).values
    w = k.max(0).values + 1
    key = k[:, 0]
    for j in range(1, 6):
        key = key * w[j] + k[:, j]
    pair = torch.unique(key * n_query + q)
    ck, cnt = torch.unique(pair // n_query, return_counts=True)
    order = torch.argsort(cnt, descending=True)
    return ck[order], cnt[order], key, C, R


def run_image(P, L, index, rng, cfg, gt_brute=False):
    """One image: coverage, sweep, candidates, check, votes. Returns one row of measurements."""
    img = M.image(P, L, rng, rmax=cfg['rmax'], sb_deg=cfg['sb'], drop=cfg['drop'], false=cfg['false'])
    Qs = M.query_tuples(img['f'], cfg['kq'])
    if cfg.get('max_queries') and len(Qs) > cfg['max_queries']:   # random subset (per-query numbers unchanged)
        Qs = Qs[np.sort(rng.choice(len(Qs), cfg['max_queries'], replace=False))]
    ids = img['ids']
    row = dict(n_vis=int((ids >= 0).sum()), n_bear=len(ids), n_query=len(Qs))
    if not len(Qs):
        return row
    wid = ids[Qs]
    truep = (wid >= 0).all(1)
    tstar = np.full(len(Qs), -1)
    if truep.any():
        tstar[truep] = index.find(wid[truep])
    covered = tstar >= 0
    row.update(true_queries=int(truep.sum()), covered=int(covered.sum()),
               m3=float(covered.sum() / max(truep.sum(), 1)))
    fq = torch.as_tensor(img['f'][Qs], dtype=torch.float64, device=DEV)
    cosq = torch.stack([(fq[:, i] * fq[:, j]).sum(-1) for i, j in M.PAIRS], 1)
    if cfg.get('lookup') == 'brute':
        if cfg.get('calib'):
            return dict(row, z=true_residuals(index, fq, tstar, wid, cfg['sb'], cfg['sp']))
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
        t2 = sync()
        res = brute(index, fq, cfg['sb'], cfg['sp'], cfg['eps'], cfg['kfac'])
        t3 = sync()
        row.update(t_check_ms=(t3 - t2) * 1e3, cand_unique_per_query=float(len(index.T)))
        return finish(row, res, index, Qs, covered, tstar, img, base_mem)
    t0 = sync()
    if cfg['adaptive']:
        vq, vk, vr, ns = M.sweep_adaptive(fq, index, cfg['ratio_max'], n0=cfg['n0'], max_depth=cfg['max_depth'],
                                          depth=(cfg['dmin'], cfg['rmax']))
    else:
        vq, vk, vr = M.sweep(fq, index, cfg['n'], cfg['ratio_max'])
        ns = len(Qs) * cfg['n'] ** 3
    t1 = sync()
    row.update(t_sweep_ms=(t1 - t0) * 1e3, visits_per_query=len(vq) / len(Qs), samples_per_query=ns / len(Qs))
    # recall of the true tuple: was its cell visited by its query?
    if covered.any():
        B = int(math.ceil(1.0 / index.cell)) + 2
        K = B ** 5
        visited = vq * K + vk                                           # sorted (unique output)
        cq = torch.as_tensor(np.flatnonzero(covered), device=DEV)
        tk = index.tkeys[torch.as_tensor(tstar[covered], device=DEV)]   # (Ncov, 32) cells of the true tuple
        want = cq[:, None] * K + tk
        pos = torch.searchsorted(visited, want).clamp(max=len(visited) - 1)
        hit = ((visited[pos] == want) & (tk >= 0)).any(1)
        row.update(recall_lookup=float(hit.float().mean()))
    lo = torch.searchsorted(index.key, vk)
    hi = torch.searchsorted(index.key, vk, right=True)
    cnt = hi - lo
    ncand = int(cnt.sum())
    row.update(cand_per_query=ncand / len(Qs))
    if not cfg.get('check', True):
        return row
    # candidates, check and votes in chunks of visits (bounded memory)
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    t2 = sync()
    csum = torch.cumsum(cnt, 0)
    parts, a, cap, nuniq = [], 0, int(cfg['cand_chunk']), 0
    while a < len(vk):
        b = int(torch.searchsorted(csum, csum[a] - cnt[a] + cap).clamp(min=a + 1, max=len(vk)))
        b = int(torch.searchsorted(vq, vq[b - 1], right=True))           # end on a query boundary
        vis, tup = M.candidates(vq[a:b], vk[a:b], index)
        pid = vq[a:b][vis] * (len(index.T) + 1) + tup                   # a tuple can sit in several cells
        _, inv = torch.unique(pid, return_inverse=True)
        first = torch.full((int(inv.max()) + 1 if len(inv) else 0,), len(pid), device=DEV, dtype=torch.long)
        first.scatter_reduce_(0, inv, torch.arange(len(pid), device=DEV), 'amin')
        vis, tup = vis[first], tup[first]
        nuniq += len(vis)
        res = verify(index, fq, cosq, vq, vr, vis + a, tup, cfg['sb'], cfg['sp'], cfg['eps'], cfg['kfac'],
                     cfg['perm_tol'])
        if res is not None:
            parts.append(res)
        a = b
    t3 = sync()
    row.update(t_check_ms=(t3 - t2) * 1e3, cand_unique_per_query=nuniq / len(Qs))
    res = {k: torch.cat([p[k] for p in parts]) for k in parts[0]} if parts else None
    return finish(row, res, index, Qs, covered, tstar, img, base_mem)


def finish(row, res, index, Qs, covered, tstar, img, base_mem):
    """Consistent set, recall of the true tuple, votes and the top pose against the truth."""
    if res is None:
        row.update(consistent_per_query=0.0, success=False)
        return row
    pairs = torch.unique(res['q'] * (len(index.T) + 1) + res['tup'])
    row.update(consistent_per_query=len(pairs) / len(Qs), votes=len(res['q']))
    if covered.any():
        tq = torch.as_tensor(np.flatnonzero(covered), device=DEV)
        tk = tq * (len(index.T) + 1) + torch.as_tensor(tstar[covered], device=DEV)
        row.update(recall_checked=float(torch.isin(tk, pairs).float().mean()))
    t4 = sync()
    ck, ccnt, key, C, R = vote(res, len(Qs))
    t5 = sync()
    row.update(t_vote_ms=(t5 - t4) * 1e3, peak_mem_mb=(torch.cuda.max_memory_allocated() - base_mem) / 2 ** 20,
               vote_mb=sum(v.element_size() * v.numel() for v in res.values()) / 2 ** 20)
    # the top cell against the truth
    Ct = torch.as_tensor(img['C'], device=DEV)
    Rt = torch.as_tensor(img['R'], device=DEV)
    member = key == ck[0]
    Cm = C[member].mean(0)
    dR = Rt.T @ R[member][0]
    rerr = math.degrees(math.acos(max(-1.0, min(1.0, (float(torch.trace(dR)) - 1) / 2))))
    row.update(top_votes=int(ccnt[0]), second_votes=int(ccnt[1]) if len(ccnt) > 1 else 0,
               top_pos_err=float((Cm - Ct).norm()), top_rot_err=rerr)
    row['success'] = row['top_pos_err'] <= 1.5 and rerr <= 15
    # votes of the true pose (cells within 1.5 m / 15 deg of the truth)
    good = ((C - Ct).norm(dim=1) <= 1.5) & (torch.rad2deg(rotvec(Rt.T[None] @ R).norm(dim=-1)) <= 15)
    row['true_pose_votes'] = int(torch.unique(res['q'][good]).numel())
    return row


def build(n_points, cfg, seed=0):
    P, L = M.world(n_points, seed=seed, layout=cfg.get('layout', 'uniform'))
    Pm = P + np.random.default_rng(seed + 1).normal(scale=cfg['sp'], size=P.shape) if cfg['sp'] > 0 else P
    T = M.map_tuples(P, cfg['km'])                                      # tuples from the true points
    index = M.MapIndex(Pm, T, cfg['cell'], cfg['margin'])              # stored with the map error
    return P, L, index


NOISE = ((0.1, 0.05), (0.3, 0.1), (0.5, 0.2))
LOOSE = 30.0                                                        # loose 4th-bearing test before the refinement
KFAC = {(0.1, 0.05): 39.17, (0.3, 0.1): 31.72, (0.5, 0.2): 20.99}   # chi2 limit, calib: 95% of true matches
BASE = dict(km=6, kq=6, n=32, cell=0.04, ratio_max=20.0, rmax=20.0, sb=0.0, sp=0.0, drop=0.2, false=0.2,
            eps=0.05, kfac=3.0, perm_tol=0.08, cand_chunk=4e6, check=True, adaptive=True, margin=0.02, n0=8,
            max_depth=7, dmin=1.0, max_queries=200)


def experiment(name, settings, images=10, n_points=10000):
    rows = []
    built = {}
    for s in settings:
        cfg = {**BASE, **s}
        npts = cfg.pop('n_points', n_points)
        key = (npts, cfg['km'], cfg['cell'], cfg['margin'], cfg['sp'], cfg.get('layout', 'uniform'))
        if key not in built:
            built.clear()
            torch.cuda.empty_cache()
            built[key] = build(npts, cfg)
        P, L, index = built[key]
        rng = np.random.default_rng(100)
        for i in range(images):
            r = run_image(P, L, index, rng, cfg)
            r.update(image=i, n_points=npts, n_tuples=len(index.T), index_mb=index.bytes / 2 ** 20,
                     **{k: v for k, v in s.items() if k != 'n_points'})
            rows.append(r)
        d = pd.DataFrame(rows)
        last = d.iloc[-images:]
        print(name, s, '|', ' '.join(f'{c} {last[c].mean():.4g}' for c in last.columns
                                    if c not in s and c not in ('image',) and last[c].dtype != object), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f'{name}.csv', index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('exp')
    ap.add_argument('--images', type=int, default=10)
    a = ap.parse_args()
    if a.exp == 'coverage':
        sets = [dict(km=km, kq=kq, check=False, n=8) for km in (6, 8, 10, 12) for kq in (4, 6, 8)]
        experiment('coverage', sets, a.images)
    elif a.exp == 'sweep':
        sets = [dict(n=n, cell=c, check=False, adaptive=False, margin=0.0) for c in (0.02, 0.04, 0.08)
                for n in (16, 24, 32, 48, 64)]
        experiment('sweep', sets, a.images)
    elif a.exp == 'adaptive':
        sets = [dict(cell=c, margin=m, check=False) for c in (0.02, 0.04, 0.08) for m in (0.005, 0.01, 0.02)
                if m < c]
        experiment('adaptive', sets, a.images)
    elif a.exp == 'size':
        sets = [dict(n_points=n, lookup='brute', max_queries=100) for n in (1000, 3000, 10000, 30000, 100000)]
        experiment('size', sets, a.images)
    elif a.exp == 'calib':
        for sb, sp in NOISE:
            cfg = {**BASE, 'sb': sb, 'sp': sp, 'lookup': 'brute', 'calib': True, 'max_queries': None}
            P, L, index = build(10000, cfg, seed=7)
            rng = np.random.default_rng(7)
            z = np.concatenate([run_image(P, L, index, rng, cfg)['z'] for _ in range(a.images)])
            print(f'noise {sb} deg, {sp} m: true matches {len(z)}, chi2 limit for 95% = {np.quantile(z, 0.95):.2f} '
                  f'(99%: {np.quantile(z, 0.99):.2f})', flush=True)
    elif a.exp == 'noise':
        sets = [dict(sb=sb, sp=sp, kfac=KFAC[(sb, sp)], lookup='brute', max_queries=100) for sb, sp in NOISE]
        experiment('noise', sets, a.images)
    else:
        sys.exit('unknown experiment')


if __name__ == '__main__':
    main()
