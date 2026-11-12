"""Step 3 (item V2): pose-search bound on the GPU.

For one query (landmarks in the body frame) and one map, the score of a pose is the found-again count at a fixed
radius r (query landmarks with a map landmark within r). The bound asks whether the true pose has the highest
score of all poses. The search is exhaustive in translation and on a grid in rotation:

- rotations: with known gravity, the query is levelled with its own VIO attitude (roll and pitch of the
  estimate, never ground truth) and only the heading is searched (step ``yaw_step``); without gravity, a grid
  over SO(3) (``so3_step`` degrees, Hopf-like sampling);
- translation, per rotation: every (query, map) landmark pair votes for t = m - R q into cells of size 2r;
  the ``topk`` cells over all rotations are kept (a cell count is an upper estimate of the score);
- local refinement of every kept pose: gated ICP (radii 2r, r, r; heading-only rotation when gravity is
  known), then the exact score.

Near-truth poses (within 0.25 m and 5 deg of the truth, also the truth itself and the refined truth) and far
poses are compared: the query counts for the bound if the best near score is strictly above the best far score.
``bound_1m`` compares only with poses beyond 1 m or 15 deg (refined poses just outside the found limits are local
optima around the truth, not other places).

Usage: env -u PYTHONPATH uv run python scripts/vio/bound.py --source standin --T 3 --min-obs 3 --radius 0.1
Output: data/work/demos/euroc/bound/<source>_<version>_T<T>_m<min_obs>_r<r>.csv
"""
from __future__ import annotations

import argparse
import itertools
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import euroc as E  # noqa: E402
from sets import Seq  # noqa: E402

DEV = 'cuda'


def yaw_mats(step_deg: float) -> torch.Tensor:
    a = torch.arange(0, 360, step_deg, dtype=torch.float64) * math.pi / 180
    c, s = torch.cos(a), torch.sin(a)
    R = torch.zeros(len(a), 3, 3, dtype=torch.float64)
    R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = c, -s, s, c, 1
    return R


def so3_grid(step_deg: float) -> torch.Tensor:
    """Roughly uniform rotations: directions on a Fibonacci sphere (spacing ~step) times in-plane angles."""
    step = math.radians(step_deg)
    n_dir = max(8, int(round(4 * math.pi / step ** 2)))
    i = np.arange(n_dir) + 0.5
    phi = np.arccos(1 - 2 * i / n_dir)
    th = math.pi * (1 + 5 ** 0.5) * i
    z = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
    out = []
    psi = np.arange(0, 2 * math.pi, step)
    for d in z:
        # rotation taking e_z to d, then a turn about d
        v = np.cross([0, 0, 1.0], d)
        s, c = np.linalg.norm(v), d[2]
        if s < 1e-9:
            R0 = np.eye(3) if c > 0 else np.diag([1.0, -1, -1])
        else:
            K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
            R0 = np.eye(3) + K + K @ K * ((1 - c) / s ** 2)
        for p in psi:
            Rz = np.array([[math.cos(p), -math.sin(p), 0], [math.sin(p), math.cos(p), 0], [0, 0, 1]])
            out.append(R0 @ Rz)
    return torch.tensor(np.array(out))


def score(q: torch.Tensor, m: torch.Tensor, R: torch.Tensor, t: torch.Tensor, r: float) -> torch.Tensor:
    """Found-again counts (B,) of poses (B, 3, 3), (B, 3)."""
    p = torch.einsum('bij,nj->bni', R, q) + t[:, None, :]
    d = torch.cdist(p.float(), m.float()[None].expand(len(p), -1, -1)).amin(-1)
    return (d <= r).sum(-1)


def refine(q, m, R, t, r, yaw_only: bool, radii=None):
    """Gated ICP per pose (batched); returns refined R, t."""
    radii = radii or (2 * r, r, r)
    for rad in radii:
        p = torch.einsum('bij,nj->bni', R, q) + t[:, None, :]
        d, j = torch.cdist(p.float(), m.float()[None].expand(len(p), -1, -1)).min(-1)
        w = (d <= rad).double()                                    # (B, N)
        n = w.sum(-1).clamp(min=1)
        mm = m[j]                                                  # (B, N, 3)
        cq = (w[..., None] * q[None]).sum(1) / n[:, None]
        cm = (w[..., None] * mm).sum(1) / n[:, None]
        A = q[None] - cq[:, None]
        Bm = mm - cm[:, None]
        if yaw_only:
            # best heading about z on the xy parts
            sxx = (w * (A[..., 0] * Bm[..., 0] + A[..., 1] * Bm[..., 1])).sum(-1)
            sxy = (w * (A[..., 0] * Bm[..., 1] - A[..., 1] * Bm[..., 0])).sum(-1)
            a = torch.atan2(sxy, sxx)
            Rn = torch.zeros_like(R)
            Rn[:, 0, 0], Rn[:, 0, 1], Rn[:, 1, 0], Rn[:, 1, 1], Rn[:, 2, 2] = a.cos(), -a.sin(), a.sin(), a.cos(), 1
        else:
            H = torch.einsum('bn,bni,bnj->bij', w, A, Bm)
            U, _, Vt = torch.linalg.svd(H)
            D = torch.ones_like(cq)
            D[:, 2] = torch.sign(torch.linalg.det(Vt.transpose(1, 2) @ U.transpose(1, 2)))
            Rn = Vt.transpose(1, 2) @ torch.diag_embed(D) @ U.transpose(1, 2)
        tn = cm - torch.einsum('bij,bj->bi', Rn, cq)
        enough = (w.sum(-1) >= 3)[:, None]
        R = torch.where(enough[..., None], Rn, R)
        t = torch.where(enough, tn, t)
    return R, t


def search(q: torch.Tensor, m: torch.Tensor, rots: torch.Tensor, r: float, topk: int = 64,
           batch_pairs: int = 10_000_000) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Translation votes per rotation; returns the topk (R, t, votes) over all rotations."""
    cell = 2 * r
    N, M = len(q), len(m)
    B = max(1, batch_pairs // (N * M))
    best_v, best_R, best_t = [], [], []
    for k in range(0, len(rots), B):
        Rb = rots[k:k + B]
        tq = torch.einsum('bij,nj->bni', Rb, q)                         # (b, N, 3)
        t = (m[None, None] - tq[:, :, None]).reshape(len(Rb), -1, 3)   # (b, N*M, 3)
        for off in (0.0, 0.5):
            c = torch.floor(t / cell + off).long()
            key = ((c[..., 0] + 4096) * 8192 + (c[..., 1] + 4096)) * 8192 + (c[..., 2] + 4096)
            key = key + torch.arange(len(Rb), device=q.device)[:, None] * (8192 ** 3)
            u, inv, cnt = torch.unique(key.reshape(-1), return_inverse=True, return_counts=True)
            kk = min(topk, len(u))
            v, idx = cnt.topk(kk)
            ui = u[idx]
            b = ui // (8192 ** 3)
            rest = ui % (8192 ** 3)
            cz = rest % 8192 - 4096
            cy = (rest // 8192) % 8192 - 4096
            cx = rest // (8192 * 8192) - 4096
            tc = (torch.stack([cx, cy, cz], 1).double() + 0.5 - off) * cell
            best_v.append(v)
            best_R.append(Rb[b])
            best_t.append(tc)
    v, R, t = torch.cat(best_v), torch.cat(best_R), torch.cat(best_t)
    o = v.argsort(descending=True)[:topk]
    return R[o], t[o], v[o]


def pose_err(Ra, ta, Rb, tb):
    te = torch.linalg.norm(ta - tb, dim=-1)
    c = ((torch.einsum('bij,bij->b', Ra, Rb.expand_as(Ra)) - 1) / 2).clamp(-1, 1)
    return te, torch.rad2deg(torch.arccos(c))


def bound_query(qx, mx, true_T, R_level, r, gravity: bool, yaw_step=2.0, so3_step=12.0, topk=64):
    q = torch.tensor(qx, device=DEV)
    m = torch.tensor(mx, device=DEV)
    Rt = torch.tensor(true_T[:3, :3], device=DEV)[None]
    tt = torch.tensor(true_T[:3, 3], device=DEV)[None]
    if gravity:
        L = torch.tensor(R_level, device=DEV)
        rots = yaw_mats(yaw_step).to(DEV) @ L
    else:
        rots = so3_grid(so3_step).to(DEV)
    R, t, v = search(q, m, rots, r, topk)
    if gravity:
        # refine in the levelled frame (heading only), then go back
        ql = q @ L.T
        Rl = R @ L.T
        Rl, t = refine(ql, m, Rl, t, r, yaw_only=True)
        R = Rl @ L
        Rtl, ttr = refine(ql, m, Rt @ L.T, tt, r, yaw_only=True)
        Rtr = Rtl @ L
    else:
        R, t = refine(q, m, R, t, r, yaw_only=False)
        Rtr, ttr = refine(q, m, Rt, tt, r, yaw_only=False)
    s = score(q, m, R, t, r)
    s_true = int(score(q, m, Rt, tt, r)[0])
    s_ref = int(score(q, m, Rtr, ttr, r)[0])
    te, re = pose_err(R, t, Rt, tt)
    te_r, re_r = pose_err(Rtr, ttr, Rt, tt)
    near = (te <= 0.25) & (re <= 5.0)
    best_near = max(s_true, s_ref if (te_r[0] <= 0.25 and re_r[0] <= 5.0) else 0,
                    int(s[near].max()) if near.any() else 0)
    far = ~near
    best_far = int(s[far].max()) if far.any() else 0
    k = int(torch.where(far, s, -1).argmax()) if far.any() else -1
    far1 = (te > 1.0) | (re > 15.0)
    best_far1 = int(s[far1].max()) if far1.any() else 0
    return dict(best_far_1m=best_far1, bound_1m=bool(best_near > best_far1), n=len(qx), m=len(mx), count_true=s_true, count_true_refined=s_ref, best_near=best_near,
                best_far=best_far, far_te=float(te[k]) if k >= 0 else np.nan, far_re=float(re[k]) if k >= 0 else np.nan,
                bound=bool(best_near > best_far), rotations=len(rots))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', default='auto')
    ap.add_argument('--version', default='final')
    ap.add_argument('--T', type=float, default=3.0)
    ap.add_argument('--min-obs', type=int, default=3)
    ap.add_argument('--map-min-obs', type=int, default=3)
    ap.add_argument('--radius', type=float, default=0.1)
    ap.add_argument('--stride', type=float, default=2.0)
    ap.add_argument('--gravity', default='both', choices=['yes', 'no', 'both'])
    ap.add_argument('--so3-step', type=float, default=12.0)
    ap.add_argument('--max-queries', type=int, default=0, help='per pair, 0 = all (no-gravity runs are slower)')
    ap.add_argument('--seqs', nargs='*')
    args = ap.parse_args()
    from diag import available
    seqs = args.seqs or available(args.source)
    S = {s: Seq(s, args.source) for s in seqs}
    maps = {s: S[s].map_set(args.map_min_obs) for s in seqs}
    rows = []
    modes = {'yes': [True], 'no': [False], 'both': [True, False]}[args.gravity]
    for a, b in itertools.permutations(seqs, 2):
        if E.room(a) != E.room(b):
            continue
        ends = S[b].window_ends(args.T, args.stride)
        if args.max_queries:
            ends = ends[np.linspace(0, len(ends) - 1, min(len(ends), args.max_queries)).astype(int)]
        for t_end in ends:
            q = S[b].query(t_end, args.T, args.min_obs, args.version, map_seq=S[a])
            if q is None or q.true_T is None or len(q.set) < 4:
                continue
            R_level = q.T_WS[:3, :3]     # VIO attitude of the query frame (levels it; heading stays unknown)
            for g in modes:
                t0 = time.perf_counter()
                r = bound_query(q.set.x, maps[a].x, q.true_T, R_level, args.radius, g, so3_step=args.so3_step)
                r.update(map=a, query=b, t_end=q.t_end, gravity=g, sec=time.perf_counter() - t0)
                rows.append(r)
        print(a, b, 'done', flush=True)
    df = pd.DataFrame(rows)
    rooms = '-'.join(sorted({E.room(s) for s in seqs}))
    out = E.WORK / 'bound' / (f"{S[seqs[0]].source}_{args.version}_T{args.T:g}_m{args.min_obs}_r{args.radius:g}_{rooms}_"
                              f"g{args.gravity}" + (f"_q{args.max_queries}" if args.max_queries else '') + '.csv')
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    df['room'] = df['map'].str[:2]
    print(df.groupby(['room', 'gravity'])[['n', 'count_true', 'best_near', 'best_far', 'bound', 'best_far_1m', 'bound_1m', 'sec']].mean().round(3).to_string())
    print(df.groupby(['room', 'gravity'])['bound'].agg(['sum', 'size']).to_string())
    print('wrote', out)


if __name__ == '__main__':
    main()
