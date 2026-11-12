"""Vote spaces of the engine: candidate poses vote, the largest groups are kept.

A vote is a distinct (query tuple, map tuple) pair, so several orderings of one pair count once (with
weights: the largest weight of the pair's hypotheses in the bin). Two grids offset by half a bin; the
``groups`` largest non-overlapping bins over both grids are kept.

``vote_dof`` (``EngineConfig``):

- ``'planar'``: bins in (x, y, heading); the rule of ``ours_vote`` (``gpu/vote_ops.distinct_votes`` and
  ``select_groups``, used unchanged when there is no scale dimension). In 2D the heading is the whole
  rotation, so 2D always votes in (x, y, heading).
- ``'gravity'``: bins in (x, y, z, heading); assumes that z is the vertical in both frames.
- ``'full'``: bins in the position of the query origin in the map (3D cells, no assumption about the
  vertical); in each kept cell the member orientation that most members agree with (geodesic angle at
  most ``vote_angle_deg``) is found and only the members that agree with it stay in the group. Position
  cells collect the votes of all orientations, so ``groups x extra['full_cells']`` (default 8) cells are
  examined and the ``groups`` cells with the most agreeing votes are kept. Option ``extra['soft']`` (a
  number of standard deviations): each candidate also votes at points along its worst-determined
  direction (:func:`soft_samples`).

``vote_scale``: log(s) is one more bin dimension (step ``extra['scale_step']``, default 0.05), so a group
has one scale.
"""
from __future__ import annotations

import math

import torch

from ..gpu import vote_ops as V
from ..gpu.torch_ops import DEV


def heading(R: torch.Tensor) -> torch.Tensor:
    return torch.atan2(R[:, 1, 0], R[:, 0, 0])


def vote_space(R, t, s, cfg):
    """Vote coordinates (H, D), bin steps and periodic flags of the configured vote space."""
    cell, ang = float(cfg.vote_cell), math.radians(cfg.vote_angle_deg)
    if cfg.dim == 2 or cfg.vote_dof == 'planar':
        cols, steps, per = [t[:, 0], t[:, 1], heading(R)], [cell, cell, ang], [False, False, True]
    elif cfg.vote_dof == 'gravity':
        cols, steps, per = [t[:, 0], t[:, 1], t[:, 2], heading(R)], [cell] * 3 + [ang], [False] * 3 + [True]
    elif cfg.vote_dof == 'full':
        cols, steps, per = [t[:, 0], t[:, 1], t[:, 2]], [cell] * 3, [False] * 3
    else:
        raise ValueError(f'unknown vote_dof {cfg.vote_dof!r}')
    if cfg.vote_scale:
        cols.append(torch.log(s))
        steps.append(float(cfg.extra.get('scale_step', 0.05)))
        per.append(False)
    return torch.stack(cols, 1), steps, per


def _steps(steps, per):
    """Periodic steps rounded to a whole number of bins per turn."""
    out, nb = [], []
    for st, p in zip(steps, per):
        n = int(round(2 * math.pi / st)) if p else 0
        out.append(2 * math.pi / n if p else st)
        nb.append(n)
    return out, nb


def bin_votes(c: torch.Tensor, steps, per, shift: float, pair: torch.Tensor, weight: torch.Tensor | None = None):
    """Bins of the vote coordinates c (H, D) with distinct-pair votes; ``distinct_votes`` for any number of
    dimensions. Returns ``inv`` (H,) bin of every hypothesis, ``votes`` (U,) and ``center`` (U, D)."""
    st, nb = _steps(steps, per)
    D = c.shape[1]
    k = torch.empty(c.shape, dtype=torch.long, device=DEV)
    for j in range(D):
        k[:, j] = torch.floor(c[:, j] / st[j] + shift).long()
        if per[j]:
            k[:, j] %= nb[j]
    k0 = k.min(0).values
    width = k.max(0).values - k0 + 1
    if float(torch.log2(width.double()).sum()) < 62:
        key = torch.zeros(len(c), dtype=torch.long, device=DEV)
        for j in range(D):
            key = key * width[j] + (k[:, j] - k0[j])
        ukey, inv = torch.unique(key, return_inverse=True)
        uk = torch.empty((len(ukey), D), dtype=torch.long, device=DEV)
        rest = ukey
        for j in range(D - 1, -1, -1):
            uk[:, j] = rest % width[j] + k0[j]
            rest = rest // width[j]
    else:                                                     # very wide maps: unique rows
        uk, inv = torch.unique(k, dim=0, return_inverse=True)
    _, pinv = torch.unique(pair, return_inverse=True)
    n = int(pinv.max()) + 1 if len(pinv) else 1
    U = len(uk)
    if weight is None:
        both = torch.unique(inv * n + pinv)
        votes = torch.bincount(both // n, minlength=U)
    else:
        both, binv = torch.unique(inv * n + pinv, return_inverse=True)
        wmax = torch.zeros(len(both), dtype=weight.dtype, device=DEV).scatter_reduce_(0, binv, weight, 'amax',
                                                                                       include_self=False)
        votes = torch.zeros(U, dtype=weight.dtype, device=DEV).index_add_(0, both // n, wmax)
    center = (uk.double() - shift + 0.5) * torch.tensor(st, dtype=torch.float64, device=DEV)
    return inv, votes, center


def select_bins(grids, groups: int, steps, per):
    """``select_groups`` for any number of dimensions: the ``groups`` largest bins over all grids; a bin
    whose centre lies within one step of a larger selected bin in every dimension is suppressed.
    Returns ``gid`` (H,) (-1 = none) and the votes (G,) of the selected bins, largest first."""
    st, _ = _steps(steps, per)
    cand = []
    for g, (_, votes, center) in enumerate(grids):
        top = torch.topk(votes, min(4 * groups, len(votes)))
        cand.append((torch.full_like(top.indices, g), top.indices, top.values, center[top.indices]))
    grid_id, bin_id, votes, center = (torch.cat(v) for v in zip(*cand))
    order = torch.argsort(votes, descending=True, stable=True)
    grid_id, bin_id, votes, center = grid_id[order], bin_id[order], votes[order], center[order]
    d = (center[:, None] - center[None]).abs()
    overlap = torch.ones(d.shape[:2], dtype=torch.bool, device=DEV)
    for j, (s, p) in enumerate(zip(st, per)):
        dj = torch.minimum(d[..., j], 2 * math.pi - d[..., j]) if p else d[..., j]
        overlap &= dj < s - 1e-9
    overlap = overlap.cpu().numpy()
    keep = []
    for i in range(len(order)):
        if len(keep) == groups:
            break
        if not any(overlap[i, j] for j in keep):
            keep.append(i)
    keep_t = torch.as_tensor(keep, device=DEV, dtype=torch.long)
    H = len(grids[0][0])
    gid = torch.full((H,), -1, dtype=torch.long, device=DEV)
    for g, (inv, v, _) in enumerate(grids):
        mine = keep_t[grid_id[keep_t] == g]
        if not len(mine):
            continue
        table = torch.full((len(v),), -1, dtype=torch.long, device=DEV)
        table[bin_id[mine]] = torch.searchsorted(keep_t, mine)
        gid = torch.where(table[inv] >= 0, table[inv], gid)
    return gid, votes[keep_t]


def distinct_count(gid: torch.Tensor, pair: torch.Tensor, n_groups: int, weight: torch.Tensor | None = None):
    """Votes per group: distinct pairs among the members (weighted: largest weight per pair)."""
    sel = gid >= 0
    g, p = gid[sel], pair[sel]
    if not len(g):
        return torch.zeros(n_groups, dtype=torch.long if weight is None else weight.dtype, device=DEV)
    _, pinv = torch.unique(p, return_inverse=True)
    n = int(pinv.max()) + 1
    if weight is None:
        both = torch.unique(g * n + pinv)
        return torch.bincount(both // n, minlength=n_groups)
    both, binv = torch.unique(g * n + pinv, return_inverse=True)
    wmax = torch.zeros(len(both), dtype=weight.dtype, device=DEV).scatter_reduce_(0, binv, weight[sel], 'amax',
                                                                                   include_self=False)
    return torch.zeros(n_groups, dtype=weight.dtype, device=DEV).index_add_(0, both // n, wmax)


def orientation_agreement(gid: torch.Tensor, R: torch.Tensor, pair: torch.Tensor, n_groups: int, angle: float,
                          weight: torch.Tensor | None = None, max_seeds: int = 64, chunk: int = 1 << 24):
    """Per group, the member orientation that most members agree with (geodesic angle <= ``angle``);
    members that do not agree leave the group. Members count as distinct pairs (the hypotheses of one pair
    share its weight). Up to ``max_seeds`` members per group, evenly spaced in candidate order, are tried
    as the orientation (all groups in one batch). Returns the new ``gid``."""
    d = R.shape[-1]
    thr = (1 + 2 * math.cos(angle) if d == 3 else 2 * math.cos(angle)) - 1e-9   # trace(Ra^T Rb) at the angle
    idx = torch.nonzero(gid >= 0).squeeze(1)
    if not len(idx):
        return gid.clone()
    g = gid[idx]
    order = torch.argsort(g, stable=True)
    idx, g = idx[order], g[order]
    cnt = torch.bincount(g, minlength=n_groups)
    first = torch.cumsum(cnt, 0) - cnt
    S = int(min(max_seeds, int(cnt.max())))
    j = torch.arange(S, device=DEV, dtype=torch.float64)
    # seed j of group c: member first[c] + round(j (cnt - 1) / (S - 1)) if cnt > S, else member j (j < cnt)
    span = (cnt.double() - 1).clamp_min(0)[:, None]
    off = torch.where(cnt[:, None] > S, (j[None] * span / max(S - 1, 1)).round(), j[None]).long()
    valid = off < cnt[:, None]
    seed = (first[:, None] + off.clamp_max((cnt[:, None] - 1).clamp_min(0))).clamp_max(len(idx) - 1)
    Rm = R[idx].reshape(len(idx), -1).float()
    Rs = Rm[seed]                                                       # (G, S, d*d)
    mw = weight[idx].double() if weight is not None else torch.ones(len(idx), dtype=torch.float64, device=DEV)
    _, pinv, pc = torch.unique(g * (int(pair.max()) + 1) + pair[idx], return_inverse=True, return_counts=True)
    mw = mw / pc[pinv]
    score = torch.zeros((n_groups, S), dtype=torch.float64, device=DEV)
    step = max(chunk // max(S, 1), 1)
    for a in range(0, len(idx), step):                                   # (K, S) agreement in chunks
        gg = g[a:a + step]
        dots = (Rm[a:a + step, None, :] * Rs[gg]).sum(-1)
        agree = (dots >= thr) & valid[gg]
        score.index_add_(0, gg, agree.double() * mw[a:a + step, None])
    best = torch.argmax(score, 1)                                       # first maximum: the earliest seed
    out = gid.clone()
    for a in range(0, len(idx), step):
        gg = g[a:a + step]
        b = Rs[gg, best[gg]]
        keep = (Rm[a:a + step] * b).sum(-1) >= thr
        out[idx[a:a + step][~keep]] = -1
    return out


def soft_samples(R: torch.Tensor, t: torch.Tensor, P: torch.Tensor, sigma: float, cell: float, n_sigma: float,
                 max_side: int = 4):
    """Vote positions along the worst-determined direction of each candidate (option ``extra['soft']``,
    'full' votes; no assumption about the vertical). A rotation error about the main axis e1 of the query
    tuple (standard deviation about ``sigma / sqrt(l2 + l3)``) moves the query origin along
    ``R (e1 x (0 - c))``; the candidate votes at its position and at up to ``max_side`` points on each side
    within ``n_sigma`` standard deviations, spaced at most half a cell. Returns the sample positions (S, 3)
    and the candidate of every sample (S,)."""
    c = P.mean(1)
    Q = P - c[:, None]
    ev, vec = torch.linalg.eigh(Q.transpose(1, 2) @ Q)               # ascending
    e1 = vec[:, :, 2]
    sd = sigma / (ev[:, 0] + ev[:, 1]).clamp_min(1e-12).sqrt()
    dq = torch.linalg.cross(e1, -c, dim=-1)                          # origin motion per radian about e1
    d = (R @ dq[..., None]).squeeze(-1)
    half = (n_sigma * sd * d.norm(dim=1)).clamp_max(max_side * 0.5 * cell)   # spacing at most half a cell
    k = torch.clamp(torch.ceil(half / (0.5 * cell)), 0, max_side).long()
    j = torch.arange(-max_side, max_side + 1, device=DEV)
    use = j[None].abs() <= k[:, None]                                 # (H, 2K+1)
    frac = torch.where(k[:, None] > 0, j[None].double() / k[:, None].clamp_min(1).double(), torch.zeros_like(use, dtype=torch.float64))
    unit = d / d.norm(dim=1, keepdim=True).clamp_min(1e-12)
    pos = t[:, None] + (frac * half[:, None])[..., None] * unit[:, None]
    hi, ji = torch.nonzero(use, as_tuple=True)
    return pos[hi, ji], hi


def vote_groups(R, t, s, pair, weight, cfg, mask=None, P=None):
    """Groups of the candidate poses. Returns ``gid`` (H,) (-1 = none), ``votes`` (G,), largest first.
    With ``mask`` (H,) bool only those candidates vote; the others get -1."""
    if mask is not None and not bool(mask.all()):
        idx = torch.nonzero(mask).squeeze(1)
        if not len(idx):
            return torch.full((len(R),), -1, dtype=torch.long, device=DEV), torch.zeros(0, dtype=torch.long, device=DEV)
        g, votes = vote_groups(R[idx], t[idx], s[idx], pair[idx], None if weight is None else weight[idx], cfg,
                               P=None if P is None else P[idx])
        gid = torch.full((len(R),), -1, dtype=torch.long, device=DEV)
        gid[idx] = g
        return gid, votes
    G = int(cfg.groups)
    if (cfg.dim == 2 or cfg.vote_dof == 'planar') and not cfg.vote_scale:   # the rule of ours_vote
        cell, step = float(cfg.vote_cell), math.radians(cfg.vote_angle_deg)
        yaw = heading(R)
        grids = [V.distinct_votes(t, yaw, pair, cell, step, sh, weight) for sh in (0.0, 0.5)]
        return V.select_groups(grids, G, cell, step)
    c, steps, per = vote_space(R, t, s, cfg)
    full = cfg.dim == 3 and cfg.vote_dof == 'full'
    soft = full and P is not None and float(cfg.extra.get('soft') or 0) > 0 and not cfg.vote_scale
    # 'full': position cells hold the votes of every orientation, so more cells are examined and ranked
    # by the votes that agree in orientation
    cells = G * int(cfg.extra.get('full_cells', 8)) if full else G
    if soft:                                                          # several vote positions per candidate
        pos, owner = soft_samples(R, t, P, float(cfg.sigma), float(cfg.vote_cell), float(cfg.extra['soft']))
        grids = [bin_votes(pos, steps, per, sh, pair[owner], None if weight is None else weight[owner])
                 for sh in (0.0, 0.5)]
        gs, votes = select_bins(grids, cells, steps, per)
        big = torch.iinfo(torch.long).max
        gid = torch.full((len(R),), big, dtype=torch.long, device=DEV)
        gid.scatter_reduce_(0, owner, torch.where(gs >= 0, gs, torch.full_like(gs, big)), 'amin')
        gid = torch.where(gid == big, torch.full_like(gid, -1), gid)
    else:
        grids = [bin_votes(c, steps, per, sh, pair, weight) for sh in (0.0, 0.5)]
        gid, votes = select_bins(grids, cells, steps, per)
    if full:
        C = len(votes)
        gid = orientation_agreement(gid, R, pair, C, math.radians(cfg.vote_angle_deg), weight,
                                    int(cfg.extra.get('seed_members', 64)))
        votes = distinct_count(gid, pair, C, weight)
        order = torch.argsort(votes, descending=True, stable=True)
        rank = torch.full((C,), -1, dtype=torch.long, device=DEV)
        rank[order[:G]] = torch.arange(min(G, C), device=DEV)
        gid = torch.where(gid >= 0, rank[gid.clamp_min(0)], gid)
        votes = votes[order[:G]]
    return gid, votes


def regroup(A: torch.Tensor, b: torch.Tensor, valid: torch.Tensor, qv: torch.Tensor, mv: torch.Tensor,
            xq3: torch.Tensor, xm3: torch.Tensor, radius: float, chunk: int = 1 << 16):
    """Group membership by residual (option ``extra['regroup']``): a candidate joins the first group (best
    first) whose pose maps all 4 of its query landmarks within ``radius`` of its 4 map landmarks. The 4
    pairs of a correct candidate are correct even when its own 4-point pose is poor (tilt of a nearly
    collinear tuple), so this collects them whatever cell their pose fell into. A (G, 3, 3), b (G, 3): group
    poses as 3D maps (``fits.lift``); valid (G,) groups with a pose. Returns the new ``gid``."""
    G = len(A)
    gid = torch.full((len(qv),), -1, dtype=torch.long, device=DEV)
    if not G:
        return gid
    for a in range(0, len(qv), chunk):
        P, Q = xq3[qv[a:a + chunk]], xm3[mv[a:a + chunk]]                 # (h, 4, 3)
        moved = torch.einsum('gij,hkj->hgki', A, P) + b[None, :, None, :]  # (h, G, 4, 3)
        ok = ((moved - Q[:, None]).norm(dim=-1).amax(-1) <= radius) & valid[None]
        first = torch.argmax(ok.int(), 1)
        gid[a:a + chunk] = torch.where(ok.any(1), first, torch.full_like(first, -1))
    return gid


def origin_error(P: torch.Tensor, sigma: float) -> torch.Tensor:
    """Predicted displacement of the query origin from the worst-determined rotation of a 4-point fit
    (option ``extra['vote_max_error']``; no assumption about the vertical): the rotation about the main
    axis of the centred tuple scatter has a standard deviation of about ``sigma / sqrt(l2 + l3)`` (l: the
    eigenvalues of the scatter, largest first), times the distance from the tuple centroid to the origin.
    P (H, 4, d) query points of the candidates."""
    c = P.mean(1)
    Q = P - c[:, None]
    ev = torch.linalg.eigvalsh(Q.transpose(1, 2) @ Q)                 # ascending
    small = ev[:, :-1].sum(1) if P.shape[-1] == 3 else ev.sum(1)
    return sigma / small.clamp_min(1e-12).sqrt() * c.norm(dim=1)
