"""Batch stages of the vote-first decision on the GPU, written with PyTorch operations.

The vote-first decision (``methods/ours_vote.py``) replaces the candidate-by-candidate acceptance
test of ``ours``: every candidate votes for its pose, the largest pose groups pool the object pairs
of their members, each group gets ONE rigid fit on the pooled pairs and ONE match count. Pooled
pairs spread over the scan, so the pose is not limited by the lever arm of a single 4-object tuple.

Stages (each one batch over all candidates or all groups; the decision logic stays outside):

- ``distinct_votes``: pose bins in (x, y, yaw); a bin's vote is the number of distinct
  (query tuple, map tuple) pairs among its hypotheses, so several orderings of one pair count once;
- ``select_groups``: the B largest bins over two grids offset by half a bin, overlapping bins
  suppressed, so a pose cluster cut by a bin border in one grid is whole in the other;
- ``pool_pairs``: (query object, map object) pairs of a group's members with their support (number
  of member hypotheses that contain the pair), made one-to-one by mutual best support;
- ``fit_segments``: weighted rigid fit per group (Horn's quaternion solution, as ``kabsch``), and
  ``residuals`` of the pooled pairs at the group poses (for the fixed refit passes);
- ``seed_poses``: alternative start of the pooled fit (the member pose that most pooled pairs agree
  with); not used by the frozen configuration, which starts from the least-squares fit;
- ``match_objects``: query objects that land within the radius of a map object at a pose, the
  closest query object per map object (the rule of ``_RecordingVerifier._matches``);
- ``pair_similarity``: feature cosine and size ratio of object pairs (optional feature variants).

Custom kernels with the same signatures may replace these functions (``gpu/backend.py``).
"""
from __future__ import annotations

import math

import torch

from .torch_ops import DEV, ObjectGrid, expand


def yaw_of(R: torch.Tensor) -> torch.Tensor:
    return torch.atan2(R[:, 1, 0], R[:, 0, 0])


# ---- votes ---------------------------------------------------------------------------------------
def distinct_votes(t: torch.Tensor, yaw: torch.Tensor, pair: torch.Tensor, cell: float, yaw_step: float,
                   shift: float, weight: torch.Tensor | None = None):
    """Pose bins with distinct-pair votes.

    t (H, 3), yaw (H,) of the hypotheses; ``pair`` (H,) long identifies the (query tuple, map tuple)
    pair of each hypothesis. Returns ``inv`` (H,) bin of every hypothesis, ``votes`` (U,) distinct
    pairs per bin and ``center`` (U, 3) bin centres (x, y, yaw). With ``weight`` (H,), a distinct pair
    votes with the largest weight of its hypotheses in the bin (float votes).
    """
    ny = int(round(2 * math.pi / yaw_step))
    yaw_step = 2 * math.pi / ny                                         # whole number of bins per turn
    kx = torch.floor(t[:, 0] / cell + shift).long()
    ky = torch.floor(t[:, 1] / cell + shift).long()
    ka = torch.floor(yaw / yaw_step + shift).long() % ny
    x0, y0 = kx.min(), ky.min()
    wy = int(ky.max() - y0) + 1
    key = ((kx - x0) * wy + (ky - y0)) * ny + ka
    ukey, inv = torch.unique(key, return_inverse=True)
    _, pinv = torch.unique(pair, return_inverse=True)
    n = int(pinv.max()) + 1 if len(pinv) else 1
    if weight is None:
        both = torch.unique(inv * n + pinv)
        votes = torch.bincount(both // n, minlength=len(ukey))
    else:
        both, binv = torch.unique(inv * n + pinv, return_inverse=True)
        wmax = torch.zeros(len(both), dtype=weight.dtype, device=DEV).scatter_reduce_(0, binv, weight, 'amax',
                                                                                       include_self=False)
        votes = torch.zeros(len(ukey), dtype=weight.dtype, device=DEV).index_add_(0, both // n, wmax)
    ua = ukey % ny
    uxy = ukey // ny
    ux, uy = uxy // wy + x0, uxy % wy + y0
    center = torch.stack([(ux.double() - shift + 0.5) * cell, (uy.double() - shift + 0.5) * cell,
                          (ua.double() - shift + 0.5) * yaw_step], 1)
    return inv, votes, center


def select_groups(grids, groups: int, cell: float, yaw_step: float):
    """The ``groups`` largest bins over all grids; a bin whose centre lies within one bin of a larger
    selected bin in x, y and yaw is suppressed (bins of one grid never overlap).

    ``grids`` is a list of ``distinct_votes`` outputs. Returns ``gid`` (H,) group of every hypothesis
    (-1 = none) and ``votes`` (G,) of the selected bins, largest first.
    """
    yaw_step = 2 * math.pi / int(round(2 * math.pi / yaw_step))
    cand = []
    for g, (_, votes, center) in enumerate(grids):
        top = torch.topk(votes, min(4 * groups, len(votes)))
        cand.append((torch.full_like(top.indices, g), top.indices, top.values, center[top.indices]))
    grid_id, bin_id, votes, center = (torch.cat(v) for v in zip(*cand))
    order = torch.argsort(votes, descending=True, stable=True)
    grid_id, bin_id, votes, center = grid_id[order], bin_id[order], votes[order], center[order]
    d = (center[:, None] - center[None]).abs()
    d[..., 2] = torch.minimum(d[..., 2], 2 * math.pi - d[..., 2])
    overlap = ((d[..., 0] < cell - 1e-9) & (d[..., 1] < cell - 1e-9) & (d[..., 2] < yaw_step - 1e-9)).cpu().numpy()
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


# ---- pooled object pairs -------------------------------------------------------------------------
def pool_pairs(gid: torch.Tensor, qv: torch.Tensor, mv: torch.Tensor, n_query: int, n_map: int):
    """Object pairs of the group members, one-to-one by mutual best support.

    gid (K,) group of each member hypothesis, qv, mv (K, 4) its query and map objects. Returns
    (group, query object, map object, support) of the kept pairs; a pair is kept if no other pair of
    the same group with the same query object or the same map object has a higher support (ties go
    to the lower map id, then the lower query id).
    """
    g = gid[:, None].expand_as(qv).reshape(-1)
    key = (g * n_query + qv.reshape(-1)) * n_map + mv.reshape(-1)
    ukey, support = torch.unique(key, return_counts=True)
    m = ukey % n_map
    gq = ukey // n_map
    q, g = gq % n_query, gq // n_query
    gm = g * n_map + m
    rank = torch.arange(len(ukey), device=DEV)              # sorted by (g, q, m): lower ids first
    packed = (support << 40) | (len(ukey) - rank)
    _, gq_i = torch.unique(gq, return_inverse=True)
    _, gm_i = torch.unique(gm, return_inverse=True)
    best_q = torch.zeros(int(gq_i.max()) + 1 if len(gq_i) else 0, dtype=torch.long, device=DEV)
    best_q.scatter_reduce_(0, gq_i, packed, 'amax')
    best_m = torch.zeros(int(gm_i.max()) + 1 if len(gm_i) else 0, dtype=torch.long, device=DEV)
    best_m.scatter_reduce_(0, gm_i, packed, 'amax')
    keep = (packed == best_q[gq_i]) & (packed == best_m[gm_i])
    return g[keep], q[keep], m[keep], support[keep]


def seed_poses(gid: torch.Tensor, R: torch.Tensor, t: torch.Tensor, g: torch.Tensor, src: torch.Tensor,
               dst: torch.Tensor, w: torch.Tensor, n_groups: int, radius: float, max_members: int = 32):
    """Per group, the member pose that agrees with the largest support of the group's pooled pairs.

    gid (K,), R (K, 3, 3), t (K, 3): member hypotheses; g (P,) sorted, src, dst (P, 3), w (P,): pooled
    pairs. The first ``max_members`` members of each group are tried (rows are ordered by query
    tuple, largest span first), so the work is at most n_groups * max_members * pairs. A few
    outlier pairs far from the true pose spoil a least-squares fit of all pooled pairs; the seed
    pose selects the consistent ones first. Returns R (G, 3, 3), t (G, 3) of the seeds.
    """
    order = torch.argsort(gid, stable=True)
    gm, Rm, tm = gid[order], R[order], t[order]
    first = torch.searchsorted(gm, torch.arange(n_groups, device=DEV))
    rank = torch.arange(len(gm), device=DEV) - first[gm]
    k = rank < max_members
    gm, Rm, tm = gm[k], Rm[k], tm[k]
    pfirst = torch.searchsorted(g, torch.arange(n_groups, device=DEV))
    pcount = torch.bincount(g, minlength=n_groups)
    pi, mi = expand(pfirst[gm], pcount[gm])
    res = ((src[pi, None, :] @ Rm[mi].transpose(1, 2)).squeeze(1) + tm[mi] - dst[pi]).norm(dim=1)
    score = torch.zeros(len(gm), dtype=torch.float64, device=DEV).index_add_(0, mi, w.double()[pi] * (res <= radius))
    idx = torch.arange(len(gm), device=DEV)
    packed = ((score * 64).long() << 24) | (len(gm) - idx)     # ties: the earlier member (larger span)
    best = torch.full((n_groups,), -1, dtype=torch.long, device=DEV)
    best.scatter_reduce_(0, gm, packed, 'amax')
    has = best >= 0
    sel = len(gm) - (best & ((1 << 24) - 1))
    sel = torch.where(has, sel, torch.zeros_like(sel))
    eye = torch.eye(3, dtype=torch.float64, device=DEV).expand(n_groups, 3, 3)
    Rs = torch.where(has[:, None, None], Rm[sel] if len(gm) else eye, eye)
    ts = torch.where(has[:, None], tm[sel] if len(gm) else torch.zeros(n_groups, 3, dtype=torch.float64, device=DEV),
                     torch.zeros(n_groups, 3, dtype=torch.float64, device=DEV))
    return Rs, ts


# ---- fits ----------------------------------------------------------------------------------------
def horn(m: torch.Tensor) -> torch.Tensor:
    """Rotation R that best maps centred source onto centred target points, from the cross-covariance
    m[a, b] = sum_i w_i s_ia t_ib (B, 3, 3); same formula as ``kabsch(..., 'horn')``."""
    xx, xy, xz, yx, yy, yz, zx, zy, zz = m.reshape(-1, 9).unbind(1)
    n = torch.stack([xx + yy + zz, yz - zy, zx - xz, xy - yx,
                     yz - zy, xx - yy - zz, xy + yx, zx + xz,
                     zx - xz, xy + yx, -xx + yy - zz, yz + zy,
                     xy - yx, zx + xz, yz + zy, -xx - yy + zz], 1).reshape(-1, 4, 4)
    q = torch.linalg.eigh(n).eigenvectors[:, :, -1]
    w, x, y, z = q.unbind(1)
    return torch.stack([w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z], 1).reshape(-1, 3, 3)


def fit_segments(src: torch.Tensor, dst: torch.Tensor, w: torch.Tensor, seg: torch.Tensor, n: int):
    """Weighted rigid fit per segment: dst ~ src @ R.T + t. src, dst (K, 3) float64, w (K,), seg (K,)
    in [0, n). Returns R (n, 3, 3), t (n, 3) and the pair count per segment (segments with fewer than
    three pairs get the identity and must be ignored by the caller)."""
    w = w.double()
    W = torch.zeros(n, dtype=torch.float64, device=DEV).index_add_(0, seg, w)
    cnt = torch.bincount(seg, minlength=n)
    Wc = W.clamp_min(1e-30)[:, None]
    cs = torch.zeros(n, 3, dtype=torch.float64, device=DEV).index_add_(0, seg, w[:, None] * src) / Wc
    ct = torch.zeros(n, 3, dtype=torch.float64, device=DEV).index_add_(0, seg, w[:, None] * dst) / Wc
    s, d = src - cs[seg], dst - ct[seg]
    m = torch.zeros(n, 3, 3, dtype=torch.float64, device=DEV).index_add_(0, seg, w[:, None, None] * s[:, :, None] * d[:, None, :])
    R = horn(m)
    R = torch.where((cnt >= 3)[:, None, None], R, torch.eye(3, dtype=torch.float64, device=DEV))
    t = ct - (R @ cs[..., None]).squeeze(-1)
    return R, t, cnt


# ---- object features ------------------------------------------------------------------------------
def pair_similarity(fq: torch.Tensor, sq: torch.Tensor, fm: torch.Tensor, sm: torch.Tensor, q: torch.Tensor,
                    m: torch.Tensor):
    """Feature agreement of object pairs (query object q, map object m): cosine of the normalised
    feature rows (rows of zeros, i.e. missing features, give 1: no evidence) and size ratio
    (smaller / larger extent)."""
    a, b = fq[q], fm[m]
    cos = (a * b).sum(-1)
    cos = torch.where((a.abs().sum(-1) == 0) | (b.abs().sum(-1) == 0), torch.ones_like(cos), cos)
    s1, s2 = sq[q], sm[m]
    return cos, torch.minimum(s1, s2) / torch.maximum(s1, s2).clamp_min(1e-6)


# ---- matches against the map objects ------------------------------------------------------------
def match_objects(objects: ObjectGrid, R: torch.Tensor, t: torch.Tensor, q: torch.Tensor, radius: float | None = None):
    """Unique matches of the query objects at every pose.

    R (P, 3, 3), t (P, 3) float64 map frame, q (N, 3) float64. Each query object takes its nearest
    map object within ``radius`` (default: the grid's radius); each map object keeps its closest query
    object. Returns (pose, query index, map id, squared distance) of the matches, sorted by pose.

    Packed int64 keys: quantised squared distance (20 bits) above the grid entry (``EBITS`` = 40 bits, up to
    2^40 map objects; until 2026-12-24 20 bits, which gave wrong objects on grids above 1,048,576 entries) and
    above the query index (20 bits).
    """
    r = objects.r if radius is None else radius
    assert r <= objects.r + 1e-9, 'the grid supports radii up to the one it was built with'
    P, N = len(R), len(q)
    EBITS = 40
    assert len(objects.x) <= 1 << EBITS, f'{len(objects.x)} map objects: more than 2^{EBITS} grid entries'
    assert N <= 1 << 20, f'{N} query objects: more than 2^20'
    p = (q[None] @ R.transpose(1, 2) + (t - objects.center)[:, None]).float().reshape(-1, 3)
    base = torch.floor((p[:, :2] - objects.r - objects.lo) / objects.c).long()
    cells = base[:, None, :] + objects.offsets[None]
    ok = (cells[..., 0] >= 0) & (cells[..., 0] < objects.nx) & (cells[..., 1] >= 0) & (cells[..., 1] < objects.ny)
    cid = (cells[..., 0] * objects.ny + cells[..., 1]).clamp(0, objects.nx * objects.ny - 1)
    cnt = torch.where(ok, objects.count[cid], torch.zeros_like(cid)).reshape(-1)
    entry, rep = expand(objects.start[cid].reshape(-1), cnt)
    pidx = rep // 4
    d2 = ((objects.x[entry] - p[pidx]) ** 2).sum(-1)
    keep = d2 <= r * r
    big = torch.iinfo(torch.long).max
    packed = ((d2[keep] / (objects.r * objects.r) * 1048575).long() << EBITS) | entry[keep]
    best = torch.full((P * N,), big, dtype=torch.long, device=DEV)
    best.scatter_reduce_(0, pidx[keep], packed, 'amin')
    has = best != big
    flat = torch.nonzero(has).squeeze(1)
    entry = best[flat] & ((1 << EBITS) - 1)
    mid = objects.ids[entry]
    dq = ((objects.x[entry] - p[flat]) ** 2).sum(-1)
    pose, qi = flat // N, flat % N
    # closest query object per (pose, map object)
    key = pose * objects.n + mid
    ukey, kinv = torch.unique(key, return_inverse=True)
    packed = ((dq / (objects.r * objects.r) * 1048575).long().clamp_max(1048575) << 20) | qi
    win = torch.full((len(ukey),), big, dtype=torch.long, device=DEV)
    win.scatter_reduce_(0, kinv, packed, 'amin')
    sel = packed == win[kinv]
    return pose[sel], qi[sel], mid[sel], dq[sel]


def residuals(R: torch.Tensor, t: torch.Tensor, seg: torch.Tensor, src: torch.Tensor, dst: torch.Tensor):
    """Distance of every pair at the pose of its segment."""
    return ((src[:, None, :] @ R[seg].transpose(1, 2)).squeeze(1) + t[seg] - dst).norm(dim=1)
