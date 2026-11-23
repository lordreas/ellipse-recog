"""Likelihood decision of the engine (item L4): accept the group whose matches are least likely by chance.

Per group, every query landmark matched at the group pose (one-to-one, nearest map landmark) contributes

    llr_i = log(1 + p_f * N(e_i; 0, S_i) / rho_i)   if d2_i <= chi-square gate (dim degrees of freedom),

with e_i the offset of the moved query landmark from its map landmark, S_i = R S_q R^T + S_m (the pair
covariance), d2_i its Mahalanobis distance and rho_i the density of map landmarks near the map landmark
(per unit volume of the landmark space). It is the log ratio of "the landmark was found again (share p_f)
or a chance landmark lies there" against "a chance landmark lies there". Misses add nothing: the share of
landmarks found again is unknown (40-70% on Boreas), so a miss is not evidence against the pose. The group
score is the sum over its matches; the best group is answered if

    score >= log_odds_threshold + log_odds_slope * n          (n = query landmarks).

Keys of ``groups`` (``Result.groups``, per group G, best first):
- 'votes' (G,) and either 'llr' (G,) precomputed by :func:`group_llr`, or the per-match arrays
  'match_group' (K,) int, 'match_d2' (K,), 'match_logdet' (K,) = log det(2 pi S_i), 'match_logrho' (K,).

``cfg.extra``: 'p_found' (default 0.4), 'count_quantile' (gate of a match, default 0.99),
'log_odds_slope' (default 0.0). Thresholds calibrated on the Boreas validation split: see
data/work/demos/_status/prob.md.
"""
from __future__ import annotations

import math

import numpy as np


def _chi2(q: float, dof: int) -> float:
    from scipy.stats import chi2
    return float(chi2.ppf(q, dof))


def match_llr(d2, logdet, logrho, cfg) -> np.ndarray:
    """Per-match log-likelihood ratio (0 outside the gate); numpy arrays."""
    d2, logdet, logrho = (np.asarray(v, dtype=np.float64) for v in (d2, logdet, logrho))
    p_f = float(cfg.extra.get('p_found', 0.4))
    gate = _chi2(float(cfg.extra.get('count_quantile', 0.99)), int(cfg.dim))
    z = math.log(p_f) - 0.5 * d2 - 0.5 * logdet - logrho
    llr = np.logaddexp(0.0, z)                               # log(1 + exp(z))
    return np.where(d2 <= gate, llr, 0.0)


def group_llr(match_group, d2, logdet, logrho, n_groups: int, cfg) -> np.ndarray:
    """Summed log-likelihood ratio per group (G,)."""
    llr = match_llr(d2, logdet, logrho, cfg)
    return np.bincount(np.asarray(match_group, dtype=np.int64), weights=llr, minlength=n_groups)[:n_groups]


def _np(v):
    return v.detach().cpu().numpy() if hasattr(v, 'detach') else np.asarray(v)


def scores(groups: dict, cfg) -> np.ndarray:
    """Group scores (G,); a group fitted on fewer than 3 pooled pairs ('pairs' < 3) scores 0, as its count."""
    if 'llr' in groups:
        out = _np(groups['llr']).astype(np.float64)
    else:
        G = len(groups['votes'])
        out = group_llr(*(_np(groups[k]) for k in ('match_group', 'match_d2', 'match_logdet', 'match_logrho')), G, cfg)
    if 'pairs' in groups:
        out = np.where(_np(groups['pairs']) >= 3, out, 0.0)
    return out


def map_log_density(xm: np.ndarray, radius: float) -> np.ndarray:
    """log density (per unit volume, d = xm.shape[1]) of map landmarks within ``radius`` of each map landmark
    (itself included). Computed once per map; ``radius`` of a few typical landmark spacings (Boreas: 5 m)."""
    from scipy.spatial import cKDTree
    xm = np.asarray(xm, dtype=np.float64)
    d = xm.shape[1]
    cnt = cKDTree(xm).query_ball_point(xm, radius, return_length=True)
    vol = math.pi ** (d / 2) / math.gamma(d / 2 + 1) * radius ** d
    return np.log(np.maximum(cnt, 1) / vol)


def match_terms(A, b, pose, qi, mi, xq, covq, xm, covm, logrho_m) -> dict:
    """Per-match terms of the likelihood decision (torch, float64, on the GPU).

    A (G, d, d) = s R and b (G, d) the group poses (map = A q + b); pose, qi, mi (K,) the matches (group,
    query landmark, map landmark) of the count; xq (N, d), covq (N, d, d) query landmarks; xm (M, d),
    covm (M, d, d) or None map landmarks; logrho_m (M,) from :func:`map_log_density`. Returns the keys
    'match_group', 'match_d2', 'match_logdet', 'match_logrho' to put into the groups dict for :func:`decide`.
    """
    import torch
    from .uncertainty import mahalanobis
    d = xq.shape[1]
    Ak = A[pose][:, :d, :d]
    e = (Ak @ xq[qi][:, :, None])[..., 0] + b[pose][:, :d] - xm[mi]
    S = Ak @ covq[qi] @ Ak.transpose(1, 2)
    if covm is not None:
        S = S + covm[mi]
    d2, logdet = mahalanobis(e, S)
    lr = logrho_m[mi] if torch.is_tensor(logrho_m) else torch.as_tensor(logrho_m, device=e.device)[mi]
    return dict(match_group=pose, match_d2=d2, match_logdet=logdet, match_logrho=lr.double())


def decide(groups: dict, n: int, cfg):
    """(index of the accepted group or None, score = best group's llr minus the threshold).

    The best group has the highest llr (ties: more votes). ``groups['ratio']`` is NOT used; the ratio of
    the best to the second-best llr is returned by :func:`second_ratio` as a diagnostic only.
    """
    if not len(groups.get('votes', ())):
        return None, -np.inf
    llr = scores(groups, cfg)
    votes = _np(groups['votes']).astype(np.float64)
    best = int(np.lexsort((-votes, -llr))[0])
    thr = float(cfg.log_odds_threshold) + float(cfg.extra.get('log_odds_slope', 0.0)) * n
    score = float(llr[best] - thr)
    return (best if score >= 0 else None), score


def second_ratio(score, t=None, min_dist: float = 15.0) -> float:
    """Ratio of the best to the second-best group score (diagnostic, not a gate).

    With the group positions ``t`` (G, d), the second-best group is the best one farther than ``min_dist``
    from the best group: two groups at the same place (neighbouring vote bins) are not two answers.
    """
    s = np.asarray(score, dtype=np.float64)
    if len(s) < 2:
        return np.inf
    b = int(np.argmax(s))
    other = np.ones(len(s), bool)
    other[b] = False
    if t is not None:
        t = np.asarray(t, dtype=np.float64)
        other &= np.linalg.norm(t - t[b], axis=1) > min_dist
    if not other.any():
        return np.inf
    return float(s[b] / max(s[other].max(), 1e-9))


# ---- decision without a line (2026-11-17; study: scripts/study/vote_decision.py, docs/night_2026-11-13.md) ----
#
# The best group (highest count; ties: votes) is answered if both rules hold:
#   ratio:  count >= nfa_ratio * (best count of a group more than nfa_dist away in x, y; at least 1)
#   bound:  NFA = H * P(Binomial(n, p) >= count) < nfa_eps
# n = query landmarks, H = number of poses tested = candidate poses that voted, but at least the number of map
# views (``min_tests``; a map with V views offers at least V places for a chance group, so the bound gets
# stricter as the map grows), p = chance that one query landmark lands within the
# count radius of a map landmark at a wrong pose. p is measured on the map itself (:func:`chance_table`): map
# landmarks of a place are moved by random rigid motions and the share that lands on a map landmark is p.
# Nothing is fitted to a data set: ratio 3, 5 m and eps 0.01 are those of the study. The rule needs no ground
# truth and no query statistics; the table is a property of the map (one number per 40 m cell).
# Known limit: the ratio rule assumes that 5 m separates two places (road scenes); see the night report.

NFA_DEFAULTS = dict(nfa_eps=0.01, nfa_ratio=3.0, nfa_dist=5.0)


def chance_table(xm: np.ndarray, radius: float, cell: float = 40.0, reach: float = 40.0, trials: int = 16,
                 max_points: int = 300, seed: int = 0, workers: int = 8) -> dict:
    """Chance ``p`` per map cell that a landmark lands within ``radius`` of a map landmark at a wrong pose.

    Per occupied cell of ``cell`` metres in x, y: the map landmarks within ``reach`` of the cell's landmark
    centroid (at most ``max_points``, fixed choice) are turned about the vertical by a uniform angle (2D: in
    the plane) and shifted by 3-20 m in a uniform horizontal direction, ``trials`` times; p is the share within
    ``radius`` of a map landmark. Cells with fewer than 5 landmarks in reach get 1e-3, and p is at least 1e-4
    (as the study). Returns {'key': sorted cell keys, 'p': values, 'cell', 'origin', 'default'}.
    """
    from scipy.spatial import cKDTree
    xm = np.asarray(xm, dtype=np.float64)
    d = xm.shape[1]
    rng = np.random.default_rng(seed)
    origin = xm[:, :2].min(0) if len(xm) else np.zeros(2)
    ij = np.floor((xm[:, :2] - origin) / cell).astype(np.int64)
    key = (ij[:, 0] << 32) | ij[:, 1]
    order = np.argsort(key, kind='stable')
    ukey, start = np.unique(key[order], return_index=True)
    tree = cKDTree(xm)
    p = np.full(len(ukey), 1e-3)
    for c, (a, b) in enumerate(zip(start, np.r_[start[1:], len(order)])):
        centre = xm[order[a:b]].mean(0)
        idx = np.asarray(tree.query_ball_point(centre, reach), dtype=np.int64)
        if len(idx) < 5:
            continue
        if len(idx) > max_points:
            idx = idx[np.linspace(0, len(idx) - 1, max_points).round().astype(np.int64)]
        P = xm[idx] - centre
        ang, shift, direc = rng.uniform(0, 2 * np.pi, trials), rng.uniform(3, 20, trials), rng.uniform(0, 2 * np.pi, trials)
        co, si = np.cos(ang)[:, None], np.sin(ang)[:, None]
        Q = np.repeat(P[None], trials, 0)
        Q[..., 0], Q[..., 1] = co * P[None, :, 0] - si * P[None, :, 1], si * P[None, :, 0] + co * P[None, :, 1]
        Q += centre
        Q[..., 0] += (shift * np.cos(direc))[:, None]
        Q[..., 1] += (shift * np.sin(direc))[:, None]
        dist, _ = tree.query(Q.reshape(-1, d), distance_upper_bound=radius, workers=workers)
        p[c] = max(float(np.isfinite(dist).mean()), 1e-4)
    return dict(key=ukey, p=p, cell=float(cell), origin=origin, default=1e-3)


def chance_at(table: dict, pos) -> float:
    """p of the map cell that holds ``pos`` (x, y, ...); an empty cell takes the largest p of its 8 neighbours,
    and a place without map landmarks the default (1e-3)."""
    ij = np.floor((np.asarray(pos, dtype=np.float64)[:2] - table['origin']) / table['cell']).astype(np.int64)
    key, p = table['key'], table['p']

    def get(i, j):
        k = (int(i) << 32) | int(j)
        at = int(np.searchsorted(key, k))
        return float(p[at]) if at < len(key) and key[at] == k else None

    v = get(ij[0], ij[1])
    if v is not None:
        return v
    near = [get(ij[0] + a, ij[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
    near = [u for u in near if u is not None]
    return max(near) if near else float(table['default'])


def log10_nfa(k: int, n: int, p: float, H: int) -> float:
    """log10 of H * P(Binomial(n, p) >= k)."""
    from scipy.special import bdtrc
    if k <= 0:
        return math.log10(max(H, 1))
    sf = float(bdtrc(k - 1, n, p)) if k <= n else 0.0
    if sf > 1e-290:
        return math.log10(max(H, 1)) + math.log10(sf)
    from scipy.special import gammaln, logsumexp             # deep tail: sum of the log terms
    j = np.arange(k, n + 1, dtype=np.float64)
    if not len(j):
        return -np.inf
    terms = gammaln(n + 1) - gammaln(j + 1) - gammaln(n - j + 1) + j * math.log(p) + (n - j) * math.log1p(-p)
    return math.log10(max(H, 1)) + float(logsumexp(terms)) / math.log(10)


def nfa_shifts(radii=(6.0, 10.0, 14.0, 18.0), dirs: int = 8) -> np.ndarray:
    """(32, 2) horizontal shifts of the local term: ``dirs`` directions on each ring, every second ring turned
    by half a step. The rings lie beyond ``nfa_dist`` (5 m) and inside the 20 m of the chance table."""
    out = []
    for i, r in enumerate(radii):
        a = (np.arange(dirs) + 0.5 * (i % 2)) * 2 * np.pi / dirs
        out.append(r * np.stack([np.cos(a), np.sin(a)], 1))
    return np.concatenate(out)


NFA_SHIFTS = nfa_shifts()


# ---- 6-DoF form of the chance table and of the local term (variant of 2026-11-19, docs/scale_vote3d.md; off by
# default: used only by methods with vote3d.decision6) ----
def chance_table_6dof(xm: np.ndarray, radius: float, cell: float = 40.0, reach: float = 40.0, trials: int = 16,
                      max_points: int = 300, seed: int = 0, workers: int = 8) -> dict:
    """:func:`chance_table` with a 6-DoF wrong pose: the map landmarks near the cell are turned about their centroid by
    a rotation uniform in SO(3) and shifted by 3-20 m in a direction uniform on the sphere. Same cells, same keys."""
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation
    xm = np.asarray(xm, dtype=np.float64)
    rng = np.random.default_rng(seed)
    origin = xm[:, :2].min(0) if len(xm) else np.zeros(2)
    ij = np.floor((xm[:, :2] - origin) / cell).astype(np.int64)
    key = (ij[:, 0] << 32) | ij[:, 1]
    order = np.argsort(key, kind='stable')
    ukey, start = np.unique(key[order], return_index=True)
    tree = cKDTree(xm)
    p = np.full(len(ukey), 1e-3)
    for c, (a, b) in enumerate(zip(start, np.r_[start[1:], len(order)])):
        centre = xm[order[a:b]].mean(0)
        idx = np.asarray(tree.query_ball_point(centre, reach), dtype=np.int64)
        if len(idx) < 5:
            continue
        if len(idx) > max_points:
            idx = idx[np.linspace(0, len(idx) - 1, max_points).round().astype(np.int64)]
        P = xm[idx] - centre
        rot = Rotation.random(trials, random_state=rng).as_matrix()
        direc = rng.normal(size=(trials, 3))
        direc /= np.linalg.norm(direc, axis=1, keepdims=True)
        shift = rng.uniform(3, 20, trials)[:, None] * direc
        Q = np.einsum('tij,nj->tni', rot, P) + centre + shift[:, None, :]
        dist, _ = tree.query(Q.reshape(-1, 3), distance_upper_bound=radius, workers=workers)
        p[c] = max(float(np.isfinite(dist).mean()), 1e-4)
    return dict(key=ukey, p=p, cell=float(cell), origin=origin, default=1e-3)


def nfa_shifts_3d(radii=(6.0, 10.0, 14.0, 18.0), dirs: int = 8) -> np.ndarray:
    """(32, 3) shifts of the 6-DoF local term: 32 directions of a Fibonacci sphere (spread evenly over the sphere),
    the ring radii in turn (6, 10, 14, 18 m)."""
    k = len(radii) * dirs
    i = np.arange(k) + 0.5
    z = 1 - 2 * i / k
    phi = np.pi * (1 + 5 ** 0.5) * i
    d = np.c_[np.sqrt(1 - z ** 2) * np.cos(phi), np.sqrt(1 - z ** 2) * np.sin(phi), z]
    r = np.asarray(radii, np.float64)[np.arange(k) % len(radii)]
    return d * r[:, None]


NFA_SHIFTS_3D = nfa_shifts_3d()


def log10_local(k: int, n: int, shift_counts) -> float:
    """log10 of the local term: the sum over the shifted poses s of P(Binomial(n, c_s / n) >= k).

    c_s is the count of the same query at the top group's pose moved by ``NFA_SHIFTS[s]`` (same heading, same
    count rule). Each shifted pose is one more test with its own measured chance rate. Reason (2026-11-17,
    freeway, candidate cap 4 million): a dense band of map objects along the road matched 40 to 52 of 178 query
    objects at every pose aligned with the band; the chance table (random rotations) gave p = 0.11 there, the
    bound held for a count of 49, and the answer was 3.2 km off. The other vote groups did not show it.
    """
    from scipy.special import bdtrc
    c = np.asarray(shift_counts, dtype=np.float64)
    if not len(c) or k <= 0:
        return -np.inf
    term = float(bdtrc(k - 1, int(n), np.clip(c / max(int(n), 1), 1e-4, 1 - 1e-9)).sum()) if k <= n else 0.0
    return math.log10(term) if term > 0 else -np.inf


def decide_nfa(count, votes, t, n: int, H: int, p: float, extra: dict | None = None, min_tests: int = 0,
               shift_counts=None):
    """Decision without a line: (index of the accepted group or None, score, details).

    ``count``, ``votes`` (G,), ``t`` (G, d) group positions (the query origin in the map), ``n`` query
    landmarks, ``H`` candidate poses that voted, ``p`` from :func:`chance_at` at the top group's position,
    ``min_tests`` the number of map views (0: H alone, the rule of the study). ``shift_counts`` (optional):
    counts of the top group's pose at the shifted poses ``NFA_SHIFTS``; their term (:func:`log10_local`) is
    added to the bound. Option ``extra['nfa_local_ref_fits']`` (off when absent; docs/sat_pieces.md): the local term
    is multiplied by H / nfa_local_ref_fits, i.e. counted once per place tested in proportion to the fits, with the
    reference number of fits of a stated map (for the aerial pieces: the median fits of the 100 km2 control).
    ``score`` = log10(eps) - log10(NFA) of the top group (positive: the bound holds). ``details``: 'top',
    'count_far', 'log10_nfa', 'ratio_ok', 'bound_ok'; with ``shift_counts`` also 'log10_local', 'shift_max'.
    """
    opt = {**NFA_DEFAULTS, **{k: v for k, v in (extra or {}).items() if k in NFA_DEFAULTS and v is not None}}
    cnt, vts = _np(count).astype(np.float64), _np(votes).astype(np.float64)
    if not len(cnt):
        return None, -np.inf, dict(top=-1, count_far=0, log10_nfa=0.0, ratio_ok=False, bound_ok=False)
    t = _np(t).astype(np.float64)
    top = int(np.lexsort((-vts, -cnt))[0])
    far = np.linalg.norm(t[:, :2] - t[top, :2], axis=1) > float(opt['nfa_dist'])
    k, k2 = int(cnt[top]), (int(cnt[far].max()) if far.any() else 0)
    lnfa = log10_nfa(k, int(n), float(p), max(int(H), int(min_tests)))
    det = {}
    if shift_counts is not None:
        loc = log10_local(k, int(n), shift_counts)
        ref = (extra or {}).get('nfa_local_ref_fits')
        if ref:                  # option (2026-11-24, off by default): the local term once per place tested, in
            loc += math.log10(max(int(H), 1) / float(ref))   # proportion to the fits (H / H_ref of a stated map)
        lnfa = float(np.logaddexp(lnfa * math.log(10), loc * math.log(10)) / math.log(10))
        det = dict(log10_local=loc, shift_max=int(np.max(shift_counts)) if len(shift_counts) else 0)
    ratio_ok = k > 0 and k >= float(opt['nfa_ratio']) * max(k2, 1)
    bound_ok = k > 0 and lnfa < math.log10(float(opt['nfa_eps']))
    score = math.log10(float(opt['nfa_eps'])) - lnfa
    return (top if ratio_ok and bound_ok else None), float(score), dict(top=top, count_far=k2, log10_nfa=lnfa,
                                                                         ratio_ok=bool(ratio_ok), bound_ok=bool(bound_ok),
                                                                         **det)
