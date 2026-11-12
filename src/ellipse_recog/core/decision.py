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
