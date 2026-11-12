"""Pose fits of the engine, 2D and 3D, rigid or similarity (``p_map = s * R @ p_query + t``).

3D rigid fits are those of ``ours_vote``: ``gpu/torch_ops.kabsch`` (Horn) for the 4-pair candidates and
``gpu/vote_ops.fit_segments`` for the pooled fits. New here: the planar closed form (2D), and the
similarity fit (Umeyama, as ``methods/ours_mono.umeyama``: the rotation of the rigid fit, then
``s = sum(d_i . R q_i) / sum(|q_i|^2)`` on centred points), and the 4-DoF fit for a known vertical
(``gravity=True``, option ``extra['fit'] = 'gravity'``: rotation about z only, 3D translation, the
closed-form heading of the planar fit on x and y).
"""
from __future__ import annotations

import torch

from ..gpu import vote_ops as V
from ..gpu.torch_ops import DEV, kabsch

S_MIN, S_MAX = 1e-3, 1e3


def rot2(angle: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(angle), torch.sin(angle)
    return torch.stack([c, -s, s, c], -1).reshape(*angle.shape, 2, 2)


def rotz(angle: torch.Tensor) -> torch.Tensor:
    """Rotations about z (B, 3, 3)."""
    R = torch.zeros(*angle.shape, 3, 3, dtype=torch.float64, device=angle.device)
    R[..., :2, :2] = rot2(angle)
    R[..., 2, 2] = 1.0
    return R


def _scale(s_c, d_c, R, w=None, seg=None, n=None):
    """Least-squares scale of centred pairs at rotation R (per row, or per segment with ``seg``)."""
    rs = s_c @ R.transpose(1, 2) if seg is None else (s_c[:, None, :] @ R[seg].transpose(1, 2)).squeeze(1)
    num, den = (d_c * rs).sum(-1), (s_c * s_c).sum(-1)
    if seg is None:
        return (num.sum(-1) / den.sum(-1).clamp_min(1e-30)).clamp(S_MIN, S_MAX)
    num = torch.zeros(n, dtype=torch.float64, device=DEV).index_add_(0, seg, w * num)
    den = torch.zeros(n, dtype=torch.float64, device=DEV).index_add_(0, seg, w * den)
    return (num / den.clamp_min(1e-30)).clamp(S_MIN, S_MAX)


def tuple_fit(S: torch.Tensor, T: torch.Tensor, scale: bool = False, gravity: bool = False):
    """Fit of every candidate's 4 pairs: T ~ s * S @ R.T + t. S, T (C, 4, d) float64.
    Returns R (C, d, d), t (C, d), s (C,), rms (C,)."""
    one = torch.ones(len(S), dtype=torch.float64, device=DEV)
    if S.shape[-1] == 3 and gravity:                  # heading only (known vertical)
        sc, tc = S.mean(1), T.mean(1)
        a, b = S - sc[:, None], T - tc[:, None]
        R = rotz(torch.atan2((a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]).sum(-1),
                             (a[..., :2] * b[..., :2]).sum((-1, -2))))
    elif S.shape[-1] == 3:
        R, t, rms = kabsch(S, T)
        if not scale:
            return R, t, one, rms
    else:
        sc, tc = S.mean(1), T.mean(1)
        a, b = S - sc[:, None], T - tc[:, None]
        R = rot2(torch.atan2((a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]).sum(-1), (a * b).sum((-1, -2))))
    sc, tc = S.mean(1), T.mean(1)
    a, b = S - sc[:, None], T - tc[:, None]
    s = _scale(a, b, R) if scale else one
    t = tc - s[:, None] * (R @ sc[..., None]).squeeze(-1)
    err = s[:, None, None] * (S @ R.transpose(1, 2)) + t[:, None] - T
    return R, t, s, err.pow(2).sum(-1).mean(-1).sqrt()


def segment_fit(src: torch.Tensor, dst: torch.Tensor, w: torch.Tensor, seg: torch.Tensor, n: int,
                scale: bool = False, gravity: bool = False):
    """Weighted fit per segment: dst ~ s * src @ R.T + t. src, dst (K, d) float64, seg (K,) in [0, n).
    Returns R (n, d, d), t (n, d), s (n,), pairs per segment (fewer than 3: identity, to be ignored)."""
    d = src.shape[1]
    if d == 3 and not scale and not gravity:
        R, t, cnt = V.fit_segments(src, dst, w, seg, n)
        return R, t, torch.ones(n, dtype=torch.float64, device=DEV), cnt
    w = w.double()
    W = torch.zeros(n, dtype=torch.float64, device=DEV).index_add_(0, seg, w)
    cnt = torch.bincount(seg, minlength=n)
    Wc = W.clamp_min(1e-30)[:, None]
    cs = torch.zeros(n, d, dtype=torch.float64, device=DEV).index_add_(0, seg, w[:, None] * src) / Wc
    ct = torch.zeros(n, d, dtype=torch.float64, device=DEV).index_add_(0, seg, w[:, None] * dst) / Wc
    a, b = src - cs[seg], dst - ct[seg]
    m = torch.zeros(n, d, d, dtype=torch.float64, device=DEV).index_add_(0, seg, w[:, None, None] * a[:, :, None] * b[:, None, :])
    if d == 3 and not gravity:
        R = V.horn(m)
    else:                                             # 2D, or heading only about z (known vertical)
        R = (rotz if d == 3 else rot2)(torch.atan2(m[:, 0, 1] - m[:, 1, 0], m[:, 0, 0] + m[:, 1, 1]))
    R = torch.where((cnt >= 3)[:, None, None], R, torch.eye(d, dtype=torch.float64, device=DEV))
    s = _scale(a, b, R, w, seg, n) if scale else torch.ones(n, dtype=torch.float64, device=DEV)
    s = torch.where(cnt >= 3, s, torch.ones_like(s))
    t = ct - s[:, None] * (R @ cs[..., None]).squeeze(-1)
    return R, t, s, cnt


def lift(R: torch.Tensor, t: torch.Tensor, s: torch.Tensor):
    """(s R, t) as 3D maps for the shared 3D operations (``vote_ops.residuals``, ``match_objects``); a 2D
    pose becomes a map of the plane z = 0."""
    if R.shape[-1] == 3:
        return s[:, None, None] * R, t
    A = torch.zeros(len(R), 3, 3, dtype=torch.float64, device=DEV)
    A[:, :2, :2] = s[:, None, None] * R
    A[:, 2, 2] = 1.0
    return A, torch.cat([t, torch.zeros(len(t), 1, dtype=torch.float64, device=DEV)], 1)


def pad3(x: torch.Tensor) -> torch.Tensor:
    """Points (N, 2) as (N, 3) with z = 0; (N, 3) unchanged."""
    if x.shape[1] == 3:
        return x
    return torch.cat([x, torch.zeros(len(x), 1, dtype=x.dtype, device=x.device)], 1)
