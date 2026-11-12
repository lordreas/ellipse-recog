"""Uncertainty of tuple descriptors, the covariance gate of the lookup and the vote weights (items L2, L3).

Per-landmark covariances are propagated to first order into descriptor space. The lookup then keeps a
map tuple only if its descriptor lies inside the chi-square gate of the pair, and a candidate whose
descriptors agree well votes more than one at the edge of the gate.

Conventions (all functions take torch tensors on any device; use float64):

- Tuple points ``P`` (T, 4, d) are ORDERED: row k of ``P`` is the tuple in the order that gives the
  descriptor (A, B, C, D). Reorder the covariances in the same way.
- ``cov`` (T, 4, d, d) per-point covariances in the frame of ``P`` (query frame for query tuples, map frame
  for map tuples). Isotropic points may be given as variances (T, 4) instead.
- ``kind = 'frame'`` (d = 3): ``h = [L, c_u, c_v, d_u, d_v, d_w]`` of ``tuplehash`` (``gpu/torch_ops.py:
  variants``), width w = 6, unit metre. ``kind = 'astrometry'`` (d = 2): the metric astrometry quad of
  ``tuplehash/quad2d.py`` / ``Descriptor('astrometry', 2, 4, scale_invariant=False)``:
  ``h = [L, x_C, y_C, x_D, y_D]`` with ``z = (Q - A) / (B - A)`` (complex), ``x = Re z + Im z``,
  ``y = Re z - Im z``; width 5; ``L`` in metres, the four coordinates without unit.
- ``normalised=True``: the scale-invariant descriptor (``scale='normalised'`` of the engine): 'frame'
  ``h[1:] / L`` (w = 5), 'astrometry' the four coordinates (w = 4).
- Scale term: a scale factor ``s`` common to the whole landmark set with relative standard deviation
  ``scale_sigma`` adds ``scale_sigma**2 * g g^T`` with ``g = dh / d(log s)``: ``g = h`` for 'frame',
  ``g = [L, 0, 0, 0, 0]`` for 'astrometry', ``g = 0`` for the normalised descriptors.
- First order is good up to about 1% relative point error (checked on the Boreas map). An error common
  to the four points (translation, rotation) cancels exactly (tested), so only independent per-landmark
  errors belong in ``cov``.
"""
from __future__ import annotations

import math

import torch

WIDTH = {('frame', False): 6, ('frame', True): 5, ('astrometry', False): 5, ('astrometry', True): 4}
CHUNK = 131_072


def chi2_quantile(q: float, dof: int) -> float:
    from scipy.stats import chi2
    return float(chi2.ppf(q, dof))


# ---- descriptors (reference implementations, same numbers as tuplehash) ---------------------------
def frame_descriptor(P: torch.Tensor, normalised: bool = False) -> torch.Tensor:
    """Descriptor of ordered 3D tuples P (T, 4, 3): [L, c_u, c_v, d_u, d_v, d_w]."""
    A, B, C, D = P.unbind(1)
    ab = B - A
    L = ab.norm(dim=-1)
    u = ab / L[:, None]
    c, d = C - A, D - A
    cu = (c * u).sum(-1)
    perp = c - cu[:, None] * u
    cv = perp.norm(dim=-1)
    v = perp / cv[:, None]
    w = torch.linalg.cross(u, v, dim=-1)
    h = torch.stack([L, cu, cv, (d * u).sum(-1), (d * v).sum(-1), (d * w).sum(-1)], -1)
    return h[:, 1:] / L[:, None] if normalised else h


def astrometry_descriptor(P: torch.Tensor, normalised: bool = False) -> torch.Tensor:
    """Descriptor of ordered 2D quads P (T, 4, 2): [L, x_C, y_C, x_D, y_D] (metric astrometry quad)."""
    A, B = P[:, 0], P[:, 1]
    D = torch.complex(B[:, 0] - A[:, 0], B[:, 1] - A[:, 1])
    out = [] if normalised else [D.abs()]
    for k in (2, 3):
        z = torch.complex(P[:, k, 0] - A[:, 0], P[:, k, 1] - A[:, 1]) / D
        out += [z.real + z.imag, z.real - z.imag]
    return torch.stack(out, -1)


def descriptor(P: torch.Tensor, kind: str = 'frame', normalised: bool = False) -> torch.Tensor:
    return frame_descriptor(P, normalised) if kind == 'frame' else astrometry_descriptor(P, normalised)


# ---- Jacobians -----------------------------------------------------------------------------------
def frame_jacobian(P: torch.Tensor, normalised: bool = False):
    """Analytic d h / d P of the 'frame' descriptor: (T, w, 4, 3) in the coordinates of P, and h (T, 6).

    First-order change for point errors written in the tuple frame (u along AB, v towards C, w = u x v):
    alpha = (dB_v - dA_v)/L, beta = (dB_w - dA_w)/L, gamma = (dC_w - dA_w - beta c_u)/c_v;
    dL = dB_u - dA_u; dc_u = dC_u - dA_u + alpha c_v; dc_v = dC_v - dA_v - alpha c_u;
    dd_u = dD_u - dA_u + alpha d_v + beta d_w; dd_v = dD_v - dA_v - alpha d_u + gamma d_w;
    dd_w = dD_w - dA_w - beta d_u - gamma d_v.
    """
    T = len(P)
    A, B, C, D = P.unbind(1)
    ab = B - A
    L = ab.norm(dim=-1)
    u = ab / L[:, None]
    c, d = C - A, D - A
    cu = (c * u).sum(-1)
    perp = c - cu[:, None] * u
    cv = perp.norm(dim=-1)
    v = perp / cv[:, None]
    w = torch.linalg.cross(u, v, dim=-1)
    du, dv, dw = (d * u).sum(-1), (d * v).sum(-1), (d * w).sum(-1)
    h = torch.stack([L, cu, cv, du, dv, dw], -1)
    z = P.new_zeros((T, 4, 3))
    iA, iB, iC, iD, U, V, W = 0, 1, 2, 3, 0, 1, 2
    al, be, ga = z.clone(), z.clone(), z.clone()
    al[:, iB, V], al[:, iA, V] = 1 / L, -1 / L
    be[:, iB, W], be[:, iA, W] = 1 / L, -1 / L
    ga[:, iC, W], ga[:, iA, W] = 1 / cv, -1 / cv
    ga = ga - be * (cu / cv)[:, None, None]
    e = lambda x: x[:, None, None]
    J = P.new_zeros((T, 6, 4, 3))
    J[:, 0, iB, U], J[:, 0, iA, U] = 1, -1
    J[:, 1, iC, U], J[:, 1, iA, U] = 1, -1
    J[:, 1] += al * e(cv)
    J[:, 2, iC, V], J[:, 2, iA, V] = 1, -1
    J[:, 2] -= al * e(cu)
    J[:, 3, iD, U], J[:, 3, iA, U] = 1, -1
    J[:, 3] += al * e(dv) + be * e(dw)
    J[:, 4, iD, V], J[:, 4, iA, V] = 1, -1
    J[:, 4] += -al * e(du) + ga * e(dw)
    J[:, 5, iD, W], J[:, 5, iA, W] = 1, -1
    J[:, 5] += -be * e(du) - ga * e(dv)
    F = torch.stack([u, v, w], 1)                                      # rows: frame axes in P coordinates
    J = torch.einsum('nkpf,nfx->nkpx', J, F)
    if normalised:
        J = (J[:, 1:] - (h[:, 1:] / L[:, None])[:, :, None, None] * J[:, :1]) / L[:, None, None, None]
    return J, h


def astrometry_jacobian(P: torch.Tensor, normalised: bool = False):
    """Analytic d h / d P of the metric astrometry quad: (T, w, 4, 2), and h (T, 5).

    With complex points, z = (Q - A) / (B - A) changes by dz = (dQ + (z - 1) dA - z dB) / (B - A);
    a complex factor c = a + ib acting on e = (ex, ey) gives d Re z = a ex - b ey, d Im z = b ex + a ey.
    """
    T = len(P)
    A, B = P[:, 0], P[:, 1]
    Dc = torch.complex(B[:, 0] - A[:, 0], B[:, 1] - A[:, 1])
    L = Dc.abs()
    J = P.new_zeros((T, 5, 4, 2))
    J[:, 0, 1, 0], J[:, 0, 1, 1] = Dc.real / L, Dc.imag / L
    J[:, 0, 0] = -J[:, 0, 1]
    h = [L]
    for row, k in ((1, 2), (3, 3)):
        z = torch.complex(P[:, k, 0] - A[:, 0], P[:, k, 1] - A[:, 1]) / Dc
        h += [z.real + z.imag, z.real - z.imag]
        for p, coef in ((k, 1 / Dc), (0, (z - 1) / Dc), (1, -z / Dc)):
            a, b = coef.real, coef.imag
            J[:, row, p, 0], J[:, row, p, 1] = a + b, a - b              # x = Re z + Im z
            J[:, row + 1, p, 0], J[:, row + 1, p, 1] = a - b, -(a + b)   # y = Re z - Im z
    h = torch.stack(h, -1)
    return (J[:, 1:] if normalised else J), h


def jacobian(P: torch.Tensor, kind: str = 'frame', normalised: bool = False):
    if kind == 'frame':
        return frame_jacobian(P, normalised)
    if kind == 'astrometry':
        return astrometry_jacobian(P, normalised)
    raise ValueError(f'unknown descriptor kind {kind!r}')


def scale_direction(h: torch.Tensor, kind: str, normalised: bool = False) -> torch.Tensor:
    """g = d h / d(log s) of the full descriptor h (T, 6 or 5)."""
    if normalised:
        return h.new_zeros((len(h), WIDTH[(kind, True)]))
    if kind == 'frame':
        return h
    g = torch.zeros_like(h)
    g[:, 0] = h[:, 0]
    return g


# ---- covariance of tuple descriptors ---------------------------------------------------------------
def tuple_covariance(P: torch.Tensor, cov: torch.Tensor, scale_sigma=0.0, kind: str = 'frame', *,
                     normalised: bool = False, chunk: int = CHUNK) -> torch.Tensor:
    """First-order covariance S (T, w, w) of the descriptors of ordered tuples.

    P (T, 4, d) ordered tuple points; cov (T, 4, d, d) per-point covariances (or (T, 4) isotropic
    variances); scale_sigma: relative standard deviation of one scale factor common to the landmark set
    (float or (T,) tensor; 0 = metric scale known); kind 'frame' (d = 3) or 'astrometry' (d = 2).
    """
    T = len(P)
    w = WIDTH[(kind, normalised)]
    S = P.new_empty((T, w, w))
    iso = cov.dim() == 2
    for a in range(0, T, chunk):
        J, h = jacobian(P[a:a + chunk], kind, normalised)
        c = cov[a:a + chunk]
        if iso:
            S[a:a + chunk] = torch.einsum('nkpa,np,nlpa->nkl', J, c, J)
        else:
            S[a:a + chunk] = torch.einsum('nkpa,npab,nlpb->nkl', J, c, J)
        if not normalised and (torch.is_tensor(scale_sigma) or scale_sigma):
            g = scale_direction(h, kind)
            ss = scale_sigma[a:a + chunk] if torch.is_tensor(scale_sigma) and scale_sigma.dim() else scale_sigma
            ss = torch.as_tensor(ss, dtype=P.dtype, device=P.device)
            S[a:a + chunk] += (ss ** 2).reshape(-1, 1, 1) * g[:, :, None] * g[:, None, :]
    return S


# ---- lookup and gate -------------------------------------------------------------------------------
def max_eigenvalue(S: torch.Tensor, chunk: int = 1 << 20) -> torch.Tensor:
    """Largest eigenvalue of every (w, w) block."""
    return torch.cat([torch.linalg.eigvalsh(S[a:a + chunk])[:, -1] for a in range(0, len(S), chunk)]) if len(S) \
        else S.new_zeros(0)


def lookup_reach(S: torch.Tensor, cfg, length: torch.Tensor | None = None, dof: int | None = None) -> torch.Tensor:
    """Radius (T,) of a ball around each query descriptor that contains its chi-square gate.

    The gate of a pair uses S_q + S_m. The map term is bounded by ``cfg.extra['map_var_max']`` (largest
    eigenvalue of the map tuple covariances, or a high quantile of it; default 0 = no map term), since
    lambda_max(S_q + S_m) <= lambda_max(S_q) + lambda_max(S_m). ``cfg.extra['reach_max']`` (optional)
    caps the radius to bound the candidates of loose tuples.

    Normalised lookup of the scale term (``scale = 'term'``): the normalised covariance of a map tuple scales
    with 1 / |AB|^2, so one bound over all map tuples is set by the shortest ones and the ball grows over
    the whole descriptor space. Then pass ``length`` (T,) = |AB| of each probe (divided by 1 + 2 scale_sigma
    for the scale range) and set ``cfg.extra['map_var_l2']`` = bound of lambda_max(S_m,normalised) * L_m^2
    (``map_var_l2(...)``): the map term becomes map_var_l2 / length^2. ``dof`` = width of the descriptor
    that is gated afterwards (6 for the metric 3D descriptor; default the width of S).
    """
    w = S.shape[-1] if dof is None else int(dof)
    q = chi2_quantile(cfg.gate_quantile, w)
    lam = max_eigenvalue(S)
    if length is not None and cfg.extra.get('map_var_l2') is not None:
        lam = lam + float(cfg.extra['map_var_l2']) / length.to(lam.dtype).clamp_min(1e-9) ** 2
    else:
        lam = lam + float(cfg.extra.get('map_var_max', 0.0))
    r = torch.sqrt(q * lam.clamp_min(0))
    if cfg.extra.get('reach_max') is not None:
        r = r.clamp_max(float(cfg.extra['reach_max']))
    return r


def map_var_l2(S_norm: torch.Tensor, length: torch.Tensor, quantile: float = 0.999, sample: int = 1_000_000) -> float:
    """Bound of lambda_max(S_m) * L_m^2 over the map tuples (normalised covariances S_norm, |AB| = length),
    for :func:`lookup_reach` with ``length``; a quantile of a random sample of at most ``sample`` tuples."""
    v = max_eigenvalue(S_norm.double()) * length.double() ** 2
    if len(v) > sample:
        v = v[torch.randperm(len(v), device=v.device)[:sample]]
    return float(torch.quantile(v, quantile)) if len(v) else 0.0


def lookup_box(S: torch.Tensor, cfg) -> torch.Tensor:
    """Half-widths (T, w) of the axis-aligned box that contains the chi-square gate of each probe:
    sqrt(q * (S_kk + map_var_max)). Tighter than the ball of :func:`lookup_reach` when the gate is long
    along a few directions (a grid can visit the cells of the box instead of those of the ball)."""
    w = S.shape[-1]
    q = chi2_quantile(cfg.gate_quantile, w)
    var = S.diagonal(dim1=-2, dim2=-1) + float(cfg.extra.get('map_var_max', 0.0))
    return torch.sqrt(q * var.clamp_min(0))


def mahalanobis(diff: torch.Tensor, S: torch.Tensor):
    """Squared Mahalanobis distance (C,) and log det(2 pi S) (C,) by a batched Cholesky factor."""
    Lc, info = torch.linalg.cholesky_ex(S)
    if bool((info != 0).any()):                         # not positive definite: add a small ridge
        bad = info != 0
        ridge = 1e-9 * S[bad].diagonal(dim1=-2, dim2=-1).abs().amax(-1).clamp_min(1e-12)
        Lc = Lc.clone()
        Lc[bad] = torch.linalg.cholesky(S[bad] + ridge[:, None, None] * torch.eye(S.shape[-1], dtype=S.dtype,
                                                                                    device=S.device))
    y = torch.linalg.solve_triangular(Lc, diff[..., None], upper=False)[..., 0]
    d2 = (y * y).sum(-1)
    logdet = 2 * torch.log(Lc.diagonal(dim1=-2, dim2=-1)).sum(-1) + S.shape[-1] * math.log(2 * math.pi)
    return d2, logdet


def ball_volume(r, w: int):
    """Volume of a w-dimensional ball of radius r."""
    return math.pi ** (w / 2) / math.gamma(w / 2 + 1) * r ** w


def density_from_counts(count: torch.Tensor, r, w: int) -> torch.Tensor:
    """Density of map tuples (per unit descriptor volume) from the count inside a ball of radius r."""
    return count.double().clamp_min(1) / ball_volume(r, w)


def log_likelihood_ratio(d2, logdet, density):
    """log of N(h_q - h_m; 0, S) / rho: matched against a chance tuple of density rho."""
    return -0.5 * d2 - 0.5 * logdet - torch.log(density)


def gate_and_weight(hq: torch.Tensor, Sq: torch.Tensor, hm: torch.Tensor, Sm: torch.Tensor | None,
                    density: torch.Tensor | None, cfg):
    """Covariance gate and vote weight per candidate.

    hq, hm (C, w) descriptors of the query tuple and the map tuple; Sq, Sm (C, w, w) their covariances
    (Sm None: no map term, the caller has put it into Sq); density (C,) of map tuples near hq per unit
    descriptor volume (needed for ``vote_weight = 'likelihood'``; else ``cfg.extra['tuple_density']``).

    keep: d2 <= chi-square quantile (``cfg.gate_quantile``, w degrees of freedom) when ``cfg.gate ==
    'covariance'``, else all. weight (float64): 'count' 1; 'agreement' exp(-d2/2); 'likelihood'
    w pi / (1 + w pi) with w = exp(-d2/2) / sqrt(det(2 pi S)) / rho and pi = ``cfg.extra['prior_in_map']``
    (default 0.05): the probability that the candidate is the true map tuple when a share pi of the
    query tuples has its partner in the map. A tight tuple counts more than a loose one at the same d2.
    """
    S = Sq if Sm is None else Sq + Sm
    d2, logdet = mahalanobis(hm - hq, S)
    if cfg.gate == 'covariance':
        keep = d2 <= chi2_quantile(cfg.gate_quantile, hq.shape[-1])
    else:
        keep = torch.ones_like(d2, dtype=torch.bool)
    mode = cfg.vote_weight
    if mode == 'count':
        weight = torch.ones_like(d2)
    elif mode == 'agreement':
        weight = torch.exp(-0.5 * d2)
    elif mode == 'likelihood':
        if density is None:
            if 'tuple_density' not in cfg.extra:
                raise ValueError("vote_weight 'likelihood' needs a density (argument or cfg.extra['tuple_density'])")
            density = torch.full_like(d2, float(cfg.extra['tuple_density']))
        prior = float(cfg.extra.get('prior_in_map', 0.05))
        llr = log_likelihood_ratio(d2, logdet, density.to(d2.dtype))
        weight = torch.sigmoid(llr + math.log(prior))
    else:
        raise ValueError(f'unknown vote weight {mode!r}')
    return keep, weight


# ---- landmark covariances --------------------------------------------------------------------------
# sigma(range) of a LiDAR object position, fitted on repeated observations of map objects (Boreas, map
# side only; scripts/core/prob_sigma_range.py): sigma = sqrt(a^2 + (b * range)^2), isotropic. Query against
# map on the validation split needs these sigmas x LIDAR_INFLATE for the 95% gate to hold 95% of the true
# tuple pairs (scripts/core/prob_calib.py: 88.4% at x1, 95.7% at x1.25).
LIDAR_SIGMA = dict(a=0.1392, b=0.000916)
LIDAR_INFLATE = 1.25


def lidar_sigma(rng, a: float | None = None, b: float | None = None):
    """Isotropic standard deviation (m) of a LiDAR object at sensor range ``rng`` (m)."""
    a = LIDAR_SIGMA['a'] if a is None else a
    b = LIDAR_SIGMA['b'] if b is None else b
    return (a * a + (b * rng) ** 2) ** 0.5


def isotropic_cov(sigma, d: int = 3):
    """(N, d, d) covariances sigma^2 I from (N,) standard deviations (numpy or torch)."""
    if torch.is_tensor(sigma):
        return sigma[:, None, None] ** 2 * torch.eye(d, dtype=sigma.dtype, device=sigma.device)
    import numpy as np
    sigma = np.asarray(sigma, dtype=np.float64)
    return sigma[:, None, None] ** 2 * np.eye(d)


def ray_cov(x, origin, sigma_range, sigma_across):
    """(N, d, d) covariance elongated along the viewing ray from ``origin`` (cameras, triangulation):
    sigma_range along the ray, sigma_across in the other directions; numpy, arrays (N,) or floats."""
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    ray = x - np.asarray(origin, dtype=np.float64)
    r = ray / np.linalg.norm(ray, axis=-1, keepdims=True)
    rr = r[:, :, None] * r[:, None, :]
    sr = np.broadcast_to(np.asarray(sigma_range, float), len(x))[:, None, None]
    st = np.broadcast_to(np.asarray(sigma_across, float), len(x))[:, None, None]
    return sr ** 2 * rr + st ** 2 * (np.eye(x.shape[1]) - rr)
