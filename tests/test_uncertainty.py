"""Covariance propagation into descriptor space, covariance gate and vote weights (core/uncertainty.py)."""
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scipy.stats import chi2

torch = pytest.importorskip('torch')

from ellipse_recog.core import uncertainty as U          # noqa: E402
from ellipse_recog.core.types import EngineConfig         # noqa: E402
from ellipse_recog.tuplehash.descriptors import Descriptor  # noqa: E402

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _spd(rng, n, d, scale):
    A = rng.normal(0, 1, (n, 4, d, d))
    return scale ** 2 * (A @ A.transpose(0, 1, 3, 2) / d + 0.2 * np.eye(d))


def _tuples(rng, n, d, size=15.0):
    """Well-shaped tuples (no near-degenerate C height), in the canonical order of tuplehash."""
    P = rng.uniform(-size / 2, size / 2, (4 * n, 4, d))
    if d == 3:
        h, order, valid = Descriptor('frame', 3, 4, False).canonical(P)
        valid &= (h[:, 2] > 0.2 * h[:, 0]) & (h[:, 1] > 1) & (h[:, 1] < h[:, 0] - 1)
    else:
        h, order, valid = Descriptor('astrometry', 2, 4, False).canonical(P)
    P = np.take_along_axis(P, order[:, :, None], axis=1)[valid][:n]
    assert len(P) == n
    return P


@pytest.mark.parametrize('normalised', [False, True])
def test_descriptors_equal_tuplehash(normalised):
    rng = np.random.default_rng(0)
    P3 = rng.uniform(-10, 10, (300, 4, 3))
    h, _ = Descriptor('frame', 3, 4, normalised).encode_ordered(P3)
    assert np.allclose(U.frame_descriptor(torch.as_tensor(P3), normalised).numpy(), h, atol=1e-10)
    P2 = rng.uniform(-10, 10, (300, 4, 2))
    h2, order, valid = Descriptor('astrometry', 2, 4, normalised).canonical(P2)
    P2o = np.take_along_axis(P2, order[:, :, None], axis=1)
    assert np.allclose(U.astrometry_descriptor(torch.as_tensor(P2o), normalised).numpy()[valid], h2[valid], atol=1e-10)


@pytest.mark.parametrize('kind,d', [('frame', 3), ('astrometry', 2)])
@pytest.mark.parametrize('normalised', [False, True])
def test_jacobian_matches_finite_differences(kind, d, normalised):
    rng = np.random.default_rng(1)
    P = torch.as_tensor(_tuples(rng, 200, d), device=DEV)
    J, _ = U.jacobian(P, kind, normalised)
    eps = 1e-6
    Jn = torch.zeros_like(J)
    for p in range(4):
        for a in range(d):
            dP = torch.zeros_like(P)
            dP[:, p, a] = eps
            Jn[:, :, p, a] = (U.descriptor(P + dP, kind, normalised) - U.descriptor(P - dP, kind, normalised)) / (2 * eps)
    assert (J - Jn).abs().max().item() < 1e-6 * max(1.0, J.abs().max().item())


@pytest.mark.parametrize('kind,d', [('frame', 3), ('astrometry', 2)])
def test_common_rigid_error_cancels(kind, d):
    rng = np.random.default_rng(2)
    P = torch.as_tensor(_tuples(rng, 100, d), device=DEV)
    J, _ = U.jacobian(P, kind)
    t = torch.as_tensor(rng.normal(0, 1, (100, 1, d)), device=DEV).expand(-1, 4, -1)
    assert torch.einsum('nkpa,npa->nk', J, t).abs().max().item() < 1e-9
    if d == 3:
        om = torch.as_tensor(rng.normal(0, 1, (100, 1, 3)), device=DEV).expand(-1, 4, -1)
        rot = torch.linalg.cross(om, P, dim=-1)                       # small rotation: dp = omega x p
    else:
        rot = torch.stack([-P[..., 1], P[..., 0]], -1)
    assert torch.einsum('nkpa,npa->nk', J, rot).abs().max().item() < 1e-8


@pytest.mark.parametrize('kind,d', [('frame', 3), ('astrometry', 2)])
@pytest.mark.parametrize('scale_sigma', [0.0, 0.05])
def test_covariance_matches_monte_carlo(kind, d, scale_sigma):
    """Empirical covariance of the descriptors of noisy tuples (0.2% point noise, optional common scale)."""
    rng = np.random.default_rng(3)
    P = _tuples(rng, 3, d)
    cov = _spd(rng, 3, d, 0.03)
    S = U.tuple_covariance(torch.as_tensor(P, device=DEV), torch.as_tensor(cov, device=DEV), scale_sigma, kind).cpu().numpy()
    n = 100_000
    for k in range(3):
        Lc = np.linalg.cholesky(cov[k])
        noise = np.einsum('pab,npb->npa', Lc, rng.standard_normal((n, 4, d)))
        s = np.exp(scale_sigma * rng.standard_normal(n))[:, None, None]
        h = U.descriptor(torch.as_tensor(s * P[k][None] + noise), kind).numpy()
        E = np.cov(h.T)
        sd = np.sqrt(np.diag(S[k]))
        rel = np.abs(E - S[k]) / np.outer(sd, sd)
        assert rel.max() < 0.03, (k, rel.max())
        # calibration: share of noisy descriptors inside the 95% gate
        h0 = U.descriptor(torch.as_tensor(P[k][None]), kind).numpy()[0]
        diff = h - h0
        d2 = np.einsum('na,ab,nb->n', diff, np.linalg.inv(S[k]), diff)
        assert abs(np.mean(d2 <= chi2.ppf(0.95, len(h0))) - 0.95) < 0.01


def test_isotropic_variances_equal_full_covariances():
    rng = np.random.default_rng(4)
    P = torch.as_tensor(_tuples(rng, 50, 3), device=DEV)
    var = torch.as_tensor(rng.uniform(0.01, 0.1, (50, 4)), device=DEV)
    full = var[..., None, None] * torch.eye(3, dtype=torch.float64, device=DEV)
    assert torch.allclose(U.tuple_covariance(P, var, 0.1), U.tuple_covariance(P, full, 0.1), atol=1e-12)


def test_scale_direction_of_the_normalised_descriptor_is_zero():
    rng = np.random.default_rng(5)
    P = torch.as_tensor(_tuples(rng, 20, 3), device=DEV)
    cov = torch.as_tensor(_spd(rng, 20, 3, 0.1), device=DEV)
    assert torch.allclose(U.tuple_covariance(P, cov, 0.3, normalised=True), U.tuple_covariance(P, cov, 0.0, normalised=True))
    J, h = U.jacobian(P, 'frame')
    # scaling the points by (1 + e) moves the metric descriptor by e * h
    assert torch.allclose(torch.einsum('nkpa,npa->nk', J, P - P[:, :1]), h, atol=1e-9)


def test_lookup_reach_contains_the_gate():
    rng = np.random.default_rng(6)
    P = torch.as_tensor(_tuples(rng, 100, 3), device=DEV)
    S = U.tuple_covariance(P, torch.as_tensor(_spd(rng, 100, 3, 0.1), device=DEV), 0.0)
    cfg = EngineConfig(gate='covariance', gate_quantile=0.95, extra={'map_var_max': 0.01})
    r = U.lookup_reach(S, cfg)
    Sm = 0.01 * torch.eye(6, dtype=torch.float64, device=DEV)
    q = chi2.ppf(0.95, 6)
    Lc = torch.linalg.cholesky(S + Sm)
    x = torch.as_tensor(rng.normal(0, 1, (100, 1000, 6)), device=DEV)
    x = x / x.norm(dim=-1, keepdim=True) * math.sqrt(q)                # points on the gate boundary
    e = torch.einsum('nab,nkb->nka', Lc, x)
    assert (e.norm(dim=-1) <= r[:, None] * (1 + 1e-9)).all()
    assert (e.norm(dim=-1).amax(1) >= 0.9 * r).all()                   # and not much larger


def test_gate_and_weight():
    rng = np.random.default_rng(7)
    C, w = 400, 6
    A = rng.normal(0, 0.1, (C, w, w))
    Sq = torch.as_tensor(A @ A.transpose(0, 2, 1) + 0.01 * np.eye(w), device=DEV)
    Sm = torch.as_tensor(np.broadcast_to(0.02 * np.eye(w), (C, w, w)).copy(), device=DEV)
    hq = torch.as_tensor(rng.normal(0, 5, (C, w)), device=DEV)
    hm = hq + torch.as_tensor(rng.normal(0, 0.3, (C, w)), device=DEV)
    cfg = EngineConfig(gate='covariance', vote_weight='agreement')
    keep, wt = U.gate_and_weight(hq, Sq, hm, Sm, None, cfg)
    S = (Sq + Sm).cpu().numpy()
    diff = (hm - hq).cpu().numpy()
    d2 = np.einsum('na,nab,nb->n', diff, np.linalg.inv(S), diff)
    assert np.array_equal(keep.cpu().numpy(), d2 <= chi2.ppf(0.95, w))
    assert np.allclose(wt.cpu().numpy(), np.exp(-d2 / 2))
    cfg.gate = 'radius'
    assert U.gate_and_weight(hq, Sq, hm, Sm, None, cfg)[0].all()
    cfg.vote_weight = 'count'
    assert (U.gate_and_weight(hq, Sq, hm, Sm, None, cfg)[1] == 1).all()
    # likelihood: same d2, a tight tuple weighs more than a loose one; more density, less weight
    cfg.vote_weight = 'likelihood'
    S0 = torch.eye(w, dtype=torch.float64, device=DEV)[None].repeat(3, 1, 1) * torch.tensor([0.01, 0.1, 0.1],
                                                                                          dtype=torch.float64, device=DEV)[:, None, None]
    h0 = torch.zeros(3, w, dtype=torch.float64, device=DEV)
    h1 = h0.clone()
    h1[:, 0] = torch.sqrt(S0[:, 0, 0])                              # d2 = 1 for every one
    rho = torch.tensor([100.0, 100.0, 1000.0], dtype=torch.float64, device=DEV)
    _, wl = U.gate_and_weight(h0, S0, h1, None, rho, cfg)
    assert wl[0] > wl[1] > wl[2]
    assert ((wl > 0) & (wl < 1)).all()


def test_likelihood_decision():
    from ellipse_recog.core import decision as D
    cfg = EngineConfig(dim=3, decision='likelihood', log_odds_threshold=10.0, extra={'p_found': 0.5})
    s2 = 0.04
    logdet = 3 * math.log(2 * math.pi * s2)
    # group 0: 6 close matches in a sparse map; group 1: 6 matches at the gate edge in a dense map;
    # group 2: one match outside the gate (adds nothing)
    g = np.array([0] * 6 + [1] * 6 + [2])
    d2 = np.array([0.5] * 6 + [10.0] * 6 + [20.0])
    logrho = np.array([math.log(0.01)] * 6 + [math.log(1.0)] * 6 + [math.log(0.01)])
    groups = dict(votes=np.array([5.0, 9.0, 1.0]), match_group=g, match_d2=d2, match_logdet=np.full(13, logdet),
                  match_logrho=logrho)
    llr = D.scores(groups, cfg)
    assert llr[0] > llr[1] > 0 and llr[2] == 0
    one = math.log1p(0.5 * math.exp(-0.25 - 0.5 * logdet - math.log(0.01)))
    assert abs(llr[0] - 6 * one) < 1e-9
    best, score = D.decide(groups, 100, cfg)
    assert best == 0 and abs(score - (llr[0] - 10.0)) < 1e-9
    cfg.extra['log_odds_slope'] = 1.0                        # threshold 10 + 1 * 100: rejected
    best, score = D.decide(groups, 100, cfg)
    assert best is None and score < 0
    assert D.decide({'votes': np.zeros(0)}, 10, cfg) == (None, -np.inf)
    # precomputed llr gives the same answer
    cfg.extra['log_odds_slope'] = 0.0
    assert D.decide(dict(votes=groups['votes'], llr=llr), 100, cfg)[0] == 0
    # second-best ratio: a group next to the best one is not the second answer
    t = np.array([[0, 0, 0], [3, 0, 0], [100, 0, 0]], float)
    assert D.second_ratio([10.0, 9.0, 2.0], t) == 5.0
    assert D.second_ratio([10.0, 9.0, 2.0]) == pytest.approx(10 / 9)


def test_match_terms_against_explicit_formula():
    from ellipse_recog.core import decision as D
    rng = np.random.default_rng(8)
    xm = rng.uniform(-30, 30, (200, 3))
    R = Rotation.from_euler('z', 0.7).as_matrix()
    t = np.array([5.0, -3.0, 0.2])
    qi = np.arange(50)
    mi = rng.choice(200, 50, replace=False)
    xq = (xm[mi] - t) @ R + rng.normal(0, 0.1, (50, 3))       # map = R q + t
    covq = _spd(rng, 50, 3, 0.1)[:, 0]
    covm = _spd(rng, 200, 3, 0.05)[:, 0]
    lr = D.map_log_density(xm, 5.0)
    T = lambda v: torch.as_tensor(v, device=DEV)
    out = D.match_terms(T(R[None]), T(t[None]), T(np.zeros(50, int)), T(qi), T(mi), T(xq), T(covq), T(xm), T(covm), T(lr))
    e = xq @ R.T + t - xm[mi]
    S = R @ covq @ R.T + covm[mi]
    d2 = np.einsum('na,nab,nb->n', e, np.linalg.inv(S), e)
    assert np.allclose(out['match_d2'].cpu().numpy(), d2)
    assert np.allclose(out['match_logdet'].cpu().numpy(), np.log(np.linalg.det(2 * np.pi * S)))
    assert np.allclose(out['match_logrho'].cpu().numpy(), lr[mi])


def test_lookup_box_contains_the_gate():
    rng = np.random.default_rng(9)
    P = torch.as_tensor(_tuples(rng, 50, 3), device=DEV)
    S = U.tuple_covariance(P, torch.as_tensor(_spd(rng, 50, 3, 0.1), device=DEV), 0.0)
    cfg = EngineConfig(gate='covariance', extra={'map_var_max': 0.01})
    box = U.lookup_box(S, cfg)
    q = chi2.ppf(0.95, 6)
    Lc = torch.linalg.cholesky(S + 0.01 * torch.eye(6, dtype=torch.float64, device=DEV))
    x = torch.as_tensor(rng.normal(0, 1, (50, 2000, 6)), device=DEV)
    e = torch.einsum('nab,nkb->nka', Lc, x / x.norm(dim=-1, keepdim=True) * math.sqrt(q))
    assert (e.abs() <= box[:, None, :] * (1 + 1e-9)).all()


def test_decide_accepts_gpu_tensors():
    from ellipse_recog.core import decision as D
    cfg = EngineConfig(dim=3, decision='likelihood', log_odds_threshold=1.0)
    T = lambda v: torch.as_tensor(v, device=DEV)
    groups = dict(votes=T([3.0, 5.0]), pairs=T([10, 2]), match_group=T([0, 0, 1, 1, 1]), match_d2=T([0.5] * 5),
                  match_logdet=T([-3.0] * 5), match_logrho=T([-4.0] * 5))
    best, score = D.decide(groups, 50, cfg)
    assert best == 0 and score > 0                              # group 1 has 3 matches but only 2 pooled pairs


def test_lookup_reach_with_length_scaled_map_term():
    rng = np.random.default_rng(10)
    P = torch.as_tensor(_tuples(rng, 40, 3), device=DEV)
    var = torch.full((40, 4), 0.04, dtype=torch.float64, device=DEV)
    Sn = U.tuple_covariance(P, var, 0.0, normalised=True)
    L = (P[:, 1] - P[:, 0]).norm(dim=1)
    c = U.map_var_l2(Sn, L, quantile=1.0)
    assert np.isclose(c, float((U.max_eigenvalue(Sn) * L ** 2).max()))
    cfg = EngineConfig(gate='covariance', extra={'map_var_l2': c})
    r = U.lookup_reach(Sn, cfg, length=L, dof=6)
    expect = torch.sqrt(chi2.ppf(0.95, 6) * (U.max_eigenvalue(Sn) + c / L ** 2))
    assert torch.allclose(r, expect)
    # without length: the old behaviour (map_var_max, width of S)
    cfg.extra['map_var_max'] = 0.0
    assert torch.allclose(U.lookup_reach(Sn, cfg), torch.sqrt(chi2.ppf(0.95, 5) * U.max_eigenvalue(Sn)))
